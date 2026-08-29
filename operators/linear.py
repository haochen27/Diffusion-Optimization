"""Linear forward operators, ported from DAPS++ forward_operator/__init__.py.

Changes vs DAPS++: images in [0,1]; device defaults to cpu; blurs support
circular padding (exact FFT adjoint, fft_diagonalizable) with 'reflect' kept
for DAPS++ parity; inpainting masks are built eagerly from an explicit seed.
"""
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F

from .base import LinearOperator, register_operator
from .resizer import Resizer
from .motionblur.motionblur import Kernel

__all__ = ['DownSampling', 'Inpainting', 'GaussianBlur', 'MotionBlur']


@register_operator(name='down_sampling')
class DownSampling(LinearOperator):
    has_negative_weights = True  # bicubic kernel has negative lobes (breaks RL)

    def __init__(self, resolution=256, scale_factor=4, device='cpu'):
        super().__init__(device)
        self.in_shape = (3, resolution, resolution)
        self.down_sample = Resizer([1, 3, resolution, resolution], 1 / scale_factor).to(self.device)

    def __call__(self, x):
        return self.down_sample(x)


def _make_mask(mask_type, resolution, rng, mask_len_range=None, mask_prob_range=None,
               margin=(32, 32)):
    """Build a (1, 1, H, W) keep-mask (1 = observed). Deterministic given rng."""
    H = W = resolution
    if mask_type == 'random':
        lo, hi = mask_prob_range
        prob = rng.uniform(lo, hi)
        mask = torch.ones(H * W)
        drop = rng.choice(H * W, int(H * W * prob), replace=False)
        mask[drop] = 0
        return mask.view(1, 1, H, W)
    # box / extreme
    lo, hi = (int(v) for v in mask_len_range)
    mh, mw = rng.randint(lo, hi), rng.randint(lo, hi)
    t = rng.randint(margin[0], H - margin[0] - mh)
    l = rng.randint(margin[1], W - margin[1] - mw)
    mask = torch.ones(1, 1, H, W)
    mask[..., t:t + mh, l:l + mw] = 0
    if mask_type == 'extreme':
        mask = 1.0 - mask
    return mask


@register_operator(name='inpainting')
class Inpainting(LinearOperator):
    def __init__(self, mask_type='box', mask_len_range=(96, 128), mask_prob_range=None,
                 resolution=256, seed=0, device='cpu'):
        assert mask_type in ('box', 'random', 'extreme')
        super().__init__(device)
        self.in_shape = (3, resolution, resolution)
        rng = np.random.RandomState(seed)
        self.mask = _make_mask(mask_type, resolution, rng,
                               mask_len_range, mask_prob_range).to(self.device)

    def __call__(self, x):
        return x * self.mask

    # masking is self-adjoint and idempotent
    def adjoint(self, y):
        return y * self.mask

    def gram(self, x):
        return x * self.mask


class _Blur(LinearOperator):
    """Shared conv/FFT machinery for Gaussian and motion blur.

    padding_mode='circular': H = IFFT2(m * FFT2(x)) with m = conj(FFT2(k_embedded)),
    matching F.conv2d (cross-correlation) with circular indexing; the adjoint is
    exact (multiplier conj(m)) and the operator is FFT-diagonalizable.
    padding_mode='reflect': DAPS++-parity ReflectionPad + conv2d; adjoint falls
    back to the autograd vjp of the base class.
    """

    def __init__(self, kernel, resolution=256, padding_mode='circular',
                 num_channels=3, device='cpu', **kwargs):
        super().__init__(device, **kwargs)
        self.in_shape = (num_channels, resolution, resolution)
        self.num_channels = num_channels
        self.resolution = resolution
        assert padding_mode in ('circular', 'reflect')
        self.padding_mode = padding_mode
        self.fft_diagonalizable = padding_mode == 'circular'

        kernel = kernel.to(torch.float32)
        self.kernel = (kernel / kernel.sum()).to(self.device)
        self.kernel_size = self.kernel.shape[-1]

        if self.fft_diagonalizable:
            c = self.kernel_size // 2
            k_img = torch.zeros(resolution, resolution, device=self.device)
            k_img[:self.kernel_size, :self.kernel_size] = self.kernel
            k_img = torch.roll(k_img, shifts=(-c, -c), dims=(0, 1))
            self._m = torch.conj(torch.fft.fft2(k_img))  # forward multiplier
        else:
            self._weight = self.kernel.view(1, 1, self.kernel_size, self.kernel_size).repeat(num_channels, 1, 1, 1)

    def __call__(self, x):
        if self.fft_diagonalizable:
            return torch.fft.ifft2(self._m * torch.fft.fft2(x)).real
        pad = self.kernel_size // 2
        return F.conv2d(F.pad(x, (pad,) * 4, mode='reflect'), self._weight,
                        groups=self.num_channels)

    def adjoint(self, y):
        if self.fft_diagonalizable:
            return torch.fft.ifft2(torch.conj(self._m) * torch.fft.fft2(y)).real
        return super().adjoint(y)

    def kernel_fft(self):
        if not self.fft_diagonalizable:
            raise NotImplementedError("kernel_fft requires padding_mode='circular'")
        return self._m


@register_operator(name='gaussian_blur')
class GaussianBlur(_Blur):
    def __init__(self, kernel_size=61, intensity=3.0, resolution=256,
                 padding_mode='circular', num_channels=3, device='cpu', **kwargs):
        n = np.zeros((kernel_size, kernel_size))
        n[kernel_size // 2, kernel_size // 2] = 1
        k = scipy.ndimage.gaussian_filter(n, sigma=intensity)
        super().__init__(torch.from_numpy(k), resolution, padding_mode,
                         num_channels, device, **kwargs)


@register_operator(name='kernel_blur')
class KernelBlur(_Blur):
    """Blur with a measured / simulated PSF loaded from disk (.npy or .tif):
    non-negative, sum-normalized, odd-sized square kernel — e.g. the
    diffraction-limited microscopy PSFs of the diffusion-prior project
    (psf_kernels/{confocal_NA1.4_525nm, two_photon_NA0.8_800nm, NA1.05_650nm}.npy,
    63x63 at 65 nm/px, psf-generator). Same conv/FFT machinery as GaussianBlur;
    the source project convolves with ReflectionPad, ours defaults to circular
    (exact FFT adjoint) — `padding_mode=reflect` reproduces theirs."""

    def __init__(self, kernel_path, resolution=512, padding_mode='circular',
                 num_channels=1, device='cpu', kernel_size=None, intensity=None,
                 **kwargs):
        # kernel_size / intensity: inherited Gaussian-blur keys when a problem
        # config swaps the operator via Hydra merge — the kernel file defines both
        path = str(kernel_path)
        if path.endswith('.npy'):
            k = np.load(path).astype(np.float32)
        else:
            from PIL import Image
            k = np.array(Image.open(path)).astype(np.float32)
        if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0:
            raise ValueError(f"PSF kernel must be odd square 2D, got {k.shape}")
        k = np.clip(k, 0.0, None)
        if k.sum() <= 0:
            raise ValueError(f"PSF kernel {path} has non-positive sum")
        self.kernel_path = path
        super().__init__(torch.from_numpy(k), resolution, padding_mode,
                         num_channels, device, **kwargs)


@register_operator(name='motion_blur')
class MotionBlur(_Blur):
    def __init__(self, kernel_size=61, intensity=0.5, resolution=256, seed=0,
                 padding_mode='circular', device='cpu'):
        # motionblur.Kernel draws from global np.random; seed around it
        state = np.random.get_state()
        np.random.seed(seed)
        k = Kernel(size=(kernel_size, kernel_size), intensity=intensity).kernelMatrix
        np.random.set_state(state)
        super().__init__(torch.from_numpy(k.astype(np.float32)), resolution,
                         padding_mode, device=device)
