"""Nonlinear forward operators, ported from DAPS++ with native [0,1] range
(the DAPS++ [-1,1]<->[0,1] conversions are removed).
"""
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .base import Operator, register_operator
from .fastmri_utils import fft2c_new, ifft2c_new


@register_operator(name='phase_retrieval')
class PhaseRetrieval(Operator):
    """y = |F pad(x)| — oversampled Fourier magnitude.

    eps keeps abs() differentiable at 0 for gradient-based solvers.
    """
    noise_scale = 1.0  # sigma is quoted directly on [0,1]-image magnitudes

    def __init__(self, oversample=2.0, resolution=256, eps=1e-12, device='cpu'):
        super().__init__(device)
        self.pad = int((oversample / 8.0) * resolution)
        self.in_shape = (3, resolution, resolution)
        self.eps = eps

    def __call__(self, x):
        x = F.pad(x, (self.pad,) * 4)
        if not torch.is_complex(x):
            x = x.type(torch.complex64)
        fft2_m = torch.view_as_complex(fft2c_new(torch.view_as_real(x)))
        return torch.sqrt(fft2_m.real ** 2 + fft2_m.imag ** 2 + self.eps ** 2)

    def _fft(self, x_full):
        return torch.view_as_complex(fft2c_new(torch.view_as_real(x_full.type(torch.complex64))))

    def _ifft(self, z):
        return torch.view_as_complex(ifft2c_new(torch.view_as_real(z))).real

    def embed(self, x):
        """Zero-pad an image into the oversampled field the magnitudes live on."""
        return F.pad(x, (self.pad,) * 4)

    def crop(self, x_full):
        p, (_, res, _) = self.pad, self.in_shape
        return x_full[..., p:p + res, p:p + res]

    def data_proj(self, x_full, y):
        """Projection onto the measurement set {u : |F u| = y}: keep the phase,
        replace the Fourier magnitudes. The A7 building block of HIO/ER/DR."""
        z = self._fft(x_full)
        return self._ifft(y * z / (z.abs() + 1e-12))

    def spectral_init(self, y, n_iter=50, trunc=3.0, generator=None):
        """Wirtinger-flow-style spectral initializer: the leading eigenvector
        of A^T diag(w) A (A = F o embed) via power iteration, with the
        largest magnitudes truncated (w_i = y_i^2 if y_i^2 <= trunc^2 * mean,
        else 0) so heavy-tailed entries do not dominate. The eigenvector is
        sign-fixed (images are nonnegative), scaled by ||y|| (= ||x|| for a
        unitary F), and channel-aligned. Deterministic up to the power-
        iteration start; lands in the basin of attraction instead of a random
        one, so it is a strong warm start for any solver (init='spectral')."""
        w = y ** 2
        if trunc:
            cap = trunc ** 2 * w.mean(dim=(-2, -1), keepdim=True)
            w = torch.where(w <= cap, w, torch.zeros_like(w))
        shape = (y.shape[0], *self.in_shape)
        v = torch.randn(shape, generator=generator).to(y.device)
        for _ in range(n_iter):
            v = self.crop(self._ifft(w * self._fft(self.embed(v))))
            norm = v.flatten(2).norm(dim=2).clamp(min=1e-12)
            v = v / norm.view(*norm.shape, 1, 1)
        v = v * torch.sign(v.mean(dim=(-2, -1), keepdim=True))
        scale = y.flatten(2).norm(dim=2)
        x = (v * scale.view(*scale.shape, 1, 1)).clamp(0.0, 1.0)
        return self._align_channels(x)

    def hio_init(self, y, n_hio=200, n_er=50, beta=0.9, generator=None):
        """Fienup HIO + ER warm start from the measured magnitudes.

        Alternates the magnitude projection with the support + [0,1] box
        constraint; returns a cropped [0,1] image for gradient-based refinement.
        """
        p, (_, res, _) = self.pad, self.in_shape
        support = torch.zeros_like(y, dtype=torch.bool)
        support[..., p:p + res, p:p + res] = True
        # one phase field shared across channels: couples the per-channel
        # flip/shift ambiguities so RGB solves land in the same orientation
        shape = (y.shape[0], 1, *y.shape[2:])
        phase = 2 * torch.pi * torch.rand(shape, generator=generator).to(y.device)
        x_full = self._ifft(y * torch.exp(1j * phase))
        for k in range(n_hio + n_er):
            x_new = self.data_proj(x_full, y)
            valid = support & (x_new >= 0) & (x_new <= 1)
            if k < n_hio:
                x_full = torch.where(valid, x_new, x_full - beta * x_new)
            else:  # ER: hard projection
                x_full = torch.where(valid, x_new, torch.zeros_like(x_new))
                x_full = torch.where(support, x_full.clamp(0.0, 1.0), torch.zeros_like(x_full))
        x = x_full[..., p:p + res, p:p + res].clamp(0.0, 1.0)
        return self._align_channels(x)

    @staticmethod
    def _align_channels(x):
        """Undo per-channel rot180 ambiguity by correlating against channel 0."""
        chans = [x[:, :1]]
        ref = chans[0] - chans[0].mean()
        for c in range(1, x.shape[1]):
            xc = x[:, c:c + 1]
            xf = torch.rot90(xc, 2, dims=(-2, -1))
            m = xc.mean()
            if ((xf - m) * ref).sum() > ((xc - m) * ref).sum():
                xc = xf
            chans.append(xc)
        return torch.cat(chans, dim=1)


@register_operator(name='nonlinear_blur')
class NonlinearBlur(Operator):
    """Learned kernel-space blur (bkse KernelWizard, GOPRO_wVAE checkpoint).

    The random latent kernel is fixed with np seed 0, as in DAPS++.
    """

    def __init__(self, opt_yml_path='operators/bkse/options/generate_blur/default.yml',
                 resolution=256, device='cpu'):
        super().__init__(device)
        self.in_shape = (3, resolution, resolution)
        self.blur_model = self._load_model(opt_yml_path)
        kernel_np = np.random.RandomState(0).randn(1, 512, 2, 2) * 1.2
        self.random_kernel = torch.from_numpy(kernel_np).float().to(self.device)

    def _load_model(self, opt_yml_path):
        from .bkse.models.kernel_encoding.kernel_wizard import KernelWizard

        with open(opt_yml_path) as f:
            opt = yaml.safe_load(f)['KernelWizard']
        model = KernelWizard(opt)
        model.eval()
        model.load_state_dict(torch.load(opt['pretrained'], map_location='cpu'))
        model.requires_grad_(False)
        return model.to(self.device)

    def __call__(self, x):
        kernel = self.random_kernel.repeat(x.shape[0], 1, 1, 1)
        return self.blur_model.adaptKernel(x, kernel=kernel).clamp(0.0, 1.0)


@register_operator(name='high_dynamic_range')
class HighDynamicRange(Operator):
    """Saturation around mid-gray: y = clip(scale * (x - 0.5) + 0.5, 0, 1).

    Preserves the DAPS++ [-1,1] semantics (clip(scale*x)) in [0,1]; a naive
    clip(scale*x, 0, 1) would only saturate highlights.
    """

    def __init__(self, scale=2.0, resolution=256, device='cpu'):
        super().__init__(device)
        self.in_shape = (3, resolution, resolution)
        self.scale = scale

    def __call__(self, x):
        return torch.clip(self.scale * (x - 0.5) + 0.5, 0.0, 1.0)
