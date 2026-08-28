"""Multi-coil MRI (SENSE) — ported from InverseBench
inverse_problems/multi_coil_mri.py.

Pipeline x is the coil-combined MVUE image as 2 real channels (complex
viewed via view_as_real), scaled by the 0.99-quantile of its magnitude.
Forward: multiply by per-slice ESPIRiT sensitivity maps, centered
orthonormal FFT, undersample phase-encode lines (R-fold acceleration with
an ACS block, seeded), return view_as_real float32 (B, C, H, W, 2).

Per-sample state: the maps (and stored k-space) differ per slice, so
main.py calls `set_sample(batch)` before measuring/evaluating each batch
(batch_size must be 1). Two measurement modes:
  measurement='simulate' (default): y = mask * F(maps * mvue_target), fed
    through the standard seeded noise path — DiffOps-consistent, mild
    inverse crime;
  measurement='stored': y = mask * measured k-space from the dataset
    (real scanner data; main.py bypasses op(target) + noise for it).
"""
import numpy as np
import torch

from .base import LinearOperator, register_operator


@register_operator(name='multi_coil_mri')
class MultiCoilMRI(LinearOperator):
    noise_scale = 1.0
    x_range = None

    def __init__(self, resolution=320, acceleration_ratio=4, pattern='random',
                 orientation='vertical', mask_seed=0, measurement='simulate',
                 device='cpu'):
        super().__init__(device)
        self.in_shape = (2, resolution, resolution)
        assert measurement in ('simulate', 'stored')
        self.measurement = measurement
        # 8% ACS center lines for R <= 6, 4% beyond (fastMRI convention)
        acs_frac = 0.08 if 1 < acceleration_ratio <= 6 else 0.04
        acs_lines = int(np.floor(acs_frac * resolution))
        mask = self._make_mask(acs_lines, resolution, acceleration_ratio,
                               pattern, mask_seed)
        if orientation == 'vertical':
            mask = mask[None, None, None, :]
        elif orientation == 'horizontal':
            mask = mask[None, None, :, None]
        else:
            raise NotImplementedError(orientation)
        self.mask = torch.from_numpy(mask.astype(bool)).to(self.device)
        self.maps = None
        self._kspace = None

    @staticmethod
    def _make_mask(acs_lines, total_lines, R, pattern, seed):
        rng = np.random.RandomState(seed)
        num_sampled = np.floor(total_lines / R)
        center = np.arange((total_lines - acs_lines) // 2,
                           (total_lines + acs_lines) // 2)
        outer = np.setdiff1d(np.arange(total_lines), center)
        if pattern == 'random':
            picked = rng.choice(outer, size=int(num_sampled - acs_lines),
                                replace=False)
        elif pattern == 'equispaced':
            picked = outer[::int(R)]
        else:
            raise NotImplementedError(pattern)
        mask = np.zeros(total_lines)
        mask[center] = 1.0
        mask[picked] = 1.0
        return mask

    @staticmethod
    def _fft(x):
        x = torch.fft.fftshift(x, dim=(-2, -1))
        x = torch.fft.fft2(x, dim=(-2, -1), norm='ortho')
        return torch.fft.ifftshift(x, dim=(-2, -1))

    @staticmethod
    def _ifft(x):
        x = torch.fft.ifftshift(x, dim=(-2, -1))
        x = torch.fft.ifft2(x, dim=(-2, -1), norm='ortho')
        return torch.fft.fftshift(x, dim=(-2, -1))

    def set_sample(self, batch):
        """Per-slice state from the dataset item (batch_size 1)."""
        self.maps = batch['maps'].to(self.device)        # (1, C, H, W) complex64
        if 'kspace' in batch:
            self._kspace = batch['kspace'].to(self.device)

    def _require_maps(self):
        if self.maps is None:
            raise RuntimeError(
                "MultiCoilMRI: sensitivity maps unset — the dataset item must "
                "carry 'maps' and main.py must call op.set_sample(batch)")

    def __call__(self, x):
        self._require_maps()
        img = torch.view_as_complex(
            x.permute(0, 2, 3, 1).contiguous().float())  # (B, H, W)
        coils = self.maps * img.unsqueeze(1)
        return torch.view_as_real(self.mask * self._fft(coils)).float()

    def adjoint(self, y):
        self._require_maps()
        k = torch.view_as_complex(y.contiguous().float())
        img = (self.maps.conj() * self._ifft(self.mask * k)).sum(dim=1)
        return torch.view_as_real(img).permute(0, 3, 1, 2).contiguous().float()

    def stored_y(self):
        """Measured k-space, masked — the 'stored' measurement mode."""
        self._require_maps()
        if self._kspace is None:
            raise RuntimeError("MultiCoilMRI: no stored k-space in the batch")
        return torch.view_as_real(self.mask * self._kspace).float()
