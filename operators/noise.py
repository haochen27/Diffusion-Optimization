"""Measurement noise models: y = H(x) + n (Gaussian) or y = Poisson(H(x)).

All sampling takes an optional torch.Generator so measurements are
reproducible per image.
"""
from abc import ABC, abstractmethod

import torch


class NoiseModel(ABC):
    @abstractmethod
    def sample(self, y0, generator=None):
        """Draw a noisy measurement from clean H(x)."""


class GaussianNoise(NoiseModel):
    def __init__(self, sigma=0.05):
        self.sigma = sigma

    def sample(self, y0, generator=None):
        # draw on the generator's device (CPU in main.py) so the measurement is
        # bit-identical regardless of cfg.device
        device = generator.device if generator is not None else y0.device
        n = torch.randn(y0.shape, generator=generator, device=device, dtype=y0.dtype)
        return y0 + self.sigma * n.to(y0.device)


class PoissonNoiseSigned(NoiseModel):
    """Poisson shot noise in the DPS / InverseBench [-1, 1] convention:
    intensities u = (y+1)/2 (clamped below at eps), counts drawn at
    lam = u * 255 * rate, mapped back and clamped to [-1, 1].

        rate = 1.0   -> peak 255 photons (DPS default)
        rate = 0.392 -> peak ~100 photons
        rate = 0.04  -> peak ~10 photons (low-light fluorescence)

    For science pipelines whose measurements live on [-1, 1]-referenced
    scales; the [0, 1] image tasks keep `PoissonNoise`. Values outside
    [-1, 1] (mean/std-normalized fields) saturate, as in InverseBench."""

    def __init__(self, rate=0.392, eps=1e-8):
        self.rate = float(rate)
        self.eps = float(eps)

    def sample(self, y0, generator=None):
        device = generator.device if generator is not None else y0.device
        peak = 255.0 * self.rate
        lam = (((y0 + 1.0) * 0.5).clamp(min=self.eps) * peak).to(device)
        counts = torch.poisson(lam, generator=generator)
        return ((counts / peak) * 2.0 - 1.0).clamp(-1.0, 1.0).to(y0.device)


class MixedPoissonGaussianNoise(NoiseModel):
    """Camera model on [0,1] intensities: Poisson shot noise plus additive
    Gaussian read noise, y = Poisson(scale * H(x)) / scale + sigma_read * n.
    `scale` = photons per unit intensity; `sigma_read` in intensity units."""

    def __init__(self, scale=100.0, sigma_read=0.01):
        self.scale = scale
        self.sigma_read = sigma_read

    def sample(self, y0, generator=None):
        device = generator.device if generator is not None else y0.device
        rate = (torch.clamp(y0, min=0.0) * self.scale).to(device)
        counts = torch.poisson(rate, generator=generator)
        n = torch.randn(y0.shape, generator=generator, device=device,
                        dtype=y0.dtype)
        return (counts / self.scale + self.sigma_read * n).to(y0.device)


class MixedPoissonGaussianNoiseSigned(NoiseModel):
    """Mixed Poisson + Gaussian read noise in the DPS [-1, 1] convention:
    shot noise at lam = 255*rate*(y+1)/2 plus read noise of std `sigma_read`
    (quoted on [0,1] intensities), mapped back and clamped to [-1, 1]."""

    def __init__(self, rate=0.392, sigma_read=0.01, eps=1e-8):
        self.rate = float(rate)
        self.sigma_read = sigma_read
        self.eps = float(eps)

    def sample(self, y0, generator=None):
        device = generator.device if generator is not None else y0.device
        peak = 255.0 * self.rate
        lam = (((y0 + 1.0) * 0.5).clamp(min=self.eps) * peak).to(device)
        counts = torch.poisson(lam, generator=generator)
        n = torch.randn(y0.shape, generator=generator, device=device,
                        dtype=y0.dtype)
        u = counts / peak + self.sigma_read * n
        return (u * 2.0 - 1.0).clamp(-1.0, 1.0).to(y0.device)


class HeteroGaussianNoise(NoiseModel):
    """Per-measurement Gaussian noise: y = H(x) + sigma_i * n, with the sigma
    vector loaded from a setup export (black hole: per-visibility thermal
    sigmas on view_as_real (B, m, 2) measurements; a zero entry — the flux
    row — stays noiseless). Matches InverseBench's vis_thermal model."""

    def __init__(self, setup_path='checkpoints/blackhole/bh_setup.pt'):
        self.sigma = torch.load(setup_path, map_location='cpu',
                                weights_only=True)['sigma']  # (m,)

    def sample(self, y0, generator=None):
        device = generator.device if generator is not None else y0.device
        n = torch.randn(y0.shape, generator=generator, device=device,
                        dtype=y0.dtype)
        sigma = self.sigma.to(y0.device).view(1, -1, 1)
        return y0 + sigma * n.to(y0.device)


class PoissonNoise(NoiseModel):
    """y = Poisson(scale * H(x)) / scale, in intensity units.

    `scale` is photons per unit intensity (peak count for [0,1] data). The
    output is NOT re-clamped to [0,1] — clamping would bias the likelihood.
    """

    def __init__(self, scale=100.0):
        self.scale = scale

    def sample(self, y0, generator=None):
        # sample and rescale on the generator's device (CPU in main.py) so the
        # measurement is bit-identical regardless of cfg.device
        device = generator.device if generator is not None else y0.device
        rate = (torch.clamp(y0, min=0.0) * self.scale).to(device)
        counts = torch.poisson(rate, generator=generator)
        return (counts / self.scale).to(y0.device)
