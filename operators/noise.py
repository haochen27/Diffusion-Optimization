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
    """Effective std = sigma * sigma_scale. sigma_scale converts a level
    quoted for another signal range into [0, 1] units (0.5 when sigma is
    quoted on [-1, 1] signals)."""

    def __init__(self, sigma=0.05, sigma_scale=1.0):
        self.sigma = sigma * sigma_scale

    def sample(self, y0, generator=None):
        # draw on the generator's device (CPU in main.py) so the measurement is
        # bit-identical regardless of cfg.device
        device = generator.device if generator is not None else y0.device
        n = torch.randn(y0.shape, generator=generator, device=device, dtype=y0.dtype)
        return y0 + self.sigma * n.to(y0.device)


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
