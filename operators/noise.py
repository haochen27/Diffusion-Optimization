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


class EHTNoise(NoiseModel):
    """InverseBench ``noise_type='eht'`` corruption for black-hole imaging.

    The reference calls ``ehtim.Image.observe_same`` with ``ampcal=False``
    and ``phasecal=False``. Its legacy corruption path first adds
    baseline-dependent complex thermal noise and then applies station-based
    amplitude gains and atmospheric phases. The one-time black-hole setup
    exports station/time indices so this runtime implementation needs only
    tensors, not ehtim.

    Gain defaults match ehtim: a 10% station-constant error followed by a
    10% station-and-time-varying error. Phases are uniform on [0, 2 pi) per
    station and time. Unlike InverseBench's unseeded numpy path, the supplied
    torch generator makes each measurement reproducible across solvers and
    CPU/GPU devices.
    """

    def __init__(self, setup_path='checkpoints/blackhole/bh_setup.pt',
                 gain_offset=0.1, gain_std=0.1):
        d = torch.load(setup_path, map_location='cpu', weights_only=True)
        required = ('sigma', 'station1', 'station2', 'time_index',
                    'num_stations', 'num_times')
        missing = [k for k in required if k not in d]
        if missing:
            raise RuntimeError(
                f"{setup_path} predates EHT noise metadata ({missing}); "
                "rerun `python scripts/setup_blackhole.py`")
        self.sigma = d['sigma'][:-1].float()
        self.station1 = d['station1'].long()
        self.station2 = d['station2'].long()
        self.time_index = d['time_index'].long()
        self.num_stations = int(d['num_stations'])
        self.num_times = int(d['num_times'])
        self.gain_offset = float(gain_offset)
        self.gain_std = float(gain_std)

    @staticmethod
    def _randn(shape, generator, dtype, device):
        return torch.randn(shape, generator=generator, device=device,
                           dtype=dtype)

    def sample(self, y0, generator=None):
        # BlackHoleImaging returns view_as_real(visibilities + final flux row).
        if y0.shape[-1] != 2 or y0.shape[1] != self.sigma.numel() + 1:
            raise ValueError(
                "EHTNoise expects (B, num_visibilities + 1, 2) complex "
                "visibilities with a final flux row")
        dtype = y0.dtype
        draw_device = generator.device if generator is not None else y0.device
        vis = torch.view_as_complex(y0[:, :-1].contiguous().to(draw_device))
        sigma = self.sigma.to(draw_device)

        # ehtim cerror(sigma): independent N(0,sigma^2) real/imaginary draws.
        nr = self._randn(vis.shape, generator, dtype, draw_device)
        ni = self._randn(vis.shape, generator, dtype, draw_device)
        vis = vis + torch.complex(nr, ni) * sigma.view(1, -1)

        # Station-constant and station/time-varying amplitude corruptions.
        g_const = self.gain_offset * self._randn(
            (y0.shape[0], self.num_stations), generator, dtype, draw_device)
        g_var = self.gain_std * self._randn(
            (y0.shape[0], self.num_times, self.num_stations), generator, dtype,
            draw_device)
        s1, s2 = self.station1.to(draw_device), self.station2.to(draw_device)
        ti = self.time_index.to(draw_device)
        gain_all = ((1.0 + g_const[:, None, :]) * (1.0 + g_var)).abs()
        gain = torch.sqrt(gain_all[:, ti, s1] * gain_all[:, ti, s2])

        # Atmospheric station phases; baseline phase is phase(t2)-phase(t1).
        phase_all = 2.0 * torch.pi * torch.rand(
            (y0.shape[0], self.num_times, self.num_stations),
            generator=generator, device=draw_device, dtype=dtype)
        phase = phase_all[:, ti, s2] - phase_all[:, ti, s1]
        vis = vis * gain * torch.exp(1j * phase)

        out = y0.to(draw_device).clone()
        out[:, :-1] = torch.view_as_real(vis).to(dtype)
        # Total flux is not corrupted, matching the reference measurement.
        return out.to(y0.device)


class PoissonNoise(NoiseModel):
    """y = Poisson(scale * H(x)) / scale, in intensity units.

    `scale` is photons per unit intensity (peak count for [0,1] data). By
    default the output is NOT re-clamped to [0,1] — clamping biases the
    likelihood at bright pixels. `clamp=True` saturates counts at the peak
    (intensity 1.0), matching the InverseBench/DPS detector convention.
    """

    def __init__(self, scale=100.0, clamp=False):
        self.scale = scale
        self.clamp = clamp

    def sample(self, y0, generator=None):
        # sample and rescale on the generator's device (CPU in main.py) so the
        # measurement is bit-identical regardless of cfg.device
        device = generator.device if generator is not None else y0.device
        rate = (torch.clamp(y0, min=0.0) * self.scale).to(device)
        counts = torch.poisson(rate, generator=generator)
        y = counts / self.scale
        if self.clamp:
            y = y.clamp(max=1.0)
        return y.to(y0.device)
