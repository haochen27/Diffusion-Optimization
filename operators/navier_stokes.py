"""Navier-Stokes final-state observation (ported from InverseBench
inverse_problems/navier_stokes.py).

Pipeline x is the initial vorticity in the prior's normalized space
(w / (2*std), std 5); the operator unnormalizes, integrates the 2D
Navier-Stokes equation to `forward_time` with a pseudo-spectral
Crank-Nicolson + Heun scheme, and returns the stride-downsampled final
vorticity in raw units. The forward is autograd-traceable (unlike the
InverseBench original, which wraps it in no_grad), but backprop through
the O(10^2-10^3) time steps is memory-heavy — the derivative-free eki
inner is the recommended pairing. jvp is unsupported (adaptive stepping
syncs via .item()).
"""
import math

import torch
import torch.fft as fft

from .base import Operator, register_operator


class NavierStokes2d:
    """Pseudo-spectral solver: w_t = -u.grad(w) + (1/Re) Lap(w) + f with
    u = (psi_y, -psi_x), -Lap(psi) = w. Adaptive time step takes the
    smallest CFL step across the batch."""

    def __init__(self, s1, s2, L1=2 * math.pi, L2=2 * math.pi,
                 device=None, dtype=torch.float32):
        self.s1 = s1
        self.s2 = s2
        self.L1 = L1
        self.L2 = L2
        self.h = 1.0 / max(s1, s2)

        # wavenumbers for first derivatives
        freq_list1 = torch.cat((torch.arange(start=0, end=s1 // 2, step=1),
                                torch.zeros((1,)),
                                torch.arange(start=-s1 // 2 + 1, end=0, step=1)), 0)
        self.k1 = freq_list1.view(-1, 1).repeat(1, s2 // 2 + 1).type(dtype).to(device)

        freq_list2 = torch.cat((torch.arange(start=0, end=s2 // 2, step=1),
                                torch.zeros((1,))), 0)
        self.k2 = freq_list2.view(1, -1).repeat(s1, 1).type(dtype).to(device)

        # negative Laplacian
        freq_list1 = torch.cat((torch.arange(start=0, end=s1 // 2, step=1),
                                torch.arange(start=-s1 // 2, end=0, step=1)), 0)
        k1 = freq_list1.view(-1, 1).repeat(1, s2 // 2 + 1).type(dtype).to(device)
        freq_list2 = torch.arange(start=0, end=s2 // 2 + 1, step=1)
        k2 = freq_list2.view(1, -1).repeat(s1, 1).type(dtype).to(device)
        self.G = ((4 * math.pi ** 2) / (L1 ** 2)) * k1 ** 2 \
            + ((4 * math.pi ** 2) / (L2 ** 2)) * k2 ** 2

        # inverse of negative Laplacian
        self.inv_lap = self.G.clone()
        self.inv_lap[0, 0] = 1.0
        self.inv_lap = 1.0 / self.inv_lap

        # dealiasing mask (2/3 rule); [0,0]=0 keeps the mean zero
        self.dealias = (k1 ** 2 + k2 ** 2
                        <= (s1 / 3) ** 2 + (s2 / 3) ** 2).type(dtype).to(device)
        self.dealias[0, 0] = 0.0

    def stream_function(self, w_h, real_space=False):
        psi_h = self.inv_lap * w_h  # -Lap(psi) = w
        if real_space:
            return fft.irfft2(psi_h, s=(self.s1, self.s2))
        return psi_h

    def velocity_field(self, stream_f, real_space=True):
        q_h = (2 * math.pi / self.L2) * 1j * self.k2 * stream_f   # psi_y
        v_h = -(2 * math.pi / self.L1) * 1j * self.k1 * stream_f  # -psi_x
        if real_space:
            return (fft.irfft2(q_h, s=(self.s1, self.s2)),
                    fft.irfft2(v_h, s=(self.s1, self.s2)))
        return q_h, v_h

    def nonlinear_term(self, w_h, f_h=None):
        dealias_w_h = w_h * self.dealias
        w = fft.irfft2(dealias_w_h, s=(self.s1, self.s2))
        q, v = self.velocity_field(self.stream_function(dealias_w_h, real_space=False))
        nonlin = -1j * ((2 * math.pi / self.L1) * self.k1 * fft.rfft2(q * w)
                        + (2 * math.pi / self.L1) * self.k2 * fft.rfft2(v * w))
        if f_h is not None:
            nonlin = nonlin + f_h
        return nonlin

    def time_step(self, q, v, f, Re):
        max_speed = torch.max(torch.sqrt(q ** 2 + v ** 2)).item()
        xi = torch.sqrt(torch.max(torch.abs(f))).item() if f is not None else 1.0
        mu = (1.0 / Re) * xi * ((self.L1 / (2 * math.pi)) ** 0.75) \
            * ((self.L2 / (2 * math.pi)) ** 0.75)
        if max_speed == 0:
            return 0.5 * (self.h ** 2) / mu
        return min(0.5 * self.h / max_speed, 0.5 * (self.h ** 2) / mu)

    def solve(self, w, f=None, T=1.0, Re=100, adaptive=True, delta_t=1e-3):
        GG = (1.0 / Re) * self.G
        w_h = fft.rfft2(w)
        f_h = fft.rfft2(f) if f is not None else None
        if adaptive:
            q, v = self.velocity_field(self.stream_function(w_h))
            delta_t = self.time_step(q, v, f, Re)
        time = 0.0
        while time < T:
            current_delta_t = min(delta_t, T - time)
            # Heun inner step with Crank-Nicolson on the linear term
            nonlin1 = self.nonlinear_term(w_h, f_h)
            w_h_tilde = (w_h + current_delta_t * (nonlin1 - 0.5 * GG * w_h)) \
                / (1.0 + 0.5 * current_delta_t * GG)
            nonlin2 = self.nonlinear_term(w_h_tilde, f_h)
            w_h = (w_h + current_delta_t * (0.5 * (nonlin1 + nonlin2) - 0.5 * GG * w_h)) \
                / (1.0 + 0.5 * current_delta_t * GG)
            time += current_delta_t
            if adaptive:
                q, v = self.velocity_field(self.stream_function(w_h))
                delta_t = self.time_step(q, v, f, Re)
        return fft.irfft2(w_h, s=(self.s1, self.s2))


@register_operator(name='navier_stokes')
class NavierStokes(Operator):
    noise_scale = 1.0
    x_range = None

    def __init__(self, resolution=128, forward_time=1.0, Re=200.0,
                 downsample_factor=2, unnorm_scale=10.0, adaptive=True,
                 delta_t=2e-3, device='cpu'):
        super().__init__(device)
        self.in_shape = (1, resolution, resolution)
        self.forward_time = forward_time
        self.Re = Re
        self.downsample_factor = downsample_factor
        self.unnorm_scale = unnorm_scale  # w = x * 2*std, std 5
        self.adaptive = adaptive
        self.delta_t = delta_t
        L = 2 * math.pi
        self.solver = NavierStokes2d(resolution, resolution, L, L,
                                     device=self.device)
        t = torch.linspace(0, L, resolution + 1, device=self.device)[:-1]
        _, yy = torch.meshgrid(t, t, indexing='ij')
        self.force = -4 * torch.cos(4.0 * yy)

    def __call__(self, x):
        w0 = (x * self.unnorm_scale).squeeze(1)
        sol = self.solver.solve(w0, self.force, self.forward_time, self.Re,
                                adaptive=self.adaptive, delta_t=self.delta_t)
        sol = sol[..., ::self.downsample_factor, ::self.downsample_factor]
        return sol.unsqueeze(1).float()

    def jvp(self, x, v):
        raise NotImplementedError(
            "NavierStokes: adaptive stepping syncs via .item(); use vjp-based "
            "solvers or eki")
