"""Regularizers R(x) — the single pluggable file.

Pick one per run via the algorithm config:
  regularizer: {_target_: functionals.TV, iso: true}   +   lam: 0.01
All expose value(x) (per-batch scalar), grad(x) where smooth, prox(x, tau)
where available, plus is_smooth / has_prox flags solvers use for compat checks.
Hard constraints (nonnegativity / box) are handled separately via the solver's
`constraint` option, but Nonneg/Box are also available here as prox-only
regularizers for splitting methods.
"""
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class Regularizer(ABC):
    is_smooth = False
    has_prox = False

    @abstractmethod
    def value(self, x):
        """R(x), one scalar per batch sample."""

    def grad(self, x):
        if not self.is_smooth:
            raise NotImplementedError(f"{type(self).__name__} is not smooth")
        x_ = x.detach().requires_grad_(True)
        v = self.value(x_).sum()
        return torch.autograd.grad(v, x_)[0]

    def prox(self, x, tau):
        """argmin_u R(u) + ||u - x||^2 / (2 tau)."""
        raise NotImplementedError


def grad2d(x, boundary='neumann'):
    """Forward differences; returns (B, C, 2, H, W)."""
    if boundary == 'periodic':
        gx = torch.roll(x, -1, dims=-2) - x
        gy = torch.roll(x, -1, dims=-1) - x
        return torch.stack([gx, gy], dim=2)
    gx = torch.zeros_like(x)
    gy = torch.zeros_like(x)
    gx[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
    gy[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
    return torch.stack([gx, gy], dim=2)


def div2d(p, boundary='neumann'):
    """Negative adjoint of grad2d: div(p), p of shape (B, C, 2, H, W)."""
    px, py = p[:, :, 0], p[:, :, 1]
    if boundary == 'periodic':
        dx = px - torch.roll(px, 1, dims=-2)
        dy = py - torch.roll(py, 1, dims=-1)
        return dx + dy
    dx = torch.zeros_like(px)
    dy = torch.zeros_like(py)
    dx[..., 0, :] = px[..., 0, :]
    dx[..., 1:-1, :] = px[..., 1:-1, :] - px[..., :-2, :]
    dx[..., -1, :] = -px[..., -2, :]
    dy[..., :, 0] = py[..., :, 0]
    dy[..., :, 1:-1] = py[..., :, 1:-1] - py[..., :, :-2]
    dy[..., :, -1] = -py[..., :, -2]
    return dx + dy


class Zero(Regularizer):
    is_smooth = True
    has_prox = True

    def value(self, x):
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

    def grad(self, x):
        return torch.zeros_like(x)

    def prox(self, x, tau):
        return x


class Tikhonov(Regularizer):
    """0.5 ||x||^2 (mode='identity') or 0.5 ||grad x||^2 (mode='gradient')."""
    is_smooth = True
    has_prox = True

    def __init__(self, mode='gradient', boundary='neumann'):
        assert mode in ('identity', 'gradient')
        self.mode = mode
        self.boundary = boundary

    def value(self, x):
        if self.mode == 'identity':
            return 0.5 * (x ** 2).flatten(1).sum(-1)
        return 0.5 * (grad2d(x, self.boundary) ** 2).flatten(1).sum(-1)

    def grad(self, x):
        if self.mode == 'identity':
            return x
        return -div2d(grad2d(x, self.boundary), self.boundary)

    def prox(self, x, tau):
        if self.mode == 'identity':
            return x / (1 + tau)
        # (I + tau L^T L)^-1 x via CG on the (Neumann-boundary) Laplacian
        u = x.clone()
        r = x - (u + tau * self.grad(u))
        p = r.clone()
        rs = (r * r).flatten(1).sum(-1)
        for _ in range(30):
            Ap = p + tau * self.grad(p)
            alpha = rs / ((p * Ap).flatten(1).sum(-1) + 1e-12)
            a = alpha.view(-1, 1, 1, 1)
            u = u + a * p
            r = r - a * Ap
            rs_new = (r * r).flatten(1).sum(-1)
            if rs_new.max() < 1e-12:
                break
            p = r + (rs_new / (rs + 1e-12)).view(-1, 1, 1, 1) * p
            rs = rs_new
        return u


class TV(Regularizer):
    """Total variation: isotropic sum_i ||(grad x)_i||_2 or anisotropic ||grad x||_1.

    value/grad use a smoothed sqrt (smooth_eps) so gradient-based solvers can
    use TV directly; prox is Chambolle's dual projection algorithm (exact TV).
    """
    is_smooth = True  # smoothed variant
    has_prox = True

    def __init__(self, iso=True, smooth_eps=1e-6, prox_iters=25):
        self.iso = iso
        self.smooth_eps = smooth_eps
        self.prox_iters = prox_iters

    def value(self, x):
        g = grad2d(x)
        if self.iso:
            mag = torch.sqrt((g ** 2).sum(dim=2) + self.smooth_eps ** 2)
        else:
            mag = g.abs().sum(dim=2)
        return mag.flatten(1).sum(-1)

    def prox(self, x, tau):
        if tau <= 0:
            return x
        # Chambolle (2004): u = x - tau*div(p), p updated by projected ascent
        p = torch.zeros_like(grad2d(x))
        step = 0.25
        for _ in range(self.prox_iters):
            g = grad2d(div2d(p) - x / tau)
            if self.iso:
                denom = 1.0 + step * torch.sqrt((g ** 2).sum(dim=2, keepdim=True) + 1e-12)
            else:
                denom = 1.0 + step * g.abs()
            p = (p + step * g) / denom
        return x - tau * div2d(p)


class L1Wavelet(Regularizer):
    """||W x||_1 over Haar detail coefficients (orthonormal => exact prox)."""
    has_prox = True

    def __init__(self, levels=3):
        self.levels = levels

    def _coeffs(self, x):
        from utils.wavelet import detail_mask, haar_dwt2
        w = haar_dwt2(x, self.levels)
        mask = detail_mask(x.shape, self.levels, x.device)
        return w, mask

    def value(self, x):
        w, mask = self._coeffs(x)
        return (w.abs() * mask).flatten(1).sum(-1)

    def prox(self, x, tau):
        from utils.wavelet import haar_idwt2
        w, mask = self._coeffs(x)
        soft = torch.sign(w) * (w.abs() - tau).clamp(min=0.0)
        w = torch.where(mask, soft, w)
        return haar_idwt2(w, self.levels)


class Nonneg(Regularizer):
    """Indicator of {x >= 0} (prox-only)."""
    has_prox = True

    def value(self, x):
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

    def prox(self, x, tau):
        return x.clamp(min=0.0)


class Box(Regularizer):
    """Indicator of {lo <= x <= hi} (prox-only)."""
    has_prox = True

    def __init__(self, lo=0.0, hi=1.0):
        self.lo, self.hi = lo, hi

    def value(self, x):
        return torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

    def prox(self, x, tau):
        return x.clamp(self.lo, self.hi)
