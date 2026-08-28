"""Data-fidelity terms D(y, z) operating in measurement space z = H(x).

Solvers stay generic across noise models: they call value/grad on z (composing
with the operator via grad_x) or prox for splitting methods. The problem
config pairs each fidelity with the matching noise model and ties sigma/scale
via OmegaConf interpolation.
"""
from abc import ABC, abstractmethod

import torch


class DataFidelity(ABC):
    has_prox = False

    @abstractmethod
    def value(self, z, y):
        """D(y, z), one scalar per batch sample."""

    @abstractmethod
    def grad(self, z, y):
        """dD/dz."""

    def prox(self, z, y, tau):
        """argmin_u D(u, y) + ||u - z||^2 / (2 tau)."""
        raise NotImplementedError

    def value_x(self, op, x, y):
        return self.value(op(x), y)

    def grad_x(self, op, x, y, return_value=False):
        """d/dx D(y, H(x)) in one autograd pass (works for nonlinear H).
        Operators that are not autograd-traceable (op.autograd = False, e.g.
        an external PDE solver) go through their explicit vjp instead."""
        if not getattr(op, 'autograd', True):
            with torch.no_grad():
                z = op(x)
                val = self.value(z, y).sum()
                gz = self.grad(z, y)
            g = op.vjp(x, gz)
            return (g, val) if return_value else g
        x_ = x.detach().requires_grad_(True)
        val = self.value(op(x_), y).sum()
        g = torch.autograd.grad(val, x_)[0]
        if return_value:
            return g, val.detach()
        return g


class GaussianLS(DataFidelity):
    """D = ||z - y||^2 / (2 sigma^2) — Gaussian negative log-likelihood."""
    has_prox = True

    def __init__(self, sigma=0.05):
        self.sigma = sigma

    def value(self, z, y):
        return ((z - y) ** 2).flatten(1).sum(-1) / (2 * self.sigma ** 2)

    def grad(self, z, y):
        return (z - y) / self.sigma ** 2

    def prox(self, z, y, tau):
        a = tau / self.sigma ** 2
        return (z + a * y) / (1 + a)


class PoissonNLL(DataFidelity):
    """Poisson negative log-likelihood for counts c = scale * y at rate scale * z + b.

    D = sum_i [ (scale*z_i + b) - c_i * log(scale*z_i + b) ]  (constants dropped)
    b is a small background keeping the log defined; z is clamped below at
    (eps - b)/scale inside value/grad so rates stay positive.
    """
    has_prox = True

    def __init__(self, scale=100.0, background=1e-6, eps=1e-8):
        self.scale = scale
        self.b = background
        self.eps = eps

    def _rate(self, z):
        return torch.clamp(self.scale * z + self.b, min=self.eps)

    def value(self, z, y):
        c = self.scale * y
        rate = self._rate(z)
        return (rate - c * torch.log(rate)).flatten(1).sum(-1)

    def grad(self, z, y):
        c = self.scale * y
        return self.scale * (1.0 - c / self._rate(z))

    def prox(self, z, y, tau):
        # 0 = (u - z)/tau + s - c*s/(s*u + b)  =>  s u^2 + B u + C = 0
        # float64: the discriminant cancels catastrophically in float32
        s, b = self.scale, self.b
        z64, c = z.double(), s * y.double()
        B = b - s * z64 + tau * s ** 2
        C = b * tau * s - b * z64 - tau * c * s
        disc = torch.clamp(B ** 2 - 4 * s * C, min=0.0)
        u = (-B + torch.sqrt(disc)) / (2 * s)
        return torch.clamp(u, min=0.0).to(z.dtype)


class PoissonNLLSigned(DataFidelity):
    """Poisson NLL in the DPS / InverseBench [-1, 1] convention (pairs with
    operators.PoissonNoiseSigned): intensities u = (z+1)/2, counts at rate
    u * 255 * rate. Delegates to PoissonNLL on the mapped variables —
    value/grad pick up the du/dz = 1/2 chain factor, prox maps the quadratic
    (z - z0)^2 = 4 (u - u0)^2 to tau/4 in intensity space. A distinct class
    (not a PoissonNLL flag) so name-based solver compat excludes solvers
    that assume nonnegative [0, 1] data (Richardson-Lucy)."""
    has_prox = True

    def __init__(self, rate=0.392, background=1e-6, eps=1e-8):
        self.rate = float(rate)
        self._p = PoissonNLL(scale=255.0 * self.rate, background=background,
                             eps=eps)

    @staticmethod
    def _u(t):
        return (t + 1.0) * 0.5

    def value(self, z, y):
        return self._p.value(self._u(z), self._u(y).clamp(0.0, 1.0))

    def grad(self, z, y):
        return 0.5 * self._p.grad(self._u(z), self._u(y).clamp(0.0, 1.0))

    def prox(self, z, y, tau):
        u = self._p.prox(self._u(z), self._u(y).clamp(0.0, 1.0), tau / 4.0)
        return 2.0 * u - 1.0


class MixedPGLS(DataFidelity):
    """Mixed Poisson-Gaussian likelihood on [0,1] intensities, in the
    standard Gaussian approximation with data-fixed weights (pairs with
    operators.MixedPoissonGaussianNoise):

        D = 1/2 sum_i (z_i - y_i)^2 / v_i,   v_i = max(y_i, 0)/scale + sigma_read^2

    Freezing the variance at the data y keeps D quadratic in z (convex,
    closed-form prox), the usual practice for mixed shot/read noise."""
    has_prox = True

    def __init__(self, scale=100.0, sigma_read=0.01, eps=1e-8):
        self.scale = scale
        self.sigma_read = sigma_read
        self.eps = eps

    def _var(self, y):
        return torch.clamp(y, min=0.0) / self.scale + self.sigma_read ** 2 + self.eps

    def value(self, z, y):
        return (((z - y) ** 2) / self._var(y)).flatten(1).sum(-1) / 2

    def grad(self, z, y):
        return (z - y) / self._var(y)

    def prox(self, z, y, tau):
        a = tau / self._var(y)
        return (z + a * y) / (1 + a)


class MixedPGLSSigned(DataFidelity):
    """MixedPGLS in the DPS [-1, 1] convention (pairs with
    operators.MixedPoissonGaussianNoiseSigned): delegates on the mapped
    intensities u = (t+1)/2 with the same chain factors as PoissonNLLSigned
    (grad x 1/2, prox tau/4). `rate` follows the 255*rate peak-count
    convention; sigma_read quoted on [0,1] intensities."""
    has_prox = True

    def __init__(self, rate=0.392, sigma_read=0.01, eps=1e-8):
        self.rate = float(rate)
        self._p = MixedPGLS(scale=255.0 * self.rate, sigma_read=sigma_read,
                            eps=eps)

    @staticmethod
    def _u(t):
        return (t + 1.0) * 0.5

    def value(self, z, y):
        return self._p.value(self._u(z), self._u(y).clamp(0.0, 1.0))

    def grad(self, z, y):
        return 0.5 * self._p.grad(self._u(z), self._u(y).clamp(0.0, 1.0))

    def prox(self, z, y, tau):
        u = self._p.prox(self._u(z), self._u(y).clamp(0.0, 1.0), tau / 4.0)
        return 2.0 * u - 1.0
