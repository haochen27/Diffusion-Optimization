"""G4 — Douglas-Rachford / proximal splitting (A7 data prox + B2/B3 prox).

min f(x) + g(x) with neither term needing to be smooth:
    x = prox_{tau f}(z);   z <- z + relax * ( prox_{tau g}(2x - z) - x )

method='raar' (relaxed averaged alternating reflections) replaces the update
with the beta-weighted average of the DR step and the data prox itself,
    z <- beta * (z + prox_g(2x - z) - x) + (1 - beta) * x,
which stagnates less than pure DR/HIO on noisy magnitudes.

f is the data term, engaged through its prox (A7):
  * linear H + GaussianLS: prox_{tau D}(v) = (tau H^T H/sigma^2 + I)^-1
    (tau H^T y/sigma^2 + v), closed-form per frequency when H is
    FFT-diagonalizable, else inner CG (same solve as ADMM's x-step).
  * operators exposing data_proj (phase retrieval): projection onto the
    measurement set {u : H(u) = y}, iterated on the oversampled field with
    support + box + regularizer as prox_g — the relaxed-HIO scheme that DR
    generalizes (Fienup's HIO is this iteration up to the relaxation).

g collects the regularizer prox (B2) and the hard constraint (B3).
"""
import torch

from .base import IncompatibleSolverError, Solver
from utils.linops import cg_solve


class DouglasRachford(Solver):
    design = ('G4', 'Douglas-Rachford / Proximal Splitting (method=raar = RAAR)',
              'A7 data prox', 'B2/B3 prox')
    prox_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, tau=1.0, relax=1.0,
                 inner_iters=20, method='dr', beta=0.9, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.tau = tau
        self.relax = relax          # in (0, 2); 1 = unrelaxed DR
        self.inner_iters = inner_iters
        assert method in ('dr', 'raar')
        self.method = method
        self.beta = beta            # RAAR relaxation, typically 0.7-0.95

    def _update(self, z, x, g):
        """One splitting step from (z, prox_f(z)=x, prox_g(2x-z)=g)."""
        if self.method == 'raar':
            return self.beta * (z + g - x) + (1 - self.beta) * x
        return z + self.relax * (g - x)

    def check_compat(self):
        super().check_compat()
        if self.method == 'raar' and self.lam > 0:
            # RAAR's (1-beta) P_M anchor assumes prox_g is a projection onto a
            # set containing the solution; a scaled regularizer prox shrinks
            # the iterate every step and the anchor blocks the compensating
            # drift that plain DR tolerates
            raise IncompatibleSolverError(
                "RAAR needs a pure projection g-step: set lam=0 "
                "(support/box only) or use method=dr for regularized splits")
        if hasattr(self.op, 'data_proj'):
            return
        if not (self.op.is_linear and type(self.fid).__name__ == 'GaussianLS'):
            raise IncompatibleSolverError(
                f"DouglasRachford needs a data prox: linear operator + GaussianLS, "
                f"or an operator with data_proj; got {self.op.name} + "
                f"{type(self.fid).__name__}")

    def _prox_g(self, v):
        u = self.reg.prox(v, self.tau * self.lam) if self.lam else v
        return self.project(u)

    def _prox_data(self, v, Hty):
        a = self.tau / self.fid.sigma ** 2
        rhs = a * Hty + v
        if self.op.fft_diagonalizable:
            m = self.op.kernel_fft()
            return torch.fft.ifft2(torch.fft.fft2(rhs) / (a * m.abs() ** 2 + 1)).real
        return cg_solve(lambda u: a * self.op.gram(u) + u, rhs, x0=v,
                        n_iter=self.inner_iters)

    def _solve_prox(self, y, x_init):
        Hty = self.op.adjoint_data(y)
        z = (self.default_init(y) if x_init is None else x_init).clone()
        x_g = z
        for k in range(self.num_iters):
            x = self._prox_data(z, Hty)
            x_g = self._prox_g(2 * x - z)
            z = self._update(z, x, x_g)
            self.log_iter(k, x_g, y, fp_residual=(x_g - x).norm().item())
        return x_g

    def _solve_projection(self, y, x_init):
        op = self.op
        if x_init is not None:
            z = op.embed(x_init.clone())
        elif self.init != 'default':
            z = op.embed(self.default_init(y))  # spectral / HIO warm start
        else:
            # random-phase field shared across channels, as in hio_init
            # (couples the per-channel rot180 ambiguities)
            shape = (y.shape[0], 1, *y.shape[2:])
            phase = 2 * torch.pi * torch.rand(shape, device=y.device)
            z = op._ifft(y * torch.exp(1j * phase))
        x_g = op.crop(z)
        for k in range(self.num_iters):
            x = op.data_proj(z, y)
            x_g = self._prox_g(op.crop(2 * x - z))
            g_full = op.embed(x_g)  # zeros off-support = support projection
            z = self._update(z, x, g_full)
            self.log_iter(k, x_g, y, fp_residual=(g_full - x).norm().item())
        x_g = x_g.clamp(0.0, 1.0)
        return op._align_channels(x_g) if hasattr(op, '_align_channels') else x_g

    def solve(self, y, x_init=None):
        if hasattr(self.op, 'data_proj'):
            return self._solve_projection(y, x_init)
        return self._solve_prox(y, x_init)
