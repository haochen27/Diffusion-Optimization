"""G7 — iteratively reweighted least squares with a Huber loss (A6 reweighting + B1 quadratic).

min sum_i rho_huber((Hx - y)_i / sigma) + lam * 0.5 ||Lx||^2 via repeated
weighted least squares: w_i = min(1, delta / |r_i|), then
    (H^T W H / sigma^2 + lam L^T L) x = H^T W y / sigma^2      [inner CG]
Robust to outliers / salt-and-pepper corruption in the measurements.
"""
import torch

from .base import IncompatibleSolverError, Solver
from utils.linops import cg_solve


class IRLS(Solver):
    design = ('G7', 'IRLS (an MM instance)', 'A6 reweight', 'B1 quadratic')
    requires_linear = True
    supported_fidelities = {'GaussianLS'}

    def __init__(self, forward_op, data_fidelity, delta=2.0, num_outer=10,
                 inner_iters=30, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.delta = delta          # Huber threshold in units of sigma
        self.num_outer = num_outer
        self.inner_iters = inner_iters

    def check_compat(self):
        super().check_compat()
        reg = self.reg.base if type(self.reg).__name__ == 'Anchored' else self.reg
        if self.lam > 0 and type(reg).__name__ not in ('Zero', 'Tikhonov'):
            raise IncompatibleSolverError(
                f"IRLS needs a quadratic regularizer (Zero/Tikhonov, possibly "
                f"Anchored); got {type(reg).__name__}")

    def solve(self, y, x_init=None):
        sigma = self.fid.sigma
        s2 = sigma ** 2
        x = self.default_init(y) if x_init is None else x_init.clone()
        # affine-quadratic regularizers (e.g. Anchored): grad(v) = A v + g0;
        # keep the linear part in the CG operator and move g0 to the RHS
        g0 = self.reg.grad(torch.zeros_like(x)) if self.lam else None
        for k in range(self.num_outer):
            r = (self.op(x) - y) / sigma
            w = torch.clamp(self.delta / r.abs().clamp(min=1e-12), max=1.0)

            def matvec(v):
                out = self.op.adjoint(w * self.op.debias(self.op(v))) / s2
                if self.lam:
                    out = out + self.lam * (self.reg.grad(v) - g0)
                return out

            b = self.op.adjoint(w * self.op.debias(y)) / s2
            if self.lam:
                b = b - self.lam * g0
            x = cg_solve(matvec, b, x0=x, n_iter=self.inner_iters)
            self.log_iter(k, x, y)
        return self.project(x)
