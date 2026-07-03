"""G5 — PDHG / Chambolle-Pock primal-dual splitting (A3/A7 prox + B4 dual).

min_x D(y, Hx) + lam * TV(x) + I_C(x) in saddle form over K = [H; grad]:
    q <- prox_{sigma D*}(q + sigma H x_bar)      # dual data block (Moreau)
    p <- Pi_{|.| <= lam}(p + sigma grad x_bar)   # dual TV block
    x <- Pi_C( x - tau (H^T q - div p) )         # primal descent
    x_bar = x + theta (x - x_prev)               # extrapolation

Matrix-free: needs only H, H^T and the fidelity prox, so it covers Gaussian
AND Poisson TV problems with no inner linear solve (unlike ADMM's x-step).
prox_{sigma D*} comes from the fidelity prox via the Moreau identity, so any
fidelity with has_prox works. Steps satisfy tau*sigma*||K||^2 < 1 via power
iteration.
"""
import math

import torch

from functionals.regularizers import div2d, grad2d
from utils.linops import power_iteration

from .base import IncompatibleSolverError, Solver


class PDHG(Solver):
    design = ('G5', 'PDHG / Chambolle-Pock', 'A3/A7 prox', 'B4 dual')
    requires_linear = True

    def __init__(self, forward_op, data_fidelity, theta=1.0, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.theta = theta

    def check_compat(self):
        super().check_compat()
        if not self.fid.has_prox:
            raise IncompatibleSolverError(
                f"PDHG needs a fidelity prox; {type(self.fid).__name__} has none")
        if self.lam > 0 and type(self.reg).__name__ != 'TV':
            raise IncompatibleSolverError(
                f"PDHG carries the regularizer in its dual TV block; "
                f"got {type(self.reg).__name__} (use TV or lam=0)")

    def solve(self, y, x_init=None):
        x = self.default_init(y) if x_init is None else x_init.clone()
        use_tv = self.lam > 0
        iso = getattr(self.reg, 'iso', True)

        def KtK(u):
            out = self.op.gram(u)
            if use_tv:
                out = out - div2d(grad2d(u))
            return out

        L2 = power_iteration(KtK, (1, *self.op.in_shape), device=y.device)
        tau = sigma = 0.99 / math.sqrt(max(L2, 1e-12))

        q = torch.zeros_like(y)
        p = torch.zeros_like(grad2d(x)) if use_tv else None
        x_bar = x.clone()
        for k in range(self.num_iters):
            v = q + sigma * self.op(x_bar)
            q = v - sigma * self.fid.prox(v / sigma, y, 1.0 / sigma)
            if use_tv:
                vp = p + sigma * grad2d(x_bar)
                if iso:
                    mag = torch.sqrt((vp ** 2).sum(dim=2, keepdim=True))
                    p = vp / torch.clamp(mag / self.lam, min=1.0)
                else:
                    p = vp.clamp(-self.lam, self.lam)
            Kt_dual = self.op.adjoint(q)
            if use_tv:
                Kt_dual = Kt_dual - div2d(p)
            x_new = self.project(x - tau * Kt_dual)
            x_bar = x_new + self.theta * (x_new - x)
            x = x_new
            self.log_iter(k, x, y)
        return x
