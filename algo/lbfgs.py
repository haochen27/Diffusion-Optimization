"""G2 — L-BFGS quasi-Newton (A4 quasi-Newton + B1 quadratic) via torch.optim.LBFGS.

Minimizes U(x) = D(y, H(x)) + lam * R(x) with strong-Wolfe line search.
Smooth regularizers only; the box constraint is applied once at the end
(use PGD/FISTA for properly constrained solves).
"""
import torch

from .base import Solver


class LBFGS(Solver):
    design = ('G2', 'BFGS / L-BFGS', 'A4 quasi-Newton', 'B1 quadratic')
    smooth_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, history_size=10, max_ls_iter=20, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.history_size = history_size
        self.max_ls_iter = max_ls_iter

    def solve(self, y, x_init=None):
        x = (self.default_init(y) if x_init is None else x_init.clone()).requires_grad_(True)
        opt = torch.optim.LBFGS(
            [x], max_iter=self.num_iters, history_size=self.history_size,
            max_eval=self.num_iters * self.max_ls_iter,
            line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-11)
        self._k = 0

        def closure():
            opt.zero_grad()
            f = self.objective(x, y).sum()
            f.backward()
            self.log_iter(self._k, x.detach(), y)
            self._k += 1
            return f

        opt.step(closure)
        return self.project(x.detach())
