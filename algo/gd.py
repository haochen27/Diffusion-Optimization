"""G2/G3 — first-order descent designs (A3 gradient steps): gradient descent with
Nesterov / heavy-ball momentum, and projected gradient (PGD = the same
iteration with the constraint projection as the defining feature, B3).

x_{k+1} = Pi_C( x_k - eta * grad U(x_k) )  (+ momentum). Works on all
operators via autograd; Poisson and Gaussian fidelities alike. Step size:
1/L via power iteration when available, else Armijo backtracking.
"""
import torch

from .base import Solver


class GD(Solver):
    design = ('G2', 'Gradient Descent / Momentum', 'A3 gradient', 'B1 quadratic')
    smooth_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, step_size=None, momentum='nesterov',
                 beta=0.9, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        assert momentum in ('none', 'nesterov', 'heavy_ball')
        self.step_size = step_size
        self.momentum = momentum
        self.beta = beta

    def _backtrack(self, x, y, g, eta, f0):
        """Armijo: halve eta until sufficient decrease; try growing next call."""
        for _ in range(30):
            x_new = self.project(x - eta * g)
            f_new = self.objective(x_new, y).sum()
            if f_new <= f0 - 1e-4 * ((x - x_new) * g).sum():
                return x_new, eta
            eta *= 0.5
        return x_new, eta

    def solve(self, y, x_init=None):
        x = self.default_init(y) if x_init is None else x_init.clone()
        eta = self.step_size
        backtracking = eta is None
        if backtracking:
            L = self.estimate_lipschitz(y)
            if L is not None:
                eta, backtracking = 1.0 / L, False
            else:
                eta = 1e-3
        v = torch.zeros_like(x)
        for k in range(self.num_iters):
            if self.momentum == 'nesterov':
                x_look = x + self.beta * v
                g = self.grad_smooth(x_look, y)
            else:
                g = self.grad_smooth(x, y)
            if backtracking:
                x_new, eta = self._backtrack(x, y, g, eta * 2.0, self.objective(x, y).sum())
                v = x_new - x
                x = x_new
            elif self.momentum == 'none':
                x = self.project(x - eta * g)
            else:
                v = self.beta * v - eta * g
                x = self.project(x + v)
            self.log_iter(k, x, y, step_size=eta)
        return x


class PGD(GD):
    design = ('G3', 'Projected Gradient', 'A3 gradient', 'B3 projection')

    def __init__(self, forward_op, data_fidelity, constraint='box', momentum='none', **kwargs):
        assert constraint != 'none', "PGD is pointless without a constraint"
        super().__init__(forward_op, data_fidelity, constraint=constraint,
                         momentum=momentum, **kwargs)
