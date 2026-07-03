"""G4 — ISTA / FISTA proximal gradient (A3 gradient + B2 prox).

x_{k+1} = prox_{eta*lam*R}( v_k - eta * grad D(v_k) )
t_{k+1} = (1 + sqrt(1 + 4 t_k^2)) / 2,  v = x_{k+1} + (t_k-1)/t_{k+1} (x_{k+1} - x_k)

accelerate=false gives ISTA. Step size 1/L via power iteration for linear
operators with GaussianLS; otherwise backtracking on the data-term
majorization (Beck-Teboulle), so nonlinear operators and Poisson data work
without hand-tuned steps. Hard constraint is applied after the prox.
"""
import math

import torch

from .base import Solver


class FISTA(Solver):
    design = ('G4', 'ISTA (accelerate=false) / FISTA', 'A3 gradient', 'B2 prox')
    prox_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, step_size=None, accelerate=True,
                 restart=True, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.step_size = step_size
        self.accelerate = accelerate
        self.restart = restart  # function restart heals non-monotone FISTA

    def _prox_step(self, v, g, eta):
        x_new = self.reg.prox(v - eta * g, eta * self.lam) if self.lam else (v - eta * g)
        return self.project(x_new)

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
        v = x.clone()
        t = 1.0
        f_prev = float('inf')
        for k in range(self.num_iters):
            if backtracking:
                g, d_v = self.fid.grad_x(self.op, v, y, return_value=True)
                eta = min(eta * 2.0, 1.0)  # optimistic growth, then shrink
                for _ in range(30):
                    x_new = self._prox_step(v, g, eta)
                    diff = x_new - v
                    d_new = self.fid.value_x(self.op, x_new, y).sum()
                    if d_new <= d_v + (g * diff).sum() + (diff ** 2).sum() / (2 * eta):
                        break
                    eta *= 0.5
            else:
                g = self.fid.grad_x(self.op, v, y)
                x_new = self._prox_step(v, g, eta)
            if self.accelerate:
                t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
                v = x_new + ((t - 1) / t_new) * (x_new - x)
                t = t_new
                if self.restart and self.log_every and k % self.log_every == 0:
                    f = self.objective(x_new, y).sum().item()
                    if f > f_prev:  # momentum overshoot -> restart
                        v, t = x_new.clone(), 1.0
                    f_prev = f
            else:
                v = x_new
            x = x_new
            self.log_iter(k, x, y)
        return x
