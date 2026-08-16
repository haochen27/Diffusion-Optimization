"""G2 — Gauss-Newton / Levenberg-Marquardt (A4 linearization + B1 quadratic).

min 0.5||H(x)-y||^2/sigma^2 + 0.5*lam*||Lx||^2, linearizing r(x) = H(x)-y:
    (J^T J / sigma^2 + lam L^T L + mu I) delta = -grad U(x)
solved matrix-free by inner CG using op.jvp/op.vjp. mu adapts (down on
accepted steps, up on rejections). The data term is nonconvex for phase
retrieval, so num_restarts random inits are tried and the best kept.
"""
import torch

from .base import IncompatibleSolverError, Solver
from utils.linops import cg_solve


class LM(Solver):
    design = ('G2', 'Gauss-Newton / Levenberg-Marquardt', 'A4 linearization', 'B1 quadratic')
    supported_fidelities = {'GaussianLS'}

    def __init__(self, forward_op, data_fidelity, mu_init=1e-2, mu_up=10.0, mu_down=0.2,
                 inner_iters=30, num_restarts=1, restart_noise=0.2, init='auto', **kwargs):
        super().__init__(forward_op, data_fidelity, init=init, **kwargs)
        self.mu_init = mu_init
        self.mu_up = mu_up
        self.mu_down = mu_down
        self.inner_iters = inner_iters
        self.num_restarts = num_restarts
        self.restart_noise = restart_noise

    def check_compat(self):
        super().check_compat()
        reg = self.reg.base if type(self.reg).__name__ == 'Anchored' else self.reg
        if self.lam > 0 and type(reg).__name__ not in ('Zero', 'Tikhonov'):
            raise IncompatibleSolverError(
                f"LM needs a quadratic regularizer (Zero/Tikhonov, possibly "
                f"Anchored); got {type(reg).__name__}")

    def _run(self, x, y):
        s2 = self.fid.sigma ** 2
        # everything per-sample so batched images never couple: mu, the
        # accept/reject test, and the tracked objective are all (B,)-shaped
        mu = torch.full((x.shape[0], 1, 1, 1), self.mu_init, device=x.device)
        f = self.objective(x, y)                                  # (B,)
        # affine-quadratic regularizers (e.g. Anchored): grad(d) = A d + g0;
        # the Hessian matvec must use only the linear part
        g0 = self.reg.grad(torch.zeros_like(x)) if self.lam else None
        for k in range(self.num_iters):
            r = self.op(x) - y
            g = self.op.vjp(x, r) / s2
            if self.lam:
                g = g + self.lam * self.reg.grad(x)

            def matvec(d):
                out = self.op.vjp(x, self.op.jvp(x, d)) / s2 + mu * d
                if self.lam:
                    out = out + self.lam * (self.reg.grad(d) - g0)
                return out

            delta = cg_solve(matvec, -g, n_iter=self.inner_iters)
            x_try = self.project(x + delta)
            f_try = self.objective(x_try, y)                      # (B,)
            acc = f_try < f
            m = acc.view(-1, 1, 1, 1)
            x = torch.where(m, x_try, x)
            f = torch.where(acc, f_try, f)
            mu = torch.where(m, (mu * self.mu_down).clamp(min=1e-10),
                             (mu * self.mu_up).clamp(max=1e10))
            self.log_iter(k, x, y, mu=float(mu.mean()))
        return x, f

    def _init(self, y, restart):
        if self.init in ('auto', 'hio') and hasattr(self.op, 'hio_init'):
            return self.op.hio_init(y)  # fresh random phases each restart
        x0 = self.default_init(y)  # backprojection / flat / spectral per init
        if restart == 0:
            return x0
        return self.project(x0 + self.restart_noise * torch.randn_like(x0))

    def solve(self, y, x_init=None):
        best_x, best_f = None, None
        for i in range(max(1, self.num_restarts)):
            x = x_init.clone() if (x_init is not None and i == 0) else self._init(y, i)
            x, f = self._run(x, y)
            if best_x is None:
                best_x, best_f = x, f
            else:  # per-sample best-of-restarts
                better = f < best_f
                best_x = torch.where(better.view(-1, 1, 1, 1), x, best_x)
                best_f = torch.where(better, f, best_f)
        return best_x
