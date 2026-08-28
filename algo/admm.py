"""G5 — ADMM operator splitting (A1/A7 x-step + B4 split: the universal combiner).

mode='reg_split' (Gaussian data):   min D(y,Hx) + lam R(z)  s.t. x = z
  x-step: (H^T H/sigma^2 + rho I) x = H^T y/sigma^2 + rho (z-u)
          closed-form per-frequency when H is FFT-diagonalizable, else CG
  z-step: prox_{lam/rho R}(x+u);  u += x - z

mode='data_split' (any fidelity with a prox, incl. Poisson):
  min D(y,v) + lam R(z)  s.t. v = Hx, z = x
  x-step: (rho1 H^T H + rho2 I) x = rho1 H^T(v-u1) + rho2 (z-u2)   [CG/FFT]
  v-step: prox_{D/rho1}(Hx+u1)   z-step: prox_{lam/rho2 R}(x+u2)

mode='auto' picks reg_split for GaussianLS, data_split otherwise.
"""
import torch

from .base import IncompatibleSolverError, Solver
from utils.linops import cg_solve


class ADMM(Solver):
    design = ('G5', 'ADMM (= Split Bregman for L1/TV; data_split = Poisson MAP / KL prox)',
                'A1/A2/A7 x-step', 'B4 split')
    requires_linear = True
    prox_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, rho=1.0, rho2=None, mode='auto',
                 inner_iters=20, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.rho = rho
        self.rho2 = rho2 if rho2 is not None else rho
        assert mode in ('auto', 'reg_split', 'data_split')
        if mode == 'auto':
            mode = 'reg_split' if type(data_fidelity).__name__ == 'GaussianLS' else 'data_split'
        self.mode = mode
        self.inner_iters = inner_iters

    def check_compat(self):
        super().check_compat()
        if self.mode == 'reg_split' and type(self.fid).__name__ != 'GaussianLS':
            raise IncompatibleSolverError("ADMM reg_split needs GaussianLS; use mode=data_split")
        if self.mode == 'data_split' and not self.fid.has_prox:
            raise IncompatibleSolverError(
                f"ADMM data_split needs a fidelity prox; {type(self.fid).__name__} has none")

    # ---- x-step linear solves ----------------------------------------------
    def _xstep_fft(self, rhs, alpha, beta):
        """(alpha H^T H + beta I)^-1 rhs via the operator's frequency multiplier."""
        m = self.op.kernel_fft()
        denom = alpha * m.abs() ** 2 + beta
        return torch.fft.ifft2(torch.fft.fft2(rhs) / denom).real

    def _xstep_cg(self, rhs, alpha, beta, x0):
        return cg_solve(lambda x: alpha * self.op.gram(x) + beta * x, rhs,
                        x0=x0, n_iter=self.inner_iters)

    def _xstep(self, rhs, alpha, beta, x0):
        if self.op.fft_diagonalizable:
            return self._xstep_fft(rhs, alpha, beta)
        return self._xstep_cg(rhs, alpha, beta, x0)

    # ---- main loops ---------------------------------------------------------
    def _solve_reg_split(self, y, x):
        s2 = self.fid.sigma ** 2
        z = x.clone()
        u = torch.zeros_like(x)
        Hty = self.op.adjoint_data(y)
        for k in range(self.num_iters):
            x = self._xstep(Hty / s2 + self.rho * (z - u), 1.0 / s2, self.rho, x)
            z = self.reg.prox(x + u, self.lam / self.rho) if self.lam else (x + u)
            z = self.project(z)
            u = u + x - z
            self.log_iter(k, z, y)
        return z

    def _solve_data_split(self, y, x):
        r1, r2 = self.rho, self.rho2
        v = self.op(x)
        z = x.clone()
        u1 = torch.zeros_like(v)
        u2 = torch.zeros_like(x)
        for k in range(self.num_iters):
            rhs = r1 * self.op.adjoint_data(v - u1) + r2 * (z - u2)
            x = self._xstep(rhs, r1, r2, x)
            Hx = self.op(x)
            v = self.fid.prox(Hx + u1, y, 1.0 / r1)
            z = self.reg.prox(x + u2, self.lam / r2) if self.lam else (x + u2)
            z = self.project(z)
            u1 = u1 + Hx - v
            u2 = u2 + x - z
            self.log_iter(k, z, y)
        return z

    def solve(self, y, x_init=None):
        x = self.default_init(y) if x_init is None else x_init.clone()
        if self.mode == 'reg_split':
            return self._solve_reg_split(y, x)
        return self._solve_data_split(y, x)
