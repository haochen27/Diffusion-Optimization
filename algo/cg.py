"""G1 — conjugate gradient on the regularized normal equations (A2 Krylov + B1 quadratic).

(H^T H / sigma^2 + lam L^T L) x = H^T y / sigma^2, matrix-free via op.gram and
the (quadratic) regularizer's grad. Early stopping doubles as regularization
(semi-convergence) when lam = 0.
"""
from .base import IncompatibleSolverError, Solver
from utils.linops import cg_solve


class CG(Solver):
    design = ('G1', 'CG / CGLS on the normal equations', 'A2 Krylov', 'B1 quadratic / B0 early-stop')
    requires_linear = True
    supported_fidelities = {'GaussianLS'}

    def __init__(self, forward_op, data_fidelity, tol=1e-6, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.tol = tol

    def check_compat(self):
        super().check_compat()
        if self.lam > 0 and type(self.reg).__name__ not in ('Zero', 'Tikhonov'):
            raise IncompatibleSolverError(
                f"CG needs a quadratic regularizer (Zero/Tikhonov); "
                f"got {type(self.reg).__name__}")

    def solve(self, y, x_init=None):
        s2 = self.fid.sigma ** 2

        def matvec(x):
            out = self.op.gram(x) / s2
            if self.lam:
                out = out + self.lam * self.reg.grad(x)
            return out

        b = self.op.adjoint(y) / s2
        x0 = self.default_init(y) if x_init is None else x_init
        x = cg_solve(matvec, b, x0=x0, n_iter=self.num_iters, tol=self.tol)
        self.log_iter(self.num_iters - 1, x, y)
        return self.project(x)
