"""G2 — Newton / trust region (A4 Newton + B1 quadratic).

Minimize the quadratic model m(p) = g^T p + 0.5 p^T (Hess U) p inside a
trusted radius with Steihaug-CG (truncated at negative curvature or at the
boundary), then adapt the radius from the agreement rho between actual and
predicted decrease:
    accept if rho > eta;  Delta *= 2 if rho > 0.75 and the step hit the
    boundary;  Delta *= 0.25 if rho < 0.25.
Hessian-vector products come from double-backward autograd, so any smooth
operator and fidelity work (Gaussian and Poisson alike); negative curvature
far from the solution — e.g. phase retrieval — is handled by the trust
region instead of LM's damping.
"""
import torch

from .base import Solver


class Newton(Solver):
    design = ('G2', 'Newton / Trust Region', 'A4 Newton', 'B1 quadratic')
    smooth_regularizer_only = True

    def __init__(self, forward_op, data_fidelity, delta0=1.0, delta_max=100.0,
                 eta=0.1, inner_iters=20, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.delta0 = delta0        # initial trust radius (in image-norm units)
        self.delta_max = delta_max
        self.eta = eta              # acceptance threshold on rho
        self.inner_iters = inner_iters

    def _hvp(self, x, v, y):
        """(Hess U)(x) v via double backward."""
        x_ = x.detach().requires_grad_(True)
        u = self.fid.value(self.op(x_), y).sum()
        if self.lam:
            u = u + self.lam * self.reg.value(x_).sum()
        g = torch.autograd.grad(u, x_, create_graph=True)[0]
        return torch.autograd.grad((g * v).sum(), x_)[0]

    @staticmethod
    def _to_boundary(p, d, delta):
        """tau >= 0 with ||p + tau d|| = delta."""
        dd = (d * d).sum()
        pd = (p * d).sum()
        pp = (p * p).sum()
        tau = (-pd + torch.sqrt(pd ** 2 + dd * (delta ** 2 - pp))) / dd.clamp(min=1e-20)
        return p + tau * d

    def _steihaug(self, x, g, y, delta):
        """Truncated CG on the trust-region subproblem; returns (p, hit_boundary)."""
        p = torch.zeros_like(g)
        r = g.clone()
        d = -r
        rs = (r * r).sum()
        for _ in range(self.inner_iters):
            Bd = self._hvp(x, d, y)
            dBd = (d * Bd).sum()
            if dBd <= 0:  # negative curvature: follow d to the boundary
                return self._to_boundary(p, d, delta), True
            alpha = rs / dBd
            p_next = p + alpha * d
            if p_next.norm() >= delta:
                return self._to_boundary(p, d, delta), True
            p = p_next
            r = r + alpha * Bd
            rs_new = (r * r).sum()
            if rs_new.sqrt() < 1e-8:
                break
            d = -r + (rs_new / rs) * d
            rs = rs_new
        return p, False

    def solve(self, y, x_init=None):
        x = self.default_init(y) if x_init is None else x_init.clone()
        delta = self.delta0
        f = self.objective(x, y).sum()
        for k in range(self.num_iters):
            g = self.grad_smooth(x, y)
            p, hit = self._steihaug(x, g, y, delta)
            pred = -((g * p).sum() + 0.5 * (p * self._hvp(x, p, y)).sum())
            x_try = self.project(x + p)
            f_try = self.objective(x_try, y).sum()
            rho = (f - f_try) / pred.clamp(min=1e-20)
            if rho > self.eta:
                x, f = x_try, f_try
            if rho > 0.75 and hit:
                delta = min(2.0 * delta, self.delta_max)
            elif rho < 0.25:
                delta = max(0.25 * delta, 1e-8)
            self.log_iter(k, x, y, trust_radius=delta, rho=rho.item())
        return x
