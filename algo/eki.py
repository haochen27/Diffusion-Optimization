"""G8 — Tikhonov ensemble Kalman inversion (A9 black-box + B1 quadratic/anchored).

Derivative-free data-consistency: only FORWARD evaluations of H, never vjp/
adjoint/gram. Per iteration, a J-particle ensemble supplies a regression
linear model of H (statistical linearization: the sample cross-covariance
replaces the Jacobian), and a tempered Kalman update moves every particle:

    x_j += Xt a_j,   solve  S a_j = Yt^T r_j / (sigma^2 T) + sum_b w_b/T Xt^T (m_b - x_j)
    S = I_J + Yt^T Yt / (sigma^2 T) + sum_b w_b/T Xt^T Xt          [J x J]

with Xt/Yt the state/observation anomaly matrices, T = num_iters the
tempering count (Gamma * T per step sums to one full Kalman update for
linear H), and each quadratic regularizer folded EXACTLY as an extra
identity-observation block (weight w_b, mean m_b): the Anchored term
(w = lam*mu, m = anchor) and identity Tikhonov (w = lam, m = 0).

LOCALIZATION (patch > 0, the default): the global update suffers the EnKF
subspace property — every correction lives in span(ensemble), rank <= J,
which is hopeless against the high-rank corrections image operators need
(measured: a global-update inner leaves diffops at the unconditional level,
~10.5 dB inpainting, misfit 5x the noise floor, INSENSITIVE to beta/spread/
iterations/J — rank is the binding constraint). Domain localization, the
standard EnKF remedy, solves the J x J system independently per ps x ps
image patch, multiplying the effective update rank by the patch count (at
ps=4, dp = 48 < J and every patch's update is full-rank). Requires H's
output to be spatially aligned with its input (inpainting, blurs, hdr);
otherwise the solver falls back to the global update automatically.

This is model-based least-squares DFO in the Larson-Menickelly-Wild
taxonomy — the class that scales where direct search (the removed dfo/mh)
provably cannot — and equals EnKG's estimator with the per-particle PF-ODE
rollouts replaced by the diffops anchor. As a diffops inner the ensemble is
re-seeded every anneal step from N(x0hat, spread^2 I) with spread =
min(1/sqrt(lam*mu), spread_cap) — the sigma-matched trust region, capped at
0.1 (measured best on every task; the cap keeps the linearization in-regime
for saturating operators like hdr) — so ensemble collapse and
interpolation-set geometry never need maintenance. Note the estimator: the
returned ensemble mean is a per-patch MMSE (posterior-mean) data step rather
than a MAP step, which is why it can beat gradient inners on PSNR
(inpainting 26.8 vs 26.1, hdr 27.1 vs 23.9, nonlinear_blur 23.5 vs 22.6 —
the last two with H treated as a pure black box).
"""
import torch

from .base import IncompatibleSolverError, Solver


class EKI(Solver):
    design = ('G8', 'Tikhonov-EKI (ensemble Kalman inversion; model-based DFO)',
              'A9 black-box (ensemble regression model)', 'B1 quadratic / anchored')
    supported_fidelities = {'GaussianLS'}

    def __init__(self, forward_op, data_fidelity, num_particles=64, spread=None,
                 spread_cap=0.1, patch=4, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.num_particles = num_particles
        self.spread = spread          # None => 1/sqrt(anchor weight), capped
        self.spread_cap = spread_cap
        self.patch = patch            # 0 => global update (subspace-limited)
        self.extras = {}

    def check_compat(self):
        super().check_compat()
        reg = self.reg.base if type(self.reg).__name__ == 'Anchored' else self.reg
        name = type(reg).__name__
        if self.lam > 0 and (name not in ('Zero', 'Tikhonov')
                             or getattr(reg, 'mode', 'identity') == 'gradient'):
            raise IncompatibleSolverError(
                f"EKI folds only identity-quadratic regularizers exactly "
                f"(Zero/Tikhonov identity, possibly Anchored); got {name}")

    def _reg_blocks(self, x0):
        """Quadratic regularizer as identity-observation blocks (weight, mean)."""
        blocks = []
        reg, lam = self.reg, self.lam
        if type(reg).__name__ == 'Anchored':
            if lam * reg.mu > 0:
                blocks.append((lam * reg.mu, reg.anchor))
            reg, lam = reg.base, lam * reg.lam_r
        if lam > 0 and type(reg).__name__ == 'Tikhonov':
            blocks.append((lam, torch.zeros_like(x0)))
        return blocks

    @staticmethod
    def _patchify(Z, ps):
        """(J, C, H, W) -> (P, J, C*ps*ps) non-overlapping patches."""
        Jb, C, H, W = Z.shape
        u = Z.unfold(2, ps, ps).unfold(3, ps, ps)      # (J, C, H/ps, W/ps, ps, ps)
        return u.permute(2, 3, 0, 1, 4, 5).reshape(
            (H // ps) * (W // ps), Jb, C * ps * ps)

    @staticmethod
    def _unpatchify(U, shape, ps):
        Jb, C, H, W = shape
        u = U.reshape(H // ps, W // ps, Jb, C, ps, ps).permute(2, 3, 0, 4, 1, 5)
        return u.reshape(Jb, C, H, W)

    def solve(self, y, x_init=None):
        x0 = self.default_init(y) if x_init is None else x_init.clone()
        blocks = self._reg_blocks(x0)
        spread = self.spread
        if spread is None:
            w0 = blocks[0][0] if blocks else None
            spread = min(1.0 / w0 ** 0.5, self.spread_cap) if w0 else self.spread_cap
        J, T = self.num_particles, max(1, self.num_iters)
        s2 = self.fid.sigma ** 2
        X = x0 + spread * torch.randn(J, *x0.shape[1:], device=x0.device)
        eye = torch.eye(J, device=x0.device)
        ps = self.patch
        for k in range(T):
            with torch.no_grad():
                HX = self.op(X)                                  # forward only
            # localization needs H spatially aligned with x: same grid (blur,
            # inpainting, hdr, ...) or an integer-factor coarser one
            # (down_sampling: a ps-patch of x maps to a ps_y-patch of y).
            # Larger-than-input outputs (oversampled Fourier ops) are treated
            # as non-local => global update.
            local, ps_y = False, ps
            if ps and HX.dim() == 4 and HX.shape[-1] <= X.shape[-1]:
                num = ps * HX.shape[-1]
                if num % X.shape[-1] == 0 and num // X.shape[-1] >= 1:
                    local, ps_y = True, num // X.shape[-1]
            Xa = (X - X.mean(0, keepdim=True)) / J ** 0.5
            Ya = (HX - HX.mean(0, keepdim=True)) / J ** 0.5
            if local:
                Xp = self._patchify(Xa, ps)                      # (P, J, dp)
                Yp = self._patchify(Ya, ps_y)
                S = eye + Yp @ Yp.mT / (s2 * T)                  # (P, J, J)
                B = Yp @ self._patchify(y - HX, ps_y).mT / (s2 * T)
                if blocks:
                    G = Xp @ Xp.mT
                    for w_b, m_b in blocks:
                        S = S + (w_b / T) * G
                        B = B + (w_b / T) * (Xp @ self._patchify(m_b - X, ps).mT)
                A = torch.linalg.solve(S, B)                     # (P, J, J)
                X = X + self._unpatchify(A.mT @ Xp, X.shape, ps)
            else:
                Xf, Yf = Xa.flatten(1), Ya.flatten(1)            # (J, d), (J, m)
                S = eye + (Yf @ Yf.T) / (s2 * T)
                B = (Yf @ (y - HX).flatten(1).T) / (s2 * T)      # (J, J)
                if blocks:
                    G = Xf @ Xf.T
                    for w_b, m_b in blocks:
                        S = S + (w_b / T) * G
                        B = B + (w_b / T) * (Xf @ (m_b - X).flatten(1).T)
                A = torch.linalg.solve(S, B)
                X = X + (A.T @ Xf).view_as(X)
            mean = X.mean(0, keepdim=True)
            self.log_iter(k, mean, y, local=int(local))
        mean = X.mean(0, keepdim=True)
        self.extras['posterior_std'] = X.std(0, keepdim=True).cpu()
        return self.project(mean)
