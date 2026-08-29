"""G6 — Richardson-Lucy / EM for Poisson data (A5 multiplicative EM).

Counts c = scale*y at rate scale*H(x) + b:
    x <- x * H^T( c / (scale*H(x) + b) ) / (H^T 1 + eps)
Multiplicative, keeps x >= 0, monotonically increases the Poisson likelihood.
tv_lam > 0 gives the TV-MAP variant (Dey et al.): the denominator gains
-tv_lam * div(grad x / |grad x|).

num_subsets > 1 gives OSEM: the measurement pixels are split into interleaved
subsets M_s and each outer iteration cycles one multiplicative update per
subset, x <- x * H^T(M_s c / rate) / H^T(M_s), for a ~num_subsets speedup per
pass (subset-cycling artifacts appear if pushed too far).

Requires a linear operator with nonnegative weights (bicubic down-sampling is
rejected) and the PoissonNLL fidelity.
"""
import torch

from functionals.regularizers import div2d, grad2d

from .base import Solver


class RichardsonLucy(Solver):
    design = ('G6', 'EM / Richardson-Lucy / OSEM (num_subsets>1)',
                'A5 EM', 'B0 early-stop / B2 TV-MAP')
    requires_linear = True
    requires_nonneg_operator = True
    # PoissonNLLSigned (the InverseBench [-1,1] Poisson convention, science
    # pipelines): the EM step runs on intensities u = (x+1)/2 with
    # H01(u) = (H(x)+1)/2 — exact for a normalized kernel (H 1 = 1) — and maps
    # back, exactly as InverseBench's DAPSppPoisson RL step does.
    supported_fidelities = {'PoissonNLL', 'PoissonNLLSigned'}

    def __init__(self, forward_op, data_fidelity, tv_lam=0.0, num_subsets=1,
                 eps=1e-8, alpha=1.0, alpha_mode='auto', alpha_c=0.05,
                 alpha_max=1.0, mult_clamp=(0.1, 10.0), **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.tv_lam = tv_lam
        self.num_subsets = num_subsets
        self.eps = eps
        # Damped (relaxed) RL: x <- x * m^alpha, m the multiplicative EM factor
        # clamped to mult_clamp. alpha is a dimensionless log-space step
        # (alpha=1 = exact EM, guaranteed likelihood ascent; <1 only slows it —
        # no divergence, nonnegativity kept), unlike the additive lr of
        # Langevin/gradient data steps whose scale is task-dependent.
        #   alpha_mode 'auto' (DEFAULT since 2026-08-29): trust-region rule tied
        #       to the anneal noise level; without an outer sigma_t (standalone RL)
        #       it reduces to the classic undamped update.
        #   alpha_mode 'fixed': alpha as given (1.0 = the classic update).
        #   auto rule:
        #       alpha_t = min(alpha_max, alpha_c * sigma_t / delta_t),
        #       delta_t = RMS of the full-step change x*(m-1) in prior units,
        #       sigma_t recovered from the anchor weight (lam_t = 1/sigma_t^2)
        #       — the data step never perturbs the anchor by more than
        #       alpha_c*sigma_t (InverseBench DAPSppPoisson `rl_alpha_mode=auto`,
        #       c frozen at 0.05 there). Falls back to 'fixed' without an anchor.
        assert alpha_mode in ('fixed', 'auto')
        self.alpha, self.alpha_mode = alpha, alpha_mode
        self.alpha_c, self.alpha_max = alpha_c, alpha_max
        self.mult_clamp = tuple(mult_clamp) if mult_clamp else None
        self.extras = {}

    def _sigma_t(self):
        """Anneal noise level for the auto rule: set by DiffOps per level
        (`sigma_t`), else inferred from the anchor weight (exact only for
        scale-1 priors: lam_t = beta/(scale^2 sigma_t^2)); None if absent."""
        s = getattr(self, 'sigma_t', None)
        if s is not None:
            return float(s)
        reg = self.reg
        if type(reg).__name__ == 'Anchored' and getattr(reg, 'mu', 0) > 0:
            return float(reg.mu) ** -0.5
        return None

    def _alpha_for(self, x, mult):
        if self.alpha_mode == 'auto':
            sigma = self._sigma_t()
            if sigma is not None:
                # prior space is [-1,1] for a [0,1] pipeline: RMS x 2
                delta = 2.0 * float((x * (mult - 1.0)).pow(2).mean().sqrt())
                a = min(self.alpha_max, self.alpha_c * sigma / (delta + self.eps))
                self.extras['alpha'] = a
                return a
        return self.alpha

    def solve(self, y, x_init=None):
        signed = type(self.fid).__name__ == 'PoissonNLLSigned'
        if signed:   # [-1,1] convention: intensities u=(x+1)/2, counts at 255*rate
            pf = self.fid._p
            scale, b = pf.scale, pf.b
            y = ((y + 1.0) * 0.5).clamp(min=0.0)
            fwd = lambda u: ((self.op(u * 2.0 - 1.0) + 1.0) * 0.5).clamp(min=0.0)
        else:
            scale, b = self.fid.scale, self.fid.b
            fwd = self.op
        c = scale * y
        x = self.default_init(y) if x_init is None else x_init.clone()
        if signed:
            x = (x + 1.0) * 0.5
        x = x.clamp(min=1e-3)
        S = max(1, self.num_subsets)
        if S == 1:
            masks = [torch.ones_like(y)]
        else:  # interleaved pixel subsets by flat index mod S
            idx = torch.arange(y.shape[-2] * y.shape[-1], device=y.device)
            idx = idx.view(1, 1, *y.shape[-2:])
            masks = [(idx % S == s).to(y.dtype).expand_as(y) for s in range(S)]
        Ht1 = [self.op.adjoint(m).clamp(min=0.0) for m in masks]
        for k in range(self.num_iters):
            for m, h in zip(masks, Ht1):
                rate = scale * fwd(x) + b
                ratio = m * c / rate.clamp(min=self.eps)
                denom = h.clone()
                if self.tv_lam > 0:
                    g = grad2d(x)
                    mag = torch.sqrt((g ** 2).sum(dim=2, keepdim=True) + 1e-8)
                    # each subset carries ~1/S of the likelihood, so the
                    # penalty is scaled to match
                    denom = denom - (self.tv_lam / S) * div2d(g / mag)
                mult = self.op.adjoint(ratio) / denom.clamp(min=self.eps)
                if self.mult_clamp is not None:
                    mult = mult.clamp(*self.mult_clamp)
                a = self._alpha_for(x, mult)
                x = x * (mult if a == 1.0 else mult.clamp(min=self.eps) ** a)
                x = x.clamp(min=0.0)
            self.log_iter(k, x * 2.0 - 1.0 if signed else x, y * 2.0 - 1.0 if signed else y)
        return self.project(x * 2.0 - 1.0 if signed else x)
