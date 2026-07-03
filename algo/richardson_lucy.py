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
    supported_fidelities = {'PoissonNLL'}

    def __init__(self, forward_op, data_fidelity, tv_lam=0.0, num_subsets=1,
                 eps=1e-8, **kwargs):
        super().__init__(forward_op, data_fidelity, **kwargs)
        self.tv_lam = tv_lam
        self.num_subsets = num_subsets
        self.eps = eps

    def solve(self, y, x_init=None):
        scale, b = self.fid.scale, self.fid.b
        c = scale * y
        x = self.default_init(y) if x_init is None else x_init.clone()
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
                rate = scale * self.op(x) + b
                ratio = m * c / rate.clamp(min=self.eps)
                denom = h.clone()
                if self.tv_lam > 0:
                    g = grad2d(x)
                    mag = torch.sqrt((g ** 2).sum(dim=2, keepdim=True) + 1e-8)
                    # each subset carries ~1/S of the likelihood, so the
                    # penalty is scaled to match
                    denom = denom - (self.tv_lam / S) * div2d(g / mag)
                x = x * self.op.adjoint(ratio) / denom.clamp(min=self.eps)
                x = x.clamp(min=0.0)
            self.log_iter(k, x, y)
        return self.project(x)
