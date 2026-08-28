"""Black-hole (EHT) imaging — ported from InverseBench
inverse_problems/blackhole.py, with the ehtim dependency confined to the
one-time scripts/setup_blackhole.py export.

Pipeline x is the per-image max-normalized image in [-1, 1] (the blackhole
prior's space); the operator maps x01 = (x+1)/2 through the dense
visibility matrix synthesized from an EHT2017 observation of M87 and
returns view_as_real float32 (B, m, 2) — the last entry is the total flux
(a row of ones in A_vis, noiseless). Pair with
operators.EHTNoise (per-visibility thermal noise plus station gain/phase
corruption, matching InverseBench's ``noise_type='eht'``) and
functionals.BlackHoleChi2 (amp / closure phase / log closure amplitude /
flux chi^2 — the closure quantities are phase-blind, so a plain Gaussian
fidelity would misread this measurement).
"""
import torch

from .base import Operator, register_operator


@register_operator(name='blackhole')
class BlackHoleImaging(Operator):
    noise_scale = 1.0
    x_range = (-1.0, 1.0)

    def __init__(self, setup_path='checkpoints/blackhole/bh_setup.pt',
                 device='cpu'):
        super().__init__(device)
        d = torch.load(setup_path, map_location='cpu', weights_only=True)
        self.A = d['A_vis'].to(self.device)          # (m, n) complex64, last row = flux
        res = int(d['imsize'])
        self.in_shape = (1, res, res)

    def __call__(self, x):
        x01 = (x + 1.0) * 0.5
        vis = torch.matmul(x01.flatten(1).to(self.A.dtype), self.A.t())  # (B, m)
        return torch.view_as_real(vis).float()
