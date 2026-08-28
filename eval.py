"""Evaluators: per-image metrics accumulated and aggregated to mean/std by
compute().

ImageEvaluator (PSNR/SSIM/LPIPS on [0,1] RGB, adapted from InverseBench
eval.Image) serves the FFHQ restoration tasks; FieldEvaluator (relative L2 +
remapped PSNR) serves mean/std-normalized science fields; MRIEvaluator scores
complex images by magnitude with a per-image dynamic range.
"""
import numpy as np
import torch
from piq import LPIPS, psnr, ssim


def relative_l2(pred, target):
    """Mean over the batch of ||pred - target|| / ||target||."""
    num = (pred - target).flatten(1).norm(dim=1)
    den = target.flatten(1).norm(dim=1).clamp(min=1e-12)
    return (num / den).mean().item()


class ImageEvaluator:
    def __init__(self, forward_op=None, use_lpips=True, ambiguity=None):
        self.forward_op = forward_op
        self.lpips = LPIPS(replace_pooling=True, reduction='none') if use_lpips else None
        # 'rot180': score up to the global flip ambiguity of Fourier magnitudes
        assert ambiguity in (None, 'rot180')
        self.ambiguity = ambiguity
        self.state = {}

    def __call__(self, pred, target, observation=None):
        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)
        if self.ambiguity == 'rot180':
            flipped = torch.rot90(pred, 2, dims=(-2, -1))
            if psnr(flipped, target, data_range=1.0) > psnr(pred, target, data_range=1.0):
                pred = flipped
        m = {
            'psnr': psnr(pred, target, data_range=1.0, reduction='none').mean().item(),
            'ssim': ssim(pred, target, data_range=1.0, reduction='none').mean().item(),
        }
        if self.lpips is not None:
            with torch.no_grad():
                self.lpips = self.lpips.to(pred.device)
                m['lpips'] = self.lpips(pred, target).mean().item()
        if self.forward_op is not None and observation is not None:
            with torch.no_grad():
                r = self.forward_op(pred) - observation
                m['data_misfit_rmse'] = r.pow(2).mean().sqrt().item()
        for k, v in m.items():
            self.state.setdefault(k, []).append(v)
        return m

    def compute(self):
        out = {}
        for k, vals in self.state.items():
            out[k] = float(np.mean(vals))
            out[f'{k}_std'] = float(np.std(vals))
        return out


class FieldEvaluator:
    """Science fields (velocity, vorticity, permittivity, microscopy...):
    relative L2 on the pipeline (normalized) field, plus PSNR (and optionally
    SSIM) on the affine remap x*scale + shift clipped to [0,1], mirroring
    InverseBench's fixed-range science PSNR."""

    def __init__(self, forward_op=None, shift=0.5, scale=0.5, with_ssim=False):
        self.forward_op = forward_op
        self.shift = shift
        self.scale = scale
        self.with_ssim = with_ssim
        self.state = {}

    def _remap(self, x):
        return (x * self.scale + self.shift).clamp(0.0, 1.0)

    def __call__(self, pred, target, observation=None):
        m = {'rel_l2': relative_l2(pred, target)}
        p01, t01 = self._remap(pred), self._remap(target)
        m['psnr'] = psnr(p01, t01, data_range=1.0, reduction='none').mean().item()
        if self.with_ssim:
            m['ssim'] = ssim(p01, t01, data_range=1.0, reduction='none').mean().item()
        if (self.forward_op is not None and observation is not None
                and getattr(self.forward_op, 'cheap_forward', True)):
            with torch.no_grad():
                r = self.forward_op(pred) - observation
                m['data_misfit_rmse'] = r.pow(2).mean().sqrt().item()
        for k, v in m.items():
            self.state.setdefault(k, []).append(v)
        return m

    compute = ImageEvaluator.compute


class MRIEvaluator:
    """Complex images stored as 2 real channels: metrics on the magnitude
    with a per-image dynamic range (InverseBench eval.MRI convention)."""

    def __init__(self, forward_op=None):
        self.forward_op = forward_op
        self.state = {}

    @staticmethod
    def _mag(x):
        return (x ** 2).sum(1, keepdim=True).sqrt()

    def __call__(self, pred, target, observation=None):
        pm, tm = self._mag(pred), self._mag(target)
        dr = tm.max().item()
        pm = pm.clamp(0.0, dr)
        m = {
            'psnr': psnr(pm, tm, data_range=dr, reduction='none').mean().item(),
            'ssim': ssim(pm, tm, data_range=dr, reduction='none').mean().item(),
            'rel_l2': relative_l2(pm, tm),
        }
        if self.forward_op is not None and observation is not None:
            with torch.no_grad():
                r = self.forward_op(pred) - observation
                m['data_misfit_rmse'] = r.pow(2).mean().sqrt().item()
        for k, v in m.items():
            self.state.setdefault(k, []).append(v)
        return m

    compute = ImageEvaluator.compute
