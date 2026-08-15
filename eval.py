"""Image evaluator: PSNR / SSIM / LPIPS (piq) + measurement-space data misfit.

Adapted from InverseBench eval.Image for [0,1] tensors; per-image metrics are
accumulated and aggregated to mean/std by compute().
"""
import numpy as np
import torch
from piq import LPIPS, psnr, ssim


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
