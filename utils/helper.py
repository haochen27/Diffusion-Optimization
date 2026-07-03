"""Logging, seeding, and image-saving helpers."""
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def create_logger(exp_dir, name='diffops'):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(Path(exp_dir) / 'log.txt')):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def to_uint8(x):
    """(1, 3, H, W) or (3, H, W) [0,1] tensor -> HxWx3 uint8 array."""
    if x.dim() == 4:
        x = x[0]
    x = x.detach().cpu().clamp(0.0, 1.0)
    return (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def observation_to_image(y, size):
    """Render a measurement tensor as a size x size RGB image for previews.

    Handles smaller spatial sizes (SR), larger (padded phase retrieval), and
    out-of-range values (amplitudes -> log scale, then min-max normalize).
    """
    v = y.detach().cpu().float()
    if v.dim() == 3:
        v = v[None]
    if v.shape[1] == 1:
        v = v.repeat(1, 3, 1, 1)
    if v.max() > 2.0:  # e.g. Fourier amplitudes
        v = torch.log1p(v)
    lo, hi = v.min(), v.max()
    if lo < -0.01 or hi > 1.01:
        v = (v - lo) / (hi - lo + 1e-12)
    if v.shape[-1] != size or v.shape[-2] != size:
        mode = 'nearest' if v.shape[-1] < size else 'area'
        v = F.interpolate(v, size=(size, size), mode=mode)
    return v.clamp(0.0, 1.0)


def save_compare_png(path, observation, recon, target, op_name=''):
    """Side-by-side observation | recon | target."""
    size = target.shape[-1]
    y_vis = observation_to_image(observation, size)
    panel = np.concatenate([to_uint8(y_vis), to_uint8(recon), to_uint8(target)], axis=1)
    Image.fromarray(panel).save(path)
