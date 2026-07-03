"""Orthonormal 2D Haar DWT/IDWT (multilevel, packed layout, no pywt dep).

Coefficients are packed into an image-shaped tensor: [LL | HL; LH | HH]
recursively in the top-left quadrant. The transform is orthogonal, so
soft-thresholding in coefficient space is the exact L1-wavelet prox.
"""
import torch


def _dwt_level(x):
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    ll = (a + b + c + d) / 2
    hl = (a - b + c - d) / 2
    lh = (a + b - c - d) / 2
    hh = (a - b - c + d) / 2
    return ll, hl, lh, hh


def _idwt_level(ll, hl, lh, hh):
    a = (ll + hl + lh + hh) / 2
    b = (ll - hl + lh - hh) / 2
    c = (ll + hl - lh - hh) / 2
    d = (ll - hl - lh + hh) / 2
    x = torch.zeros(*ll.shape[:-2], ll.shape[-2] * 2, ll.shape[-1] * 2,
                    device=ll.device, dtype=ll.dtype)
    x[..., 0::2, 0::2] = a
    x[..., 0::2, 1::2] = b
    x[..., 1::2, 0::2] = c
    x[..., 1::2, 1::2] = d
    return x


def haar_dwt2(x, levels=3):
    """Packed multilevel DWT; x spatial dims must be divisible by 2**levels."""
    out = x.clone()
    size = x.shape[-1]
    for _ in range(levels):
        ll, hl, lh, hh = _dwt_level(out[..., :size, :size])
        h = size // 2
        out[..., :h, :h] = ll
        out[..., :h, h:size] = hl
        out[..., h:size, :h] = lh
        out[..., h:size, h:size] = hh
        size = h
    return out


def haar_idwt2(w, levels=3):
    out = w.clone()
    size = w.shape[-1] // 2 ** (levels - 1)
    for _ in range(levels):
        h = size // 2
        rec = _idwt_level(out[..., :h, :h], out[..., :h, h:size],
                          out[..., h:size, :h], out[..., h:size, h:size])
        out[..., :size, :size] = rec
        size *= 2
    return out


def detail_mask(shape, levels=3, device='cpu'):
    """Boolean mask of detail (non-LL) coefficients in the packed layout."""
    m = torch.ones(shape[-2], shape[-1], dtype=torch.bool, device=device)
    h = shape[-1] // 2 ** levels
    m[:h, :h] = False
    return m
