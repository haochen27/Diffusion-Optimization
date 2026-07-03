"""Matrix-free linear-algebra helpers."""
import torch


def power_iteration(matvec, shape, n_iter=30, device='cpu', seed=0):
    """Largest eigenvalue of a symmetric PSD operator given by matvec (e.g. H^T H)."""
    gen = torch.Generator(device='cpu').manual_seed(seed)
    v = torch.randn(shape, generator=gen).to(device)
    v = v / v.norm()
    lam = torch.tensor(1.0)
    for _ in range(n_iter):
        w = matvec(v)
        lam = w.norm()
        if lam == 0:
            return 0.0
        v = w / lam
    return lam.item()


def cg_solve(matvec, b, x0=None, n_iter=50, tol=1e-6):
    """Conjugate gradient for symmetric PSD matvec(x) = b. Shapes are (B,C,H,W)."""
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - matvec(x)
    p = r.clone()
    rs = (r * r).flatten(1).sum(-1)
    b_norm = (b * b).flatten(1).sum(-1).clamp(min=1e-20)
    for _ in range(n_iter):
        Ap = matvec(p)
        alpha = rs / ((p * Ap).flatten(1).sum(-1) + 1e-20)
        a = alpha.view(-1, 1, 1, 1)
        x = x + a * p
        r = r - a * Ap
        rs_new = (r * r).flatten(1).sum(-1)
        if (rs_new / b_norm).max() < tol ** 2:
            break
        p = r + (rs_new / (rs + 1e-20)).view(-1, 1, 1, 1) * p
        rs = rs_new
    return x
