"""Sanity checks: adjoint dot-tests, fidelity/regularizer gradients, proxes.

Run from the repo root:  python scripts/test_adjoints.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from functionals import (Anchored, GaussianLS, MixedPGLS, MixedPGLSSigned,
                         PoissonNLL, PoissonNLLSigned, Tikhonov, TV, grad2d,
                         div2d)
from operators import DownSampling, GaussianBlur, Inpainting, MotionBlur
from utils.linops import power_iteration

torch.manual_seed(0)
FAILED = []


def check(name, val, tol):
    ok = val < tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {val:.3e} (tol {tol:.0e})")
    if not ok:
        FAILED.append(name)


def dot_test(op, name, tol=1e-5):
    """<A x, u> == <x, A^T u> on the linear part (H(x) - H(0) for affine H).
    All operators emit real tensors (complex measurements as view_as_real),
    so the inner products stay real."""
    shape = getattr(op, 'in_shape', None) or (3, 256, 256)
    x = torch.rand(2, *shape)
    Hx = op.debias(op(x))
    u = torch.randn_like(Hx)
    lhs = (Hx * u).sum()
    rhs = (x * op.adjoint(u)).sum()
    rel = (lhs - rhs).abs().item() / (Hx.norm() * u.norm()).item()
    check(f"adjoint dot-test {name}", rel, tol)


def vjp_jvp_test(op, name, tol=1e-4):
    """Nonlinear operators: <J v, u> == <v, J^T u>, and vjp vs a central
    finite difference of <H(x), u> along v."""
    shape = getattr(op, 'in_shape', None) or (3, 256, 256)
    x = torch.rand(1, *shape)
    v = torch.randn_like(x)
    u = torch.randn_like(op(x))
    rhs = (v * op.vjp(x, u)).sum()
    try:
        lhs = (op.jvp(x, v) * u).sum()
        rel = (lhs - rhs).abs().item() / (rhs.abs().item() + 1e-12)
        check(f"vjp/jvp consistency {name}", rel, tol)
    except NotImplementedError:
        print(f"SKIP  vjp/jvp consistency {name}: jvp unsupported")
    eps = 1e-3
    fd = ((op(x + eps * v) * u).sum() - (op(x - eps * v) * u).sum()) / (2 * eps)
    rel = (fd - rhs).abs().item() / (rhs.abs().item() + 1e-12)
    check(f"vjp vs finite difference {name}", rel, 1e-2)


def main():
    ops = {
        'gaussian_blur(circular)': GaussianBlur(61, 3.0),
        'gaussian_blur(reflect)': GaussianBlur(61, 3.0, padding_mode='reflect'),
        'motion_blur(circular)': MotionBlur(61, 0.5, seed=0),
        'down_sampling': DownSampling(scale_factor=4),
        'inpainting(box)': Inpainting('box', (96, 128), seed=0),
        'inpainting(random)': Inpainting('random', mask_prob_range=(0.5, 0.7), seed=0),
    }
    for name, op in ops.items():
        dot_test(op, name)

    # FFT path vs plain conv2d path for circular blur
    import torch.nn.functional as F
    op = ops['gaussian_blur(circular)']
    x = torch.rand(1, 3, 256, 256)
    w = op.kernel.view(1, 1, 61, 61).repeat(3, 1, 1, 1)
    y_conv = F.conv2d(F.pad(x, (30,) * 4, mode='circular'), w, groups=3)
    rel = (op(x) - y_conv).norm().item() / y_conv.norm().item()
    check("FFT path == circular conv2d", rel, 1e-5)

    # blur operator norm should be ~1 (normalized kernel, DC eigenvector)
    L = power_iteration(op.gram, (1, 3, 256, 256), n_iter=200)
    check("||H||^2 ~= 1 for normalized blur", abs(L - 1.0), 1e-2)

    # grad2d / div2d adjointness: <grad x, p> = <x, -div p>
    x = torch.randn(2, 3, 64, 64)
    p = torch.randn(2, 3, 2, 64, 64)
    rel = ((grad2d(x) * p).sum() + (x * div2d(p)).sum()).abs().item() / p.norm().item()
    check("grad2d/div2d adjointness", rel, 1e-5)

    # fidelity gradients vs autograd
    z = torch.rand(2, 3, 32, 32) + 0.05
    y = torch.rand_like(z)
    for fid in (GaussianLS(0.05), PoissonNLL(100.0)):
        z_ = z.clone().requires_grad_(True)
        fid.value(z_, y).sum().backward()
        rel = (fid.grad(z, y) - z_.grad).norm().item() / z_.grad.norm().item()
        check(f"{type(fid).__name__}.grad vs autograd", rel, 1e-5)

    # prox optimality: 0 = (u - z)/tau + dD/du at u = prox(z)
    tau = 0.3
    for fid in (GaussianLS(0.05), PoissonNLL(100.0)):
        u = fid.prox(z, y, tau)
        resid = ((u - z) / tau + fid.grad(u, y))
        # ignore entries clamped at 0 (KKT allows positive residual there)
        mask = u > 1e-7
        rel = resid[mask].norm().item() / (fid.grad(u, y)[mask].norm().item() + 1e-9)
        check(f"{type(fid).__name__}.prox optimality", rel, 1e-3)

    # signed ([-1,1] DPS convention) Poisson fidelity: grad vs autograd and
    # prox optimality on signed tensors
    fid = PoissonNLLSigned(rate=0.392)
    zs = (torch.rand(2, 1, 32, 32) * 1.8 - 0.9)
    ys = (torch.rand_like(zs) * 2.0 - 1.0)
    zs_ = zs.clone().requires_grad_(True)
    fid.value(zs_, ys).sum().backward()
    rel = (fid.grad(zs, ys) - zs_.grad).norm().item() / zs_.grad.norm().item()
    check("PoissonNLLSigned.grad vs autograd", rel, 1e-5)
    u = fid.prox(zs, ys, 0.3)
    resid = (u - zs) / 0.3 + fid.grad(u, ys)
    mask = u > -1.0 + 1e-6
    rel = resid[mask].norm().item() / (fid.grad(u, ys)[mask].norm().item() + 1e-9)
    check("PoissonNLLSigned.prox optimality", rel, 1e-3)

    # mixed Poisson-Gaussian (Gaussian approximation, data-fixed weights):
    # grad vs autograd + exact prox optimality, both conventions
    for fid, zz, yy in ((MixedPGLS(100.0, 0.01), z, y),
                        (MixedPGLSSigned(0.392, 0.01), zs, ys)):
        name = type(fid).__name__
        z_ = zz.clone().requires_grad_(True)
        fid.value(z_, yy).sum().backward()
        rel = (fid.grad(zz, yy) - z_.grad).norm().item() / z_.grad.norm().item()
        check(f"{name}.grad vs autograd", rel, 1e-5)
        u = fid.prox(zz, yy, 0.3)
        resid = (u - zz) / 0.3 + fid.grad(u, yy)
        rel = resid.norm().item() / (fid.grad(u, yy).norm().item() + 1e-9)
        check(f"{name}.prox optimality", rel, 1e-4)

    # Tikhonov(gradient) prox solves (I + tau L^T L) u = x
    reg = Tikhonov(mode='gradient')
    x = torch.randn(1, 3, 64, 64)
    u = reg.prox(x, 0.5)
    rel = (u + 0.5 * reg.grad(u) - x).norm().item() / x.norm().item()
    check("Tikhonov(gradient).prox optimality", rel, 1e-4)

    # Anchored: grad vs autograd, exact quadratic-folded prox (pure and with a
    # smooth base), and Zero-reduction
    a = torch.rand(1, 3, 64, 64)
    x = torch.randn(1, 3, 64, 64)
    reg = Anchored(base=Tikhonov(mode='gradient'), lam_r=0.7, mu=3.0, anchor=a)
    x_ = x.clone().requires_grad_(True)
    reg.value(x_).sum().backward()
    rel = (reg.grad(x) - x_.grad).norm().item() / x_.grad.norm().item()
    check("Anchored.grad vs autograd", rel, 1e-5)
    tau = 0.4
    u = reg.prox(x, tau)
    rel = (u + tau * reg.grad(u) - x).norm().item() / x.norm().item()
    check("Anchored(Tikhonov).prox optimality", rel, 1e-4)
    reg = Anchored(mu=3.0, anchor=a)  # base=Zero: closed form (x + tau*mu*a)/(1+tau*mu)
    u = reg.prox(x, tau)
    rel = (u - (x + tau * 3.0 * a) / (1 + tau * 3.0)).norm().item() / x.norm().item()
    check("Anchored(Zero).prox closed form", rel, 1e-6)

    # Scheduler parses negative poly exponents (DAPS++ 'poly--7')
    from utils.scheduler import Scheduler
    sched = Scheduler(num_steps=10, sigma_max=100, sigma_min=0.1, timestep='poly--7')
    ok = (sched.sigma_steps[0] >= sched.sigma_steps[5] >= sched.sigma_steps[-1]
          and abs(sched.sigma_steps[0] - 100) < 1e-6)
    check("Scheduler poly--7 monotone grid", 0.0 if ok else 1.0, 0.5)

    # TV prox decreases the Moreau envelope vs identity
    reg = TV()
    x = torch.rand(1, 3, 64, 64)
    u = reg.prox(x, 0.1)
    env_u = reg.value(u).sum() + ((u - x) ** 2).sum() / (2 * 0.1)
    env_x = reg.value(x).sum()
    check("TV.prox decreases envelope", (env_u - env_x).clamp(min=0).item(), 1e-6)

    print("\n" + ("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}"))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
