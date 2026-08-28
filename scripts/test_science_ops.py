"""CPU sanity checks for the science operator family (InverseBench port).

Run from the repo root:  python scripts/test_science_ops.py [--only ns,mri,...]

Loads one reference sample per domain from the InverseBench datasets (read
in place), checks forward shapes, adjoint dot-tests, vjp correctness, and
cross-checks against the InverseBench implementations where they import
cleanly. Writes nothing; exits nonzero on failure. FWI needs devito
(pip install --user devito==4.8.12 'codepy<2025' pytest) and blackhole
needs checkpoints/blackhole/bh_setup.pt (scripts/setup_blackhole.py) —
both SKIP cleanly when missing.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

IB = '/groups/showard/hchen27/InverseBench'
DATA = f'{IB}/datasets'
FAILED = []


def check(name, val, tol):
    ok = val < tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {val:.3e} (tol {tol:.0e})")
    if not ok:
        FAILED.append(name)


def check_true(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILED.append(name)


def dot_test(op, name, tol=1e-4):
    x = torch.rand(2, *op.in_shape)
    Hx = op.debias(op(x))
    u = torch.randn_like(Hx)
    rel = ((Hx * u).sum() - (x * op.adjoint(u)).sum()).abs().item() \
        / (Hx.norm() * u.norm()).item()
    check(f"adjoint dot-test {name}", rel, tol)


def test_microscopy():
    from datasets import MicroscopyDataset
    from operators import GaussianBlur
    ds = MicroscopyDataset(f'{DATA}/microscopy', num_images=1)
    x = ds[0]['target'][None]
    check_true("microscopy target (1,512,512) in [-1,1]",
               x.shape == (1, 1, 512, 512) and x.min() >= -1.001 and x.max() <= 1.001)
    op = GaussianBlur(61, 3.0, resolution=512, num_channels=1,
                      noise_scale=1.0, x_range=None)
    y = op(x)
    check_true("microscopy blur shape/finite",
               y.shape == x.shape and torch.isfinite(y).all().item())
    dot_test(op, 'microscopy blur', tol=1e-5)


def test_ns():
    from datasets import LMDBDataset
    from operators import NavierStokes
    from operators.navier_stokes import NavierStokes2d
    ds = LMDBDataset(f'{DATA}/navier-stokes-test/Re200.0-t5.0', num_images=1,
                     resolution=128, mean=0.0, std=5.0)
    x = ds[0]['target'][None]
    op = NavierStokes()
    y = op(x)
    check_true("ns forward (1,1,64,64) finite",
               y.shape == (1, 1, 64, 64) and torch.isfinite(y).all().item())
    # cross-check vs InverseBench (imports cleanly: no module collisions)
    sys.path.append(IB)
    from inverse_problems.navier_stokes import ForwardNavierStokes2d
    ib = ForwardNavierStokes2d(resolution=128, forward_time=1.0, Re=200.0,
                               downsample_factor=2, unnorm_scale=10.0,
                               adaptive=True, device='cpu', sigma_noise=0.0,
                               unnorm_shift=0.0)
    rel = (y - ib.forward(x, unnormalize=True)).norm().item() / y.norm().item()
    check("ns vs InverseBench", rel, 1e-6)
    # autograd correctness on a tiny grid (full-scale FD is chaos-limited)
    s = 16
    solver = NavierStokes2d(s, s, dtype=torch.float64)
    t = torch.linspace(0, 2 * math.pi, s + 1, dtype=torch.float64)[:-1]
    _, yy = torch.meshgrid(t, t, indexing='ij')
    force = -4 * torch.cos(4.0 * yy)
    w0 = (torch.randn(1, s, s, dtype=torch.float64) * 2).requires_grad_(True)
    ok = torch.autograd.gradcheck(
        lambda w: solver.solve(w, force, T=0.05, Re=200.0, adaptive=False,
                               delta_t=1e-2),
        (w0,), eps=1e-6, atol=1e-6, rtol=1e-4)
    check_true("ns solver gradcheck (tiny)", ok)


def test_scatter():
    from datasets import LMDBDataset
    from operators import InverseScattering
    op = InverseScattering()
    ds = LMDBDataset(f'{DATA}/inv-scatter-test', num_images=1, resolution=128,
                     mean=0.5, std=0.25)
    x = ds[0]['target'][None]
    y = op(x)
    check_true("scatter forward (1,20,360,2)", y.shape == (1, 20, 360, 2))
    dot_test(op, 'inv_scatter')
    check_true("scatter bias nonzero (affine map)", op.bias.norm().item() > 0)
    sys.path.append(IB)
    from inverse_problems.inverse_scatter import InverseScatter as IBScatter
    ib = IBScatter(Lx=0.18, Ly=0.18, Nx=128, Ny=128, wave=6, numRec=360,
                   numTrans=20, sensorRadius=1.6, svd=False, device='cpu',
                   sigma_noise=0.0, unnorm_shift=1.0, unnorm_scale=0.5)
    y_ib = ib.forward(x, unnormalize=True)
    rel = (torch.view_as_complex(y.double()) - y_ib).abs().max().item() \
        / y_ib.abs().max().item()
    check("scatter vs InverseBench", rel, 1e-6)


def test_mri():
    from datasets import MRIKneeLMDB
    from operators import MultiCoilMRI
    ds = MRIKneeLMDB(f'{DATA}/knee_test_lmdb', num_images=1)
    item = ds[0]
    x = item['target'][None]
    op = MultiCoilMRI()
    op.set_sample({'maps': item['maps'][None], 'kspace': item['kspace'][None]})
    y = op(x)
    check_true("mri forward (1,15,320,320,2)", y.shape == (1, 15, 320, 320, 2))
    dot_test(op, 'multi_coil_mri', tol=1e-5)
    # forward vs the SENSE formula written out inline
    img = torch.view_as_complex(x.permute(0, 2, 3, 1).contiguous())
    k = torch.fft.fftshift(img[:, None] * item['maps'][None], dim=(-2, -1))
    k = torch.fft.fft2(k, dim=(-2, -1), norm='ortho')
    k = op.mask * torch.fft.ifftshift(k, dim=(-2, -1))
    rel = (y - torch.view_as_real(k).float()).norm().item() / y.norm().item()
    check("mri vs inline SENSE formula", rel, 1e-6)
    check_true("mri stored_y shape matches", op.stored_y().shape == y.shape)


def test_fwi():
    try:
        from operators import AcousticFWI
        op = AcousticFWI(resolution=70, spacing=(20.0, 10.0), tn=200.0,
                         nshots=2, nreceivers=33, nbl=40, src_depth=300.0)
    except ImportError as e:
        print(f"SKIP  fwi: {e}")
        return
    from datasets import LMDBDataset
    ds = LMDBDataset(f'{DATA}/fwi-test', num_images=1, resolution=70,
                     raw_resolution=70, mean=3000.0, std=500.0)
    xt = ds[0]['target'][None]
    y = op(xt)
    check_true("fwi forward finite",
               y.shape[1] == 2 and torch.isfinite(y).all().item())
    # adjoint-state vjp is a descent direction: 3 steps decrease the misfit
    torch.manual_seed(0)
    x = xt + 0.15 * torch.randn_like(xt)
    mis = []
    for _ in range(3):
        r = op(x) - y
        mis.append(0.5 * r.pow(2).sum().item())
        g = op.vjp(x, r)
        x = x - (0.5 * mis[-1] / g.pow(2).sum()) * g
    check_true(f"fwi vjp descent {mis[0]:.2e}->{mis[-1]:.2e}", mis[-1] < mis[0])


def test_blackhole():
    setup = Path('checkpoints/blackhole/bh_setup.pt')
    if not setup.exists():
        print(f"SKIP  blackhole: {setup} missing (run scripts/setup_blackhole.py)")
        return
    from datasets import BlackHoleDataset
    from functionals import BlackHoleChi2
    from operators import BlackHoleImaging, HeteroGaussianNoise
    op, noise, fid = BlackHoleImaging(), HeteroGaussianNoise(), BlackHoleChi2()
    ds = BlackHoleDataset(f'{DATA}/blackhole_test', num_images=3)
    x = ds[1]['target'][None]
    gen = torch.Generator().manual_seed(0)
    y = noise.sample(op(x), generator=gen)
    v_gt = fid.value(op(x), y).item()
    v_other = fid.value(op(ds[2]['target'][None]), y).item()
    check_true(f"blackhole chi2 gt<{v_gt:.1e} other<{v_other:.1e}", v_gt < v_other)
    n_dof = fid._sig.numel() + fid.cp_index.shape[0] + fid.camp_index.shape[0]
    check_true("blackhole chi2(gt) ~ O(dof)", v_gt < 10 * n_dof)
    # fidelity gradient descends from a perturbed start
    x0 = x + 0.3 * torch.randn_like(x)
    mis = []
    for _ in range(3):
        v = fid.value(op(x0), y).item()
        mis.append(v)
        g = fid.grad_x(op, x0, y)
        x0 = x0 - (0.1 * v / g.pow(2).sum()) * g
    check_true(f"blackhole grad descent {mis[0]:.2e}->{mis[-1]:.2e}", mis[-1] < mis[0])


def test_space():
    from omegaconf import OmegaConf
    from algo.diffops import PRETRAIN_DIR
    want = {'ffhq256': (0.5, 0.5, (0.0, 1.0)),
            'navier_stokes': (0.0, 1.0, None),
            'blackhole': (0.0, 1.0, (-1.0, 1.0))}
    ok = True
    for name, w in want.items():
        pre = OmegaConf.load(PRETRAIN_DIR / f'{name}.yaml')
        s = OmegaConf.to_container(pre.space, resolve=True) if 'space' in pre else {}
        shift, scale = float(s.get('shift', 0.5)), float(s.get('scale', 0.5))
        box = s.get('box', [0.0, 1.0] if not s else None)
        got = (shift, scale, tuple(box) if box is not None else None)
        ok = ok and got == w
    check_true("pretrain space blocks parse", ok)
    beta, sigma = 1.0, 3.7
    check("lam_t legacy identity (scale .5 == 4b/s^2)",
          abs(beta / (0.5 ** 2 * sigma ** 2) - 4.0 * beta / sigma ** 2), 1e-12)


SUITES = {'microscopy': test_microscopy, 'ns': test_ns, 'scatter': test_scatter,
          'mri': test_mri, 'fwi': test_fwi, 'blackhole': test_blackhole,
          'space': test_space}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None,
                    help=f"comma list of {','.join(SUITES)}")
    args = ap.parse_args()
    torch.manual_seed(0)
    names = args.only.split(',') if args.only else list(SUITES)
    for n in names:
        print(f"--- {n}")
        SUITES[n]()
    print("\n" + ("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}"))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
