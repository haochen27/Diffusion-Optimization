"""Diffusion-prior smoke test: load every pretrained model in
configs/pretrain/ and draw a short unconditional sample.

PASS = checkpoint loads into the instantiated architecture and the sampler
returns a finite tensor of the right shape; sample quality is NOT the
criterion (use the full per-config sampler.num_steps for that). Previews
land in exps/pretrain_smoke/<name>.png (min-max normalized).

Run from the repo root (device defaults to cuda when available):
    python scripts/test_diffusion.py [--steps 8] [--device cpu|cuda] [name ...]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from omegaconf import OmegaConf
from PIL import Image

from models import load_pretrain
from utils.diffusion import DiffusionSampler
from utils.scheduler import Scheduler

FAILED = []


def save_preview(x, path):
    img = x[0].cpu()
    img = (img - img.min()) / (img.max() - img.min() + 1e-12)
    if img.shape[0] not in (1, 3):  # e.g. 2-channel complex MRI -> magnitude
        img = (img ** 2).sum(0, keepdim=True).sqrt()
        img = (img - img.min()) / (img.max() - img.min() + 1e-12)
    arr = (img * 255).byte().permute(1, 2, 0).numpy().squeeze()
    Image.fromarray(arr).save(path)


def run(cfg_path, steps, out_dir, device):
    cfg = OmegaConf.load(cfg_path)
    t0 = time.time()
    net = load_pretrain(cfg, device=device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  loaded {type(net).__name__}: {n_params / 1e6:.1f}M params, "
          f"{net.img_channels}ch @{net.img_resolution}, "
          f"sigma [{net.sigma_min:.3g}, {net.sigma_max:.3g}] "
          f"({time.time() - t0:.1f}s)")

    sampler_cfg = OmegaConf.to_container(cfg.sampler)
    sde = sampler_cfg.pop('sde', False)
    sampler_cfg['num_steps'] = steps
    sched = Scheduler(**sampler_cfg)
    x = torch.randn(1, net.img_channels, net.img_resolution, net.img_resolution,
                    device=device)
    x = x * sched.sigma_max
    t0 = time.time()
    with torch.no_grad():
        sample = DiffusionSampler(sched).sample(net, x, SDE=sde)
    ok = bool(torch.isfinite(sample).all()) and sample.shape == x.shape
    print(f"  sampled {steps} steps ({'SDE' if sde else 'ODE'}) in "
          f"{time.time() - t0:.1f}s: shape {tuple(sample.shape)}, "
          f"range [{sample.min():.2f}, {sample.max():.2f}]")
    save_preview(sample, out_dir / f"{cfg.name}.png")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*', help='pretrain config names (default: all)')
    ap.add_argument('--steps', type=int, default=8, help='sampler steps for the smoke run')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    print(f"device: {args.device}")
    torch.manual_seed(0)
    root = Path(__file__).resolve().parents[1]
    out_dir = root / 'exps' / 'pretrain_smoke'
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = root / 'configs' / 'pretrain'
    paths = ([cfg_dir / f"{n}.yaml" for n in args.names] if args.names
             else sorted(cfg_dir.glob('*.yaml')))

    for p in paths:
        print(f"=== {p.stem} ===")
        try:
            ok = run(p, args.steps, out_dir, args.device)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            ok = False
        print(f"{'PASS' if ok else 'FAIL'}  {p.stem}")
        if not ok:
            FAILED.append(p.stem)

    print("\n" + ("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}"))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
