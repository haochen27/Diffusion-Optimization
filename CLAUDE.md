# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Runtime comes from the cluster module, not pip — do NOT create a venv/conda or pip-install:

```bash
source /etc/profile.d/modules.sh; module load pytorch/2.9.1   # torch + hydra + omegaconf + piq + scipy + gdown
```

`device: cpu` is the default; on GPU nodes pass `device=cuda` (measurements stay bit-identical — noise is drawn on the CPU generator). Complex-tensor CUDA kernels (phase retrieval's `data_proj`) JIT via NVRTC, which the user-local pip `nvidia` package shadows — prefix GPU runs with `export LD_LIBRARY_PATH=/software/p/pytorch/2.9.1/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH` or they die with `libnvrtc-builtins.so` errors. `bash download.sh` (one-time) fetches the KernelWizard checkpoint needed by `nonlinear_blur` into `operators/bkse/experiments/pretrained/`.

## Commands

```bash
python main.py problem=gaussian_blur algorithm=fista exp_name=demo   # single run
bash scripts/run_all.sh [exp_name]        # full problems x algorithms sweep
python scripts/test_adjoints.py           # the sanity gate: adjoint dot-tests, grad/prox checks
python scripts/test_diffusion.py --steps 8  # load every diffusion prior + short CPU sample
python scripts/summarize.py               # aggregate exps/ metrics
```

Problems: `gaussian_blur`, `motion_blur`, `down_sampling`, `inpainting`, `phase_retrieval`, `nonlinear_blur`, `hdr`, plus `*_poisson` variants, plus the science family ported from InverseBench — `microscopy_deblur`, `navier_stokes`, `inv_scatter`, `multi_coil_mri` (batch_size=1; per-slice maps), `fwi` (needs `pip install --user devito==4.8.12 'codepy<2025' pytest`), `blackhole` (run `scripts/setup_blackhole.py` once; needs `pip install --user ehtim`) — data read in place from `/groups/showard/hchen27/InverseBench/datasets/`, `python scripts/test_science_ops.py` is their gate (see the README science table). Algorithms: `wiener cg gd lbfgs lm newton pgd fista dr admm pdhg rl irls eki mala smc diffops` (see `configs/algorithm/`). `rl` defaults to the auto-damped step (α_t = min(1, 0.05·σ_t/δ_t); inert standalone; `alpha_mode=fixed` = classic EM). Frozen per-problem DiffOps presets (settings only, inherit `diffops`): `diffops_mri` (CG×2, β=0.001), `diffops_blackhole` (LBFGS×10, β=1, real-obs setup_path), `diffops_scatter` (CG×20, β=1), `diffops_poisson` (RL×1 auto-damped c=0.05, β=1; 10-photon pair `problem=gaussian_blur_poisson10 algorithm=diffops_poisson10`, c=0.025), microscopy `problem=microscopy_poisson{,10} algorithm=diffops_micro{,10}` (c=0.1 / 0.075); real-PSF variant `problem=microscopy_psf{,10}` (`operators.KernelBlur`, kernels from `~/group_hchen27/diffusion-prior/psf_kernels/`, select via `problem.operator.kernel_path=`) — frozen 2026-08-29, evidence in `ref/exps_0828/KERNEL-SETTINGS.md` §A.9. `eki` is the derivative-free family (forward evals of H only; patch-localized ensemble Kalman) — the diffops inner for black-box operators. (`dfo` and `mh` existed and were removed 2026-08: capability-limited at image scale — documented as deliberate absences in the README design-coverage table.)

**Noise can be a composable config group** (`configs/noise/`): a problem opts in by selecting a pair in its defaults list (`- /noise@_global_.noise: <option>` — the `@_global_.noise` package spelling is what makes the plain `noise=<option>` CLI key work) and carrying the scalars the pairs read (`noise_level`/`fid_sigma`, `photon_rate`). Option files define `model:` + `fidelity:`; main.py instantiates from `cfg.noise` when the group is present, else falls back to the problem's inline `noise:`/`data_fidelity:` blocks (all other problems). Currently adopted by `microscopy_deblur` (default `poisson_gaussian_signed` — mixed shot+read noise, `sigma_read` via `noise.model.sigma_read=`; alternatives `gaussian`, `poisson_signed` = the InverseBench DPS [-1,1] Poisson, bit-identical draws, rl skips by compat).

Results land in `exps/<problem>/<algorithm>/<exp_name>/` (resolved config, `log.txt`, `result_<id>.pt`, `compare_<id>.png`, `metrics.json`). Existing `result_*.pt` are **reused** (per-image resume) — delete the exp dir to force recompute.

There is no test framework; `scripts/test_adjoints.py` is the check to run after touching operators, fidelities, or regularizers (exits nonzero on failure).

## Architecture

Everything minimizes `U(x) = D(y, H(x)) + lam * R(x) + I_C(x)` with pluggable pieces wired by Hydra (`configs/config.yaml` composes `problem/` + `algorithm/`):

- `operators/` — forward maps `H` (registry via `@register_operator`; `Operator` with autograd `vjp`/`jvp`, `LinearOperator` adds `adjoint`/`gram`/`kernel_fft`). Noise models live in `operators/noise.py`, separate from likelihoods.
- `functionals/` — data fidelities `D` (`GaussianLS`, `PoissonNLL`) and regularizers `R` (`Zero`, `Tikhonov`, `TV`, `L1Wavelet`, `Nonneg`/`Box`), each exposing `value`/`grad`/`prox` with `is_smooth`/`has_prox` flags.
- `algo/` — one file per design (variants are settings), all subclassing `algo/base.py:Solver`, which provides `objective`, `grad_smooth`, `default_init` (normalized backprojection), `estimate_lipschitz` (power iteration), constraint projection, and iteration-history logging.
- `main.py` — instantiates operator + noise + fidelity + dataset + solver + evaluator from config, generates measurements, runs `solve(y)`, saves results/metrics.
- `models/` + `configs/pretrain/` — pretrained diffusion priors (EDM/VP denoisers `net(x, sigma)`): `models.load_pretrain(cfg)` loads a config+checkpoint pair; `utils/scheduler.py` + `utils/diffusion.py` hold the Euler reverse-SDE/ODE sampler. Checkpoints referenced in place from `/groups/showard/hchen27/InverseBench/checkpoints/`.
- `algo/diffops.py` — the bridge between the two: DAPS/DAPS++ annealing (Tweedie above `sigma_bar`, PF-ODE below) with any classical solver nested as the per-step data-consistency step on `D + lam_t/2||x - x0hat||^2 + lam*R` (`functionals.Anchored` wraps the inner's regularizer; `lam_t = 4*beta/sigma_t^2`). State is in prior space [-1,1]; conversion only at the anchor boundary. Iteration knobs: `annealing.num_steps` x `inner.num_iters` x `diffusion.num_steps`; `inner.num_iters=0` = unconditional sampling. See the README `diffops` section for measured baselines.

**Compatibility system**: solvers declare requirements as class attributes (`requires_linear`, `requires_fft_diagonalizable`, `supported_fidelities`, `smooth_regularizer_only`, `prox_regularizer_only`, ...); `Solver.check_compat()` raises `IncompatibleSolverError` and `main.py` logs + exits cleanly, so sweeps never crash. See the README compat matrix.

**Design taxonomy**: every solver class declares `design = (group, method, A-technique, B-technique)` — groups G1–G9 are the solver families, A1–A9 the data-term techniques, B0–B5 the regularizer/constraint techniques (definitions in `algo/base.py`; `main.py` logs the slot at startup). The README's "Design coverage" table maps the full classical method space onto the solvers — directly, as a variant setting, or with the reason a method is deliberately absent.

**Adding a solver**: one `algo/` file per *design* — variants of the same design are settings on the existing class (ISTA is `fista accelerate=false`, HMC is `mala num_leapfrog>1`, OSEM is `rl num_subsets>1`), not new files or configs. For a genuinely new design: subclass `Solver`, implement `solve(y, x_init=None)`, declare compat flags and the `design` tuple, add `configs/algorithm/<name>.yaml` (Hydra `_target_` style); `algo/diffops.py` (diffusion-prior posterior sampler with a nested inner solver) is the template for solvers that compose other solvers (`_recursive_: false` + `instantiate(inner, forward_op=..., data_fidelity=...)`). **Adding an operator**: subclass `Operator`/`LinearOperator` with `@register_operator`, add a problem config.

## Conventions and gotchas

- Images are `(1, 3, 256, 256)` float32 in **[0, 1]** — DAPS++-ported code used [-1, 1]; those conversions were deliberately stripped. Data: FFHQ test images 49000–49004 from `/groups/showard/hchen27/WACV2026/dataset/test-ffhq`.
- Measurement noise is seeded per image (`seed*10000 + int(img_id)`) so every solver sees identical `y`. Don't break this when touching `main.py`.
- Noise convention (since 2026-08-16): config `sigma` is quoted in the standard literature convention per task; `Operator.noise_scale` (a fixed class attribute, not a config knob) maps it into the [0,1] pipeline — 0.5 for image-domain operators (σ quoted on [-1,1] signals; effective std 0.025), 1.0 for `phase_retrieval` (σ quoted on [0,1] Fourier magnitudes). A config `sigma: 0.05` is therefore directly comparable to published 0.05 numbers. Results recorded before this date on image-domain tasks used effective std 0.05 (double).
- `GaussianLS` is scaled `1/σ_eff²`, so config `lam` values look large — useful λ is in the tens, not ~0.01.
- Blurs default to `padding_mode: circular` (exact FFT adjoint; required by Wiener and the ADMM FFT x-step). `reflect` exists for DAPS++ parity but loses `fft_diagonalizable`.
- `PoissonNLL.prox` must run in float64 (float32 discriminant cancellation; `test_adjoints.py` catches it).
- Diffusion priors sample in their trained space, NOT repo [0,1]: `ffhq256` is [-1,1] (DDPM convention), science domains are mean/std-normalized. Each `configs/pretrain/*.yaml` carries a `space: {shift, scale, box}` block (prior -> pipeline affine) that `diffops` applies at the anchor boundary; science datasets emit the trained space directly (identity), so science pipeline space is NOT [0,1] — operators set `x_range` (None = unconstrained) which range-aware `constraint: box`/`default_init` respect, and complex measurements travel as `view_as_real` float32.
- Phase retrieval has a global rot180 ambiguity — the evaluator scores up to it, and classical solvers plateau around ~16 dB PSNR here by design (nonconvexity; diffusion priors are the planned fix). Its frequency-domain structure is exposed as operator hooks — `spectral_init`/`hio_init` (usable from any solver via `init=spectral`/`init=hio`/`init=auto`) and `data_proj` (iterated by `dr`, incl. `method=raar`).
