# DiffOps

Classical optimization pipeline for imaging inverse problems
`y = H(x) + Gaussian noise` or `y = Poisson(H(x))`. Every solver minimizes

```
U(x) = D(y, H(x)) + lam * R(x) + I_C(x)
```

with a pluggable data term `D` (Gaussian least-squares / Poisson NLL), a
pluggable regularizer `R` (`functionals/regularizers.py`), and an optional box
constraint. The structure (Hydra configs, `algo/` one file per design, `exps/`
results tree) follows InverseBench; pretrained domain diffusion priors are
already loadable (`configs/pretrain/`, `models/`) so diffusion samplers can
slot in as new `algo/` entries next.

## Quickstart

```bash
module load pytorch/2.9.1        # provides torch + hydra + piq + scipy
bash download.sh                 # one-time: KernelWizard ckpt for nonlinear_blur

python main.py problem=gaussian_blur algorithm=fista exp_name=demo
python main.py problem=gaussian_blur_poisson algorithm=rl
python main.py problem=phase_retrieval algorithm=lm
python main.py problem=microscopy_deblur noise=poisson_signed algorithm=fista  # swap the noise/fidelity pair
bash scripts/run_all.sh          # full problems x algorithms sweep
python scripts/test_adjoints.py  # adjoint dot-tests + grad/prox checks
python scripts/test_diffusion.py # load + sample every diffusion prior (CPU)
```

Results land in `exps/<problem>/<algorithm>/<exp_name>/`: resolved
`config.yaml`, `log.txt`, `result_<id>.pt` (observation/recon/target/history),
`compare_<id>.png` (observation | recon | target), `metrics.json`
(per-image + aggregate PSNR/SSIM/LPIPS/data-misfit). Existing `result_*.pt`
are reused (per-image resume), so delete the exp dir to recompute.

## Conventions

Images are `(1, 3, 256, 256)` float32 in `[0, 1]` (FFHQ test images
49000–49004 from WACV2026, resized from 512). Measurements are seeded per
image (`seed*10000 + id`), so every solver sees identical `y`.

**Science problems** (ported from InverseBench, data read in place from
`/groups/showard/hchen27/InverseBench/datasets/`) break the image
conventions deliberately: pipeline space is the matching prior's *trained*
normalized space (mean/std fields, [-1,1] microscopy/blackhole, complex
MVUE as 2 real channels), operators set `x_range = None` (or their own
box) so `constraint: box` adapts, `noise_scale = 1.0`, and complex
measurements travel as `view_as_real` float32 tensors so fidelities,
noise seeding, and solvers stay real:

| problem | operator | x (pipeline) | y | notes |
|---|---|---|---|---|
| `microscopy_deblur` | `GaussianBlur(num_channels=1)` | (1,512,512) [-1,1] | same | 16-bit PNGs; prior `microscopy` |
| `navier_stokes` | `NavierStokes` | (1,128,128) w/10 | (1,64,64) raw vorticity | pseudo-spectral solve to t=1; autograd-traceable but heavy — `eki`/`gd`; prior `navier_stokes` |
| `inv_scatter` | `InverseScattering` | (1,128,128) (eps-.5)/.5 | (20,360,2) complex vis | linear Born, AFFINE in x (`bias`); prior `inv_scatter` |
| `multi_coil_mri` | `MultiCoilMRI` | (2,320,320) complex MVUE | (15,320,320,2) k-space | per-slice maps via `set_sample` (batch_size=1); stored scanner k-space by default (`simulate` opt-in); prior `mri_knee` |
| `fwi` | `AcousticFWI` | (1,128,128) (v-3000)/1000 | (16,~1001,129) shot gathers | Devito adjoint-state `vjp`, `autograd=False` — `gd`/`lbfgs`/`eki` only; needs `pip install --user devito==4.8.12 'codepy<2025' pytest` |
| `blackhole` | `BlackHoleImaging` | (1,64,64) [-1,1] | (832,2) vis+flux | run `scripts/setup_blackhole.py` once (ehtim-synthesized EHT2017 obs); `EHTNoise` thermal + station gain/phase corruption and `BlackHoleChi2` closure chi² |

`python scripts/test_science_ops.py` is the science-family gate: forward
shapes, adjoint dot-tests, vjp checks, and cross-checks against the
InverseBench implementations (NS bit-identical; scatter/MRI to float32
rounding). FWI/blackhole SKIP cleanly when their setup is missing.

**Noise can be a composable config group** (`configs/noise/`): a problem
opts in by selecting a noise/fidelity pair in its defaults list
(`- /noise@_global_.noise: <option>`) plus the scalars the pairs read
(`noise_level`/`fid_sigma`, `photon_rate`); the pair is then swappable from
the CLI (`noise=<option>`). main.py instantiates from `cfg.noise` when
present and falls back to the problem's inline blocks otherwise (all other
problems keep those). Currently adopted by `microscopy_deblur`, whose
default is the low-light camera model:

| option | noise -> fidelity | convention |
|---|---|---|
| `poisson_gaussian_signed` | MixedPoissonGaussianNoiseSigned -> MixedPGLSSigned | mixed Poisson shot + Gaussian read noise on [-1,1] (microscopy default; ~100 peak photons + `sigma_read` 0.01, overridable via `noise.model.sigma_read=`); fidelity is the standard data-fixed-variance Gaussian approximation (quadratic, closed-form prox) |
| `poisson_signed` | PoissonNoiseSigned -> PoissonNLLSigned | pure DPS [-1,1] Poisson (`photon_rate` 0.392 = ~100 peak photons; bit-identical draws to InverseBench's microscopy-deblur-poisson). rl skips by compat |
| `gaussian` | GaussianNoise -> GaussianLS | additive Gaussian (`noise_level`/`fid_sigma`) |

The [0,1] image-convention classes (`MixedPoissonGaussianNoise` ->
`MixedPGLS`) exist in code for the FFHQ tasks as well.

## Solvers (design groups G1–G9)

One file per *design*; variants of the same design are settings, not new
files or configs. Each class declares its slot as
`design = (group, method, A-technique, B-technique)`, logged at startup:
groups G1–G9 name the solver families, A1–A9 the ways a data term can be
engaged (direct solve, Krylov, gradient, Newton linearization, EM,
reweighting, prox/projection, sampling, black-box), and B0–B5 the ways a
regularizer or constraint enters (early stop, quadratic fold-in, prox,
projection, split/dual, sampling prior) — definitions in `algo/base.py`.

| config | class | group | idea (variant settings) |
|---|---|---|---|
| `wiener` | Wiener | G1 | one-shot FFT Tikhonov filter; `filter=tsvd` = spectral truncation |
| `cg` | CG | G1 | CGLS on regularized normal equations, matrix-free |
| `gd` | GD | G2 | gradient descent + Nesterov, autograd (all operators) |
| `pgd` | PGD | G3 | projected gradient (box/nonneg), in `gd.py` |
| `lbfgs` | LBFGS | G2 | torch L-BFGS with strong-Wolfe line search |
| `lm` | LM | G2 | Levenberg–Marquardt via jvp/vjp CG; HIO/ER warm start + restarts for phase retrieval |
| `newton` | Newton | G2 | trust-region Newton-CG on the exact Hessian (autograd HVPs, Steihaug) |
| `fista` | FISTA | G4 | proximal gradient + momentum; `accelerate=false` = ISTA |
| `dr` | DouglasRachford | G4 | reflected data-prox / reg-prox splitting (= relaxed HIO on phase retrieval); `method=raar` = RAAR |
| `admm` | ADMM | G5 | reg-split (Gaussian, FFT/CG x-step) or data-split (Poisson KL prox = Poisson MAP) |
| `pdhg` | PDHG | G5 | Chambolle–Pock primal-dual TV, matrix-free; Gaussian and Poisson |
| `rl` | RichardsonLucy | G6 | multiplicative EM for Poisson; `num_subsets>1` = OSEM, `tv_lam>0` = TV-MAP |
| `irls` | IRLS | G7 | Huber reweighted least squares (robust) |
| `eki` | EKI | G8 | Tikhonov ensemble Kalman inversion — derivative-free (forward evals of H only), patch-localized Kalman updates; anchored/Tikhonov terms folded exactly |
| `mala` | MALA | G9 | Langevin sampling; `num_leapfrog>1` = HMC; mean + pixelwise std, in `sampling.py` |
| `smc` | SMC | G9 | sequential Monte Carlo: tempering ladder + resampling + tempered moves, in `sampling.py` |
| `diffops` | DiffOps | G9 | annealed diffusion posterior (DAPS/DAPS++ design): Tweedie/PF-ODE denoise, nested classical inner solver, VE re-noising |

Regularizers (`functionals/regularizers.py`, pick via
`algorithm.method.regularizer` + `lam`): `Zero`, `Tikhonov`
(identity/gradient), `TV` (smoothed grad + Chambolle prox), `L1Wavelet`
(orthonormal Haar), `Nonneg`/`Box`.

## Solver x problem compatibility

Enforced by `Solver.check_compat()`; `main.py` logs the reason and exits
cleanly, so sweeps never crash.

| solver | SR | inpaint | g-blur | m-blur | phase-ret | nl-blur | HDR | Gaussian | Poisson |
|---|---|---|---|---|---|---|---|---|---|
| wiener | – | – | Y | Y | – | – | – | Y | – |
| cg, irls | Y | Y | Y | Y | – | – | – | Y | – |
| gd, lbfgs, newton, pgd, mala, smc | Y | Y | Y | Y | Y | Y | Y* | Y | Y |
| eki | Y | Y | Y | Y | Y§ | Y | Y | Y | – |
| lm | Y | Y | Y | Y | Y | Y | Y* | Y | – |
| fista | Y | Y | Y | Y | Y† | Y† | Y† | Y | Y |
| dr | Y | Y | Y | Y | Y | – | – | Y | – |
| admm | Y | Y | Y | Y | – | – | – | Y | Y |
| pdhg | Y | Y | Y | Y | – | – | – | Y | Y |
| rl | – | Y | Y | Y | – | – | – | – | Y |
| diffops | Y | Y | Y | Y | Y | Y | Y | Y | Y‡ |

\* HDR gradients vanish in saturated regions — runs, but clipped content is
unrecoverable classically. † needs an explicit `step_size` on nonlinear
operators. RL rejects SR (bicubic kernel has negative lobes). Phase-retrieval
metrics are computed up to the global rot180 ambiguity. ‡ `diffops` inherits
its inner solver's compatibility (default `gd` inner: everything) and needs a
pretrain whose resolution matches the operator (`ffhq256` = 256px).
§ `eki`'s localized updates need H spatially aligned with x (same or
integer-coarser grid); on oversampled-Fourier operators (phase retrieval) it
falls back to a global rank-≤J update — runs, but weak there.

## Design coverage (the classical method map)

The classical inverse-problem toolbox factors into the named methods below
(grouped G1–G9). How each maps onto the design files above — directly, as a
setting of the same design, or why it is deliberately absent.

| G | method | status / how to run |
|---|---|---|
| G1 | Closed Form / Normal Equations | not built: dense `H^T H` is infeasible at 256²×3; the A1 direct solve is realized spectrally by `wiener` and by ADMM's FFT x-step |
| G1 | SVD / Spectral Filtering | `algorithm=wiener algorithm.method.filter=tsvd` |
| G1 | Wiener / Tikhonov Filtering | `algorithm=wiener` |
| G1 | CG / CGLS / LSQR | `algorithm=cg` (early stopping via `num_iters`/`tol` = B0 semi-convergence) |
| G2 | Gradient Descent / Momentum | `algorithm=gd` (`momentum: none/nesterov/heavy_ball`) |
| G2 | BFGS / L-BFGS | `algorithm=lbfgs` |
| G2 | Newton / Trust Region | `algorithm=newton` (Steihaug trust-region Newton-CG, autograd Hessian-vector products) |
| G2 | Gauss-Newton / Levenberg-Marquardt | `algorithm=lm` |
| G3 | Projected Gradient | `algorithm=pgd` |
| G3 | L-BFGS-B | not built: torch ships no bound-constrained L-BFGS; `lbfgs` projects only at the end — use `pgd`/`fista` for real constraints |
| G3 | Active-Set / SQP / Interior-Point | not built: KKT machinery does not pay at 196k-pixel scale without exploitable constraint structure |
| G4 | ISTA | `algorithm=fista algorithm.method.accelerate=false` |
| G4 | FISTA | `algorithm=fista` |
| G4 | Douglas-Rachford / Proximal Splitting | `algorithm=dr` (on phase retrieval: relaxed HIO, which DR generalizes) |
| G5 | ADMM | `algorithm=admm` |
| G5 | Split Bregman | ≡ ADMM reg_split for L1/TV (algebraically equivalent Bregman-variable form) |
| G5 | PDHG / Chambolle-Pock | `algorithm=pdhg` |
| G6 | EM | = `rl` in this deconvolution setting (the background `b` lives in PoissonNLL) |
| G6 | Richardson-Lucy / OSEM | `algorithm=rl` (`num_subsets>1` = OSEM) |
| G6 | Poisson MAP / KL Proximal | `algorithm=admm` on a `*_poisson` problem (auto → data_split = KL prox in the splitting) or `rl` with `tv_lam>0` |
| G7 | IRLS | `algorithm=irls` |
| G7 | Robust ADMM | not built: needs an L1/Laplace fidelity class plus an outlier-corruption problem config — the natural next fidelity |
| G7 | MM / Majorization-Minimization | meta-recipe, not a solver: `irls` and `rl` are its instances |
| G8 | Ensemble Kalman Inversion (model-based DFO) | `algorithm=eki` — patch-localized Tikhonov-EKI: ensemble regression linear model of H + tempered Kalman update, forward evals only; the diffops black-box inner |
| G8 | Nelder-Mead / Powell / Simulated Annealing / CMA-ES | deliberately absent — a low-dim DCT-basis DFO (direct search, the weakest DFO class per Larson–Menickelly–Wild) was built, evaluated, and removed: ~13.5 dB as a diffops inner vs 25.9 for gradient inners. G8 is instead served by the model-based class (`eki`). CMA-ES additionally lacks a cluster package |
| G9 | Metropolis-Hastings / Gibbs | deliberately absent — random-walk MH was built, evaluated, and removed (~11 dB as a diffops inner even at 200 iters/cycle: a random walk cannot mix in 196k dims); Gibbs: no closed-form pixel-block conditionals kept at this scale |
| G9 | MALA / HMC | `algorithm=mala`; HMC = `algorithm.method.num_leapfrog=15 algorithm.method.target_accept=0.65` |
| G9 | SMC / Parallel Tempering / Laplace | SMC: `algorithm=smc` (tempering ladder, ESS resampling, tempered MALA moves); parallel tempering / Laplace bands not built — Laplace around any MAP is a cheap future add-on |

Phase retrieval additionally gets frequency-domain machinery as *operator
hooks*, so any solver can use it: `hio_init` (Fienup HIO+ER warm start;
`init=hio`, LM's default via `auto`), `spectral_init` (truncated
power-iteration spectral initializer in the Wirtinger-flow style;
`init=spectral` on any solver — `gd init=spectral` is amplitude flow), and
the magnitude projection `data_proj` that `dr` / `dr method=raar` iterate
(RAAR needs `lam=0` — its anchor term assumes a pure projection g-step).
Empirically (5-image sweep): the HIO warm start is the big lever (`gd`
+1.8 dB, `newton` +3.2 dB, matching `lm`/`dr` at ~14 dB with the misfit
at the noise floor), while the spectral initializer is weak for *pure
oversampled Fourier* measurements — `F* diag(y^2) F` is convolution with
the autocorrelation, so its top eigenvector is a low-frequency blob; it
is the right tool for randomized/coded-diffraction measurements instead.

## Diffusion priors (`configs/pretrain/`)

Pretrained domain diffusion models (EDM/VP preconditioned denoisers
`net(x, sigma) -> D_x`), loadable on CPU. Architectures live in `models/`
(EDM SongUNet/DhariwalUNet stack, guided-diffusion ADM, microscopy UNet);
checkpoints are referenced in place from
`/groups/showard/hchen27/InverseBench/checkpoints/`. Entry points:
`models.load_pretrain(cfg)` (config -> weighted eval-mode net) and
`utils/diffusion.py:DiffusionSampler` + `utils/scheduler.py:Scheduler`
(first-order Euler on the reverse SDE / PF-ODE; each config carries its
sampler preset).

| config | domain | wrapper + backbone | res x ch | trained-space normalization |
|---|---|---|---|---|
| `ffhq256` | FFHQ faces | VPPrecond + ADM | 256x3 | **[-1, 1]** (DDPM convention; repo images are [0, 1]) |
| `celebahq256_rf` | CelebA-HQ faces | RectifiedFlowPrecond + NCSN++ (**flow matching**: velocity field mapped to the net(x, sigma) denoiser interface via t = 1/(1+sigma)) | 256x3 | **[-1, 1]** (`bash download.sh` fetches + converts the ckpt into `checkpoints/`) |
| `navier_stokes` | NS vorticity | EDMPrecond + DhariwalUNet | 128x1 | std 5.0 |
| `fwi` | seismic velocity | EDMPrecond + DhariwalUNet | 128x1 | mean 3000, std 500 |
| `inv_scatter` | permittivity | EDMPrecond + DhariwalUNet | 128x1 | mean 0.5, std 0.25 |
| `blackhole` | EHT imaging | VPPrecond + SongUNet | 64x1 | — |
| `microscopy` | fluorescence | MicroscopyEDMPrecond | 512x1 | sigma_data 0.4 |
| `mri_knee` / `mri_brain` | fastMRI MVUE | EDMPrecond + DhariwalUNet | 320x2 (complex) | — |

```bash
python scripts/test_diffusion.py --steps 8   # load every prior + short CPU sample
```
The smoke test checks load + finite sampling only; real samples need the
per-config `sampler.num_steps` (`--steps 200` EDM / `--steps 1000` VP —
verified on CPU: ~7 min blackhole, ~30 min microscopy, ~25 min MRI,
~100 min ffhq256; previews in `exps/pretrain_smoke/`). Each prior samples
in its own trained space; the config's `space: {shift, scale, box}` block
declares the prior->pipeline affine (`x = u*scale + shift`), which
`diffops` uses at the anchor boundary — `{0.5, 0.5, [0,1]}` for the face
priors ([-1,1] DDPM -> [0,1] images), identity for the science priors
(their datasets emit the trained space directly).

## Diffusion-prior posterior solver (`diffops`)

`algo/diffops.py` joins the two halves of the repo: the DAPS/DAPS++ annealing
loop with any classical solver nested as the data-consistency step. Per
annealing step `sigma_t` (state `u` in prior space [-1,1], images `x` in
[0,1], `u = 2x - 1`):

1. **Denoise**: `u0hat = net(u_t, sigma_t)` (1-NFE Tweedie) when
   `sigma_t > sigma_bar`, else an Euler PF-ODE from `sigma_t` to 0
   (`diffusion.num_steps` NFE) — the DAPS++ gate.
2. **Inner solve**: the nested solver minimizes
   `D(y, H(x)) + lam_t/2 ||x - x0hat||^2 + lam * R(x)` from
   `x_init = x0hat`, with `lam_t = 4*beta/sigma_t^2` (the factor 4 is the
   [-1,1] -> [0,1] range change). The coupling is a `functionals.Anchored`
   wrapper around the inner's own regularizer, so `R` stays a free choice —
   `Zero` (default) is the pure-prior comparison mode.
3. **Re-noise**: `u_{t+1} = (2*x0y - 1) + sigma_{t+1} * eps` until the
   annealing grid (last sigma ~ 0) is exhausted.

Iteration control: `annealing.num_steps` (outer anneal), `diffusion.num_steps`
(ODE budget per denoise), `inner.num_iters` (inner optimization), `sigma_bar`
(huge = classic DAPS, 0 = all-Tweedie cheapest), `beta` (anchor weight),
`sde` (stochastic denoising). `inner.num_iters=0` degenerates to annealed
unconditional sampling.

Every solver family plugs in as the inner (smoke-tested + tuned on
inpainting, 5 FFHQ images; time is s/image on an A10, prior NFE floor
~3.4 s): the smooth/Krylov/robust families `gd pgd cg fista lbfgs newton lm
irls` all land on the identical anchored optimum (25.93 dB, ~3.5 s), the
splitting pair `dr admm` sits slightly above it (26.09 / 26.05, 3.8 s —
laxer data fit, better SSIM/LPIPS), and the samplers tune to near-optimizer
quality as true posterior variants: HMC (`mala num_leapfrog=3 num_iters=50`)
25.69 with the best LPIPS of any inner (0.173, 6.4 s), SMC 25.52 with
`num_particles=4 moves_per_temp=10 init_noise=0.02` (7.6 s — the default
init_noise=0.1 corrupts the anchor and costs 8 dB). The gradient-free
corner splits by DFO class: direct search (random-walk MH, DCT-basis DFO)
proved capability-limited rather than mistuned — ~11 and ~13.5 dB even with
enlarged budgets — and both solvers were removed; the model-based class,
`eki` (patch-localized Tikhonov-EKI, forward evals of H only, ensemble
re-seeded per anneal step at min(1/sqrt(lam_t), 0.1)), is instead the
strongest inner measured on three tasks: inpainting 26.84/LPIPS 0.144 (best
of any inner; 7.3 s), hdr 27.07 vs 23.85 for the gradient best, and
nonlinear_blur 23.46 vs 22.61 with H treated as a pure black box (57 s —
batched KernelWizard forwards). The mechanism: the ensemble mean is a
per-patch MMSE (posterior-mean) data step, not a MAP step, and MMSE is the
PSNR-optimal estimator. Its honest limits: kernels wider than the patch break
localization (motion_blur 18.7 — use `wiener` there), down_sampling gives one
observation per patch (22.4 vs 25.8 for the exact 1-step inner), and a
global-update EKI (`patch=0`) is a documented failure — rank-≤J updates
leave diffops at the unconditional level (10.5 dB) regardless of
beta/spread/iterations/J, the EnKF subspace property in action. `wiener` (non-FFT operator here) and `rl` (Gaussian
fidelity) SKIP cleanly via check_compat; `pdhg` declines Anchored by design
(its regularizer lives in the dual TV block). Two more timing facts: the
minimal-budget settings are also the fastest (wiener inner 3.39 s on blur =
best PSNR; nonlinear_blur n=5 is 2.7x faster than n=20 at equal quality,
8.7 vs 23.9 s), and fixed inner steps on nonlinear operators diverge
(10-14 dB) — the Armijo backtracking is the sigma-adaptive mechanism there,
so n=1 cannot replace n=5 outside the linear/prox cases. Phase retrieval's
lm inner costs 48 s/image (jvp/vjp CG inside Gauss-Newton), 96 s at 100
anneal steps — the one genuinely expensive configuration.

Defaults (50 anneal steps, 98 NFE, ~3-6 s/image on an A10, 5 FFHQ test
images; measured BEFORE the sigma_scale convention change, i.e. at effective
noise std 0.05 in [0,1] — double the current image-domain default of 0.025):

| problem | PSNR | LPIPS | classical reference |
|---|---|---|---|
| gaussian_blur | 26.04 | 0.219 | cg 24.69 / LPIPS 0.373 |
| motion_blur | 25.40 | 0.239 | |
| down_sampling | 25.74 | 0.245 | |
| inpainting | 25.93 | 0.184 | |
| hdr | 23.85 | 0.239 | |
| nonlinear_blur | 22.58 | 0.316 | |
| phase_retrieval | 17.05 +/- 3.5 | 0.484 | classical plateau ~14.3 |

Phase retrieval improves sharply with a PR-native inner solver
(`gd` 17.0 -> `dr` 20.2 -> `lm` 23.3 dB; `lm` + 100 anneal steps 24.0):
Gauss-Newton linearization engages the magnitude data term far better than
plain gradients, so use `inner._target_=algo.lm.LM` there. The 5-step ODE
tail below `sigma_bar` is worth ~2.7 dB on phase retrieval
(`diffusion.num_steps=1` = 50 NFE drops to 21.3); `sde=true` hurts. The
remaining per-image variance (one image can still miss the mode) is the DAPS
paper's known failure case — its remedy is best-of-N restarts.

Noise convention: config `sigma` is quoted per the standard convention for
each task; `Operator.noise_scale` (a fixed class attribute) maps it into the
[0,1] pipeline, so a config `sigma: 0.05` is directly comparable to
published 0.05 results for both image-domain tasks and phase retrieval. The
table above predates this change (image-domain rows ran at effective 0.05 =
double today's default; gaussian_blur is ~26.9 dB under the current
convention, phase retrieval is unaffected).

**Information matching** (the ICLR2027A principle: the data step must not
inject error larger than the sigma_t the denoiser removes next): in the
additive/Gaussian case the anchor penalty `lam_t = 4*beta/sigma_t^2` already
enforces it — the effective step is `1/(L + lam_t) -> sigma_t^2/(4 beta)` —
so with `beta=1` the per-cycle inner budget reduces to what the data term's
conditioning needs, validated across all seven FFHQ tasks:

| problem | n=1 | n=5 | n=20 | minimal setting |
|---|---|---|---|---|
| gaussian_blur | 24.78 | 26.02 | 26.04 | **`inner=wiener`: exact 1-shot FFT prox, 26.06** |
| motion_blur | 21.48 | 25.28 | 25.40 | **`inner=wiener`: 25.57 (beats iterative)** |
| down_sampling | 25.77 | — | 25.74 | `n=1` (disjoint support: one step is exact) |
| inpainting | 26.00 | 25.93 | 25.93 | `n=1` (mask rows disjoint) |
| hdr | 23.40 | 23.79 | 23.85 | `n=5` |
| nonlinear_blur | 21.49 | 22.61 | 22.58 | `n=5` (2.5x faster) |
| phase_retrieval | 11.96 | 14.84 | 23.27 | `lm n=20` (nonconvex: needs a real inner loop) |

So "one application per cycle" holds for 4/7 problems once the application is
the right one: a single penalized gradient step where operator rows are
disjoint, or the closed-form anchored Wiener/Tikhonov solve (the exact prox,
two FFTs) for circular convolutions — same mechanics, the penalty carries the
sigma-adaptivity. Smooth nonlinear operators need ~5 backtracked steps, and
only nonconvex phase retrieval needs a real inner loop (one Gauss-Newton
linearization per cycle cannot extract the recoverable information).
An explicit sigma-matched displacement clamp
(`alpha = min(1, c*sigma_t/2 / RMS(x0y - x0hat))`) was tried on top and
removed: it never engages, because the anchor penalty already holds the
displacement well inside the trust radius (`RMS/sigma_t ~ 0.045` at every
tuned optimum, so `alpha = 1` throughout, including on nonconvex phase
retrieval). The penalty is the damping. A pure-data
1-step loop without the penalty (`beta=0`) overfits cumulatively
(down_sampling misfit 0.009 << the 0.05 noise floor) even though each single
displacement respects the bound — keep the penalty on for Gaussian data.

```bash
python main.py problem=gaussian_blur algorithm=diffops exp_name=demo device=cuda
# swap the inner solver / add a classical regularizer on top of the prior:
python main.py problem=inpainting algorithm=diffops device=cuda \
  algorithm.method.inner._target_=algo.fista.FISTA \
  algorithm.method.inner.regularizer._target_=functionals.TV \
  algorithm.method.inner.lam=5.0
```

## Layout

```
main.py                 hydra entry point        configs/config.yaml
models/                 diffusion-prior architectures + load_pretrain
operators/              forward ops (DAPS++ port, [0,1] range) + noise models
functionals/            data_fidelity.py (GaussianLS/PoissonNLL), regularizers.py
algo/                   base.py + one file per design (variants are settings)
utils/                  linops, wavelet, diffusion sampler + scheduler, helpers
configs/problem/        operator + noise + fidelity + data per task
configs/pretrain/       diffusion prior arch + ckpt + sampler preset
configs/algorithm/      solver + hyperparameters + regularizer choice
scripts/                test_adjoints.py, test_diffusion.py, run_all.sh
exps/                   results
```

Adding a solver: subclass `algo.base.Solver`, implement `solve(y)`, declare
compat flags and its `design = (group, method, A, B)` slot, add
`configs/algorithm/<name>.yaml`; if it is a variant of an existing design,
add a setting to that file instead of a new one. Adding an operator:
subclass `Operator`/`LinearOperator` with `@register_operator`, add a problem
config. A future diffusion sampler is just another `Solver` whose
`solve` uses a prior network.

## References

The benchmark structure and the pretrained domain priors follow
InverseBench; the diffusion-prior deconvolution direction builds on our
fluorescence-microscopy work:

```bibtex
@inproceedings{zheng2025inversebench,
  title     = {InverseBench: Benchmarking Plug-and-Play Diffusion Priors for Inverse Problems in Physical Sciences},
  author    = {Zheng, Hongkai and Chu, Wenda and Zhang, Bingliang and Wu, Zihui and Wang, Austin and Feng, Berthy and Zou, Caifeng and others},
  booktitle = {International Conference on Learning Representations},
  volume    = {2025},
  pages     = {90912--90940},
  year      = {2025}
}

@article{chen2026improving,
  title   = {Improving Richardson--Lucy Deconvolution with Diffusion Priors for Fluorescence Microscopy},
  author  = {Chen, Hao and Howard, Scott S.},
  journal = {arXiv preprint arXiv:2606.25924},
  year    = {2026}
}
```
