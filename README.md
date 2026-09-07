# DiffOps

**Diffusion priors with classical optimization for imaging inverse problems.**

DiffOps combines pretrained diffusion models with interchangeable optimization
steps for measurement consistency. Run the same solvers as classical baselines
or inside the diffusion loop, using shared operators, datasets, and evaluation.

[Installation](#installation) · [Quickstart](#quickstart) ·
[Benchmarks](#benchmarks) · [Configuration](#configuration)

![Ground truth and DiffOps reconstructions for Gaussian deblurring, microscopy, MRI, and inverse scattering](docs/assets/overview.png)

*Examples from four domains. Top: ground truth. Bottom: DiffOps. Each example
is selected closest to its run's median PSNR.*

## Overview

At each noise level, DiffOps denoises the current state, refines the estimate
with a classical solver, and re-noises it for the next level. The inner solver
can use the structure of the forward problem: an FFT solve for convolution,
conjugate gradients for linear operators, Richardson–Lucy for Poisson data,
or gradient, proximal, and ensemble methods for other tasks.

- **Interchangeable solvers:** Wiener, CG, GD, L-BFGS, LM, Newton-CG,
  PGD, FISTA, Douglas–Rachford, ADMM, PDHG, RL, IRLS, EKI, MALA, and SMC.
- **Imaging and science tasks:** restoration, microscopy, MRI, inverse
  scattering, fluid dynamics, seismic inversion, and black-hole imaging.
- **Reproducible experiments:** Hydra configs, measurements seeded per image,
  saved reconstructions, automatic resume, and task-specific metrics.

## Installation

```bash
git clone https://github.com/haochen27/Diffusion-Optimization.git
cd Diffusion-Optimization
python -m pip install -r requirements.txt
```

Use a PyTorch installation appropriate for your CPU or CUDA environment.
On the project's cluster, `module load pytorch/2.9.1` provides the runtime.
Science datasets stored in LMDB additionally require `python -m pip install lmdb`.

Datasets and pretrained weights are not bundled. Before running:

1. Set `problem.data.root` to your dataset directory. The image loader accepts
   RGB PNGs with integer filenames such as `49000.png` and resizes them to
   256 × 256. Science dataset formats are defined in [datasets.py](datasets.py).
2. Set `ckpt` in the appropriate [pretrain config](configs/pretrain/) to the
   matching model checkpoint. The science data and domain priors are available
   through [InverseBench](https://github.com/devzhk/InverseBench).
3. For measured-PSF microscopy or black-hole imaging, supply the kernel or
   observation setup required by the [problem config](configs/problem/).

## Quickstart

Run a classical baseline without a diffusion checkpoint:

```bash
python main.py problem=gaussian_blur algorithm=fista \
  problem.data.root=/path/to/pngs problem.data.num_images=1 \
  exp_name=fista_demo
```

After configuring the FFHQ checkpoint, run DiffOps with an FFT data step:

```bash
python main.py problem=gaussian_blur algorithm=diffops \
  problem.data.root=/path/to/pngs problem.data.num_images=1 \
  algorithm.method.inner._target_=algo.wiener.Wiener \
  algorithm.method.beta=2 device=cuda exp_name=diffops_demo
```

Results are saved under `exps/<problem>/<algorithm>/<exp_name>/`:
`config.yaml`, `log.txt`, reconstructions in `result_<id>.pt`, previews in
`compare_<id>.png`, and per-image/aggregate scores in `metrics.json`.
Existing results are reused; choose a new `exp_name` when changing settings.

## Benchmarks

Selected DiffOps results with 50 outer annealing levels and task-specific
inner solvers. PSNR and SSIM are averages over the full evaluation set;
results across different tasks use their respective evaluators.

| Task | Inner solver | Images | PSNR ↑ | SSIM ↑ |
|---|---|---:|---:|---:|
| FFHQ Gaussian deblurring | FFT | 100 | 28.12 | 0.781 |
| Microscopy, confocal PSF, 100 photons | RL × 1 | 100 | 26.24 | 0.843 |
| Knee MRI, 4×, simulated k-space | CG × 20 | 96 | 32.86 | 0.819 |
| Inverse scattering, 360 receivers | CG × 20 | 100 | 35.81 | 0.989 |

Use the [benchmark presets](configs/benchmark/) to run these configurations:

```bash
python main.py +benchmark=gaussian_blur \
  problem.data.root=/path/to/ffhq device=cuda
```

[Benchmark setup and commands](docs/BENCHMARKS.md) cover the four tasks,
required assets, and evaluation conventions. [Result records](docs/results.json)
provide the sample IDs and metrics behind this table and the figure.

For a comparison of classical solvers on your images:

```bash
python main.py --multirun problem=gaussian_blur algorithm=cg,fista,wiener \
  problem.data.root=/path/to/pngs problem.data.num_images=100 \
  device=cuda exp_name=classical_benchmark
```

## Configuration

[configs/problem/](configs/problem/) defines operators, noise, data, and metrics;
[configs/algorithm/](configs/algorithm/) defines solvers;
[configs/pretrain/](configs/pretrain/) defines diffusion models and checkpoints.

| Override | Purpose |
|---|---|
| `algorithm.method.inner._target_` | Choose the DiffOps data-consistency solver |
| `algorithm.method.inner.num_iters` | Set its iteration budget |
| `algorithm.method.annealing.num_steps` | Set the number of outer noise levels |
| `algorithm.method.beta` | Set the denoised-anchor coupling |
| `algorithm.method.pretrain` | Select a domain pretrain config by name |
| `seed` / `run_seed` | Control measurements / solver randomness |
| `exp_name` / `exp_root` | Name the run / choose the output directory |

Inspect a configuration before running:

```bash
python main.py +benchmark=inv_scatter --cfg job --resolve
```

The prior must match the operator's resolution and channel count. Solver
compatibility is checked automatically; unsupported pairs log a `SKIP` reason.
MRI defaults to stored scanner k-space; the `mri_simulated` benchmark explicitly
uses simulated measurements and requires `batch_size=1`.

## Code structure

```text
main.py           Experiment runner
algo/             Classical solvers and the DiffOps loop
operators/        Forward operators and noise models
functionals/      Data fidelities and regularizers
models/           Diffusion architectures and checkpoint loading
configs/          Problem, solver, pretrain, and benchmark configurations
datasets.py       Dataset readers
eval.py           Image, field, and MRI metrics
utils/            Schedules, diffusion integration, and numerical utilities
```

To add a solver, subclass `algo.base.Solver`, implement
`solve(y, x_init=None)`, declare its compatibility requirements, and add an
algorithm config. Variants of an existing solver belong in its settings.
