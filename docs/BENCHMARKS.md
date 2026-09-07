# Running the selected benchmarks

These four presets reproduce the configurations used for the selected results
in the [README](../README.md). Each uses 50 outer levels and one RK4 interval
for ODE denoising. Set up the datasets and checkpoints before running.

## Data and checkpoints

| Benchmark | Dataset | Pretrain config | Additional asset |
|---|---|---|---|
| `gaussian_blur` | FFHQ PNGs, IDs 49000–49099 | `ffhq256.yaml` | — |
| `microscopy_confocal` | Microscopy 16-bit PNGs, matched subset in the preset | `microscopy.yaml` | Confocal NA 1.4, 525 nm PSF `.npy` |
| `mri_simulated` | Knee test LMDB, slices 0–95 | `mri_knee.yaml` | Coil maps contained in the dataset |
| `inv_scatter` | Inverse-scattering test LMDB, fields 0–99 | `inv_scatter.yaml` | — |

Edit `ckpt` in the selected file under [configs/pretrain/](../configs/pretrain/)
to point to your checkpoint. `algorithm.method.pretrain` selects this file by
name; it is not a Hydra checkpoint-path override. Science datasets and model
weights can be obtained from [InverseBench](https://github.com/devzhk/InverseBench).
Install `lmdb` for the MRI and scattering datasets.

For microscopy, preserve the dataset's sorted PNG order: its `id_list` indexes
that order, rather than selecting filename stems. The preset records the
100-image subset used for the reported result. Provide the same confocal PSF
to reproduce that condition; choosing another kernel defines a different run.

## Commands

```bash
# FFHQ Gaussian deblurring: exact FFT data step, beta=2, batch_size=10.
python main.py +benchmark=gaussian_blur \
  problem.data.root=/path/to/ffhq device=cuda

# Microscopy: 100-photon Poisson noise, RL x1, alpha_c=0.1.
python main.py +benchmark=microscopy_confocal \
  problem.data.root=/path/to/microscopy \
  problem.operator.kernel_path=/path/to/confocal_NA1.4_525nm.npy device=cuda

# Knee MRI: 4x simulated k-space, CG x20, beta=0, sigma_min=0.01.
python main.py +benchmark=mri_simulated \
  problem.data.root=/path/to/knee_test_lmdb device=cuda

# Inverse scattering: 360 receivers, CG x20, beta=1, sigma_min=0.01.
python main.py +benchmark=inv_scatter \
  problem.data.root=/path/to/inv-scatter-test device=cuda
```

Each preset supplies a distinct `exp_name`. Results are written under
`exps/<problem.name>/diffops/<exp_name>/`. Use a new experiment name for a new
configuration; otherwise saved `result_<id>.pt` files are reused. Keep the
preset's batch size when comparing stochastic reconstructions, since batching
changes how the solver consumes random draws. Synthetic measurements remain
seeded per image.

Append `--cfg job --resolve` to inspect the composed configuration without
inference. To evaluate existing reconstructions again, rerun with the same
output directory and `inference=false`.

## Evaluation

The [result records](results.json) contain the full evaluation IDs, aggregate
PSNR/SSIM, and representative figure IDs. These are completed runs, not a new
benchmark execution performed when generating the README.

- FFHQ uses 256 × 256 RGB images in `[0,1]`. The configured Gaussian sigma
  `0.05` becomes `0.025` in that space through the operator's noise scale.
- Microscopy uses the signed Poisson model and evaluates images after mapping
  `[-1,1]` to `[0,1]`.
- MRI scores magnitude images with `MRIEvaluator`. This preset simulates
  measurements from the target and coil maps; it is a different condition
  from the default `diffops_mri` preset on stored scanner k-space.
- Scattering uses `7.07e-5` noise per real component, evaluator shift and scale
  `0.5`, and SSIM. The table uses the corrected evaluator convention.

See [eval.py](../eval.py) for the evaluator implementations. Per-task scores
should be compared within the same dataset, measurements, and normalization.
