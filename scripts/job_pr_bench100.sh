#!/bin/bash
# DiffOps phase-retrieval 100-image benchmark (SGE job, gpu queue).
#
# Same protocol as the DAPS/DAPS++ tables extracted in ref/PR-BENCHMARK.md:
# FFHQ test images 49000-49099 (= their ids 0-99), per-image seeded
# measurements, 5 inner-solver configs for algorithm=diffops. Batched
# solving (batch_size=10) except the sampler inner (per-sample acceptance
# not yet batch-safe -> batch_size=1).
#
# Submit:            qsub scripts/job_pr_bench100.sh
# One config only:   qsub -v ONLY=lm100 scripts/job_pr_bench100.sh
#   (ONLY in {lm50, gd50, dr50, lm100, hmc})
#
# Idempotent: main.py resumes per image (existing result_<id>.pt are reused),
# so requeueing or running after a partial interactive run is safe and the
# already-finished lm50 images are skipped for free.

#$ -M hchen27@nd.edu
#$ -m abe
#$ -pe smp 8
#$ -q gpu
#$ -l gpu_card=1
#$ -N diffops_pr100
#$ -j y
#$ -cwd

set -e
cd /groups/showard/hchen27/DiffOps
module load pytorch/2.9.1 2>/dev/null || true
# complex CUDA kernels (phase retrieval data_proj) JIT via NVRTC; the module's
# libs must shadow the user-local pip nvidia package (see CLAUDE.md)
export LD_LIBRARY_PATH=/software/p/pytorch/2.9.1/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export HYDRA_FULL_ERROR=1

P="problem=phase_retrieval problem.data.num_images=100 device=cuda algorithm=diffops"
run() {  # run <name> unless ONLY is set to something else
  local name=$1; shift
  if [ -n "${ONLY:-}" ] && [ "$ONLY" != "$name" ]; then return 0; fi
  echo "===== [$name] $(date) ====="
  python main.py $P exp_name=bench100_$name "$@"
}

run lm50  batch_size=10 algorithm.method.inner._target_=algo.lm.LM \
          algorithm.method.inner.num_iters=20 algorithm.method.trust_c=1.0
run gd50  batch_size=10
run dr50  batch_size=10 algorithm.method.inner._target_=algo.dr.DouglasRachford \
          algorithm.method.inner.num_iters=20
run lm100 batch_size=10 algorithm.method.inner._target_=algo.lm.LM \
          algorithm.method.inner.num_iters=20 algorithm.method.annealing.num_steps=100
run hmc   batch_size=1 algorithm.method.inner._target_=algo.sampling.MALA \
          algorithm.method.inner.num_iters=50 +algorithm.method.inner.num_leapfrog=3 \
          +algorithm.method.inner.target_accept=0.65 \
          +algorithm.method.inner.num_burnin=0 +algorithm.method.inner.thin=1

echo "ALL_BENCH_DONE $(date)"
