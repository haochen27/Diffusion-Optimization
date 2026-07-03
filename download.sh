#!/bin/bash
# Download the KernelWizard checkpoint needed by the nonlinear_blur operator.
# (The DAPS++ copy pointed at retired /scratch365 storage.)
set -e
cd "$(dirname "$0")"
mkdir -p operators/bkse/experiments/pretrained
gdown https://drive.google.com/uc?id=1vRoDpIsrTRYZKsOMPNbPcMtFDpCT6Foy \
      -O operators/bkse/experiments/pretrained/GOPRO_wVAE.pth
