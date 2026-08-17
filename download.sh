#!/bin/bash
# Download the KernelWizard checkpoint needed by the nonlinear_blur operator
# (the DAPS++ copy pointed at retired /scratch365 storage) and the
# RectifiedFlow CelebA-HQ checkpoint for the celebahq256_rf flow prior.
set -e
cd "$(dirname "$0")"
mkdir -p operators/bkse/experiments/pretrained
gdown https://drive.google.com/uc?id=1vRoDpIsrTRYZKsOMPNbPcMtFDpCT6Foy \
      -O operators/bkse/experiments/pretrained/GOPRO_wVAE.pth
mkdir -p checkpoints
gdown https://drive.google.com/uc?id=1ryhuJGz75S35GEdWDLiq4XFrsbwPdHnF \
      -O checkpoints/rf_celebahq_checkpoint_10.pth
python scripts/convert_rf_ckpt.py   # bakes EMA weights into checkpoints/celebahq256_rf.pt
