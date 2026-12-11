#!/usr/bin/env bash
# exp029 (Ultra-fast 45-min SmolVLA base, h=1, abakus RTX 4090 — streaming SigLIP RAM fix):
# Fixes exp028's RAM OOM (status 137) by streaming MP4 decode -> SigLIP encode per MP4 (<1 GB raw RAM,
# 16.9 GB total for 6x GPU-aug passes). Saves intermediate checkpoints at steps 2.5k, 5k, 10k, 20k, 30k
# plus best val_first5 checkpoint to checkpoints/last/pretrained_model for live evaluation on sahni.
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp029_smolvla_fast_stack_h1_45m"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp029_smolvla_fast_stack_h1_45m}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --max-train-seconds 2700 \
  "$@"
