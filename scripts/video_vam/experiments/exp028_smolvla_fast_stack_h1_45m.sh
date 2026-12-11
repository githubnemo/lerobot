#!/usr/bin/env bash
# exp028 (Ultra-fast 45-min SmolVLA base, h=1, abakus RTX 4090):
# Custom train_smolvla_fast.py (15x faster than lerobot-train): pre-encoded frozen SigLIP across
# 6 GPU-augmented passes (1 clean + 5 ColorJitter/RandomAffine), Flash SDPA, BF16, CUDA graphs
# (reduce-overhead), fused CUDA AdamW, +/-5 deg cal-aug, 25% state dropout, 4x critical / 0.1x idle.
# Runs ~35k-40k steps at BS=64 (~2.4M samples) in 45 min with live held-out val best-checkpointing.
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp028_smolvla_fast_stack_h1_45m"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp028_smolvla_fast_stack_h1_45m}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --max-train-seconds 2700 \
  "$@"
