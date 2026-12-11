#!/usr/bin/env bash
# exp034 (Controlled A/B vs exp030: Ultra-fast v2 Triton SmolVLA base, h=1, 24-D pos_vel_load_curr, --delta-actions):
# Identical to exp030 (20k steps, BS 64, 24-D pos_vel_load_curr, 6x GPU-aug SigLIP, 4x/0.1x crit weight, +/-5 deg cal-aug)
# EXCEPT arm joints 0..4 are predicted as deltas relative to current state (gripper dim 5 remains absolute 0..100).
# Direct apples-to-apples test of delta actions vs absolute actions on the fast SmolVLA baseline that stacked a cube.
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp034_smolvla_v2_stack_h1_24d_delta_20k"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp034_smolvla_v2_stack_h1_24d_delta_20k}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_FAST_SPLIT_PREFIX=1
export LEROBOT_TRITON_SWIGLU=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --state-feature-groups pos_vel_load_curr \
  --delta-actions \
  --max-steps 20000 \
  "$@"
