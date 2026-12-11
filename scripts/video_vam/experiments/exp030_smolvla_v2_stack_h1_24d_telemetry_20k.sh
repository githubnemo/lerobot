#!/usr/bin/env bash
# exp030 (Ultra-fast v2 Triton SmolVLA base, h=1, 24-D sensible proprioception: pos+vel+load+current):
# Uses SmolVLA v2 custom Triton kernels (25.7 opt steps/s @ BS 64 on RTX 4090, 0 Dynamo graph breaks:
# split no_grad() VLM + custom Triton FlashAttention-2 + fused QK-RoPE + fused Add+RMSNorm).
# Trains on 24-D `pos_vel_load_curr` (excludes drifting temperature, voltage, moving, status) for 20k steps
# (~13 min training + ~8 min streaming SigLIP), saving checkpoints at 2.5k, 5k, 10k, 15k, 20k + best val_first5.
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp030_smolvla_v2_stack_h1_24d_telemetry_20k"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp030_smolvla_v2_stack_h1_24d_20k}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_FAST_SPLIT_PREFIX=1
export LEROBOT_TRITON_SWIGLU=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --state-feature-groups pos_vel_load_curr \
  --max-steps 20000 \
  "$@"
