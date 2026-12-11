#!/usr/bin/env bash
# exp039 (Sim-Trained SmolVLA 24-D pos_vel_load_curr, --delta-actions RELATIVE, 20k steps):
# Exact exp036 recipe trained on outputs/datasets/so101_stack_cubes_real2sim (train 0:44 / val 44:52)
# for controlled Sim-Trained Absolute (exp038) vs Delta (exp039) 20-trial closed-loop A/B comparison.
# Reuses exp038's SigLIP disk cache (~9s startup!).
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp039_smolvla_sim_stack_24d_delta_20k"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_FAST_SPLIT_PREFIX=1
export LEROBOT_TRITON_SWIGLU=0
export LEROBOT_SMOLVLA_CUDA_GRAPH=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --state-feature-groups pos_vel_load_curr \
  --delta-actions \
  --max-steps 20000 \
  "$@"
