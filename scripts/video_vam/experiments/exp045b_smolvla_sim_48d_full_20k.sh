#!/usr/bin/env bash
# exp045b_smolvla_sim_48d_full_20k: Controlled sim ablation vs exp038 (24-D abs, --no-cal-aug-shift-actions, 20k) on outputs/datasets/so101_stack_cubes_real2sim.
# Supersedes exp045 (failed because max_state_dim=32 < 48 before zero-init state_proj expansion in train_smolvla_fast.py).
# Reuses abakus 16 GB sim SigLIP disk cache (~9s startup, ~14m training).
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp045b_smolvla_sim_48d_full_20k"
export GPU_LOCK="${GPU_LOCK:-0}"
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
  --state-feature-groups all \
  --no-cal-aug-shift-actions \
  --max-steps 20000 \
  "$@"
