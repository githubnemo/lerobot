#!/usr/bin/env bash
# exp048b_smolvla_sim_24d_ema_fp32_20k: Controlled sim ablation vs exp038 (24-D abs, --no-cal-aug-shift-actions, 20k).
# Supersedes exp048 (which uncovered a critical BF16 PowerLawEMA lerp underflow bug that froze all 474 lm_expert
# bfloat16 tensors around step ~500 while fp32 state/action projections kept updating -> 0% grasp!).
# Now uses fixed FP32-shadow PowerLawEMA in src/lerobot/policies/vam/robustness.py.
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp048b_smolvla_sim_24d_ema_fp32_20k"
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
  --state-feature-groups pos_vel_load_curr \
  --no-cal-aug-shift-actions \
  --use-ema \
  --max-steps 20000 \
  "$@"
