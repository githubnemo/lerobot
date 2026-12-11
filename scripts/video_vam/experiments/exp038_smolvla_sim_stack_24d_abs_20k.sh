#!/usr/bin/env bash
# exp038 (Sim-Trained SmolVLA 24-D pos_vel_load_curr, ABSOLUTE actions, 20k steps):
# Exact exp030 recipe trained on the 52-episode real-to-sim converted MuJoCo dataset
# (outputs/datasets/so101_stack_cubes_real2sim, train 0:44 / val 44:52) for direct
# closed-loop 20-trial grasp & stack benchmarking in SO101StackCubes-v0.
# Uses --no-cal-aug-shift-actions (state-only +/-5 deg cal noise) matching exp030's high V-SNR.
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp038_smolvla_sim_stack_24d_abs_20k"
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
  --max-steps 20000 \
  "$@"
