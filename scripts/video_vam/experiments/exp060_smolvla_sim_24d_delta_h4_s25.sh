#!/usr/bin/env bash
# exp060_smolvla_sim_24d_delta_h4_s25:
# SmolVLA 24-D pos_vel_load_curr + DELTA actions + Multi-Frame Temporal Memory (h=4, stride=25 = 2.5 s @ 30 Hz).
# Clean 1-variable test vs exp039 (h=1: 85% Grasp / 80% Lift / 0% Stack on symmetric SO101StackCubesEnv):
# tests whether 2.5 s of wrist-camera history solves occlusion of Cube B during grasp-carry-stack.
# Saves BOTH matched-sample (50k, 200k, 640k) and matched-time (15m, 30m) checkpoints + live val_dir_cos.
# Target host: abakus RTX 4090 (24 GB) — ~10.3 step/s eager (~659 smp/s, 4.7 GB VRAM), capped at 30 min.
set -Eeuo pipefail

export RUN_TAG="exp060_smolvla_sim_24d_delta_h4_s25"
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
  --delta-actions \
  --no-cal-aug-shift-actions \
  --history-size 4 \
  --history-stride 25 \
  --no-compile \
  --max-steps 20000 \
  --max-train-seconds 1815 \
  --val-every 2000 \
  --save-samples 50000,200000,640000 \
  --save-minutes 15,30 \
  --seed 42 \
  "$@"
