#!/usr/bin/env bash
# exp061_smolvla_sim_24d_delta_vis_attnres_h1:
# SmolVLA 24-D pos_vel_load_curr + DELTA actions + Cross-Layer Visual AttnRes (h=1, VLM taps [3, 7, 11, 15]).
# Clean 1-variable test of Anton's Visual AttnRes hypothesis vs exp039 (single-layer cross-attention):
# each action-expert cross-attention layer softly mixes visual K/V across VLM depths (zero-init identity).
# Saves BOTH matched-sample (50k, 200k, 640k) and matched-time (15m, 30m) checkpoints + live val_dir_cos.
# Target host: abakus RTX 4090 (24 GB) — ~10.35 step/s eager (~662 smp/s, 3.5 GB VRAM), capped at 30 min.
set -Eeuo pipefail

export RUN_TAG="exp061_smolvla_sim_24d_delta_vis_attnres_h1"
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
  --history-size 1 \
  --use-visual-attn-res \
  --no-compile \
  --max-steps 20000 \
  --max-train-seconds 1815 \
  --val-every 2000 \
  --save-samples 50000,200000,640000 \
  --save-minutes 15,30 \
  --seed 42 \
  "$@"
