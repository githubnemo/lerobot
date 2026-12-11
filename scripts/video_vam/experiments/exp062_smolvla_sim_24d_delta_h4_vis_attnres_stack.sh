#!/usr/bin/env bash
# exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack:
# Combined SmolVLA architecture stack:
#   1. 24-D pos_vel_load_curr + DELTA actions
#   2. Multi-Frame Temporal Memory (h=4, stride=25 = 2.5 s wrist-cam history)
#   3. Cross-Layer Visual AttnRes (VLM taps [3, 7, 11, 15], zero-init identity)
#   4. Verified exp056 winner upgrades: --use-telemetry-adarms-bypass + --use-adarms-zero --adarms-bottleneck-dim 128
# Saves BOTH matched-sample (50k, 200k, 640k) and matched-time (15m, 30m) checkpoints + live val_dir_cos.
# Target host: abakus RTX 4090 (24 GB) — ~9.7 step/s eager (~620 smp/s, 5.6 GB VRAM), capped at 30 min.
set -Eeuo pipefail

export RUN_TAG="exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack"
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
  --use-visual-attn-res \
  --use-telemetry-adarms-bypass \
  --use-adarms-zero --adarms-bottleneck-dim 128 \
  --no-compile \
  --max-steps 20000 \
  --max-train-seconds 1815 \
  --val-every 2000 \
  --save-samples 50000,200000,640000 \
  --save-minutes 15,30 \
  --seed 42 \
  "$@"
