#!/usr/bin/env bash
# exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack:
# Combines our two strongest h=1 SmolVLA winners WITHOUT h=4's causal-confusion Lift drop:
#   1. 24-D pos_vel_load_curr + DELTA actions
#   2. Cross-Layer Visual AttnRes (exp061: 100% Grasp / 85% Lift @ 640k samples!)
#   3. exp056 Winner Stack (--use-telemetry-adarms-bypass + --use-adarms-zero --adarms-bottleneck-dim 128)
# Saves matched-sample (50k, 200k, 640k) and matched-time (15m, 20m) checkpoints + live val_dir_cos.
# Target host: abakus RTX 4090 (24 GB) — ~9.5 step/s eager (~608 smp/s, 3.6 GB VRAM), capped at 20 min.
set -Eeuo pipefail

export RUN_TAG="exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack"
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
  --use-telemetry-adarms-bypass \
  --use-adarms-zero --adarms-bottleneck-dim 128 \
  --no-compile \
  --max-steps 14000 \
  --max-train-seconds 1215 \
  --val-every 2000 \
  --save-samples 50000,200000,640000 \
  --save-minutes 15,20 \
  --seed 42 \
  "$@"
