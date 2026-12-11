#!/usr/bin/env bash
# exp056_smolvla_sim_24d_delta_winner_stack_20k: Phase 3B Winner Stack combining ONLY empirically verified winners:
#   1. --delta-actions (exp039: +40 pp Lift -> 70% Lift / 65% Grasp)
#   2. --use-telemetry-adarms-bypass (exp047: ONLY zero-shot stacker 5% Stack + 35%/35% @10k)
#   3. --use-adarms-zero --adarms-bottleneck-dim 128 (exp051: +25 pp Grasp / +20 pp Lift @10k)
#   Excludes every upgrade that hurt closed-loop (EMA 0.999, Block AttnRes, 2D bias, Gated Attn, Muon).
# Target host: abakus RTX 4090 (24 GB) — ~15 min wall-clock.
set -Eeuo pipefail

export RUN_TAG="exp056_smolvla_sim_24d_delta_winner_stack_20k"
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
  --use-telemetry-adarms-bypass \
  --use-adarms-zero --adarms-bottleneck-dim 128 \
  --max-steps 20000 \
  "$@"
