#!/usr/bin/env bash
# exp072_smolvla_real44_multiscale_pose_temporal_attnres:
# Clean 1-variable upgrade over exp067 on the 44 real2sim demos (0:44 train / 44:52 val):
# Adds Anton's logarithmic 5.0 s multi-scale history (-150,-75,-30,-10,0 = -5s,-2.5s,-1s,-0.33s,0s @ 30 Hz)
# + per-frame pose & relative-time conditioning (--use-history-pose-cond)
# + zero-init Temporal AttnRes (--use-temporal-attn-res) + 35% history dropout (--history-dropout-prob 0.35).
# Target host: abakus RTX 4090 (24 GB) — 18 min, reuses existing 14 GB real2sim SigLIP cache!
set -Eeuo pipefail

export RUN_TAG="exp072_smolvla_real44_multiscale_pose_temporal_attnres"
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
  --state-offset-aug-deg 0.5 \
  --state-dropout-prob 0.05 \
  --critical-weight 6.0 \
  --history-offsets=-150,-75,-30,-10,0 \
  --use-history-pose-cond \
  --use-temporal-attn-res \
  --history-dropout-prob 0.35 \
  --use-visual-attn-res \
  --use-telemetry-adarms-bypass \
  --use-adarms-zero --adarms-bottleneck-dim 128 \
  --no-compile \
  --max-steps 12000 \
  --max-train-seconds 1100 \
  --val-every 2000 \
  --save-samples 200000,640000 \
  --save-minutes 15,18 \
  --seed 42 \
  "$@"
