#!/usr/bin/env bash
# exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv:
# SmolVLA logarithmic 5s multi-scale history (-150,-75,-30,-10,0) + per-frame pose & time
# + zero-init Temporal AttnRes + Cross-Layer Visual AttnRes + WinnerStack + low noise (0.5 deg / 5%, no Plucker)
# on converted real-robot transitions (outputs/datasets/so101_stack_cubes_real2sim, 0:44 train / 44:52 val),
# trained to true val_dir_cos convergence (min_delta=0.005, patience=5, no premature 16-18m cutoff).
# Target host: abakus RTX 4090 (24 GB) — reuses existing real2sim SigLIP disk cache.
set -Eeuo pipefail

export RUN_TAG="exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv"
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
  --select-metric val_dir_cos \
  --val-every 1500 \
  --min-steps 8000 \
  --min-delta 0.005 \
  --patience 5 \
  --max-steps 40000 \
  --save-samples 200000,640000 \
  --save-minutes 15,30 \
  --seed 42 \
  "$@"
