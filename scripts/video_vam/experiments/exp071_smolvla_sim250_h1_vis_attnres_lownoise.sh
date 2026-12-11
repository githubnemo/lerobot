#!/usr/bin/env bash
# exp071_smolvla_sim250_h1_vis_attnres_lownoise:
# Step-1 Data-Scarcity Sanity Check: exact exp067 recipe (SmolVLA h=1 + Cross-Layer Visual AttnRes
# + WinnerStack + low proprioception noise 0.5 deg / 5% dropout + critical-weight 6.0), trained on
# 250 diverse wrist-only MuJoCo stacking demos (outputs/datasets/so101_stack_cubes_sim_ik, 0:250 train / 250:280 val).
# Directly tests whether 44 demos vs 250 demos breaks the 4% stacking ceiling for single-frame wrist-only SmolVLA.
# Target host: abakus RTX 4090 (24 GB) — 18 min (~640k samples, BS=64, eager ~9 step/s).
set -Eeuo pipefail

export RUN_TAG="exp071_smolvla_sim250_h1_vis_attnres_lownoise"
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
  --dataset-repo-id local/so101_stack_cubes_sim_ik \
  --dataset-root outputs/datasets/so101_stack_cubes_sim_ik \
  --train-episodes 0:250 \
  --val-episodes 250:280 \
  --state-feature-groups pos_vel_load_curr \
  --delta-actions \
  --no-cal-aug-shift-actions \
  --state-offset-aug-deg 0.5 \
  --state-dropout-prob 0.05 \
  --critical-weight 6.0 \
  --aug-passes 2 \
  --history-size 1 \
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
