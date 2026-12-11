#!/usr/bin/env bash
# exp075_smolvla_sim250_multiscale_pose_plucker_vlm_lora:
# Tests adding lightweight Upper-VLM LoRA (L8..15, r=8, alpha=16) on top of exp074
# (250 sim demos + logarithmic 5 s multi-scale history + per-frame pose + 3D FK Plucker rays + Temporal AttnRes)
# so upper VLM layers can adapt to fuse & triangulate across pose-tagged wrist views.
# Target host: abakus RTX 4090 (24 GB) — 18 min, reuses exp071's sim250 SigLIP disk cache!
set -Eeuo pipefail

export RUN_TAG="exp075_smolvla_sim250_multiscale_pose_plucker_vlm_lora"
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
  --history-offsets=-150,-75,-30,-10,0 \
  --use-history-pose-cond \
  --use-plucker-rays \
  --use-temporal-attn-res \
  --history-dropout-prob 0.35 \
  --vlm-lora-start-layer 8 \
  --vlm-lora-rank 8 \
  --vlm-lora-alpha 16.0 \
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
