#!/usr/bin/env bash
# exp037 (Upgraded SmolVLA 24-D absolute + EMA, 20k steps — gated by live exp030 diagnostics):
# Directly targets the pathologies measured by diagnose_smolvla_health.py on exp030:
#   - 8.6-13.2% black-padding attention sink + 20% constant-text sink -> --use-gated-attention
#   - Blurry frozen even-layer VLM K/V (23-35% RGB vs 58-75% odd)     -> --vlm-lora-start-layer 8 (r=8, alpha=16, 0.25x LR)
#   - Deep-layer visual smoothing                                     -> --use-value-residuals (70 params)
#   - Layer-0 one-shot flow-time injection for 3-step Euler           -> --use-adarms-zero (128-dim)
#   - High-variance raw AdamW flow weights                            -> --use-ema (power-law EMA)
#   - Frame-consistent +/-5 deg cal-aug (--cal-aug-shift-actions, default True)
# Reuses abakus 16 GB SigLIP disk cache (~3s startup!).
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp037_smolvla_v2_stack_24d_upgraded_ema_20k"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp037_smolvla_v2_stack_24d_upgraded_ema_20k}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_FAST_SPLIT_PREFIX=1
export LEROBOT_TRITON_SWIGLU=0
export LEROBOT_SMOLVLA_CUDA_GRAPH=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --state-feature-groups pos_vel_load_curr \
  --use-gated-attention \
  --use-value-residuals \
  --use-adarms-zero \
  --adarms-bottleneck-dim 128 \
  --vlm-lora-start-layer 8 \
  --vlm-lora-rank 8 \
  --vlm-lora-alpha 16.0 \
  --vlm-lora-lr-scale 0.25 \
  --use-ema \
  --max-steps 20000 \
  "$@"
