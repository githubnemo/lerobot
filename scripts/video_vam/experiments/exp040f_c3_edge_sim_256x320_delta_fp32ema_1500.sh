#!/usr/bin/env bash
# exp040f (Cosmos 3 Edge L20, 256x320, h=1, 24-D pos_vel_load_curr, DELTA actions, FIXED FP32-shadow EMA):
# Supersedes exp040e (which used buggy BF16 PowerLawEMA that froze BF16 SmolExpert weights early!).
# Reuses abakus 3.5 GB 256x320 WanVAE disk cache (~0.96s reload, ~4 min total!).
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_TRITON_SWIGLU=0

PY="${PYTHON_BIN:-.venv/bin/python}"
OUT_DIR="outputs/train/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500"

echo "=== [exp040f] 1-Stage Cosmos 3 Edge (256x320, h=1, 24-D, DELTA, K=4 FM, FIXED FP32 EMA, 1500 steps) ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --backbone-prompt "Stack the cubes on top of each other" \
  --online-backbone cosmos3_edge \
  --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
  --backbone-layer 20 \
  --image-height 256 \
  --image-width 320 \
  --state-feature-groups pos_vel_load_curr \
  --delta-actions \
  --history-size 1 \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --no-spatial-crop \
  --precache-vae-latents \
  --vae-aug-passes 6 \
  --train-backbone-lora \
  --backbone-lora-pathway gen_only \
  --backbone-lora-rank 16 \
  --backbone-lora-alpha 32 \
  --no-backbone-grad-checkpointing \
  --compile-dit \
  --compile-loss \
  --compile-mode default \
  --triton-kernels \
  --num-flow-timesteps 4 \
  --use-ema \
  --num-steps 5 \
  --val-flow-num-t 4 \
  --backbone-lora-lr 2e-5 \
  --lr 1.5e-4 \
  --weight-decay 0.05 \
  --batch-size 32 \
  --grad-accum-steps 1 \
  --warmup-steps 150 \
  --val-every 300 \
  --patience 999 \
  --min-steps 300 \
  --max-steps 1500 \
  --max-train-seconds 600 \
  --select-metric val_first5 \
  --seed 42 \
  --overwrite \
  --output-dir "$OUT_DIR"
