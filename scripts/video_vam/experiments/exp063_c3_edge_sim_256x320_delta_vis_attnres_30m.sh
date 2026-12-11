#!/usr/bin/env bash
# exp063_c3_edge_sim_256x320_delta_vis_attnres_30m:
# Cosmos 3 Edge (256x320, h=1, 24-D pos_vel_load_curr, DELTA actions, FIXED FP32 PowerLawEMA)
# + Cross-Layer Visual AttnRes across DiT layers [10, 15, 20] (zero-init anchored at L20).
# Scales exp040f (which hit 45% Grasp / 30% Lift in only 3.9 min / 38k samples!) up to a full
# 30-min matched-time & matched-sample (50k, 200k) comparison vs SmolVLA & EVO-1.
# Reuses existing 3.5 GB 256x320 WanVAE disk cache (~2.2s reload, ~5.2 step/s = ~166 smp/s).
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp063_c3_edge_sim_256x320_delta_vis_attnres_30m"
export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_TRITON_SWIGLU=0

PY="${PYTHON_BIN:-.venv/bin/python}"
OUT_DIR="outputs/train/${RUN_TAG}"

echo "=== [${RUN_TAG}] Cosmos 3 Edge (256x320, h=1, 24-D DELTA, VisualAttnRes [10,15,20], FP32 EMA, 30m) ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --backbone-prompt "Stack the cubes on top of each other" \
  --online-backbone cosmos3_edge \
  --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
  --backbone-layer 20 \
  --backbone-tap-layers 10,15,20 \
  --use-visual-attn-res \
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
  --warmup-steps 200 \
  --val-every 1000 \
  --patience 999 \
  --min-steps 500 \
  --max-steps 9500 \
  --max-train-seconds 1815 \
  --save-samples 50000,200000 \
  --save-minutes 15,30 \
  --select-metric val_first5 \
  --seed 42 \
  --overwrite \
  --output-dir "$OUT_DIR" \
  "$@"
