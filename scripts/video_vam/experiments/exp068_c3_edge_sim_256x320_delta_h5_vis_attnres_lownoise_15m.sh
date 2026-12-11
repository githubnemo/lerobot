#!/usr/bin/env bash
# exp068_c3_edge_sim_256x320_delta_h5_vis_attnres_lownoise_15m:
# Combines BOTH Cosmos 3 Edge Shootout v2 winners + low proprioception noise:
#   1. Native 5-frame (2.0 s) video history (exp064: 90% Grasp / 60% Lift in ONLY 50k samples!)
#   2. Cross-Layer Visual AttnRes across DiT layers [10, 15, 20] (exp063: +35 pp Lift over exp040f!)
#   3. Low proprioception noise (--state-offset-aug-deg 0.5 --state-dropout-prob 0.05) + critical-weight 6.0
# Instant ~3s WanVAE disk cache HIT (reuses exp064's 4.6 GB h=5 cache!), trains 16 min to peak (~95k samples).
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp068_c3_edge_sim_256x320_delta_h5_vis_attnres_lownoise_15m"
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

echo "=== [${RUN_TAG}] Cosmos 3 Edge (256x320, h=5x15 + VisualAttnRes [10,15,20], low-noise 0.5/0.05, 16m) ==="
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
  --history-size 5 \
  --history-stride 15 \
  --state-offset-aug-deg 0.5 \
  --state-dropout-prob 0.05 \
  --critical-weight 6.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --no-spatial-crop \
  --precache-vae-latents \
  --vae-aug-passes 4 \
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
  --batch-size 16 \
  --grad-accum-steps 2 \
  --warmup-steps 200 \
  --val-every 600 \
  --patience 999 \
  --min-steps 300 \
  --max-steps 3600 \
  --max-train-seconds 960 \
  --save-samples 50000 \
  --save-minutes 15 \
  --select-metric val_first5 \
  --seed 42 \
  --overwrite \
  --output-dir "$OUT_DIR" \
  "$@"
