#!/usr/bin/env bash
# exp076_c3_edge_sim250_stage3_only_multiscale_pose:
# Step-3 2x2 Ablation Cell (0,0) — Stage 3 Action SFT ONLY (no Stage-1 video_pred, no Stage-2 state_pred).
# Cosmos 3 Edge (256x320) with Anton's logarithmic 5.0 s multi-scale history (-150,-75,-30,-10,0 -> T_lat=2)
# + per-frame past poses (--use-history-poses) + Cross-Layer Visual AttnRes [10,15,20]
# + low proprioception noise (0.5 deg / 5% dropout) on 250 wrist-only sim stacking demos (0:250 / 250:280).
# Target host: abakus RTX 4090 (24 GB) — 16 min Stage-3 SFT.
set -Eeuo pipefail

export RUN_TAG="exp076_c3_edge_sim250_stage3_only_multiscale_pose"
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

echo "=== [${RUN_TAG}] Cosmos 3 Edge Stage-3 ONLY (sim250, multiscale -150,-75,-30,-10,0 + past poses + VisualAttnRes) ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id local/so101_stack_cubes_sim_ik \
  --dataset-root outputs/datasets/so101_stack_cubes_sim_ik \
  --train-episodes 0:250 \
  --val-episodes 250:280 \
  --train-stride 2 \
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
  --history-offsets=-150,-75,-30,-10,0 \
  --use-history-poses \
  --history-dropout-prob 0.25 \
  --state-offset-aug-deg 0.5 \
  --state-dropout-prob 0.05 \
  --critical-weight 6.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --no-spatial-crop \
  --precache-vae-latents \
  --vae-aug-passes 2 \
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
