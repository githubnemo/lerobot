#!/usr/bin/env bash
# exp084_c3_edge_real44_stage1_to_3_videopred_conv:
# Cosmos 3 Edge Stage 1 (native video_pred LoRA on real2sim) -> Stage 3 Action SFT
# with logarithmic 5s history (-150,-75,-30,-10,0) + past poses + Cross-Layer Visual AttnRes [10,15,20]
# on converted real-robot transitions (outputs/datasets/so101_stack_cubes_real2sim, 0:44 train / 44:52 val),
# trained to true val_dir_cos convergence (min_delta=0.005, patience=5, no premature 16-18m cutoff).
# Target host: abakus RTX 4090 (24 GB).
set -Eeuo pipefail

export RUN_TAG="exp084_c3_edge_real44_stage1_to_3_videopred_conv"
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
STAGE1_LORA="${STAGE1_LORA:-outputs/pretrain/c3_real44_stage1_videopred/stage1_backbone_lora.safetensors}"

echo "=== [${RUN_TAG}] Cosmos 3 Edge Stage 1 (video_pred real2sim) -> Stage 3 SFT to val_dir_cos convergence ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --train-stride 1 \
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
  --init-backbone-lora "$STAGE1_LORA" \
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
  --select-metric val_dir_cos \
  --val-every 400 \
  --min-steps 2000 \
  --min-delta 0.005 \
  --patience 5 \
  --max-steps 12000 \
  --save-samples 50000,200000 \
  --save-minutes 15,30 \
  --seed 42 \
  --overwrite \
  --output-dir "$OUT_DIR" \
  "$@"
