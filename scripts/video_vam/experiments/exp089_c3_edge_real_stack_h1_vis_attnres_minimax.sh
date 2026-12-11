#!/usr/bin/env bash
# exp089_c3_edge_real_stack_h1_vis_attnres_minimax:
# Cosmos 3 Edge h=1 (single-frame, ultra-fast ~48-59 ms on sahni RTX 3050 8 GB)
# + Cross-Layer Visual AttnRes [10,15,20] + DELTA arm actions
# on REAL 60-ep 30 Hz full-telemetry dataset
# (Orellius/so101_stack_cubes_full_telemetry@d7fc3c81, 0:52 train / 52:60 val),
# trained to true DirCos + Sun et al. Quantile-Profile Minimax (M=16) convergence.
# Target host: abakus RTX 4090 (24 GB) -> deployable locally on sahni RTX 3050 (8 GB).
set -Eeuo pipefail

export RUN_TAG="exp089_c3_edge_real_stack_h1_vis_attnres_minimax"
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

echo "=== [${RUN_TAG}] Cosmos 3 Edge h=1 + Visual AttnRes [10,15,20] -> Minimax convergence ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \
  --dataset-root outputs/datasets/so101_stack_cubes_full_telemetry \
  --dataset-revision d7fc3c81f124886f9a1ec4840891660d60691424 \
  --train-episodes 0:52 \
  --val-episodes 52:60 \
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
  --history-size 1 \
  --state-offset-aug-deg 1.0 \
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
  --select-metric val_dir_cos_minimax \
  --val-m-samples 16 \
  --minimax-tol 0.02 \
  --val-every 500 \
  --min-steps 2000 \
  --patience 5 \
  --max-steps 15000 \
  --save-samples 50000,200000 \
  --save-minutes 15,30 \
  --seed 42 \
  --overwrite \
  --output-dir "$OUT_DIR" \
  "$@"
