#!/usr/bin/env bash
# exp043b: X-VLA (Florence-2-large 0.90B + Soft-Prompt DiT Action Head) on converted MuJoCo Stack-Cubes sim dataset
# Fixes exp043's 22 MiB VRAM OOM (when idle train2generalize holds 3.15 GiB) via BS=8 x grad_accum=4 (eff BS=32).
# Split: 0:44 train / 44:52 val | 24-D pos_vel_load_curr | ABSOLUTE actions | <= 25 min on abakus RTX 4090.
set -Eeuo pipefail

export RUN_TAG="exp043b_xvla_sim_stack_24d_bs8_25m"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_AUTO_UPLOAD=0
export GPU_LOCK=0

PY="${PYTHON_BIN:-.venv/bin/python}"
OUT_DIR="outputs/train/${RUN_TAG}"
DATASET_ROOT="outputs/datasets/so101_stack_cubes_real2sim"

"$PY" scripts/video_vam/train_xvla_fast.py \
  --dataset-repo-id "local/so101_stack_cubes_real2sim" \
  --dataset-root "$DATASET_ROOT" \
  --train-episodes "0:44" \
  --val-episodes "44:52" \
  --state-feature-groups "pos_vel_load_curr" \
  --pretrained-path "lerobot/xvla-base" \
  --freeze-vlm-mode "soft_prompt_only" \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --max-steps 4000 \
  --max-train-seconds 1500 \
  --lr 1e-4 \
  --vlm-lr 1e-5 \
  --warmup-steps 100 \
  --eval-every 500 \
  --save-every 1000 \
  --log-every 50 \
  --val-anchors 120 \
  --val-stride 25 \
  --use-ema \
  --ema-decay 0.999 \
  --state-dropout-prob 0.25 \
  --cal-aug-deg 5.0 \
  --no-cal-aug-shift-actions \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --seed 42 \
  --output-dir "$OUT_DIR"
