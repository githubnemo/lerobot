#!/usr/bin/env bash
# exp041 (X-VLA Florence-2-large 0.90B, 24-D pos_vel_load_curr, BF16, MEAN_STD norm, EMA, 25m cap):
# Trained on the 52-ep converted MuJoCo dataset (outputs/datasets/so101_stack_cubes_real2sim, 0:44 train / 44:52 val).
# Target host: abakus RTX 4090 (24 GB) — runs in ~2.5 GB BF16 on sahni RTX 3050!
set -Eeuo pipefail

export RUN_TAG="exp041_xvla_sim_stack_24d_25m"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
PY="${PYTHON_BIN:-.venv/bin/python}"

"$PY" scripts/video_vam/train_xvla_fast.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --camera-key observation.images.front \
  --task "Stack the cubes on top of each other" \
  --state-feature-groups pos_vel_load_curr \
  --pretrained-path lerobot/xvla-base \
  --dtype bfloat16 \
  --norm-mode MEAN_STD \
  --action-mode auto \
  --num-denoising-steps 10 \
  --domain-id 0 \
  --tokenizer-max-length 64 \
  --resize-height 224 \
  --resize-width 224 \
  --img-aug \
  --state-dropout-prob 0.25 \
  --state-offset-aug-deg 5.0 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --batch-size 32 \
  --grad-accum-steps 1 \
  --lr 1e-4 \
  --vlm-lr-scale 0.1 \
  --soft-prompt-lr-scale 1.0 \
  --decay-lr 2.5e-6 \
  --weight-decay 1e-4 \
  --warmup-steps 500 \
  --max-steps 20000 \
  --max-train-seconds 1500 \
  --grad-clip-norm 10.0 \
  --use-ema \
  --ema-max-decay 0.999 \
  --grad-ckpt \
  --val-every 1500 \
  --val-stride 15 \
  --log-every 100 \
  --seed 42 \
  --output-dir "outputs/train/${RUN_TAG}" \
  "$@"
