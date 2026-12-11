#!/usr/bin/env bash
# exp042 (EVO-1 InternVL3-1B 0.77B, 448x448, native 24-D + RTC, 2-stage SFT, BF16, EMA, 28m cap):
# Trained on the 52-ep converted MuJoCo dataset (outputs/datasets/so101_stack_cubes_real2sim, 0:44 train / 44:52 val).
# Target host: abakus RTX 4090 (24 GB) — runs in ~1.8 GB BF16 at 10 denoising steps on sahni RTX 3050!
set -Eeuo pipefail

export RUN_TAG="exp042_evo1_sim_stack_24d_28m"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
PY="${PYTHON_BIN:-.venv/bin/python}"

"$PY" scripts/video_vam/train_evo1_fast.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --camera-key observation.images.front \
  --task "Stack the cubes on top of each other" \
  --state-feature-groups pos_vel_load_curr \
  --vlm-model-name OpenGVLab/InternVL3-1B-hf \
  --vlm-num-layers 14 \
  --image-size 448 \
  --max-state-dim 24 \
  --max-action-dim 24 \
  --chunk-size 50 \
  --n-action-steps 50 \
  --num-inference-steps 10 \
  --dtype bfloat16 \
  --norm-mode MIN_MAX \
  --use-sdpa \
  --img-aug \
  --state-dropout-prob 0.25 \
  --state-offset-aug-deg 5.0 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --stage1-steps 1500 \
  --stage1-lr 1e-4 \
  --stage1-warmup-steps 150 \
  --lr 5e-5 \
  --vlm-lr-scale 0.1 \
  --decay-lr 1e-6 \
  --weight-decay 1e-5 \
  --warmup-steps 300 \
  --max-steps 20000 \
  --max-train-seconds 1680 \
  --batch-size 16 \
  --grad-accum-steps 2 \
  --grad-clip-norm 1.0 \
  --use-ema \
  --ema-max-decay 0.999 \
  --grad-ckpt \
  --fp32-master-weights \
  --val-every 1500 \
  --val-stride 15 \
  --log-every 100 \
  --seed 42 \
  --output-dir "outputs/train/${RUN_TAG}" \
  "$@"
