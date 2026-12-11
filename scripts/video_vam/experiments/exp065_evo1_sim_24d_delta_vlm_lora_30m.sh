#!/usr/bin/env bash
# exp065_evo1_sim_24d_delta_vlm_lora_30m:
# EVO-1 (InternVL3-1B 0.77B, 448x448, 24-D pos_vel_load_curr, RTC) upgraded with:
#   1. --delta-actions (matching SmolVLA & Cosmos 3 Edge's winning action space!)
#   2. Stage-2 InternVL3 VLM LoRA (r=16, alpha=32) instead of full-VLM fine-tuning -> ~3x less VRAM,
#      allowing --no-grad-ckpt at BS=8x4 (effective BS=32) for +50% Stage-2 throughput (~36 smp/s).
#   3. --compile-action-head --compile-mode default
# Saves BOTH matched-sample (50k) and matched-time (15m, 30m) checkpoints + live val_dir_cos.
# Target host: abakus RTX 4090 (24 GB) — capped at 30 min.
set -Eeuo pipefail

export RUN_TAG="exp065_evo1_sim_24d_delta_vlm_lora_30m"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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
  --delta-actions \
  --vlm-lora-rank 16 \
  --vlm-lora-alpha 32.0 \
  --compile-action-head \
  --compile-mode default \
  --use-sdpa \
  --img-aug \
  --state-dropout-prob 0.25 \
  --state-offset-aug-deg 5.0 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --stage1-steps 500 \
  --stage1-lr 1e-4 \
  --stage1-warmup-steps 100 \
  --lr 5e-5 \
  --vlm-lr-scale 0.5 \
  --decay-lr 1e-6 \
  --weight-decay 1e-5 \
  --warmup-steps 150 \
  --max-steps 20000 \
  --max-train-seconds 1815 \
  --save-samples 50000 \
  --save-minutes 15,30 \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --grad-clip-norm 1.0 \
  --use-ema \
  --ema-max-decay 0.999 \
  --no-grad-ckpt \
  --fp32-master-weights \
  --val-every 500 \
  --val-stride 15 \
  --log-every 100 \
  --seed 42 \
  --output-dir "outputs/train/${RUN_TAG}" \
  "$@"
