#!/usr/bin/env bash
# exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax:
# Cosmos 3 Edge Stage 1 (native video_pred LoRA on REAL 30 fps video) -> Stage 3 Action SFT
# with logarithmic 5s history (-150,-75,-30,-10,0) + past poses + Cross-Layer Visual AttnRes [10,15,20]
# on REAL 60-ep 30 Hz full-telemetry dataset
# (Orellius/so101_stack_cubes_full_telemetry@d7fc3c81, 0:52 train / 52:60 val),
# trained to true DirCos + Sun et al. Quantile-Profile Minimax (M=16) convergence.
# Target host: abakus RTX 4090 (24 GB) -> deployable locally on sahni RTX 3050 (8 GB).
set -Eeuo pipefail

export RUN_TAG="exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax"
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
S1_DIR="${STAGE1_DIR:-outputs/pretrain/c3_real_stack_stage1_videopred}"
STAGE1_LORA="${STAGE1_LORA:-${S1_DIR}/stage1_backbone_lora.safetensors}"

if [[ ! -f "$STAGE1_LORA" ]]; then
  echo "=== [${RUN_TAG}] Stage 1: Cosmos 3 Edge native video_pred LoRA on REAL 30 fps stacking video ==="
  "$PY" scripts/video_vam/pretrain_cosmos3_temporal.py \
    --stage video_pred \
    --output-dir "$S1_DIR" \
    --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
    --dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \
    --dataset-root outputs/datasets/so101_stack_cubes_full_telemetry \
    --dataset-revision d7fc3c81f124886f9a1ec4840891660d60691424 \
    --train-episodes 0:52 \
    --val-episodes 52:60 \
    --train-stride 1 \
    --val-stride 15 \
    --history-offsets=-150,-75,-30,-10,0 \
    --prompt "Stack the cubes on top of each other" \
    --image-height 256 \
    --image-width 320 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --lora-pathway gen_only \
    --batch-size 8 \
    --grad-accum-steps 2 \
    --lr 1e-4 \
    --warmup-steps 80 \
    --max-steps 1000 \
    --val-every 200 \
    --patience 10 \
    --seed 42 \
    --overwrite
fi

echo "=== [${RUN_TAG}] Stage 3: Cosmos 3 Edge Multi-Scale 5s + Past Poses + Visual AttnRes [10,15,20] -> Minimax convergence ==="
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
  --history-offsets=-150,-75,-30,-10,0 \
  --use-history-poses \
  --history-dropout-prob 0.25 \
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
