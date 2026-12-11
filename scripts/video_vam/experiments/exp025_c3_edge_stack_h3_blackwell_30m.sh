#!/usr/bin/env bash
# exp025 (Blackwell 30-min benchmark — Cosmos 3 Edge L20 Joint Action-LoRA, h=3 rand-FPS):
# Cosmos 3 Edge (L20, gen_only LoRA r=16/a=32) on Orellius/so101_stack_cubes_full_telemetry@d7fc3c81
# (train 0..51 / val 52..59), history_size=3 with randomized-FPS stride [1..4] +/-1 jitter + 15%
# static-history start aug, 6-D pos state, delta actions, +/-5 deg cal-aug, 25% state dropout,
# 4x critical / 0.1x idle weighting.
# Blackwell optimizations: --no-backbone-grad-checkpointing (96 GB VRAM), BS=16 x 4 (eff BS 64),
# Triton kernels + native F.rms_norm + fused CUDA AdamW. Exact 30-min budget (--max-train-seconds 1800).
# Target host: RunPod NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120)
set -Eeuo pipefail

export RUN_TAG="exp025_c3_edge_stack_h3_blackwell_30m"
export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp025_c3_edge_stack_h3_30m}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1

bash scripts/video_vam/run_experiment.sh c3_sort_cubes_portable \
  --dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \
  --dataset-revision d7fc3c81f124886f9a1ec4840891660d60691424 \
  --train-episodes 0:52 \
  --val-episodes 52:60 \
  --backbone-prompt "Stack the cubes on top of each other" \
  --online-backbone cosmos3_edge \
  --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
  --backbone-layer 20 \
  --state-feature-groups pos \
  --history-size 3 \
  --history-stride 3 \
  --history-min-stride 1 \
  --history-max-stride 4 \
  --history-jitter-frames 1 \
  --static-history-prob 0.15 \
  --delta-actions \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --train-backbone-lora \
  --backbone-lora-pathway gen_only \
  --backbone-lora-rank 16 \
  --backbone-lora-alpha 32 \
  --no-backbone-grad-checkpointing \
  --triton-kernels \
  --backbone-lora-lr 5e-5 \
  --lr 3e-4 \
  --batch-size 16 \
  --grad-accum-steps 4 \
  --warmup-steps 200 \
  --val-every 250 \
  --patience 999 \
  --min-steps 500 \
  --max-steps 20000 \
  --max-train-seconds 1800 \
  --select-metric val_first5 \
  --val-flow-num-t 4 \
  --seed 42 \
  "$@"
