#!/usr/bin/env bash
# exp033 (15-min Cosmos 3 Edge L20 Joint Action-LoRA, h=9 spaced ~3.0s history, 24-D pos_vel_load_curr):
# Supersedes exp032 (failed at argparse --history-size choices=[1,3,5]; fixed to [1,3,5,9,13]).
# Tests long-horizon temporal context (~3s) on Orellius/so101_stack_cubes_full_telemetry (30 Hz):
#   - --history-size 9 (exact native Wan 2.1 Causal VAE T = 1 + 4*2 = 9 -> 3 latent slots = 900 tokens, zero pad)
#   - --history-stride 11 (8 * 11 = 88 frames = 2.93 s @ 30 Hz), jittered stride 8..14 + +-2f jitter + 15% static start
#   - 24-D sensible proprioception (pos+vel+load+current), delta actions, physics aug
#   - L20 Joint Action-LoRA (gen_only, r=16/a=32), compiled DiT + Triton FA2 + fused Add+RMSNorm + 82 fused DiT RMSNorms
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp033_c3_edge_h9_3s_fast_24d_15m"
export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp033_c3_edge_h9_3s_fast_24d_15m}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_TRITON_SWIGLU=0

bash scripts/video_vam/run_experiment.sh c3_sort_cubes_portable \
  --dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \
  --dataset-revision d7fc3c81f124886f9a1ec4840891660d60691424 \
  --train-episodes 0:52 \
  --val-episodes 52:60 \
  --backbone-prompt "Stack the cubes on top of each other" \
  --online-backbone cosmos3_edge \
  --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
  --backbone-layer 20 \
  --state-feature-groups pos_vel_load_curr \
  --history-size 9 \
  --history-stride 11 \
  --history-min-stride 8 \
  --history-max-stride 14 \
  --history-jitter-frames 2 \
  --static-history-prob 0.15 \
  --delta-actions \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --train-backbone-lora \
  --backbone-lora-pathway gen_only \
  --backbone-lora-rank 16 \
  --backbone-lora-alpha 32 \
  --no-backbone-grad-checkpointing \
  --compile-dit \
  --compile-loss \
  --triton-kernels \
  --backbone-lora-lr 5e-5 \
  --lr 2e-4 \
  --batch-size 6 \
  --grad-accum-steps 1 \
  --warmup-steps 50 \
  --val-every 200 \
  --patience 999 \
  --min-steps 200 \
  --max-steps 20000 \
  --max-train-seconds 900 \
  --select-metric val_first5 \
  --val-flow-num-t 4 \
  --seed 42 \
  "$@"
