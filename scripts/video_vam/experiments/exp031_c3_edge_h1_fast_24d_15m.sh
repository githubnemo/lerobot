#!/usr/bin/env bash
# exp031 (Ultra-fast 15-min Cosmos 3 Edge L20 Joint Action-LoRA, h=1 single-frame, 24-D pos_vel_load_curr):
# Applies our full Cosmos 3 h=1 optimization round (3.25x faster on RTX 4090: 22.9 -> 74.4 smp/s, 1.59x faster
# than exp024 on a 96 GB Blackwell!):
#   - --precache-vae-latents --vae-aug-passes 6 (streams K=6 physics-aug passes once -> 0 ms VAE/step, offloads VAE)
#   - --no-backbone-grad-checkpointing + --compile-dit (compiled 20-layer batched gen_only DiT + fused Add+RMSNorm)
#   - Custom Triton FlashAttention-2 + cross-boundary Add+RMSNorm in SmolExpert + fused CUDA AdamW
#   - Single-frame input (--history-size 1) + 24-D sensible proprioception (pos+vel+load+current), BS=32, 15 min (900s)
# Target host: abakus RTX 4090 (24 GB)
set -Eeuo pipefail

export RUN_TAG="exp031_c3_edge_h1_fast_24d_15m"
export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp031_c3_edge_h1_fast_24d_15m}"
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
  --history-size 1 \
  --delta-actions \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --precache-vae-latents \
  --vae-aug-passes 6 \
  --train-backbone-lora \
  --backbone-lora-pathway gen_only \
  --backbone-lora-rank 16 \
  --backbone-lora-alpha 32 \
  --no-backbone-grad-checkpointing \
  --compile-dit \
  --compile-loss \
  --triton-kernels \
  --backbone-lora-lr 5e-5 \
  --lr 3e-4 \
  --batch-size 32 \
  --grad-accum-steps 1 \
  --warmup-steps 200 \
  --val-every 500 \
  --patience 999 \
  --min-steps 500 \
  --max-steps 20000 \
  --max-train-seconds 900 \
  --select-metric val_first5 \
  --val-flow-num-t 4 \
  --seed 42 \
  "$@"
