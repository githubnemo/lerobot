#!/usr/bin/env bash
# exp026 (Blackwell 30-min benchmark — SmolVLA base, h=1, RMSNorm AMP dtype fix):
# Standard SmolVLA (lerobot/smolvla_base, frozen VLM + trainable action expert) on
# Orellius/so101_stack_cubes_full_telemetry@d7fc3c81 (strictly train episodes 0..51, held-out 52..59).
# Fixes exp023 step-0 float!=bfloat16 mismatch in _FusedRMSNormWrapper (triton_kernels.py).
# Blackwell optimizations: Triton RoPE (7.02x), dtype-safe native F.rms_norm + torch.compile (2.07x),
# fused CUDA AdamW, AMP bf16. Exact 30-min wall-clock budget (--max_train_seconds=1800).
# Target host: RunPod Blackwell GPU (sm_120)
set -Eeuo pipefail

export RUN_TAG="exp026_smolvla_stack_h1_blackwell_30m"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-1}"
export HF_UPLOAD_OWNER="${HF_UPLOAD_OWNER:-Orellius}"
export HF_REPO_ID="${HF_REPO_ID:-Orellius/so101_exp026_smolvla_stack_h1_30m}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1

bash scripts/video_vam/run_experiment.sh smolvla_sort_cubes_100k \
  --dataset.repo_id=Orellius/so101_stack_cubes_full_telemetry \
  --dataset.revision=d7fc3c81f124886f9a1ec4840891660d60691424 \
  --dataset.episodes=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51] \
  --dataset.video_backend=pyav \
  --policy.history_size=1 \
  --policy.delta_actions=false \
  --policy.state_feature_groups=pos \
  --policy.state_dropout_prob=0.25 \
  --policy.use_amp=true \
  --policy.compile_model=true \
  --policy.compile_mode=default \
  --optimizer.fused=true \
  --use_policy_training_preset=false \
  --batch_size=64 \
  --num_workers=8 \
  --steps=100000 \
  --max_train_seconds=1800 \
  --save_freq=5000 \
  --log_freq=200 \
  --scheduler.num_warmup_steps=500 \
  --scheduler.num_decay_steps=20000 \
  --seed=42 \
  "$@"
