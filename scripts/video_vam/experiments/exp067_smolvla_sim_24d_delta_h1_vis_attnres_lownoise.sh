#!/usr/bin/env bash
# exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise:
# Hypothesis test on our 95% Lift / 1.08 cm champion (exp066):
# Forensics showed exp061/exp066 carry cubes directly over Cube B (xy < 1-2 cm, rew=0.77-0.795)
# but hover 8-16 cm high and refuse to descend/release when Cube A occludes the wrist camera.
# exp066 used --state-offset-aug-deg 5.0 (+/-3.5 cm Z blindness!) and --state-dropout-prob 0.25.
# Here we lower proprioception noise to 0.5 deg / 0.05 dropout and upweight critical grasp/release
# transitions (critical-weight 6.0) so the policy can trust its exact Z height & load at placement.
# Target host: abakus RTX 4090 (24 GB) — 18 min (~640k samples, exact exp061/exp066 peak).
set -Eeuo pipefail

export RUN_TAG="exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_FAST_SDPA=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_FAST_SPLIT_PREFIX=1
export LEROBOT_TRITON_SWIGLU=0
export LEROBOT_SMOLVLA_CUDA_GRAPH=0

bash scripts/video_vam/run_experiment.sh smolvla_fast_stack \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --state-feature-groups pos_vel_load_curr \
  --delta-actions \
  --no-cal-aug-shift-actions \
  --state-offset-aug-deg 0.5 \
  --state-dropout-prob 0.05 \
  --critical-weight 6.0 \
  --history-size 1 \
  --use-visual-attn-res \
  --use-telemetry-adarms-bypass \
  --use-adarms-zero --adarms-bottleneck-dim 128 \
  --no-compile \
  --max-steps 12000 \
  --max-train-seconds 1100 \
  --val-every 2000 \
  --save-samples 200000,640000 \
  --save-minutes 15,18 \
  --seed 42 \
  "$@"
