#!/usr/bin/env bash
# exp086_smolvla_real_stack_h1_abs_minimax:
# Controlled absolute-action twin of exp085:
# SmolVLA h=1 + Cross-Layer Visual AttnRes + WinnerStack (Telemetry AdaRMS bypass + AdaRMS-Zero)
# + ABSOLUTE arm actions on REAL 60-ep 30 Hz full-telemetry dataset
# (Orellius/so101_stack_cubes_full_telemetry@d7fc3c81, 0:52 train / 52:60 val),
# trained to true DirCos + Sun et al. Quantile-Profile Minimax (M=16) convergence.
# Target host: abakus RTX 4090 (24 GB) -> deployable locally on sahni RTX 3050 (8 GB).
set -Eeuo pipefail

export RUN_TAG="exp086_smolvla_real_stack_h1_abs_minimax"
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
  --dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \
  --dataset-root outputs/datasets/so101_stack_cubes_full_telemetry \
  --dataset-revision d7fc3c81f124886f9a1ec4840891660d60691424 \
  --train-episodes 0:52 \
  --val-episodes 52:60 \
  --state-feature-groups pos_vel_load_curr \
  --no-cal-aug-shift-actions \
  --state-offset-aug-deg 1.0 \
  --state-dropout-prob 0.05 \
  --critical-weight 6.0 \
  --history-size 1 \
  --use-visual-attn-res \
  --use-telemetry-adarms-bypass \
  --use-adarms-zero --adarms-bottleneck-dim 128 \
  --no-compile \
  --select-metric val_dir_cos_minimax \
  --val-m-samples 16 \
  --minimax-tol 0.02 \
  --val-every 2000 \
  --min-steps 8000 \
  --patience 5 \
  --max-steps 45000 \
  --save-samples 200000,640000 \
  --save-minutes 15,30 \
  --seed 42 \
  "$@"
