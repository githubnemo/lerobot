#!/usr/bin/env bash
# exp081_flow_rl_sparse_pos_only_exp071_m18_adarms_fix:
# Step 4 (Fixed!) — Pure-Binary 0/1 (--reward-mode sparse) Positive-Only Direct Flow-Policy RL (LoRA-Flow-KTO)
# on top of our #1 wrist-only stacking policy:
#   exp071_smolvla_sim250_h1_vis_attnres_lownoise/checkpoints/minutes_18/pretrained_model (42.0% = 21/50 Stack baseline).
# Fixes the critical FlowRLTrainer._smolvla_velocities bug caught in exp080 where adarms_cond
# (AdaRMS-Zero flow timestep + 18-D telemetry bypass) was omitted, inflating ell_demo ~14x (0.931) and collapsing RL.
# Strict pure-binary 0/1 physical stack reward (--reward-mode sparse), positive-only (--lambda-neg 0.0),
# 80 spawn groups x 4 trials = 320 closed-loop rollouts, evaluated every 16 groups on held-out seeds 0..49.
# Target host: abakus RTX 4090 (24 GB) — ~25 min total.
set -Eeuo pipefail

export RUN_TAG="exp081_flow_rl_sparse_pos_only_exp071_m18_adarms_fix"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp071_smolvla_sim250_h1_vis_attnres_lownoise/checkpoints/minutes_18/pretrained_model"
OUT_DIR="outputs/rl/${RUN_TAG}"
mkdir -p "$OUT_DIR"

echo "=== [${RUN_TAG}] Pure-Binary 0/1 Positive-Only Flow-RL (adarms_cond FIX) on exp071_minutes_18 (42% Stack base) ==="
"$PY" scripts/video_vam/run_sim_flow_rl.py \
  --policy-path "$BASE_CKPT" \
  --policy-type smolvla \
  --demo-dataset-root outputs/datasets/so101_stack_cubes_sim_ik \
  --demo-dataset-repo-id local/so101_stack_cubes_sim_ik \
  --demo-episodes 0:60 \
  --demo-stride 8 \
  --reward-mode sparse \
  --lora-rank 8 \
  --lora-alpha 16.0 \
  --no-train-action-out \
  --lr 2.5e-5 \
  --weight-decay 1e-2 \
  --beta 1.5 \
  --lambda-neg 0.0 \
  --lambda-demo 0.50 \
  --lambda-kl 0.35 \
  --explore-tau 1.10 \
  --group-size 4 \
  --total-groups 80 \
  --update-steps-per-group 15 \
  --batch-size 32 \
  --cache-stride 3 \
  --max-buffer-episodes 200 \
  --eval-every-groups 16 \
  --eval-trials 50 \
  --eval-seed-start 0 \
  --train-seed-start 1000 \
  --max-steps 600 \
  --exec-horizon 10 \
  --realism training_nominal \
  --seed 42 \
  --output-dir "$OUT_DIR" \
  "$@"
