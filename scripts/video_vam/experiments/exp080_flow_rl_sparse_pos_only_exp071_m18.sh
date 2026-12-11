#!/usr/bin/env bash
# exp080_flow_rl_sparse_pos_only_exp071_m18:
# Step 4 — Pure-Binary 0/1 (--reward-mode sparse) Positive-Only Direct Flow-Policy RL (LoRA-Flow-KTO)
# on top of our #1 wrist-only stacking policy:
#   exp071_smolvla_sim250_h1_vis_attnres_lownoise/checkpoints/minutes_18/pretrained_model
#   (40.0% = 20/50 held-out full physical stacking, 98% Grasp, 98% Lift, 17.5 ms inference).
# Uses the collapse-free positive-only recipe validated in exp070:
#   --reward-mode sparse (strict binary 0/1 physical stack ONLY — zero dense shaping)
#   --lambda-neg 0.0 (never repel near-miss failed rollouts)
#   --lambda-kl 0.35 --lambda-demo 0.50 --lr 2.5e-5 --no-train-action-out
#   80 spawn groups x 4 trials = 320 closed-loop rollouts (~120+ pure binary 1.0 stacking wins!)
#   Evaluated every 16 groups on the EXACT 50 held-out symmetric seeds (0..49).
# Target host: abakus RTX 4090 (24 GB) — ~25-30 min total.
set -Eeuo pipefail

export RUN_TAG="exp080_flow_rl_sparse_pos_only_exp071_m18"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp071_smolvla_sim250_h1_vis_attnres_lownoise/checkpoints/minutes_18/pretrained_model"
OUT_DIR="outputs/rl/${RUN_TAG}"
mkdir -p "$OUT_DIR"

echo "=== [${RUN_TAG}] Pure-Binary 0/1 Positive-Only Flow-RL on exp071_minutes_18 (40.0% Stack baseline) ==="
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
