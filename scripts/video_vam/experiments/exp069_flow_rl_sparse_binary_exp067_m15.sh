#!/usr/bin/env bash
# exp069_flow_rl_sparse_binary_exp067_m15:
# Dead-realistic PURE-BINARY 0/1 (--reward-mode sparse) Direct Flow-Policy RL (LoRA-Flow-KTO)
# on our #1 50-trial SFT stacker (exp067_minutes_15: 2/50 = 4.0% Stack | 86% Grasp | 76% Lift).
# Zero dense distance shaping: R_i = 1.0 ONLY on physically settled cube stack, 0.0 otherwise.
# Zero-success spawn groups are cleanly skipped; any group with >=1 real stack updates LoRA
# via Dr. GRPO score-centered Flow-KTO anchored by 50/50 SFT demo replay + velocity-space KL.
# Disjoint train spawns (seeds 1000..1079, G=8 -> 640 rollouts) vs held-out 50-trial eval (seeds 0..49).
# Target host: abakus RTX 4090 (24 GB) — ~35 min wall-clock, ~3.8 GB VRAM.
set -Eeuo pipefail

export RUN_TAG="exp069_flow_rl_sparse_binary_exp067_m15"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/minutes_15/pretrained_model"
OUT_DIR="outputs/train/${RUN_TAG}"

echo "=== [${RUN_TAG}] Pure-Binary 0/1 (--reward-mode sparse) LoRA-Flow-KTO RL on exp067_minutes_15 ==="
"$PY" scripts/video_vam/run_sim_flow_rl.py \
  --policy-path "$BASE_CKPT" \
  --policy-type smolvla \
  --demo-dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --demo-dataset-repo-id local/so101_stack_cubes_real2sim \
  --demo-episodes 0:44 \
  --demo-stride 5 \
  --reward-mode sparse \
  --explore-tau 1.18 \
  --group-size 8 \
  --total-groups 80 \
  --update-steps-per-group 25 \
  --batch-size 32 \
  --lora-rank 8 \
  --lora-alpha 16.0 \
  --lr 8e-5 \
  --beta 1.5 \
  --lambda-neg 0.15 \
  --lambda-demo 0.50 \
  --lambda-kl 0.15 \
  --min-pos-weight 0.25 \
  --exec-prefix-len 12 \
  --tail-weight 0.25 \
  --max-buffer-episodes 200 \
  --eval-every-groups 20 \
  --eval-trials 50 \
  --eval-seed-start 0 \
  --train-seed-start 1000 \
  --max-steps 600 \
  --exec-horizon 10 \
  --realism training_nominal \
  --seed 42 \
  --output-dir "$OUT_DIR" \
  "$@"
