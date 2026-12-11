#!/usr/bin/env bash
# exp070_flow_rl_sparse_pos_only_exp067_m15:
# Follow-up to exp069 (where lambda_neg=0.15 + lr=8e-5 + train_action_out caused 2.54 deg KL drift
# and dropped Lift 70% -> 54% after just 1 sparse success group because 7 failed episodes that DID
# grasp+lift were negatively repelled across all 600 timesteps!).
# Here we run PURE-BINARY 0/1 (--reward-mode sparse) Positive-Only Flow RL (Expert Iteration / RWR):
#   - --reward-mode sparse (R_i = 1.0 ONLY on settled physical stack, 0.0 otherwise — zero dense shaping)
#   - --lambda-neg 0.0 (never punish lifting/grasping on failed trials!)
#   - --lr 2e-5, --lambda-kl 0.50, --no-train-action-out, --update-steps-per-group 12 (safe trust region)
#   - --group-size 8, --total-groups 80 (640 online rollouts on disjoint seeds 1000..1079)
#   - Held-out 50-trial symmetric eval on seeds 0..49 every 20 groups.
# Target host: abakus RTX 4090 (24 GB) — ~28 min wall-clock, ~3.8 GB VRAM.
set -Eeuo pipefail

export RUN_TAG="exp070_flow_rl_sparse_pos_only_exp067_m15"
export GPU_LOCK="${GPU_LOCK:-0}"
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/minutes_15/pretrained_model"
OUT_DIR="outputs/train/${RUN_TAG}"

echo "=== [${RUN_TAG}] Pure-Binary 0/1 Positive-Only Flow RL (RWR/EI, lambda_neg=0.0) on exp067_minutes_15 ==="
"$PY" scripts/video_vam/run_sim_flow_rl.py \
  --policy-path "$BASE_CKPT" \
  --policy-type smolvla \
  --demo-dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --demo-dataset-repo-id local/so101_stack_cubes_real2sim \
  --demo-episodes 0:44 \
  --demo-stride 5 \
  --reward-mode sparse \
  --explore-tau 1.15 \
  --group-size 8 \
  --total-groups 80 \
  --update-steps-per-group 12 \
  --batch-size 32 \
  --lora-rank 8 \
  --lora-alpha 16.0 \
  --no-train-action-out \
  --lr 2e-5 \
  --beta 1.5 \
  --lambda-neg 0.0 \
  --lambda-demo 0.50 \
  --lambda-kl 0.50 \
  --min-pos-weight 0.50 \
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
