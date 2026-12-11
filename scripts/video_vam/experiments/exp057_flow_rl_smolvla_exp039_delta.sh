#!/usr/bin/env bash
# exp057_flow_rl_smolvla_exp039_delta: Phase 4 Direct Flow-Policy RL (LoRA-Flow-KTO, zero separate residual net)
# directly post-training our #1 SFT base policy: exp039_smolvla_sim_stack_24d_delta_20k (65% Grasp / 70% Lift / 0% Stack).
# Uses grouped MuJoCo rollouts (G=4, 32 groups = 128 rollouts) on disjoint seeds >= 1000, curriculum rewards,
# 50/50 SFT demo replay anchor, exact velocity KL trust region, and periodic 20-trial held-out eval (seeds 0..19).
# Target host: abakus RTX 4090 (24 GB) — ~25 min wall-clock.
set -Eeuo pipefail

export RUN_TAG="exp057_flow_rl_smolvla_exp039_delta"
export MUJOCO_GL=egl
export GPU_LOCK=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp039_smolvla_sim_stack_24d_delta_20k/checkpoints/020000/pretrained_model"
if [[ ! -d "$BASE_CKPT" ]]; then
  BASE_CKPT="outputs/train/exp039_smolvla_sim_stack_24d_delta_20k/checkpoints/last/pretrained_model"
fi
OUT_DIR="outputs/sim_flow_rl/${RUN_TAG}"

"$PY" scripts/video_vam/run_sim_flow_rl.py \
  --policy-path "$BASE_CKPT" \
  --policy-type smolvla \
  --demo-dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --demo-dataset-repo-id local/so101_stack_cubes_real2sim \
  --demo-episodes 0:44 \
  --demo-stride 5 \
  --lora-rank 8 \
  --lora-alpha 16.0 \
  --train-action-out \
  --lr 5e-5 \
  --weight-decay 1e-2 \
  --grad-clip-norm 1.0 \
  --beta 1.5 \
  --lambda-neg 0.20 \
  --lambda-demo 0.50 \
  --lambda-kl 0.15 \
  --explore-tau 1.12 \
  --reward-mode curriculum \
  --group-size 4 \
  --total-groups 32 \
  --update-steps-per-group 20 \
  --batch-size 32 \
  --cache-stride 3 \
  --eval-every-groups 8 \
  --eval-trials 20 \
  --eval-seed-start 0 \
  --train-seed-start 1000 \
  --max-steps 600 \
  --exec-horizon 10 \
  --realism training_nominal \
  --randomize \
  --seed 42 \
  --output-dir "$OUT_DIR" \
  "$@"
