#!/usr/bin/env bash
# exp059_flow_rl_smolvla_exp056_winner_stack: Phase 4 Direct Flow-Policy RL (LoRA-Flow-KTO, zero separate residual net)
# directly post-training our Phase 3B Winner Stack (exp056 @10k: 55% Grasp / 50% Lift / 5.0% ZERO-SHOT STACK!).
# Starting RL from a policy that already hits real stacking successes lets curriculum RL immediately amplify stacking!
# Uses --batch-size 16 (~2.6 GiB VRAM) for safe coexistence on abakus.
# Target host: abakus RTX 4090 (24 GB) — ~20 min wall-clock.
set -Eeuo pipefail

export RUN_TAG="exp059_flow_rl_smolvla_exp056_winner_stack"
export MUJOCO_GL=egl
export GPU_LOCK=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp056_smolvla_sim_24d_delta_winner_stack_20k/checkpoints/010000/pretrained_model"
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
  --total-groups 24 \
  --update-steps-per-group 32 \
  --batch-size 16 \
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
