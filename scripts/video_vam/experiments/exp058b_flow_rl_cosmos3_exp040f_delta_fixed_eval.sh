#!/usr/bin/env bash
# exp058b_flow_rl_cosmos3_exp040f_delta_fixed_eval: Phase 4 Direct Flow-Policy RL (LoRA-Flow-KTO) on
# Cosmos 3 Edge 256x320 Delta (exp040f: 45% Grasp / 30% Lift) after fixing video_vam's tau=1.0 trial_gen noise
# in run_sim_flow_rl.py (in exp058, noise=None triggered constant action_seed=0 during internal eval while
# training rollouts with trial_gen achieved 34.8% lift!).
# Target host: abakus RTX 4090 (24 GB) — ~18 min wall-clock.
set -Eeuo pipefail

export RUN_TAG="exp058b_flow_rl_cosmos3_exp040f_delta_fixed_eval"
export MUJOCO_GL=egl
export GPU_LOCK=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-.venv/bin/python}"
BASE_CKPT="outputs/train/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500"
OUT_DIR="outputs/sim_flow_rl/${RUN_TAG}"

"$PY" scripts/video_vam/run_sim_flow_rl.py \
  --policy-path "$BASE_CKPT" \
  --policy-type video_vam \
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
  --total-groups 16 \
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
