#!/usr/bin/env bash
# Phase 4 Direct Flow-Policy RL (LoRA-Flow-KTO) Suite:
#   1. exp057b: LoRA-Flow-KTO on SmolVLA exp039 Delta (65% Grasp / 70% Lift)
#   2. exp059:  LoRA-Flow-KTO on SmolVLA exp056 @10k Winner Stack (55% Grasp / 50% Lift / 5% ZERO-SHOT STACK!)
#   3. exp058b: LoRA-Flow-KTO on Cosmos 3 Edge exp040f Delta (45% Grasp / 30% Lift, fixed video_vam eval noise)
set -uo pipefail

PY="${PYTHON_BIN:-.venv/bin/python}"
export MUJOCO_GL=egl
export GPU_LOCK=0
export HF_AUTO_UPLOAD=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SIM_DIR="outputs/sim_eval/campaign_2026_12_08"
VAL_DIR="outputs/val_metrics/campaign_2026_12_08"
mkdir -p "$SIM_DIR" "$VAL_DIR" outputs/campaign_logs

eval_ckpt() {
  local label="$1"
  local ckpt="$2"
  local num_vids="${3:-2}"
  if [[ ! -e "$ckpt" ]]; then
    echo "[rl-suite] SKIP eval ${label}: not found at ${ckpt}"
    return 0
  fi
  if [[ ! -f "${SIM_DIR}/${label}_sim20.json" ]]; then
    echo ">>> [rl-suite] 20-trial MuJoCo eval: ${label} (${ckpt})"
    "$PY" scripts/video_vam/eval_sim_stack_cubes.py \
      --checkpoints "${label}=${ckpt}" \
      --num-trials 20 --seed-start 0 --max-steps 600 --exec-horizon 10 \
      --realism training_nominal --randomize \
      --task "Stack the cubes on top of each other" \
      --out-json "${SIM_DIR}/${label}_sim20.json" \
      --save-videos-dir "${SIM_DIR}/videos" --num-videos "${num_vids}" \
      2>&1 | tee "outputs/campaign_logs/${label}_sim20.log" || echo "[rl-suite] WARN sim eval failed for ${label}"
  fi
  if [[ ! -f "${VAL_DIR}/${label}_uval.json" ]]; then
    echo ">>> [rl-suite] Universal offline val metric: ${label} (${ckpt})"
    "$PY" scripts/video_vam/eval_universal_val_metric.py \
      --checkpoints "${label}=${ckpt}" \
      --dataset-repo-id local/so101_stack_cubes_real2sim \
      --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
      --val-episodes 44:52 --train-episodes 0:8 \
      --stride 25 --max-anchors 100 --k-samples 8 --batch-size 16 \
      --task "Stack the cubes on top of each other" \
      --out-json "${VAL_DIR}/${label}_uval.json" \
      2>&1 | tee "outputs/campaign_logs/${label}_uval.log" || echo "[rl-suite] WARN uval failed for ${label}"
  fi
}

update_correlation() {
  echo ">>> [rl-suite] Updating live Spearman/Kendall correlation table..."
  "$PY" scripts/video_vam/eval_universal_val_metric.py \
    --correlate-with-sim "$SIM_DIR" "$VAL_DIR" \
    2>&1 | tee "${VAL_DIR}/live_correlation_table.md" || true
}

# Wait briefly if abakus_finale is still finishing exp058 uval
while tmux has-session -t abakus_finale 2>/dev/null; do
  echo "[rl-suite] Waiting for abakus_finale to finish exp058 eval..."
  sleep 10
done

# 1. exp057b: LoRA-Flow-KTO on SmolVLA exp039 Delta
echo "=== [rl-suite] Launching exp057b (LoRA-Flow-KTO on SmolVLA exp039 Delta, BS=16) ==="
bash scripts/video_vam/experiments/exp057b_flow_rl_smolvla_exp039_delta_bs16.sh 2>&1 | tee outputs/exp057b_launch.log || echo "[rl-suite] ERROR exp057b"
eval_ckpt "exp057b_flow_rl_smolvla_exp039_best" "outputs/sim_flow_rl/exp057b_flow_rl_smolvla_exp039_delta_bs16/best_merged_checkpoint" 2
update_correlation

# 2. exp059: LoRA-Flow-KTO on SmolVLA exp056 @10k Winner Stack (5% zero-shot stacker!)
echo "=== [rl-suite] Launching exp059 (LoRA-Flow-KTO on SmolVLA exp056_10k Winner Stack, BS=16) ==="
bash scripts/video_vam/experiments/exp059_flow_rl_smolvla_exp056_winner_stack.sh 2>&1 | tee outputs/exp059_launch.log || echo "[rl-suite] ERROR exp059"
eval_ckpt "exp059_flow_rl_smolvla_exp056_best" "outputs/sim_flow_rl/exp059_flow_rl_smolvla_exp056_winner_stack/best_merged_checkpoint" 2
update_correlation

# 3. exp058b: LoRA-Flow-KTO on Cosmos 3 Edge exp040f Delta (fixed video_vam eval noise)
echo "=== [rl-suite] Launching exp058b (LoRA-Flow-KTO on Cosmos 3 Edge exp040f Delta, fixed eval) ==="
bash scripts/video_vam/experiments/exp058b_flow_rl_cosmos3_exp040f_delta_fixed_eval.sh 2>&1 | tee outputs/exp058b_launch.log || echo "[rl-suite] ERROR exp058b"
eval_ckpt "exp058b_flow_rl_cosmos3_best" "outputs/sim_flow_rl/exp058b_flow_rl_cosmos3_exp040f_delta_fixed_eval/best_merged_checkpoint" 2
update_correlation

echo "=== [rl-suite] ALL PHASE 4 RL EXPERIMENTS COMPLETE at $(date) ==="
