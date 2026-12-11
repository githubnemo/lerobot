#!/usr/bin/env bash
# Finale Orchestrator (Phases 3B & 4): Winner Stack (exp056) + Direct Flow-Policy RL on SmolVLA (exp057) & Cosmos 3 (exp058)
# Plus full universal offline validation and Spearman/Kendall correlation update!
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
  local num_vids="${3:-1}"
  if [[ ! -e "$ckpt" ]]; then
    echo "[finale] SKIP eval ${label}: checkpoint not found at ${ckpt}"
    return 0
  fi
  if [[ ! -f "${SIM_DIR}/${label}_sim20.json" ]]; then
    echo ">>> [finale] 20-trial MuJoCo eval: ${label} (${ckpt})"
    "$PY" scripts/video_vam/eval_sim_stack_cubes.py \
      --checkpoints "${label}=${ckpt}" \
      --num-trials 20 --seed-start 0 --max-steps 600 --exec-horizon 10 \
      --realism training_nominal --randomize \
      --task "Stack the cubes on top of each other" \
      --out-json "${SIM_DIR}/${label}_sim20.json" \
      --save-videos-dir "${SIM_DIR}/videos" --num-videos "${num_vids}" \
      2>&1 | tee "outputs/campaign_logs/${label}_sim20.log" || echo "[finale] WARN sim eval failed for ${label}"
  fi
  if [[ ! -f "${VAL_DIR}/${label}_uval.json" ]]; then
    echo ">>> [finale] Universal offline val metric: ${label} (${ckpt})"
    "$PY" scripts/video_vam/eval_universal_val_metric.py \
      --checkpoints "${label}=${ckpt}" \
      --dataset-repo-id local/so101_stack_cubes_real2sim \
      --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
      --val-episodes 44:52 --train-episodes 0:8 \
      --stride 25 --max-anchors 100 --k-samples 8 --batch-size 16 \
      --task "Stack the cubes on top of each other" \
      --out-json "${VAL_DIR}/${label}_uval.json" \
      2>&1 | tee "outputs/campaign_logs/${label}_uval.log" || echo "[finale] WARN uval failed for ${label}"
  fi
}

update_correlation() {
  echo ">>> [finale] Updating live Spearman/Kendall correlation table..."
  "$PY" scripts/video_vam/eval_universal_val_metric.py \
    --correlate-with-sim "$SIM_DIR" "$VAL_DIR" \
    2>&1 | tee "${VAL_DIR}/live_correlation_table.md" || true
}

# 1. Phase 3B: exp056 Winner Stack (SmolVLA 24-D Delta + Telemetry AdaRMS Bypass + AdaRMS-Zero 128)
if [[ ! -d "outputs/train/exp056_smolvla_sim_24d_delta_winner_stack_20k/checkpoints/020000/pretrained_model" ]]; then
  echo "=== [finale] Launching exp056 (SmolVLA Delta Winner Stack, 20k) ==="
  bash scripts/video_vam/experiments/exp056_smolvla_sim_24d_delta_winner_stack_20k.sh 2>&1 | tee outputs/exp056_launch.log || echo "[finale] ERROR exp056"
fi
eval_ckpt "exp056_winner_stack_delta_10k" "outputs/train/exp056_smolvla_sim_24d_delta_winner_stack_20k/checkpoints/010000/pretrained_model" 1
eval_ckpt "exp056_winner_stack_delta_20k" "outputs/train/exp056_smolvla_sim_24d_delta_winner_stack_20k/checkpoints/020000/pretrained_model" 2
update_correlation

# 2. Phase 4A: exp057 Direct Flow-Policy RL (LoRA-Flow-KTO) on #1 Base Policy (SmolVLA exp039 Delta 70% Lift)
if [[ ! -d "outputs/sim_flow_rl/exp057_flow_rl_smolvla_exp039_delta/best_merged_checkpoint" ]]; then
  echo "=== [finale] Launching exp057 (LoRA-Flow-KTO RL on SmolVLA exp039 Delta) ==="
  bash scripts/video_vam/experiments/exp057_flow_rl_smolvla_exp039_delta.sh 2>&1 | tee outputs/exp057_launch.log || echo "[finale] ERROR exp057"
fi
eval_ckpt "exp057_flow_rl_smolvla_best" "outputs/sim_flow_rl/exp057_flow_rl_smolvla_exp039_delta/best_merged_checkpoint" 2
update_correlation

# 3. Phase 4B: exp058 Direct Flow-Policy RL (LoRA-Flow-KTO) on #2 Architecture (Cosmos 3 Edge exp040f Delta 45% Grasp / 30% Lift)
if [[ ! -d "outputs/sim_flow_rl/exp058_flow_rl_cosmos3_exp040f_delta/best_merged_checkpoint" ]]; then
  echo "=== [finale] Launching exp058 (LoRA-Flow-KTO RL on Cosmos 3 Edge exp040f Delta) ==="
  bash scripts/video_vam/experiments/exp058_flow_rl_cosmos3_exp040f_delta.sh 2>&1 | tee outputs/exp058_launch.log || echo "[finale] ERROR exp058"
fi
eval_ckpt "exp058_flow_rl_cosmos3_best" "outputs/sim_flow_rl/exp058_flow_rl_cosmos3_exp040f_delta/best_merged_checkpoint" 2
update_correlation

echo "=== [finale] ALL FINALE EXPERIMENTS COMPLETE at $(date) ==="
