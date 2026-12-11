#!/usr/bin/env bash
# Resumable Matched-Time (15m, 30m) & Matched-Sample (50k, 200k, 640k) Stacking Shootout v2
# Runs exp060..exp065 on abakus RTX 4090 and evaluates every saved milestone checkpoint on:
#   1. Fixed symmetric SO101StackCubesEnv (20 trials, seeds 0..19, 600 steps @ 30 Hz)
#   2. Universal Offline Validation Metrics (eval_universal_val_metric.py)
# Safe to re-run: skips already completed training runs and already written eval JSONs.
set -Eeuo pipefail

cd "$(dirname "$0")/../.."
PY="${PYTHON_BIN:-.venv/bin/python}"
EVAL_DIR="outputs/eval/shootout_v2_2026_12_08"
mkdir -p "$EVAL_DIR"

export GPU_LOCK=0
export HF_AUTO_UPLOAD=0
export MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

wait_for_vram_mb() {
  local need_mb="$1"
  while true; do
    local free_mb
    free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [[ -n "$free_mb" && "$free_mb" -ge "$need_mb" ]]; then
      log "VRAM check OK: ${free_mb} MiB free >= ${need_mb} MiB needed."
      return 0
    fi
    log "Waiting for VRAM (${free_mb:-?} MiB free < ${need_mb} MiB needed)..."
    sleep 60
  done
}

eval_run_milestones() {
  local run_tag="$1"
  local policy_kind="$2" # smolvla | cosmos3 | evo1
  local run_dir="outputs/train/${run_tag}"
  local specs=()

  if [[ "$policy_kind" == "cosmos3" ]]; then
    for cand in samples_0050000 samples_0200000 minutes_15 minutes_30; do
      if [[ -f "${run_dir}/${cand}/best.safetensors" || -f "${run_dir}/${cand}/best.pt" || -f "${run_dir}/${cand}/last.safetensors" ]]; then
        specs+=("${run_tag}_${cand}=${run_dir}/${cand}")
      fi
    done
    if [[ -f "${run_dir}/best.safetensors" || -f "${run_dir}/best.pt" || -f "${run_dir}/last.safetensors" ]]; then
      specs+=("${run_tag}_best=${run_dir}")
    fi
  else
    for cand in samples_0050000 samples_0200000 samples_0640000 minutes_15 minutes_20 minutes_30 best last; do
      local p="${run_dir}/checkpoints/${cand}/pretrained_model"
      if [[ -d "$p" ]]; then
        specs+=("${run_tag}_${cand}=${p}")
      fi
    done
  fi

  if [[ ${#specs[@]} -eq 0 ]]; then
    log "WARNING: no checkpoints found for ${run_tag} in ${run_dir}"
    return 0
  fi

  local sim_json="${EVAL_DIR}/${run_tag}_sim20.json"
  if [[ ! -f "$sim_json" ]]; then
    log "=== Sim-Eval (20 symmetric trials) for ${run_tag} (${#specs[@]} checkpoints) ==="
    "$PY" scripts/video_vam/eval_sim_stack_cubes.py \
      --checkpoints "${specs[@]}" \
      --num-trials 20 \
      --seed-start 0 \
      --max-steps 600 \
      --exec-horizon 10 \
      --realism training_nominal \
      --out-json "$sim_json" \
      --save-videos-dir "${EVAL_DIR}/videos/${run_tag}" \
      --num-videos 2 || log "ERROR: sim eval failed for ${run_tag}"
  else
    log "Skip sim eval (exists): ${sim_json}"
  fi

  local val_json="${EVAL_DIR}/${run_tag}_val_metrics.json"
  if [[ ! -f "$val_json" ]]; then
    log "=== Offline Val Metrics for ${run_tag} (${#specs[@]} checkpoints) ==="
    "$PY" scripts/video_vam/eval_universal_val_metric.py \
      --checkpoints "${specs[@]}" \
      --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
      --train-episodes 0:44 \
      --val-episodes 44:52 \
      --max-anchors 80 \
      --k-samples 4 \
      --out-json "$val_json" || log "ERROR: val metrics failed for ${run_tag}"
  else
    log "Skip val metrics (exists): ${val_json}"
  fi
}

run_one() {
  local run_tag="$1"
  local script_path="$2"
  local policy_kind="$3"
  local need_vram_mb="${4:-6000}"
  local done_marker="${EVAL_DIR}/${run_tag}.trained"

  if [[ ! -f "$done_marker" ]]; then
    wait_for_vram_mb "$need_vram_mb"
    log "=================================================================="
    log "STARTING ${run_tag} (${script_path})"
    log "=================================================================="
    if bash "$script_path" 2>&1 | tee "${EVAL_DIR}/${run_tag}_train.log"; then
      touch "$done_marker"
      log "COMPLETED TRAINING: ${run_tag}"
    else
      log "FAILED TRAINING: ${run_tag} (continuing to eval partial checkpoints if any)"
    fi
  else
    log "Skip training (done marker exists): ${run_tag}"
  fi

  eval_run_milestones "$run_tag" "$policy_kind"
}

run_one "exp060_smolvla_sim_24d_delta_h4_s25" \
        "scripts/video_vam/experiments/exp060_smolvla_sim_24d_delta_h4_s25.sh" \
        "smolvla" 5500

run_one "exp061_smolvla_sim_24d_delta_vis_attnres_h1" \
        "scripts/video_vam/experiments/exp061_smolvla_sim_24d_delta_vis_attnres_h1.sh" \
        "smolvla" 4500

run_one "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack" \
        "scripts/video_vam/experiments/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack.sh" \
        "smolvla" 6200

run_one "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack" \
        "scripts/video_vam/experiments/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack.sh" \
        "smolvla" 4500

run_one "exp063_c3_edge_sim_256x320_delta_vis_attnres_30m" \
        "scripts/video_vam/experiments/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m.sh" \
        "cosmos3" 13500

run_one "exp064_c3_edge_sim_256x320_delta_h5_s15_30m" \
        "scripts/video_vam/experiments/exp064_c3_edge_sim_256x320_delta_h5_s15_30m.sh" \
        "cosmos3" 13500

run_one "exp065_evo1_sim_24d_delta_vlm_lora_30m" \
        "scripts/video_vam/experiments/exp065_evo1_sim_24d_delta_vlm_lora_30m.sh" \
        "evo1" 12200

log "=================================================================="
log "ALL SHOOTOUT V2 RUNS COMPLETE! Summarizing results..."
log "=================================================================="
"$PY" - <<'PYEOF'
import glob, json, os
rows = []
for p in sorted(glob.glob("outputs/eval/shootout_v2_2026_12_08/*_sim20.json")):
    d = json.load(open(p))
    for r in d.get("results", []):
        rows.append(r)
rows.sort(key=lambda r: (r["stack_rate"], r["lift_rate"], r["grasp_rate"]), reverse=True)
print(f"{'Checkpoint':<62} {'Stack':>6} {'Lift':>6} {'Grasp':>6} {'Dense':>6} {'ms':>6}")
print("-" * 100)
for r in rows:
    print(f"{r['label']:<62} {100*r['stack_rate']:5.1f}% {100*r['lift_rate']:5.1f}% {100*r['grasp_rate']:5.1f}% {r['mean_max_dense_reward']:6.3f} {r['mean_infer_ms']:6.1f}")
PYEOF
