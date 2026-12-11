#!/usr/bin/env bash
# Resumable Step 1 (280-ep wrist-only sim dataset + exp071 h=1 sanity check)
# & Step 2 (exp072-exp075 SmolVLA Multi-Scale Pose + Plucker Rays + Zero-Init Temporal AttnRes + VLM LoRA).
# Evaluates every run on 50 held-out symmetric trials (seeds 0..49) in SO101StackCubes-v0.
set -Eeuo pipefail

cd "$(dirname "$0")/../.."
PY="${PYTHON_BIN:-.venv/bin/python}"
EVAL_DIR="outputs/eval/temporal_v1_2026_12_09"
mkdir -p "$EVAL_DIR"

export GPU_LOCK=0
export HF_AUTO_UPLOAD=0
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Step 1a: Generate 280 verified wrist-only MuJoCo stacking demos (seeds 5000+, disjoint from 0..49)
DS_DIR="outputs/datasets/so101_stack_cubes_sim_ik"
if [[ ! -f "${EVAL_DIR}/sim280.generated" ]]; then
  log "=== GENERATING 280 VERIFIED WRIST-ONLY SIM STACKING DEMOS (${DS_DIR}) ==="
  rm -rf "$DS_DIR"
  "$PY" scripts/video_vam/generate_sim_stack_demos.py \
    --num-episodes 280 \
    --seed-start 5000 \
    --realism training_nominal \
    --vcodec h264 \
    --output-dir "$DS_DIR" \
    --repo-id local/so101_stack_cubes_sim_ik \
    --summary-json "${EVAL_DIR}/sim280_summary.json" 2>&1 | tee "${EVAL_DIR}/sim280_gen.log"
  touch "${EVAL_DIR}/sim280.generated"
  log "COMPLETED 280-EP DATASET GENERATION"
else
  log "Skip dataset generation (done marker exists): ${DS_DIR}"
fi

run_smol_exp() {
  local run_tag="$1"
  local script_path="$2"
  local done_marker="${EVAL_DIR}/${run_tag}.trained"

  if [[ ! -f "$done_marker" ]]; then
    log "=================================================================="
    log "STARTING ${run_tag} (${script_path})"
    log "=================================================================="
    if bash "$script_path" 2>&1 | tee "${EVAL_DIR}/${run_tag}_train.log"; then
      touch "$done_marker"
      log "COMPLETED TRAINING: ${run_tag}"
    else
      log "FAILED TRAINING: ${run_tag}"
    fi
  else
    log "Skip training (done): ${run_tag}"
  fi

  local sim_json="${EVAL_DIR}/${run_tag}_sim50.json"
  if [[ ! -f "$sim_json" ]]; then
    local specs=()
    for cand in minutes_15 minutes_18 samples_0640000 last; do
      local p="outputs/train/${run_tag}/checkpoints/${cand}/pretrained_model"
      [[ -d "$p" ]] && specs+=("${run_tag}_${cand}=${p}")
    done
    if [[ ${#specs[@]} -gt 0 ]]; then
      log "=== 50-Trial Symmetric Eval for ${run_tag} (${#specs[@]} ckpts) ==="
      "$PY" scripts/video_vam/eval_sim_stack_cubes.py \
        --checkpoints "${specs[@]}" \
        --num-trials 50 \
        --seed-start 0 \
        --max-steps 600 \
        --exec-horizon 10 \
        --realism training_nominal \
        --out-json "$sim_json" \
        --save-videos-dir "${EVAL_DIR}/videos/${run_tag}" \
        --num-videos 3 || log "ERROR: sim50 failed for ${run_tag}"
    fi
  else
    log "Skip sim50 (exists): ${sim_json}"
  fi
}

# Step 1b: h=1 SmolVLA sanity check on 250 sim demos
run_smol_exp "exp071_smolvla_sim250_h1_vis_attnres_lownoise" \
             "scripts/video_vam/experiments/exp071_smolvla_sim250_h1_vis_attnres_lownoise.sh"

# Step 2a: SmolVLA multi-scale pose + Temporal AttnRes on 44 real2sim demos
run_smol_exp "exp072_smolvla_real44_multiscale_pose_temporal_attnres" \
             "scripts/video_vam/experiments/exp072_smolvla_real44_multiscale_pose_temporal_attnres.sh"

# Step 2b: + 3D FK Plucker rays on 44 real2sim demos
run_smol_exp "exp073_smolvla_real44_multiscale_pose_plucker_temporal_attnres" \
             "scripts/video_vam/experiments/exp073_smolvla_real44_multiscale_pose_plucker_temporal_attnres.sh"

# Step 2c: Multi-scale pose + Plucker rays + Temporal AttnRes on 250 sim demos (vs exp071!)
run_smol_exp "exp074_smolvla_sim250_multiscale_pose_plucker_temporal_attnres" \
             "scripts/video_vam/experiments/exp074_smolvla_sim250_multiscale_pose_plucker_temporal_attnres.sh"

# Step 2d: + Upper-VLM LoRA (L8..15) on 250 sim demos
run_smol_exp "exp075_smolvla_sim250_multiscale_pose_plucker_vlm_lora" \
             "scripts/video_vam/experiments/exp075_smolvla_sim250_multiscale_pose_plucker_vlm_lora.sh"

log "=== TEMPORAL V1 (STEP 1 + STEP 2) COMPLETE ==="
