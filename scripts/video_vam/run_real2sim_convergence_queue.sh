#!/usr/bin/env bash
# Resumable Background Queue: Real2Sim-Only (0:44 train / 44:52 val) val_dir_cos Convergence Shootout
#   1. exp082: SmolVLA h=1 + Visual AttnRes + low noise (0.5 deg / 5%) -> val_dir_cos convergence
#   2. exp083: SmolVLA multi-scale (-150,-75,-30,-10,0) + pose + Temporal AttnRes + Visual AttnRes + low noise -> val_dir_cos convergence
#   3. Stage 1 pretrain: Cosmos 3 Edge native video_pred LoRA on real2sim (1000 steps)
#   4. exp084: Cosmos 3 Edge Stage 1 -> Stage 3 (log 5s + poses + Visual AttnRes [10,15,20]) -> val_dir_cos convergence
# Each finished run is evaluated on 50 held-out symmetric MuJoCo trials (seeds 0..49) in SO101StackCubes-v0.
set -Eeuo pipefail

cd "$(dirname "$0")/../.."
PY="${PYTHON_BIN:-.venv/bin/python}"
EVAL_DIR="outputs/eval/real2sim_convergence_2026_12_10"
mkdir -p "$EVAL_DIR" outputs/pretrain

export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export GPU_LOCK=0
export HF_AUTO_UPLOAD=0
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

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
      return 1
    fi
  else
    log "Skip training (done): ${run_tag}"
  fi

  local sim_json="${EVAL_DIR}/${run_tag}_sim50.json"
  if [[ ! -f "$sim_json" ]]; then
    local specs=()
    for cand in minutes_15 minutes_30 samples_0640000 last; do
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
        --num-videos 3 2>&1 | tee "${EVAL_DIR}/${run_tag}_sim50.log" || log "ERROR: sim50 failed for ${run_tag}"
    fi
  else
    log "Skip sim50 (exists): ${sim_json}"
  fi
}

# 1. SmolVLA h=1 to val_dir_cos convergence on real2sim
run_smol_exp "exp082_smolvla_real44_h1_vis_attnres_lownoise_conv" \
             "scripts/video_vam/experiments/exp082_smolvla_real44_h1_vis_attnres_lownoise_conv.sh" || true

# 2. SmolVLA multi-scale + pose + Visual AttnRes to val_dir_cos convergence on real2sim
run_smol_exp "exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv" \
             "scripts/video_vam/experiments/exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv.sh" || true

# 3. Cosmos 3 Edge Stage 1 native video_pred LoRA on real2sim
S1_DIR="outputs/pretrain/c3_real44_stage1_videopred"
if [[ ! -f "${S1_DIR}/stage1_backbone_lora.safetensors" ]]; then
  log "=================================================================="
  log "STARTING PRETRAIN STAGE 1 (real2sim video_pred LoRA -> ${S1_DIR})"
  log "=================================================================="
  "$PY" scripts/video_vam/pretrain_cosmos3_temporal.py \
    --stage video_pred \
    --output-dir "$S1_DIR" \
    --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
    --dataset-repo-id local/so101_stack_cubes_real2sim \
    --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
    --train-episodes 0:44 \
    --val-episodes 44:52 \
    --train-stride 1 \
    --val-stride 15 \
    --history-offsets=-150,-75,-30,-10,0 \
    --prompt "Stack the cubes on top of each other" \
    --image-height 256 \
    --image-width 320 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --lora-pathway gen_only \
    --batch-size 8 \
    --grad-accum-steps 2 \
    --lr 1e-4 \
    --warmup-steps 80 \
    --max-steps 1000 \
    --val-every 200 \
    --patience 10 \
    --seed 42 \
    --overwrite 2>&1 | tee "${EVAL_DIR}/pretrain_stage1_real44_videopred.log"
else
  log "Skip Stage 1 pretrain (exists): ${S1_DIR}/stage1_backbone_lora.safetensors"
fi

# 4. Cosmos 3 Edge Stage 1 -> Stage 3 to val_dir_cos convergence on real2sim
C3_TAG="exp084_c3_edge_real44_stage1_to_3_videopred_conv"
C3_SCRIPT="scripts/video_vam/experiments/${C3_TAG}.sh"
C3_DONE="${EVAL_DIR}/${C3_TAG}.trained"
if [[ ! -f "$C3_DONE" ]]; then
  log "=================================================================="
  log "STARTING ${C3_TAG} (${C3_SCRIPT})"
  log "=================================================================="
  if bash "$C3_SCRIPT" 2>&1 | tee "${EVAL_DIR}/${C3_TAG}_train.log"; then
    touch "$C3_DONE"
    log "COMPLETED TRAINING: ${C3_TAG}"
  else
    log "FAILED TRAINING: ${C3_TAG}"
  fi
else
  log "Skip training (done): ${C3_TAG}"
fi

C3_SIM_JSON="${EVAL_DIR}/${C3_TAG}_sim50.json"
if [[ ! -f "$C3_SIM_JSON" ]]; then
  specs=()
  for cand in samples_0050000 samples_0200000 minutes_15 minutes_30; do
    p="outputs/train/${C3_TAG}/${cand}"
    [[ -f "${p}/best.safetensors" ]] && specs+=("${C3_TAG}_${cand}=${p}")
  done
  if [[ -f "outputs/train/${C3_TAG}/best.safetensors" ]]; then
    specs+=("${C3_TAG}_best=outputs/train/${C3_TAG}")
  fi
  if [[ ${#specs[@]} -gt 0 ]]; then
    log "=== 50-Trial Symmetric Eval for ${C3_TAG} (${#specs[@]} ckpts) ==="
    "$PY" scripts/video_vam/eval_sim_stack_cubes.py \
      --checkpoints "${specs[@]}" \
      --num-trials 50 \
      --seed-start 0 \
      --max-steps 600 \
      --exec-horizon 10 \
      --realism training_nominal \
      --out-json "$C3_SIM_JSON" \
      --save-videos-dir "${EVAL_DIR}/videos/${C3_TAG}" \
      --num-videos 3 2>&1 | tee "${EVAL_DIR}/${C3_TAG}_sim50.log" || log "ERROR: sim50 failed for ${C3_TAG}"
  fi
else
  log "Skip sim50 (exists): ${C3_SIM_JSON}"
fi

log "=== REAL2SIM CONVERGENCE QUEUE (exp082-exp084) COMPLETE ==="
