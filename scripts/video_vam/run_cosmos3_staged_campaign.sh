#!/usr/bin/env bash
# Resumable Step-3 Orchestrator: Anton's Clean 3-Stage Temporal Pretraining 2x2 Ablation on Cosmos 3 Edge
# Dataset: local/so101_stack_cubes_sim_ik (0:250 train / 250:280 val, wrist-only 5-frame log spacing -150,-75,-30,-10,0).
#   Pretrain A: Stage 1 (video_pred LoRA, 1000 steps)
#   Pretrain B: Stage 2a (state_pred from scratch, withholding q_t, 1000 steps)
#   Pretrain C: Stage 2b (state_pred initialized from Stage 1 LoRA, 1000 steps)
#   Stage 3 SFT + 50-trial symmetric eval (seeds 0..49):
#     exp076: Stage 3 only
#     exp077: Stage 1 -> Stage 3
#     exp078: Stage 2 -> Stage 3
#     exp079: Stage 1 -> Stage 2 -> Stage 3
set -Eeuo pipefail

cd "$(dirname "$0")/../.."
PY="${PYTHON_BIN:-.venv/bin/python}"
EVAL_DIR="outputs/eval/cosmos3_staged_2026_12_09"
mkdir -p "$EVAL_DIR" outputs/pretrain

export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export GPU_LOCK=0
export HF_AUTO_UPLOAD=0
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ---------------------------------------------------------------------------
# Pretraining Stage 1: Native Cosmos 3 video denoising LoRA
# ---------------------------------------------------------------------------
S1_DIR="outputs/pretrain/c3_sim250_stage1_videopred"
if [[ ! -f "${S1_DIR}/stage1_backbone_lora.safetensors" ]]; then
  log "=== PRETRAIN STAGE 1: Native Cosmos 3 video_pred LoRA (${S1_DIR}) ==="
  "$PY" scripts/video_vam/pretrain_cosmos3_temporal.py \
    --stage video_pred \
    --output-dir "$S1_DIR" \
    --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
    --dataset-repo-id local/so101_stack_cubes_sim_ik \
    --dataset-root outputs/datasets/so101_stack_cubes_sim_ik \
    --train-episodes 0:250 \
    --val-episodes 250:280 \
    --train-stride 3 \
    --val-stride 25 \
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
    --overwrite 2>&1 | tee "${EVAL_DIR}/pretrain_stage1_videopred.log"
else
  log "Skip Stage 1 pretrain (exists): ${S1_DIR}/stage1_backbone_lora.safetensors"
fi

# ---------------------------------------------------------------------------
# Pretraining Stage 2a: Past-only state_pred (withholding q_t) from scratch
# ---------------------------------------------------------------------------
S2A_DIR="outputs/pretrain/c3_sim250_stage2_statepred"
if [[ ! -f "${S2A_DIR}/stage2_backbone_lora.safetensors" ]]; then
  log "=== PRETRAIN STAGE 2a: state_pred from scratch (${S2A_DIR}) ==="
  "$PY" scripts/video_vam/pretrain_cosmos3_temporal.py \
    --stage state_pred \
    --output-dir "$S2A_DIR" \
    --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
    --dataset-repo-id local/so101_stack_cubes_sim_ik \
    --dataset-root outputs/datasets/so101_stack_cubes_sim_ik \
    --train-episodes 0:250 \
    --val-episodes 250:280 \
    --train-stride 3 \
    --val-stride 25 \
    --history-offsets=-150,-75,-30,-10,0 \
    --prompt "Stack the cubes on top of each other" \
    --image-height 256 \
    --image-width 320 \
    --backbone-layer 20 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --lora-pathway gen_only \
    --state-offset-aug-deg 0.5 \
    --batch-size 16 \
    --grad-accum-steps 2 \
    --lr 5e-5 \
    --decoder-lr 2e-4 \
    --warmup-steps 80 \
    --max-steps 1000 \
    --val-every 200 \
    --patience 10 \
    --seed 42 \
    --overwrite 2>&1 | tee "${EVAL_DIR}/pretrain_stage2a_statepred.log"
else
  log "Skip Stage 2a pretrain (exists): ${S2A_DIR}/stage2_backbone_lora.safetensors"
fi

# ---------------------------------------------------------------------------
# Pretraining Stage 2b: Past-only state_pred initialized from Stage 1 LoRA
# ---------------------------------------------------------------------------
S2B_DIR="outputs/pretrain/c3_sim250_stage1_2_statepred"
if [[ ! -f "${S2B_DIR}/stage2_backbone_lora.safetensors" ]]; then
  log "=== PRETRAIN STAGE 2b: Stage 1 -> state_pred (${S2B_DIR}) ==="
  "$PY" scripts/video_vam/pretrain_cosmos3_temporal.py \
    --stage state_pred \
    --output-dir "$S2B_DIR" \
    --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
    --init-backbone-lora "${S1_DIR}/stage1_backbone_lora.safetensors" \
    --dataset-repo-id local/so101_stack_cubes_sim_ik \
    --dataset-root outputs/datasets/so101_stack_cubes_sim_ik \
    --train-episodes 0:250 \
    --val-episodes 250:280 \
    --train-stride 3 \
    --val-stride 25 \
    --history-offsets=-150,-75,-30,-10,0 \
    --prompt "Stack the cubes on top of each other" \
    --image-height 256 \
    --image-width 320 \
    --backbone-layer 20 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --lora-pathway gen_only \
    --state-offset-aug-deg 0.5 \
    --batch-size 16 \
    --grad-accum-steps 2 \
    --lr 5e-5 \
    --decoder-lr 2e-4 \
    --warmup-steps 80 \
    --max-steps 1000 \
    --val-every 200 \
    --patience 10 \
    --seed 42 \
    --overwrite 2>&1 | tee "${EVAL_DIR}/pretrain_stage2b_from_s1.log"
else
  log "Skip Stage 2b pretrain (exists): ${S2B_DIR}/stage2_backbone_lora.safetensors"
fi

# ---------------------------------------------------------------------------
# Stage 3 Action SFT + 50-Trial Symmetric Eval Helper
# ---------------------------------------------------------------------------
run_c3_exp() {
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
    for cand in minutes_15 samples_0050000; do
      local p="outputs/train/${run_tag}/${cand}"
      [[ -f "${p}/best.safetensors" ]] && specs+=("${run_tag}_${cand}=${p}")
    done
    if [[ -f "outputs/train/${run_tag}/best.safetensors" ]]; then
      specs+=("${run_tag}_best=outputs/train/${run_tag}")
    fi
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

run_c3_exp "exp076_c3_edge_sim250_stage3_only_multiscale_pose" \
           "scripts/video_vam/experiments/exp076_c3_edge_sim250_stage3_only_multiscale_pose.sh"

run_c3_exp "exp077_c3_edge_sim250_stage1_to_3_videopred" \
           "scripts/video_vam/experiments/exp077_c3_edge_sim250_stage1_to_3_videopred.sh"

run_c3_exp "exp078_c3_edge_sim250_stage2_to_3_statepred" \
           "scripts/video_vam/experiments/exp078_c3_edge_sim250_stage2_to_3_statepred.sh"

run_c3_exp "exp079_c3_edge_sim250_stage1_2_3_full_curriculum" \
           "scripts/video_vam/experiments/exp079_c3_edge_sim250_stage1_2_3_full_curriculum.sh"

log "=== STEP 3 (COSMOS 3 STAGED 2x2 ABLATION: exp076-exp079) COMPLETE ==="
