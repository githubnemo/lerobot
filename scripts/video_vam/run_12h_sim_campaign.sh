#!/usr/bin/env bash
# Autonomous 12-Hour Scientific Simulation Campaign Orchestrator (abakus RTX 4090).
# Resumable: skips any eval JSON or completed checkpoint already present!
# Never stalls GPU waiting on slow HF Hub downloads (evo1 runs once InternVL3-1B-hf is cached).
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
    echo "[campaign] SKIP eval ${label}: checkpoint not found at ${ckpt}"
    return 0
  fi
  if [[ ! -f "${SIM_DIR}/${label}_sim20.json" ]]; then
    echo ">>> [campaign] 20-trial MuJoCo eval: ${label} (${ckpt})"
    "$PY" scripts/video_vam/eval_sim_stack_cubes.py \
      --checkpoints "${label}=${ckpt}" \
      --num-trials 20 --seed-start 0 --max-steps 600 --exec-horizon 10 \
      --realism training_nominal --randomize \
      --task "Stack the cubes on top of each other" \
      --out-json "${SIM_DIR}/${label}_sim20.json" \
      --save-videos-dir "${SIM_DIR}/videos" --num-videos "${num_vids}" \
      2>&1 | tee "outputs/campaign_logs/${label}_sim20.log" || echo "[campaign] WARN sim eval failed for ${label}"
  fi
  if [[ ! -f "${VAL_DIR}/${label}_uval.json" ]]; then
    echo ">>> [campaign] Universal offline val metric: ${label} (${ckpt})"
    "$PY" scripts/video_vam/eval_universal_val_metric.py \
      --checkpoints "${label}=${ckpt}" \
      --dataset-repo-id local/so101_stack_cubes_real2sim \
      --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
      --val-episodes 44:52 --train-episodes 0:8 \
      --stride 25 --max-anchors 100 --k-samples 8 --batch-size 16 \
      --task "Stack the cubes on top of each other" \
      --out-json "${VAL_DIR}/${label}_uval.json" \
      2>&1 | tee "outputs/campaign_logs/${label}_uval.log" || echo "[campaign] WARN uval failed for ${label}"
  fi
}

update_correlation() {
  echo ">>> [campaign] Updating live Spearman/Kendall correlation table..."
  "$PY" scripts/video_vam/eval_universal_val_metric.py \
    --correlate-with-sim "$SIM_DIR" "$VAL_DIR" \
    2>&1 | tee "${VAL_DIR}/live_correlation_table.md" || true
}

# 1. Clean post-pos_v-fix evals of real-trained baselines + exp040 Cosmos 3 Stage 1
eval_ckpt "exp030_real_24d_abs_20k"  "outputs/train/exp030_smolvla_v2_stack_h1_24d_telemetry_20k/checkpoints/020000/pretrained_model" 0
eval_ckpt "exp036_real_24d_delta_20k" "outputs/train/exp036_smolvla_v2_stack_h1_24d_delta_20k/checkpoints/last/pretrained_model" 0
eval_ckpt "exp040_c3_256x320_abs_s1_best" "outputs/train/exp040_c3_edge_sim_256x320_abs_stage1" 2
update_correlation

# 2. Run exp040d Cosmos 3 Edge Stage 2 (55+ ep / 1.28M on memmapped 24.85 GB adapted features, --compile-mode default, ~15 min!)
if [[ ! -f "outputs/train/exp040d_c3_edge_sim_256x320_abs_stage2/config.json" ]]; then
  echo "=== [campaign] Launching exp040d (Cosmos 3 Edge Stage 2, 20k steps, memmap, Inductor default) ==="
  if ! bash scripts/video_vam/experiments/exp040d_c3_edge_sim_256x320_abs_stage2.sh 2>&1 | tee outputs/exp040d_launch.log; then
    echo "[campaign] ERROR: exp040d failed (see outputs/exp040d_launch.log)"
  fi
fi
if [[ -f "outputs/train/exp040d_c3_edge_sim_256x320_abs_stage2/config.json" ]]; then
  eval_ckpt "exp040d_c3_256x320_abs_s2_best" "outputs/train/exp040d_c3_edge_sim_256x320_abs_stage2" 2
  eval_ckpt "exp040d_c3_256x320_abs_s2_last" "outputs/train/exp040d_c3_edge_sim_256x320_abs_stage2/last.safetensors" 1
  update_correlation
fi

# 2b. Run exp040e Regularized 1-Stage Cosmos 3 Edge 256x320 DELTA actions (reuses 3.5 GB WanVAE cache, ~5 min!)
if [[ ! -f "outputs/train/exp040e_c3_edge_sim_256x320_delta_1500/config.json" ]]; then
  echo "=== [campaign] Launching exp040e (Cosmos 3 Edge 256x320 1-Stage DELTA, 1500 steps) ==="
  if ! bash scripts/video_vam/experiments/exp040e_c3_edge_sim_256x320_delta_1500.sh 2>&1 | tee outputs/exp040e_launch.log; then
    echo "[campaign] ERROR: exp040e failed (see outputs/exp040e_launch.log)"
  fi
fi
if [[ -f "outputs/train/exp040e_c3_edge_sim_256x320_delta_1500/config.json" ]]; then
  eval_ckpt "exp040e_c3_256x320_delta_best" "outputs/train/exp040e_c3_edge_sim_256x320_delta_1500" 2
  eval_ckpt "exp040e_c3_256x320_delta_last" "outputs/train/exp040e_c3_edge_sim_256x320_delta_1500/last.safetensors" 1
  update_correlation
fi

# 2c. Run exp040f Cosmos 3 Edge 256x320 DELTA with FIXED FP32-shadow PowerLawEMA (~4 min!)
if [[ ! -f "outputs/train/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500/config.json" ]]; then
  echo "=== [campaign] Launching exp040f (Cosmos 3 Edge 256x320 DELTA, FIXED FP32 EMA) ==="
  if ! bash scripts/video_vam/experiments/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500.sh 2>&1 | tee outputs/exp040f_launch.log; then
    echo "[campaign] ERROR: exp040f failed (see outputs/exp040f_launch.log)"
  fi
fi
if [[ -f "outputs/train/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500/config.json" ]]; then
  eval_ckpt "exp040f_c3_256x320_delta_fp32ema_best" "outputs/train/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500" 1
  eval_ckpt "exp040f_c3_256x320_delta_fp32ema_last" "outputs/train/exp040f_c3_edge_sim_256x320_delta_fp32ema_1500/last.safetensors" 2
  update_correlation
fi

# 3. Run exp043d XVLA (Florence-2-large 0.90B Soft-Prompt + Action-Head adaptation, BS 32, ~25 min)
if [[ ! -d "outputs/train/exp043d_xvla_sim_stack_24d_softprompt_25m/checkpoints/last/pretrained_model" ]]; then
  echo "=== [campaign] Launching exp043d (XVLA Florence-2 Soft-Prompt + Action-Head, BS 32) ==="
  if ! bash scripts/video_vam/experiments/exp043d_xvla_sim_stack_24d_softprompt_25m.sh 2>&1 | tee outputs/exp043d_launch.log; then
    echo "[campaign] ERROR: exp043d failed (see outputs/exp043d_launch.log)"
  fi
fi
if [[ -d "outputs/train/exp043d_xvla_sim_stack_24d_softprompt_25m/checkpoints/last/pretrained_model" ]]; then
  eval_ckpt "exp043d_xvla_24d_best" "outputs/train/exp043d_xvla_sim_stack_24d_softprompt_25m/checkpoints/best/pretrained_model" 1
  eval_ckpt "exp043d_xvla_24d_last" "outputs/train/exp043d_xvla_sim_stack_24d_softprompt_25m/checkpoints/last/pretrained_model" 2
  update_correlation
fi

# 4. Run Phase 2 & Phase 3 Telemetry + 1-by-1 SmolVLA Upgrade Ablations (exp044..exp055, ~14m each!)
# (Also launches exp042 EVO-1 automatically as soon as InternVL3-1B-hf background prefetch completes!)
EVO1_DONE=0
maybe_run_evo1() {
  if [[ "$EVO1_DONE" == "1" ]]; then return 0; fi
  if [[ -d "outputs/train/exp042_evo1_sim_stack_24d_28m/checkpoints/last/pretrained_model" ]]; then
    EVO1_DONE=1
    return 0
  fi
  if ! tmux has-session -t abakus_hf_prefetch 2>/dev/null; then
    echo "=== [campaign] InternVL3-1B-hf prefetch ready -> Launching exp042 (EVO-1 InternVL3-1B 0.77B) ==="
    if bash scripts/video_vam/experiments/exp042_evo1_sim_stack_24d_28m.sh 2>&1 | tee outputs/exp042_launch.log; then
      eval_ckpt "exp042_evo1_24d_best" "outputs/train/exp042_evo1_sim_stack_24d_28m/checkpoints/best/pretrained_model" 1
      eval_ckpt "exp042_evo1_24d_last" "outputs/train/exp042_evo1_sim_stack_24d_28m/checkpoints/last/pretrained_model" 2
      update_correlation
    else
      echo "[campaign] ERROR: exp042 failed (see outputs/exp042_launch.log)"
    fi
    EVO1_DONE=1
  fi
}

SMOLVLA_EXPS=(
  "exp044_smolvla_sim_6d_pos_20k"
  "exp045b_smolvla_sim_48d_full_20k"
  "exp046_smolvla_sim_24d_factorized_4tok_20k"
  "exp047_smolvla_sim_24d_telemetry_adarms_20k"
  "exp048_smolvla_sim_24d_ema_20k"
  "exp048b_smolvla_sim_24d_ema_fp32_20k"
  "exp049_smolvla_sim_24d_gated_attn_20k"
  "exp050_smolvla_sim_24d_value_res_20k"
  "exp051_smolvla_sim_24d_adarms_zero_20k"
  "exp052_smolvla_sim_24d_block_attnres_20k"
  "exp053_smolvla_sim_24d_spatial_2d_bias_20k"
  "exp054_smolvla_sim_24d_vlm_lora_l8_20k"
  "exp055_smolvla_sim_24d_muon_20k"
)

for tag in "${SMOLVLA_EXPS[@]}"; do
  maybe_run_evo1
  if [[ ! -d "outputs/train/${tag}/checkpoints/last/pretrained_model" ]]; then
    echo "=== [campaign] Launching ${tag} ==="
    if ! bash "scripts/video_vam/experiments/${tag}.sh" 2>&1 | tee "outputs/${tag}_launch.log"; then
      echo "[campaign] ERROR: ${tag} failed (see outputs/${tag}_launch.log)"
    fi
  fi
  if [[ -d "outputs/train/${tag}/checkpoints/last/pretrained_model" ]]; then
    eval_ckpt "${tag}_10k" "outputs/train/${tag}/checkpoints/010000/pretrained_model" 0
    eval_ckpt "${tag}_step20k" "outputs/train/${tag}/checkpoints/020000/pretrained_model" 1
    update_correlation
  fi
done

maybe_run_evo1
echo "=== [campaign] PHASES 1-3 COMPLETE at $(date) ==="
update_correlation
