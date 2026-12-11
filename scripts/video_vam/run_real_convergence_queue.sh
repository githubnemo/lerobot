#!/usr/bin/env bash
# Resumable Real-Data Convergence Queue (2026-12-11):
# Trains 5 real-robot cube-stacking policies on Orellius/so101_stack_cubes_full_telemetry (0:52 / 52:60)
# to true DirCos + Sun et al. Quantile-Profile Minimax (M=16) convergence:
#   1. exp085: SmolVLA h=1 + Visual AttnRes + WinnerStack (Delta)
#   2. exp086: SmolVLA h=1 + Visual AttnRes + WinnerStack (Absolute)
#   3. exp087: SmolVLA Multi-Scale 5s + Pose + Temporal AttnRes + Visual AttnRes (Delta)
#   4. exp088: Cosmos 3 Edge Stage 1 video_pred -> Stage 3 Multi-Scale 5s + Poses + Visual AttnRes (Delta)
#   5. exp089: Cosmos 3 Edge h=1 + Visual AttnRes (Delta, fast local sahni baseline)
# Runs automatic SmolVLA health diagnostics (V-SNR, attention heatmaps, attribution) after exp085-087
# and prints a sahni-readiness summary at the end.
set -Eeuo pipefail

cd "$(dirname "$0")/../.."
PY="${PYTHON_BIN:-.venv/bin/python}"
EVAL_DIR="outputs/eval/real_convergence_2026_12_11"
mkdir -p "$EVAL_DIR" outputs/pretrain

export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export GPU_LOCK=0
export HF_AUTO_UPLOAD="${HF_AUTO_UPLOAD:-0}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

run_exp_and_diag() {
  local run_tag="$1"
  local script_path="$2"
  local is_smolvla="$3"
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

  if [[ "$is_smolvla" == "1" ]]; then
    local ckpt="outputs/train/${run_tag}/checkpoints/best_minimax/pretrained_model"
    [[ -d "$ckpt" ]] || ckpt="outputs/train/${run_tag}/checkpoints/last/pretrained_model"
    local diag_out="${EVAL_DIR}/health_${run_tag}"
    if [[ -d "$ckpt" && ! -f "${diag_out}/health_report.json" ]]; then
      log "=== Running SmolVLA Health & V-SNR Audit for ${run_tag} ==="
      "$PY" scripts/video_vam/diagnose_smolvla_health.py \
        --checkpoint "$ckpt" \
        --dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \
        --dataset-revision d7fc3c81f124886f9a1ec4840891660d60691424 \
        --val-episodes 52:60 \
        --save-heatmaps \
        --output-dir "$diag_out" 2>&1 | tee "${EVAL_DIR}/${run_tag}_health.log" || log "WARNING: health audit failed for ${run_tag}"
    fi
  fi
}

# 1. SmolVLA h=1 Delta (real 0:52 / 52:60)
run_exp_and_diag "exp085_smolvla_real_stack_h1_delta_minimax" \
                 "scripts/video_vam/experiments/exp085_smolvla_real_stack_h1_delta_minimax.sh" 1 || true

# 2. SmolVLA h=1 Absolute (real 0:52 / 52:60)
run_exp_and_diag "exp086_smolvla_real_stack_h1_abs_minimax" \
                 "scripts/video_vam/experiments/exp086_smolvla_real_stack_h1_abs_minimax.sh" 1 || true

# 3. SmolVLA Multi-Scale 5s + Pose + Temporal AttnRes + Visual AttnRes Delta (real 0:52 / 52:60)
run_exp_and_diag "exp087_smolvla_real_stack_multiscale_pose_delta_minimax" \
                 "scripts/video_vam/experiments/exp087_smolvla_real_stack_multiscale_pose_delta_minimax.sh" 1 || true

# 4. Cosmos 3 Edge Stage 1 video_pred -> Stage 3 Multi-Scale 5s + Poses + Visual AttnRes Delta
run_exp_and_diag "exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax" \
                 "scripts/video_vam/experiments/exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax.sh" 0 || true

# 5. Cosmos 3 Edge h=1 + Visual AttnRes Delta (fast local sahni RTX 3050 baseline)
run_exp_and_diag "exp089_c3_edge_real_stack_h1_vis_attnres_minimax" \
                 "scripts/video_vam/experiments/exp089_c3_edge_real_stack_h1_vis_attnres_minimax.sh" 0 || true

log "=== Summarizing Real-Data Convergence Queue & sahni Local Deployability ==="
"$PY" - <<'PYEOF' | tee "${EVAL_DIR}/queue_summary.txt"
import json
from pathlib import Path

eval_dir = Path("outputs/eval/real_convergence_2026_12_11")
runs = [
    ("exp085_smolvla_real_stack_h1_delta_minimax", "smolvla"),
    ("exp086_smolvla_real_stack_h1_abs_minimax", "smolvla"),
    ("exp087_smolvla_real_stack_multiscale_pose_delta_minimax", "smolvla"),
    ("exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax", "cosmos3"),
    ("exp089_c3_edge_real_stack_h1_vis_attnres_minimax", "cosmos3"),
]
summary = []
print(f"{'Run':58s} | {'BestStep':>8s} | {'TotStep':>7s} | {'DirCos':>6s} | {'DC-M16':>6s} | {'H1':>6s} | {'F5':>6s} | {'Deployable':>10s}")
print("-" * 125)
for tag, kind in runs:
    rdir = Path("outputs/train") / tag
    ts_path = rdir / "training_summary.json"
    bm_path = rdir / "best_metrics.json"
    if not ts_path.is_file():
        print(f"{tag:58s} | MISSING (not finished)")
        continue
    ts = json.loads(ts_path.read_text())
    bm = json.loads(bm_path.read_text()) if bm_path.is_file() else ts.get("best_metrics", {})
    if kind == "smolvla":
        ckpt_ok = (rdir / "checkpoints" / "best_minimax" / "pretrained_model" / "model.safetensors").is_file()
        h1 = bm.get("val_h1", 0.0)
        f5 = bm.get("val_first5", 0.0)
        dc = bm.get("val_dir_cos", ts.get("best_val_dir_cos", 0.0))
        dcm = bm.get("val_dir_cos_mean_m", 0.0)
    else:
        ckpt_ok = (rdir / "best_minimax" / "best.safetensors").is_file() and (rdir / "best_minimax" / "config.json").is_file()
        h1 = bm.get("val_h1", 0.0)
        f5 = bm.get("val_first5", 0.0)
        dc = bm.get("val_dir_cos", ts.get("best_val_dir_cos", 0.0))
        dcm = bm.get("val_dir_cos_mean_m", 0.0)
    row = {
        "run_tag": tag,
        "kind": kind,
        "best_step": ts.get("best_step"),
        "total_steps": ts.get("total_steps"),
        "best_dircos_step": ts.get("best_dircos_step"),
        "val_dir_cos": dc,
        "val_dir_cos_mean_m": dcm,
        "val_h1": h1,
        "val_first5": f5,
        "sahni_deployable": ckpt_ok,
    }
    health_path = eval_dir / f"health_{tag}" / "health_report.json"
    if health_path.is_file():
        hr = json.loads(health_path.read_text())
        row["r_vis_vs_state"] = hr.get("jacobian", {}).get("r_vis_vs_state")
    summary.append(row)
    print(f"{tag:58s} | {str(row['best_step']):>8s} | {str(row['total_steps']):>7s} | {dc:6.3f} | {dcm:6.3f} | {h1:6.3f} | {f5:6.3f} | {'OK' if ckpt_ok else 'CHECK':>10s}")

(eval_dir / "queue_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PYEOF
log "ALL DONE! Summary written to ${EVAL_DIR}/queue_summary.json"
