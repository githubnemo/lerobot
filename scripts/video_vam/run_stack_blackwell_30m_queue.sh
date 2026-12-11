#!/usr/bin/env bash
# Autonomous RunPod background queue for 3x 30-min Blackwell policies on
# Orellius/so101_stack_cubes_full_telemetry@d7fc3c81f124886f9a1ec4840891660d60691424:
#   1. exp023: SmolVLA base (h=1, BS=64, Triton RoPE + F.rms_norm + torch.compile + fused AdamW)
#   2. exp024: Cosmos 3 Edge L20 Joint Action-LoRA (h=1, no grad_ckpt, BS=32x2, Triton + fused AdamW)
#   3. exp025: Cosmos 3 Edge L20 Joint Action-LoRA (h=3 rand-FPS, no grad_ckpt, BS=32x2, Triton + fused AdamW)
#
# Designed to run detached inside tmux on the RunPod pod itself so the user's laptop can close.
# After each run: auto-uploads weights to HF Hub (Orellius/...), runs the 5-metric held-out stress
# suite on episodes 52..59, uploads stress_eval_52_60.json + training log to the HF repo, and
# finally self-terminates ONLY this pod (POD_ID) via RunPod API (with a 150-min safety watchdog).
set -uo pipefail

if [[ -f "${HOME}/.env.ml" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/.env.ml"
fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$REPO_ROOT"

PYTHON="${VAM_VENV:-${REPO_ROOT}/.venv}/bin/python"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1
export PYTHONUNBUFFERED=1
export VAM_CACHE_DIR="${VAM_CACHE_DIR:-/workspace/.cache/video-vam}"
export HF_AUTO_UPLOAD=1
export HF_UPLOAD_OWNER="Orellius"

DATASET_REPO="Orellius/so101_stack_cubes_full_telemetry"
DATASET_REV="d7fc3c81f124886f9a1ec4840891660d60691424"
TASK_TEXT="Stack the cubes on top of each other"
POD_ID="${TARGET_POD_ID:-${RUNPOD_POD_ID:-3wzzyp7owhj76j}}"
AUTO_TERMINATE="${AUTO_TERMINATE_POD:-1}"
WATCHDOG_SECONDS="${WATCHDOG_SECONDS:-9000}"

mkdir -p outputs/logs
QUEUE_LOG="outputs/logs/stack_blackwell_30m_queue_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$QUEUE_LOG") 2>&1

terminate_this_pod() {
  local reason="${1:-completed}"
  if [[ "$AUTO_TERMINATE" != "1" ]]; then
    echo "[queue] AUTO_TERMINATE_POD=$AUTO_TERMINATE — skipping pod termination ($reason)."
    return 0
  fi
  if [[ -z "$POD_ID" ]]; then
    echo "[queue] WARNING: POD_ID empty — cannot self-terminate."
    return 1
  fi
  echo "[queue] Self-terminating RunPod pod ${POD_ID} (reason=${reason}) at $(date -u +%Y-%m-%dT%H:%M:%SZ)..."
  "$PYTHON" scripts/video_vam/runpod/provision_5090.py terminate --pod-id "$POD_ID" || true
}

upload_extra_file() {
  local repo_id="$1"
  local local_path="$2"
  local path_in_repo="$3"
  [[ -f "$local_path" ]] || return 0
  "$PYTHON" - "$repo_id" "$local_path" "$path_in_repo" <<'PY'
import os, sys
from huggingface_hub import HfApi
repo_id, local_path, path_in_repo = sys.argv[1], sys.argv[2], sys.argv[3]
token = os.environ.get("HF_TOKEN") or None
api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
api.upload_file(
    path_or_fileobj=local_path,
    path_in_repo=path_in_repo,
    repo_id=repo_id,
    repo_type="model",
    commit_message=f"Add {path_in_repo}",
)
print(f"[hf] Uploaded {local_path} -> {repo_id}:{path_in_repo}")
PY
}

run_eval_and_upload_extras() {
  local run_tag="$1"
  local policy_type="$2"
  local ckpt_path="$3"
  local repo_id="$4"

  local eval_json="outputs/train/${run_tag}/stress_eval_52_60.json"
  echo "[queue] Running 5-metric held-out stress eval (${policy_type}) on episodes 52:60 for ${run_tag}..."
  if [[ -e "$ckpt_path" ]]; then
    "$PYTHON" scripts/video_vam/eval_stress_suite.py \
      --policy-type "$policy_type" \
      --checkpoint "$ckpt_path" \
      --dataset-repo-id "$DATASET_REPO" \
      --dataset-revision "$DATASET_REV" \
      --episodes "52:60" \
      --eval-stride 15 \
      --task "$TASK_TEXT" \
      --output-json "$eval_json" || echo "[queue] WARNING: stress eval failed for ${run_tag}"
  else
    echo "[queue] WARNING: checkpoint path missing for eval: ${ckpt_path}"
  fi

  upload_extra_file "$repo_id" "$eval_json" "stress_eval_52_60.json" || true
  local latest_log
  latest_log="$(ls -1t outputs/logs/${run_tag}_*.log 2>/dev/null | head -n1 || true)"
  if [[ -n "$latest_log" ]]; then
    upload_extra_file "$repo_id" "$latest_log" "training.log" || true
  fi
}

# Safety hard-cap watchdog so the pod can never bill indefinitely if anything hangs
WATCHDOG_PID=""
if [[ "$AUTO_TERMINATE" == "1" ]]; then
  (
    sleep "$WATCHDOG_SECONDS"
    echo "[watchdog] Hard cap ${WATCHDOG_SECONDS}s reached — terminating pod ${POD_ID}"
    "$PYTHON" scripts/video_vam/runpod/provision_5090.py terminate --pod-id "$POD_ID" || true
  ) &
  WATCHDOG_PID=$!
fi

cleanup() {
  if [[ -n "$WATCHDOG_PID" ]]; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "========================================================================"
echo "[queue] Starting autonomous 3x 30-min Blackwell training queue"
echo "[queue] Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[queue] Pod ID:    ${POD_ID} (auto_terminate=${AUTO_TERMINATE}, watchdog=${WATCHDOG_SECONDS}s)"
echo "[queue] GPU:       $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n1)"
echo "========================================================================"

# ------------------------------------------------------------------------------
# 1. exp023: SmolVLA base (h=1, 30 min)
# ------------------------------------------------------------------------------
echo ""
echo "[queue] >>> [1/3] Launching exp023_smolvla_stack_h1_blackwell_30m (30 min)"
if bash scripts/video_vam/experiments/exp023_smolvla_stack_h1_blackwell_30m.sh; then
  echo "[queue] [1/3] exp023 finished cleanly."
else
  echo "[queue] WARNING: [1/3] exp023 exited non-zero ($?); attempting checkpoint upload + eval anyway."
  "$PYTHON" scripts/video_vam/push_checkpoint_to_hf.py \
    --run-dir "outputs/train/exp023_smolvla_stack_h1_blackwell_30m" \
    --repo-id "Orellius/so101_exp023_smolvla_stack_h1_30m" || true
fi
run_eval_and_upload_extras \
  "exp023_smolvla_stack_h1_blackwell_30m" \
  "smolvla" \
  "outputs/train/exp023_smolvla_stack_h1_blackwell_30m/checkpoints/last/pretrained_model" \
  "Orellius/so101_exp023_smolvla_stack_h1_30m"

# ------------------------------------------------------------------------------
# 2. exp024: Cosmos 3 Edge L20 Joint Action-LoRA (h=1, 30 min)
# ------------------------------------------------------------------------------
echo ""
echo "[queue] >>> [2/3] Launching exp024_c3_edge_stack_h1_blackwell_30m (30 min)"
if bash scripts/video_vam/experiments/exp024_c3_edge_stack_h1_blackwell_30m.sh; then
  echo "[queue] [2/3] exp024 finished cleanly."
else
  echo "[queue] WARNING: [2/3] exp024 exited non-zero ($?); attempting checkpoint upload + eval anyway."
  "$PYTHON" scripts/video_vam/push_checkpoint_to_hf.py \
    --run-dir "outputs/train/exp024_c3_edge_stack_h1_blackwell_30m" \
    --repo-id "Orellius/so101_exp024_c3_edge_stack_h1_30m" || true
fi
run_eval_and_upload_extras \
  "exp024_c3_edge_stack_h1_blackwell_30m" \
  "video_vam" \
  "outputs/train/exp024_c3_edge_stack_h1_blackwell_30m" \
  "Orellius/so101_exp024_c3_edge_stack_h1_30m"

# ------------------------------------------------------------------------------
# 3. exp025: Cosmos 3 Edge L20 Joint Action-LoRA (h=3 rand-FPS, 30 min)
# ------------------------------------------------------------------------------
echo ""
echo "[queue] >>> [3/3] Launching exp025_c3_edge_stack_h3_blackwell_30m (30 min)"
if bash scripts/video_vam/experiments/exp025_c3_edge_stack_h3_blackwell_30m.sh; then
  echo "[queue] [3/3] exp025 finished cleanly."
else
  echo "[queue] WARNING: [3/3] exp025 exited non-zero ($?); attempting checkpoint upload + eval anyway."
  "$PYTHON" scripts/video_vam/push_checkpoint_to_hf.py \
    --run-dir "outputs/train/exp025_c3_edge_stack_h3_blackwell_30m" \
    --repo-id "Orellius/so101_exp025_c3_edge_stack_h3_30m" || true
fi
run_eval_and_upload_extras \
  "exp025_c3_edge_stack_h3_blackwell_30m" \
  "video_vam" \
  "outputs/train/exp025_c3_edge_stack_h3_blackwell_30m" \
  "Orellius/so101_exp025_c3_edge_stack_h3_30m"

# Upload master queue log to the last repo for full post-mortem traceability
upload_extra_file "Orellius/so101_exp025_c3_edge_stack_h3_30m" "$QUEUE_LOG" "queue_master.log" || true

echo "========================================================================"
echo "[queue] All 3 runs & uploads finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"
sleep 3
terminate_this_pod "all_3_runs_completed"
