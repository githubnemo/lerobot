#!/usr/bin/env bash
# exp040d (Stage 2 of exp040 Two-Stage Cosmos 3 Edge L20, 256x320, h=1, 24-D, ABSOLUTE actions, EMA):
# Supersedes exp040c (which ran at 2,763 flow-smp/s to step 2500 before hitting KeyError: 'checkpoints' in run_artifacts.py, now fixed).
# Runs 20,000 steps (55+ epochs / 1.28M samples) pure SmolExpert on the already-dumped 24.85 GB
# K=4 adapted Cosmos 3 features (outputs/cache/exp040_c3_edge_sim_256x320_feats) using np.memmap (<2 GB RAM).
# Target host: abakus RTX 4090 (24 GB) — ~10 min wall-clock!
set -Eeuo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_TRITON_SWIGLU=0

PY="${PYTHON_BIN:-.venv/bin/python}"
S1_DIR="outputs/train/exp040_c3_edge_sim_256x320_abs_stage1"
FEAT_DIR="outputs/cache/exp040_c3_edge_sim_256x320_feats"
S2_DIR="outputs/train/exp040d_c3_edge_sim_256x320_abs_stage2"
LORA_W="${S1_DIR}/last_backbone_lora.safetensors"
if [[ ! -f "$LORA_W" ]]; then
  LORA_W="${S1_DIR}/best_backbone_lora.safetensors"
fi

echo "=== [exp040d] Stage 2: 20,000-step (55+ ep / 1.28M) Pure SmolExpert + EMA on Adapted Features ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --cached-features-dir "$FEAT_DIR" \
  --feature-token-dropout 0.05 \
  --feature-jitter-std 0.01 \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --compile-loss \
  --compile-mode default \
  --triton-kernels \
  --num-flow-timesteps 2 \
  --use-ema \
  --num-steps 3 \
  --val-flow-num-t 4 \
  --lr 3e-4 \
  --batch-size 64 \
  --grad-accum-steps 1 \
  --warmup-steps 500 \
  --val-every 2500 \
  --patience 999 \
  --min-steps 2500 \
  --max-steps 20000 \
  --max-train-seconds 960 \
  --select-metric val_first5 \
  --seed 42 \
  --overwrite \
  --output-dir "$S2_DIR"

echo "=== [exp040d] Packaging self-contained VideoVAMPolicy deployment config in ${S2_DIR} ==="
"$PY" -c "
import json, shutil
from pathlib import Path
s1 = Path('${S1_DIR}')
s2 = Path('${S2_DIR}')
lora_src = Path('${LORA_W}')
lora_dst = s2 / 'best_backbone_lora.safetensors'
shutil.copy2(lora_src, lora_dst)
cfg = json.loads((s1 / 'config.json').read_text())
cfg['cosmos3_lora_weights'] = str(lora_dst.resolve())
(s2 / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
print('Packaged self-contained VideoVAMPolicy config ->', s2 / 'config.json')
"
echo "=== [exp040d] DONE ==="
