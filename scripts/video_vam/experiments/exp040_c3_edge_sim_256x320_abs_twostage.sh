#!/usr/bin/env bash
# exp040 (Two-Stage Cosmos 3 Edge L20, 256x320, h=1, 24-D pos_vel_load_curr, ABSOLUTE actions, EMA):
# Trained on the 52-ep converted MuJoCo dataset (outputs/datasets/so101_stack_cubes_real2sim, 0:44 train / 44:52 val).
#   Stage 1 (~8-10 min): Joint LoRA (r=16, a=32) + K=4 stratified flow matching + BF16 SmolExpert + GPU-resident 256x320 WanVAE cache + EMA
#   Dump    (~2-3 min):  Forward-only K=4 adapted feature cache using Stage 1's trained LoRA
#   Stage 2 (~7-8 min):  20,000 steps (55+ epochs / 1.28M samples matching exp038 SmolVLA!) pure SmolExpert + EMA + token dropout
# Target host: abakus RTX 4090 (24 GB) — runs at ~59 ms (16.9 Hz) on sahni RTX 3050!
set -Eeuo pipefail

export VAM_CACHE_DIR="${VAM_CACHE_DIR:-$HOME/.cache/video-vam}"
export TRITON_DEFAULT_FP_FUSION=1
export LEROBOT_TRITON_KERNELS=1
export LEROBOT_TRITON_FLASH_ATTN=1
export LEROBOT_TRITON_SWIGLU=0

PY="${PYTHON_BIN:-.venv/bin/python}"
S1_DIR="outputs/train/exp040_c3_edge_sim_256x320_abs_stage1"
FEAT_DIR="outputs/cache/exp040_c3_edge_sim_256x320_feats"
S2_DIR="outputs/train/exp040_c3_edge_sim_256x320_abs_stage2"

echo "=== [exp040] Stage 1: Joint Action-LoRA (256x320, h=1, 24-D, ABSOLUTE, K=4 FM, EMA, 10m cap) ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --backbone-prompt "Stack the cubes on top of each other" \
  --online-backbone cosmos3_edge \
  --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
  --backbone-layer 20 \
  --image-height 256 \
  --image-width 320 \
  --state-feature-groups pos_vel_load_curr \
  --history-size 1 \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --no-spatial-crop \
  --precache-vae-latents \
  --vae-aug-passes 6 \
  --train-backbone-lora \
  --backbone-lora-pathway gen_only \
  --backbone-lora-rank 16 \
  --backbone-lora-alpha 32 \
  --no-backbone-grad-checkpointing \
  --compile-dit \
  --compile-loss \
  --compile-mode reduce-overhead \
  --triton-kernels \
  --num-flow-timesteps 4 \
  --use-ema \
  --num-steps 3 \
  --val-flow-num-t 4 \
  --backbone-lora-lr 5e-5 \
  --lr 3e-4 \
  --batch-size 32 \
  --grad-accum-steps 1 \
  --warmup-steps 200 \
  --val-every 500 \
  --patience 999 \
  --min-steps 500 \
  --max-steps 3500 \
  --max-train-seconds 600 \
  --select-metric val_first5 \
  --seed 42 \
  --overwrite \
  --output-dir "$S1_DIR"

LORA_W="${S1_DIR}/last_backbone_lora.safetensors"
if [[ ! -f "$LORA_W" ]]; then
  LORA_W="${S1_DIR}/best_backbone_lora.safetensors"
fi

echo "=== [exp040] Stage 1->2: Dumping K=4 adapted Cosmos 3 features using ${LORA_W} ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --dataset-repo-id local/so101_stack_cubes_real2sim \
  --dataset-root outputs/datasets/so101_stack_cubes_real2sim \
  --train-episodes 0:44 \
  --val-episodes 44:52 \
  --backbone-prompt "Stack the cubes on top of each other" \
  --online-backbone cosmos3_edge \
  --backbone-checkpoint "${VAM_CACHE_DIR}/cosmos3-edge" \
  --backbone-layer 20 \
  --backbone-lora-weights "$LORA_W" \
  --backbone-lora-pathway gen_only \
  --backbone-lora-rank 16 \
  --backbone-lora-alpha 32 \
  --image-height 256 \
  --image-width 320 \
  --state-feature-groups pos_vel_load_curr \
  --history-size 1 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --augment \
  --aug-strategy physics \
  --no-spatial-crop \
  --precache-vae-latents \
  --vae-aug-passes 6 \
  --triton-kernels \
  --batch-size 32 \
  --dump-features-dir "$FEAT_DIR" \
  --dump-aug-passes 4 \
  --seed 42 \
  --overwrite \
  --output-dir "${S1_DIR}_dump_tmp"

echo "=== [exp040] Stage 2: 20,000-step (55+ ep / 1.28M) Pure SmolExpert + EMA on Adapted Features ==="
"$PY" scripts/video_vam/train_smolexpert.py \
  --cached-features-dir "$FEAT_DIR" \
  --feature-token-dropout 0.05 \
  --feature-jitter-std 0.01 \
  --state-offset-aug-deg 5.0 \
  --state-dropout-prob 0.25 \
  --critical-weight 4.0 \
  --idle-weight 0.1 \
  --compile-loss \
  --compile-mode reduce-overhead \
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
  --max-train-seconds 600 \
  --select-metric val_first5 \
  --seed 42 \
  --overwrite \
  --output-dir "$S2_DIR"

echo "=== [exp040] Packaging self-contained VideoVAMPolicy deployment config in ${S2_DIR} ==="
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
echo "=== [exp040] DONE ==="
