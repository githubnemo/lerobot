# Abakus Overnight Handoff: Real-Data Convergence (`exp085`–`exp089`) + FLUX 3 Action Sim→Real (`exp090`–`exp091`)

**Date:** 2026-12-11
**Branch:** `feat-video-vam`
**Target Host:** `abakus` (`/home/anton/lerobot-video-vam`, `.venv`, RTX 4090 24 GB)
**Downstream Robot Host (tomorrow):** `sahni` (RTX 3050 8 GB, physical SO-101 `shabby` on `/dev/ttyACM0`, wrist cam `/dev/video0` @ 30 Hz)
**Time Budget:** ~10–12 hours unattended on `abakus`

---

## 1. Where We Stand Right Now

1. **Built-in `DirCos + Sun et al. (arXiv:2611.01565) Quantile-Profile Minimax` is implemented, tested, and wired into both trainers**:
   - Shared module: [`src/lerobot/policies/common/dircos_minimax.py`](../src/lerobot/policies/common/dircos_minimax.py) (`QUANTILE_GRID`, `compute_dircos_quantile_profile`, `QuantileMinimaxTracker`).
   - Unit tests: [`tests/video_vam/test_dircos_minimax.py`](../tests/video_vam/test_dircos_minimax.py) (`2/2` passing).
   - Empirical validation (`scripts/video_vam/eval_quantile_minimax.py`, `N=50` checkpoints across 10 multi-checkpoint runs `exp060`–`067` + `exp082`–`084` on `abakus:outputs/eval/quantile_minimax_2026_12_11/results.json`):
     - **Hybrid `1 − DirCos` (step-wise) + Quantile-Profile Minimax (`M=16`)**: **`3.00 pp` Lift regret** (`5/10` exact best; `3.29 pp` across 7 SmolVLA runs; `2.33 pp` across 3 Cosmos 3 runs).
     - vs. 1-sample `DirCos` (`6.00 pp`), Sun et al. `MSE-10` Minimax (`8.20 pp`), Mean L2 (`17.50 pp`), Sun et al. `MSE-30` (`22.10 pp`).
   - **SmolVLA trainer** ([`scripts/video_vam/train_smolvla_fast.py`](../scripts/video_vam/train_smolvla_fast.py)): supports `--select-metric val_dir_cos_minimax --val-m-samples 16 --minimax-tol 0.02`. Reuses cached SigLIP embeddings across all `M=16` stochastic draws, tracks `QuantileMinimaxTracker`, saves both `checkpoints/best_minimax/pretrained_model` and `checkpoints/best_dircos/pretrained_model`, promotes `best_minimax` into `checkpoints/last/pretrained_model`, writes `minimax_ranking.json`, early-stops on minimax patience, and prunes temporary `eval_*` dirs at exit.
   - **Cosmos 3 trainer** ([`scripts/video_vam/train_smolexpert.py`](../scripts/video_vam/train_smolexpert.py)): supports `--select-metric val_dir_cos_minimax --val-m-samples 16 --minimax-tol 0.02`. Reuses extracted DiT `contexts` across all `M=16` stochastic `SmolExpert` draws (adds <1 s/eval!), saves deployable `best_minimax/` and `best_dircos/`, promotes winning `best_minimax` weights into root `best.safetensors` + `best_backbone_lora.safetensors` + `config.json`, writes `minimax_ranking.json`, early-stops on minimax patience, and prunes temporary `eval_*` dirs at exit.

2. **Host & Data Readiness on `abakus`**:
   - **GPU**: RTX 4090 24.5 GB. An unrelated process (`train2generalize`) holds ~3.2 GiB VRAM — **DO NOT kill it**; always run with `export GPU_LOCK=0`.
   - **Disk**: `/mnt/archive` has ~2.6 TB free (`outputs/train` is symlinked there).
   - **Datasets already on `abakus`**:
     - Real 60-ep 30 Hz 48-D full-telemetry cube stacking: `outputs/datasets/so101_stack_cubes_full_telemetry` (`Orellius/so101_stack_cubes_full_telemetry@d7fc3c81f124886f9a1ec4840891660d60691424`, `0:52` train / `52:60` val; 16 GB SigLIP cache already cached in `~/.cache/video-vam/siglip_cache/`).
     - Real-to-Sim MuJoCo transitions: `outputs/datasets/so101_stack_cubes_real2sim` (`0:44` train / `44:52` val).
     - Clean 280-ep wrist-only MuJoCo stacking demos: `outputs/datasets/so101_stack_cubes_sim_ik` (`0:250` train / `250:280` val).
   - **Backbone Caches already on `abakus`**:
     - Cosmos 3 Edge: `~/.cache/video-vam/cosmos3-edge` (via `${VAM_CACHE_DIR:-$HOME/.cache/video-vam}`).
     - FLUX 3 Action (both gated repos ALREADY cached offline!):
       - `~/.cache/huggingface/hub/models--black-forest-labs--flux-3-action-so101/snapshots/c9e13b2a...`
       - `~/.cache/huggingface/hub/models--black-forest-labs--flux-3-action-base/snapshots/62878e29...`

---

## 2. Phase A — Real-Data Convergence Queue (`exp085`–`exp089`, ~6–8 hours)

**Launch command (in a named `tmux` session on `abakus`):**
```bash
cd /home/anton/lerobot-video-vam
bash scripts/video_vam/run_real_convergence_queue.sh
```

All 5 scripts are immutable in `scripts/video_vam/experiments/`, use `Orellius/so101_stack_cubes_full_telemetry@d7fc3c81f124886f9a1ec4840891660d60691424` (`0:52` train / `52:60` val), `24-D pos_vel_load_curr` telemetry, `±1.0°` calibration offset aug + `5%` state dropout, `critical_weight=6.0`, and train to **true `val_dir_cos_minimax` (`M=16`, `patience=5`) convergence** with NO premature wall-clock cutoff:

| Order | Exp | Script | Model & Key Recipe | Est. Time (4090) | `sahni` 8 GB Local? |
| :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | **`exp085`** | [`exp085_smolvla_real_stack_h1_delta_minimax.sh`](../scripts/video_vam/experiments/exp085_smolvla_real_stack_h1_delta_minimax.sh) | SmolVLA `h=1` + Visual AttnRes + WinnerStack (**Delta** arm actions), `val_every=2000`, `min=8k`, `patience=5`, `max=45k` | ~45–60 min | **Yes** (~30 ms) |
| 2 | **`exp086`** | [`exp086_smolvla_real_stack_h1_abs_minimax.sh`](../scripts/video_vam/experiments/exp086_smolvla_real_stack_h1_abs_minimax.sh) | SmolVLA `h=1` + Visual AttnRes + WinnerStack (**Absolute** arm actions — exact twin of `exp085`) | ~45–60 min | **Yes** (~30 ms) |
| 3 | **`exp087`** | [`exp087_smolvla_real_stack_multiscale_pose_delta_minimax.sh`](../scripts/video_vam/experiments/exp087_smolvla_real_stack_multiscale_pose_delta_minimax.sh) | SmolVLA Multi-Scale 5s (`-150,-75,-30,-10,0`) + per-frame pose/time + Temporal AttnRes + Visual AttnRes + WinnerStack (**Delta**, no Plücker) | ~75–100 min | **Yes** (~45 ms) |
| 4 | **`exp088`** | [`exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax.sh`](../scripts/video_vam/experiments/exp088_c3_edge_real_stack_stage1_to_3_multiscale_minimax.sh) | Cosmos 3 Edge **Stage 1 `video_pred` LoRA** on real 30 fps video (`1000` steps) → **Stage 3** Multi-Scale 5s + Past Poses + Visual AttnRes `[10,15,20]` (**Delta**), `val_every=500`, `min=2k`, `patience=5`, `max=15k` | ~2.5–3.0 h | **Yes** (~150–185 ms) |
| 5 | **`exp089`** | [`exp089_c3_edge_real_stack_h1_vis_attnres_minimax.sh`](../scripts/video_vam/experiments/exp089_c3_edge_real_stack_h1_vis_attnres_minimax.sh) | Cosmos 3 Edge `h=1` + Visual AttnRes `[10,15,20]` (**Delta** — fast single-frame `sahni` baseline) | ~1.5–2.0 h | **Yes** (~50–60 ms) |

### Automated Post-Run Diagnostics in `run_real_convergence_queue.sh`
- Automatically runs `scripts/video_vam/diagnose_smolvla_health.py --save-heatmaps` on `best_minimax` for `exp085`, `exp086`, and `exp087` to record `R_vis_vs_state` (V-SNR), attention heatmaps, and per-group attribution (`outputs/eval/real_convergence_2026_12_11/health_<tag>/`).
- Verifies every checkpoint's local `sahni` deployability (`model.safetensors` / `best.safetensors` + `config.json` + `normalizer.safetensors` + `best_backbone_lora.safetensors`) and prints `outputs/eval/real_convergence_2026_12_11/queue_summary.txt` + `queue_summary.json`.

### `sahni` Local Staging Checklist (for tomorrow's physical robot session)
1. Confirm every `exp085`–`exp089` run has:
   - SmolVLA (`exp085`–`087`): `outputs/train/<tag>/checkpoints/best_minimax/pretrained_model/` (also promoted to `checkpoints/last/pretrained_model/`) + `checkpoints/best_dircos/pretrained_model/` + `minimax_ranking.json`.
   - Cosmos 3 (`exp088`–`089`): `outputs/train/<tag>/best_minimax/` (containing `best.safetensors`, `best_backbone_lora.safetensors`, `normalizer.safetensors`, `config.json`, `visual_attnres_meta.json`) + top-level `best.safetensors` & `config.json` + `best_dircos/` + `minimax_ranking.json`.
2. **Optional smoke-test**: Load each `best_minimax` checkpoint once via `UniversalPolicyWrapper` (or `SmolVLAPolicy.from_pretrained` / `VideoVAMPolicy.from_pretrained`) to prove zero missing keys and clean forward pass on a dummy real observation (`3x480x640` + `24-D` state).
3. **Optional staging to `sahni` or HF Hub**: Do NOT touch `sahni` if `run_mac_vam_rpc` or `lerobot-rollout` is running; check `ssh sahni "ps -ef | grep -E 'run_mac_vam_rpc|lerobot-rollout'"` first. Best practice: push top converged checkpoints to HF Hub (`Orellius/so101_<tag>`) via `scripts/video_vam/push_checkpoint_to_hf.py` AND/OR note the exact `rsync` command to `sahni:~/code/hf/lerobot/githubnemo/outputs/eval_models/` in the final report.

---

## 3. Phase B — Experiment 6: FLUX 3 Action Sim→Real (`exp090`–`exp091`, ~4–5 hours)

Read [`docs/plan_flux3_action.md`](./plan_flux3_action.md) first — it documents every `abakus`-specific FLUX 3 gotcha already solved in September!

### Critical `abakus` FLUX 3 Environment & VRAM Gotchas
1. **CUDA / Transformer Engine env**: ALWAYS run `source scripts/video_vam/cosmos_cuda_env.sh` before any FLUX 3 Python command on `abakus` (otherwise `peft` imports `transformer_engine` and fails to locate `libcudart`).
2. **Offline local snapshot paths** (do NOT pass HF repo IDs with `HF_HUB_OFFLINE=1` because pinned snapshots have no `refs/main`):
   - Locate exact snapshot paths via:
     ```bash
     ls -d ~/.cache/huggingface/hub/models--black-forest-labs--flux-3-action-so101/snapshots/*
     ls -d ~/.cache/huggingface/hub/models--black-forest-labs--flux-3-action-base/snapshots/*
     ```
   - Ensure `${VAM_CACHE_DIR}/flux3-action-so101` symlinks to the `so101` snapshot (and base snapshot is accessible for `video_vae` / `text_encoder` if referenced).
3. **VRAM budget with `train2generalize` (~3.2 GiB active on 24.5 GB 4090)**:
   - Stock `f3a_sort_cubes_lora_w1` uses `batch_size=2` (`23.8–24.0 GiB` — WILL OOM while `train2generalize` holds `3.2 GiB`!).
   - **Use `--batch_size=1 --policy.gradient_accumulation_steps=8` (or `grad_accum=8`) + `--policy.text_encoder_on_cpu=true`** so peak training VRAM stays ~18–19 GiB and never collides with `train2generalize`!
4. **Hardware note (`sahni` vs `abakus`)**:
   - FLUX 3 Action is a **7B world-action model** (~15.8 GiB peak BF16 inference, ~655 ms/chunk merged with `CFG 1/1`, ~1.25 s/chunk merged with `CFG 4/1`). It will **NOT** fit locally on `sahni`'s 8 GB RTX 3050 in BF16 — tomorrow it runs from `abakus` 4090 (or check if FP8 serving works) while `exp085`–`exp089` run directly locally on `sahni`.

### Step 6a — Simulation First: Verify Closed-Loop Working & `DirCos + Quantile Minimax` Overfitting Detection (`exp090`)
Before committing hours of real-data training, verify FLUX 3 Action in our photorealistic MuJoCo digital twin (`SO101StackCubes-v0`):

1. **Wire FLUX 3 into evaluation & `DirCos + Quantile Minimax`**:
   - Extend `scripts/video_vam/evaluate_flux3_action_rmse.py` (or add a clean helper script `scripts/video_vam/eval_flux3_minimax.py`) to compute `val_dir_cos`, `val_speed_ratio`, and `M=16` `q_1m_dc_step` using `compute_dircos_quantile_profile` and `QuantileMinimaxTracker` from `src/lerobot/policies/common/dircos_minimax.py`!
   - Add a `flux3` loader/adapter branch to `scripts/video_vam/eval_sim_stack_cubes.py` (`UniversalPolicyWrapper`):
     - Support W1 wrist-duplicated (`scene` + `wrist` both fed from wrist camera `observation.images.front`), synchronous action chunk execution (`n_action_steps=32` or configurable `--exec-horizon`), episode processor resets, and optional LoRA `merge_and_unload()` + configurable CFG (`--flux3-guidance 1.0` for 655 ms fast eval vs `4.0/1.0` split CFG).
     - Run a quick 2-trial smoke test with the recalibrated zero-shot base first to verify no shape/action-sign/delta-integration bugs!
2. **Create & run immutable `scripts/video_vam/experiments/exp090_flux3_sim_stack_lora_w1.sh`**:
   - Dataset: `outputs/datasets/so101_stack_cubes_real2sim` (`0:44` train / `44:52` val) — OR `outputs/datasets/so101_stack_cubes_sim_ik` (`0:250` train / `250:280` val) if you want higher stacking signal (recommend **`sim_ik` `0:250` / `250:280`**, since `real2sim` `0:44` caps at ~2–4% Stack while `sim_ik` lets us clearly measure both Grasping/Lifting AND Stacking + overfitting!).
   - Recalibrate state/action quantiles via `scripts/video_vam/export_flux3_recalibrated_base.py` on the exact train split (`0:250`).
   - Train FLUX 3 Action LoRA (`r=32, alpha=32`, W1 wrist-duplicated, `batch_size=1, grad_accum=8`, `text_encoder_on_cpu=true`, saving checkpoints every `500` optimizer updates, e.g. `500, 1000, 1500, 2000, 2500` updates — stop early if `DirCos + Quantile Minimax` clearly degrades for 2+ checkpoints!).
   - Evaluate saved checkpoints on:
     - Offline held-out `DirCos + Quantile Minimax (M=16)` (verify it catches overfitting if late updates degrade!).
     - Closed-loop **50-trial symmetric `SO101StackCubes-v0`** (`eval_sim_stack_cubes.py --num-trials 50 --seed-start 0`). Compare directly against SmolVLA (`exp071`: `40%` Stack / `98%` Lift) and Cosmos 3 Edge (`exp076`/`077`: `20–24%` Stack).

### Step 6b — Real-Data FLUX 3 Action Training (`exp091`)
Once Step 6a confirms FLUX 3 Action works cleanly in closed-loop sim and `DirCos + Quantile Minimax` selects the right checkpoint:
1. **Create & run immutable `scripts/video_vam/experiments/exp091_flux3_real_stack_lora_w1.sh`**:
   - Dataset: `Orellius/so101_stack_cubes_full_telemetry@d7fc3c81f124886f9a1ec4840891660d60691424` (`0:52` train / `52:60` val).
   - Recalibrate base quantiles on `0:52` → `outputs/bases/flux3-so101-realstack-recal`.
   - Train LoRA (`W1` wrist-duplicated, `batch_size=1, grad_accum=8`, `text_encoder_on_cpu=true`, periodic checkpoints every `500` updates up to convergence).
   - Run `DirCos + Quantile Minimax (M=16)` across all saved checkpoints to select the winning `best_minimax` checkpoint!
   - Merge the winning LoRA adapter (`merge_and_unload()`) into `outputs/train/exp091_flux3_real_stack_lora_w1/best_minimax_merged/` and benchmark inference latency on `abakus` (`CFG 4/1` and `CFG 1/1`) so it is ready to test on `shabby` tomorrow via `abakus` RPC!

---

## 4. Mandatory Logging & Git Hygiene Before Finishing

Before ending your session on `abakus`:
1. Append every executed experiment (`exp085`–`exp091`, including any early-stopped/failed run) to:
   - [`docs/video_vam_leaderboard.md`](./video_vam_leaderboard.md)
   - [`docs/video_vam_status.md`](./video_vam_status.md)
   - [`docs/video_vam_research_diary.md`](./video_vam_research_diary.md)
   - [`docs/daily/2026-12-11.md`](./daily/2026-12-11.md) (and keep `docs/daily/README.md` up to date).
2. Keep every executed `scripts/video_vam/experiments/expNNN_*.sh` immutable (never overwrite an already-executed script; increment to `exp(N+1)_...` if tweaking hyperparameters).
3. Stage & commit clean code/scripts/docs (NEVER commit `outputs/`, `media/`, `wandb/`, or checkpoints) and push `feat-video-vam` to `origin`.
4. Leave a crisp final report summarizing:
   - Table of all converged `exp085`–`exp089` models (`best_step`, `total_steps`, `val_dir_cos`, `val_dir_cos_mean_m`, `val_h1`, `val_first5`, `V-SNR`, local `sahni` checkpoint paths & exact `lerobot-rollout` / `eval` commands for tomorrow).
   - Experiment 6 (`FLUX 3 Action`) sim (`exp090`) closed-loop Grasp/Lift/Stack + `DirCos + Quantile Minimax` overfitting findings + real (`exp091`) winning merged checkpoint & latency.
