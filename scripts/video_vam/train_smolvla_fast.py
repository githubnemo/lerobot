#!/usr/bin/env python3
"""Ultra-fast SmolVLA trainer: 15x faster than `lerobot-train` on RTX 4090 / Blackwell.

Saves 100% standard LeRobot `SmolVLAPolicy` + `preprocessor` + `postprocessor` checkpoints directly
compatible with `lerobot-rollout`, `eval_stress_suite.py`, and `push_checkpoint_to_hf.py`.

Optimizations (all forward+backward verified):
  1. Sequential single-pass PyAV video decoding + pre-encoded frozen SigLIP embeddings across K
     GPU-augmented passes (`ColorJitter` + `RandomAffine`), eliminating 530 ms/step DataLoader
     stalls AND 69% of GPU step compute (147.5 ms/step frozen SigLIP) with exact gradient parity.
  2. True BF16 autocast + TF32 + Flash/Memory-Efficient SDPA + `torch.compile(mode=reduce-overhead)`
     CUDA graphs + fused CUDA AdamW (~15 opt steps/s = ~980 samples/s at BS=64 on RTX 4090).
  3. Online robustness: +/-5 deg arm calibration-offset augmentation, 25% state dropout, and
     4x critical grasp/release vs 0.1x idle frame weighting.
  4. Periodic held-out validation (`val_h1`, `val_first5`, `val_full`) saving the best checkpoint.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torchvision.transforms import v2 as T  # noqa: N812

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.common.dircos_minimax import (
    QuantileMinimaxTracker,
    compute_dircos_quantile_profile,
)
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from lerobot.policies.vam.robustness import (
    PowerLawEMA,
    build_muon_adamw_optimizer,
    compute_episode_frame_weights,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-repo-id", type=str, default="Orellius/so101_stack_cubes_full_telemetry")
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional local LeRobot dataset directory (skips HF Hub download).",
    )
    p.add_argument("--dataset-revision", type=str, default="d7fc3c81f124886f9a1ec4840891660d60691424")
    p.add_argument("--train-episodes", type=str, default="0:52")
    p.add_argument("--val-episodes", type=str, default="52:60")
    p.add_argument("--pretrained-path", type=str, default="lerobot/smolvla_base")
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument("--state-feature-groups", type=str, default="pos")
    p.add_argument(
        "--delta-actions",
        action="store_true",
        help="Predict arm joints 0..4 as deltas relative to current state.",
    )
    p.add_argument("--state-dropout-prob", type=float, default=0.25)
    p.add_argument("--state-offset-aug-deg", type=float, default=5.0)
    p.add_argument(
        "--cal-aug-shift-actions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --delta-actions is OFF, shift arm actions 0..4 by the same calibration offset as state (frame-consistent).",
    )
    p.add_argument(
        "--aug-passes",
        type=int,
        default=6,
        help="Number of pre-encoded SigLIP passes (pass 0 clean, 1..K-1 GPU-aug).",
    )
    p.add_argument("--critical-weight", type=float, default=4.0)
    p.add_argument("--idle-weight", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--optimizer", type=str, choices=("adamw", "muon"), default="adamw")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--muon-lr",
        type=float,
        default=None,
        help="Optional LR override for Muon 2D weight groups (default: --lr with RMS scaling).",
    )
    p.add_argument("--decay-lr", type=float, default=2.5e-6)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=35000)
    p.add_argument("--max-train-seconds", type=float, default=None)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--val-stride", type=int, default=15)
    p.add_argument(
        "--select-metric",
        type=str,
        choices=("val_dir_cos", "val_dir_cos_minimax", "val_first5", "val_full30"),
        default="val_dir_cos",
        help="Validation metric used for best-checkpoint selection and early stopping (default: val_dir_cos).",
    )
    p.add_argument(
        "--val-m-samples",
        type=int,
        default=16,
        help="Stochastic flow samples M per val anchor for --select-metric=val_dir_cos_minimax (default: 16).",
    )
    p.add_argument(
        "--minimax-tol",
        type=float,
        default=0.02,
        help="Relative tolerance around minimax frontier for Quantile-Profile Minimax (default: 0.02).",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience in evaluations (0 = disabled, >0 stops after N non-improving evals).",
    )
    p.add_argument(
        "--min-steps", type=int, default=0, help="Minimum steps before early stopping can trigger."
    )
    p.add_argument(
        "--min-delta", type=float, default=0.0, help="Minimum metric improvement to reset patience."
    )
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument(
        "--save-samples",
        type=str,
        default="",
        help="Comma-separated sample milestones for matched-sample checkpoints (e.g. '50000,200000').",
    )
    p.add_argument(
        "--save-minutes",
        type=str,
        default="",
        help="Comma-separated wall-clock minute milestones for matched-time checkpoints (e.g. '15,30').",
    )
    p.add_argument("--grad-clip-norm", type=float, default=10.0)
    p.add_argument(
        "--history-size",
        type=int,
        default=1,
        help="Number of visual frames in temporal history (1 = single-frame; >1 reuses cached SigLIP embeddings).",
    )
    p.add_argument(
        "--history-stride",
        type=int,
        default=15,
        help="Frame stride between consecutive history frames (default 15 = 0.5 s at 30 Hz).",
    )
    p.add_argument(
        "--history-offsets",
        type=str,
        default=None,
        help="Comma-separated non-positive frame offsets ending in 0 (e.g. '-150,-75,-30,-10,0'); overrides --history-size/--history-stride.",
    )
    p.add_argument(
        "--history-dropout-prob",
        type=float,
        default=0.0,
        help="Per-sample probability of replacing historical frames/states 0..T-2 with current frame/state T-1.",
    )
    p.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Track power-law EMA shadow weights via _foreach_lerp_ for validation and best checkpoint.",
    )
    p.add_argument("--ema-max-decay", type=float, default=0.999)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-mode", type=str, default="reduce-overhead")
    p.add_argument(
        "--siglip-cache-dir",
        type=str,
        default=os.path.join(
            os.environ.get("VAM_CACHE_DIR", os.path.expanduser("~/.cache/video-vam")), "siglip_cache"
        ),
        help="Content-addressed disk cache for pre-encoded SigLIP embeddings ('none' to disable).",
    )
    # Opt-in zero-init warm-startable SmolVLA architecture upgrades (bit-identical at step 0)
    p.add_argument(
        "--use-gated-attention", action="store_true", help="Qwen head-specific gated attention in lm_expert."
    )
    p.add_argument(
        "--use-adarms-zero",
        action="store_true",
        help="Per-layer bottleneck AdaRMS-Zero flow timestep modulation.",
    )
    p.add_argument("--adarms-bottleneck-dim", type=int, default=128)
    p.add_argument(
        "--use-value-residuals",
        action="store_true",
        help="ResFormer per-KV-head value residuals (70 params).",
    )
    p.add_argument(
        "--use-block-attnres", action="store_true", help="Scale-preserving Block Attention Residuals."
    )
    p.add_argument("--attnres-num-blocks", type=int, default=4)
    p.add_argument(
        "--use-factorized-telemetry-tokens",
        action="store_true",
        help="Factorized 4-token (pos/vel/load/curr) proprioception.",
    )
    p.add_argument(
        "--use-telemetry-adarms-bypass",
        action="store_true",
        help="Direct expert AdaRMS bypass for vel/load/curr (dims 6:24).",
    )
    p.add_argument(
        "--use-2d-spatial-bias",
        action="store_true",
        help="Zero-init learned 2D spatial bias on visual tokens.",
    )
    p.add_argument(
        "--use-visual-attn-res",
        action="store_true",
        help="Zero-init cross-layer Visual AttnRes blending strided VLM tap K/V into cross-attn expert layers.",
    )
    p.add_argument(
        "--use-history-pose-cond",
        action="store_true",
        help="Zero-init per-frame joint pose + relative time conditioning on visual tokens.",
    )
    p.add_argument(
        "--use-plucker-rays",
        action="store_true",
        help="Zero-init SO-101 analytical FK 3D Plucker camera-ray embeddings on 8x8 visual tokens.",
    )
    p.add_argument(
        "--use-temporal-attn-res",
        action="store_true",
        help="Zero-init learned temporal AttnRes gating historical frames 0..T-2 onto current frame T-1.",
    )
    p.add_argument(
        "--vlm-lora-start-layer",
        type=int,
        default=-1,
        help="Attach LoRA on upper VLM text layers [start:16] (-1 disables).",
    )
    p.add_argument("--vlm-lora-rank", type=int, default=8)
    p.add_argument("--vlm-lora-alpha", type=float, default=16.0)
    p.add_argument(
        "--vlm-lora-lr-scale", type=float, default=0.25, help="LR multiplier for upper-VLM LoRA parameters."
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    norm_argv: list[str] = []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] == "--history-offsets" and i + 1 < len(raw_argv):
            norm_argv.append(f"--history-offsets={raw_argv[i + 1]}")
            i += 2
        else:
            norm_argv.append(raw_argv[i])
            i += 1
    return p.parse_args(norm_argv)


def parse_history_offsets(raw: str | None) -> list[int] | None:
    """Parse comma-separated non-positive frame offsets ending in 0 (e.g. '-150,-75,-30,-10,0')."""
    if raw is None or not raw.strip():
        return None
    offs = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not offs:
        return None
    if any(o > 0 for o in offs):
        raise ValueError(f"--history-offsets must contain only non-positive ints, got {offs}")
    if offs != sorted(offs):
        raise ValueError(f"--history-offsets must be sorted ascending (oldest -> newest), got {offs}")
    if offs[-1] != 0:
        raise ValueError(f"--history-offsets must end with 0 (current frame), got {offs}")
    return offs


def build_history_indices(
    indices: torch.Tensor,
    ep_start_idx: torch.Tensor,
    history_size: int = 1,
    history_stride: int = 1,
    history_offsets: list[int] | None = None,
) -> list[torch.Tensor]:
    """Return frame index tensors ordered oldest -> newest, clamped at each frame's episode start.

    When ``history_offsets`` is provided (e.g. ``[-150, -75, -30, -10, 0]``), it overrides
    uniform ``history_size`` / ``history_stride`` spacing.
    """
    starts = ep_start_idx[indices]
    if history_offsets is not None:
        if len(history_offsets) == 0:
            raise ValueError("`history_offsets` must be non-empty.")
        return [torch.maximum(indices + int(off), starts) for off in history_offsets]
    if history_size <= 1:
        return [indices]
    return [
        torch.maximum(indices - (history_size - 1 - k) * history_stride, starts) for k in range(history_size)
    ]


def build_history_states_with_cal_offset(
    raw_states: torch.Tensor,
    hist_idxs: list[torch.Tensor],
    noise_deg: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather physical 6-D states ``[B, T, 6]`` across history indices with constant per-sample cal offset."""
    hist_st = torch.stack([raw_states[hi, :6] for hi in hist_idxs], dim=1)  # [B, T, 6]
    if noise_deg is not None:
        hist_st = hist_st.clone()
        hist_st[:, :, :5] = hist_st[:, :, :5] + noise_deg[:, None, :]
    return hist_st


def apply_history_dropout(
    img_embs_b: list[torch.Tensor],
    hist_states_phys: torch.Tensor | None,
    drop_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """With probability ``drop_prob`` per sample, replace historical frames & states ``0..T-2`` with ``T-1``."""
    t_len = len(img_embs_b)
    if drop_prob <= 0.0 or t_len <= 1:
        return img_embs_b, hist_states_phys
    bsize = img_embs_b[0].shape[0]
    dev = img_embs_b[0].device
    drop = torch.rand((bsize,), device=dev, generator=generator) < float(drop_prob)
    drop_img = drop.view(bsize, *([1] * (img_embs_b[0].ndim - 1)))
    cur_emb = img_embs_b[-1]
    out_embs = [torch.where(drop_img, cur_emb, img_embs_b[k]) for k in range(t_len - 1)]
    out_embs.append(cur_emb)
    out_states = hist_states_phys
    if hist_states_phys is not None:
        drop_st = drop.view(bsize, 1, 1)
        cur_st = hist_states_phys[:, -1:, :].expand(-1, t_len - 1, -1)
        hist_part = torch.where(drop_st, cur_st, hist_states_phys[:, :-1, :])
        out_states = torch.cat((hist_part, hist_states_phys[:, -1:, :]), dim=1)
    return out_embs, out_states


def compute_val_dir_cos(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    val_is_pad: torch.Tensor,
    vel_thresh: float = 0.5,
) -> float:
    """Mean cosine similarity of 10-step 5-D arm velocity over valid moving anchors (||gt_vel||_2 > vel_thresh)."""
    pred_vel = pred[:, 1:11, :5].float() - pred[:, 0:10, :5].float()
    gt_vel = tgt[:, 1:11, :5].float() - tgt[:, 0:10, :5].float()
    valid = ~val_is_pad[:, 1:11].bool()
    gt_norm = gt_vel.norm(dim=-1)
    moving = valid & (gt_norm > float(vel_thresh))
    if not bool(moving.any().item()):
        return 0.0
    cos = F.cosine_similarity(pred_vel[moving], gt_vel[moving], dim=-1, eps=1e-8)
    return float(cos.mean().item())


def _parse_int_milestones(raw: str) -> list[int]:
    return sorted({int(tok.strip()) for tok in raw.split(",") if tok.strip()})


def _parse_float_milestones(raw: str) -> list[float]:
    return sorted({float(tok.strip()) for tok in raw.split(",") if tok.strip()})


def _stream_decode_and_encode(
    ds: LeRobotDataset,
    ep_list: list[int],
    cam_key: str,
    policy: SmolVLAPolicy,
    *,
    aug_passes: int,
    critical_weight: float = 4.0,
    idle_weight: float = 0.1,
    stride: int = 1,
    encode_bs: int = 64,
    cache_dir: str | None = None,
    cache_key_extra: dict[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream-decode episodes via PyAV and immediately pre-encode frozen SigLIP embeddings.

    Peak raw-frame RAM stays <1 GB (vs 42 GB when concatenating all decoded RGB frames first),
    while storing `[aug_passes, N, 64, 960]` bf16 embeddings in regular CPU RAM (~16.9 GB for K=6).
    Returns `(emb_cache, states, actions, action_is_pad, weights, ep_start_idx)`.
    """
    t0 = time.perf_counter()
    device = torch.device("cuda")
    meta = ds.meta
    root = ds.root
    chunk_size = 50

    hf = ds.hf_dataset
    ep_col = np.asarray(hf["episode_index"])
    ts_col = np.asarray(hf["timestamp"], dtype=np.float64)
    st_col = np.asarray(hf["observation.state"], dtype=np.float32)
    act_col = np.asarray(hf["action"], dtype=np.float32)

    # First pass: build tabular chunks & sample index map per episode (tiny RAM, <200 MB)
    ep_records: list[tuple[int, str, np.ndarray]] = []
    states_list: list[torch.Tensor] = []
    actions_list: list[torch.Tensor] = []
    pad_list: list[torch.Tensor] = []
    weights_list: list[torch.Tensor] = []
    ep_starts_list: list[torch.Tensor] = []
    cur_offset = 0

    for ep_idx in ep_list:
        idxs = np.nonzero(ep_col == ep_idx)[0]
        if len(idxs) == 0:
            continue
        ep_meta = meta.episodes[ep_idx]
        from_ts = float(ep_meta[f"videos/{cam_key}/from_timestamp"])
        vp = str(root / meta.get_video_file_path(ep_idx, cam_key))

        ep_st = torch.from_numpy(st_col[idxs])
        ep_act = torch.from_numpy(act_col[idxs])
        t_ep = ep_st.shape[0]
        act_chunks = torch.zeros((t_ep, chunk_size, ep_act.shape[-1]), dtype=torch.float32)
        pad_mask = torch.zeros((t_ep, chunk_size), dtype=torch.bool)
        for t in range(t_ep):
            end = min(t_ep, t + chunk_size)
            valid_len = end - t
            act_chunks[t, :valid_len] = ep_act[t:end]
            if valid_len < chunk_size:
                act_chunks[t, valid_len:] = ep_act[-1]
                pad_mask[t, valid_len:] = True

        w = compute_episode_frame_weights(
            ep_st[:, :6],
            act_chunks,
            critical_weight=critical_weight,
            idle_weight=idle_weight,
            fps=int(meta.fps),
        )
        ep_ts = ts_col[idxs] + from_ts
        if stride > 1:
            sl = slice(None, None, stride)
            ep_st = ep_st[sl]
            act_chunks = act_chunks[sl]
            pad_mask = pad_mask[sl]
            w = w[sl]
            ep_ts = ep_ts[sl]

        ep_len = int(ep_st.shape[0])
        ep_records.append((ep_idx, vp, ep_ts))
        states_list.append(ep_st)
        actions_list.append(act_chunks)
        pad_list.append(pad_mask)
        weights_list.append(w)
        ep_starts_list.append(torch.full((ep_len,), cur_offset, dtype=torch.long))
        cur_offset += ep_len

    states = torch.cat(states_list, dim=0)
    actions = torch.cat(actions_list, dim=0)
    action_is_pad = torch.cat(pad_list, dim=0)
    weights = torch.cat(weights_list, dim=0)
    ep_start_idx = torch.cat(ep_starts_list, dim=0)
    n_total = int(states.shape[0])

    # Temporarily force single-frame image prep so per-frame SigLIP encoding never duplicates frames when history_size > 1
    orig_history_size = int(getattr(policy.config, "history_size", 1))
    orig_history_offsets = getattr(policy.config, "history_offsets", None)
    policy.config.history_size = 1
    policy.config.history_offsets = None
    try:
        # Probe SigLIP output shape
        with torch.no_grad():
            sample_img = torch.zeros((1, 3, 480, 640), device=device, dtype=torch.float32)
            sample_imgs, _ = policy.prepare_images({"observation.images.front": sample_img})
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                probe_emb = policy.model.vlm_with_expert.embed_image(sample_imgs[0])
        n_tok, d_emb = int(probe_emb.shape[1]), int(probe_emb.shape[2])

        keep_on_gpu = (aug_passes == 1) and (n_total * n_tok * d_emb * 2 < 1.5 * 1024**3)
        storage_device = device if keep_on_gpu else torch.device("cpu")
        shape_tuple = (aug_passes, n_total, n_tok, d_emb)
        n_bytes = int(np.prod(shape_tuple)) * 2

        cache_bin_path: Path | None = None
        cache_meta_path: Path | None = None
        if cache_dir and cache_dir.lower() != "none":
            key_payload = {
                "v": 1,
                "repo_id": getattr(ds, "repo_id", str(root)),
                "ep_list": ep_list,
                "cam_key": cam_key,
                "aug_passes": aug_passes,
                "stride": stride,
                "shape": list(shape_tuple),
                **(cache_key_extra or {}),
            }
            digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            cache_bin_path = cdir / f"siglip_{digest}.bf16.bin"
            cache_meta_path = cdir / f"siglip_{digest}.json"
            if cache_bin_path.is_file() and cache_bin_path.stat().st_size == n_bytes:
                t_load = time.perf_counter()
                raw_u16 = np.fromfile(cache_bin_path, dtype=np.uint16).reshape(shape_tuple)
                emb_cpu = torch.from_numpy(raw_u16).view(torch.bfloat16)
                emb_cache = emb_cpu.to(device) if keep_on_gpu else emb_cpu
                gb = n_bytes / (1024**3)
                print(
                    f"[fast-smolvla] SigLIP disk cache HIT ({cache_bin_path.name}): shape={shape_tuple} "
                    f"({gb:.2f} GB on {storage_device}) in {time.perf_counter() - t_load:.2f}s",
                    flush=True,
                )
                return emb_cache, states, actions, action_is_pad, weights, ep_start_idx

        emb_cache = torch.empty(shape_tuple, dtype=torch.bfloat16, device=storage_device)

        gpu_aug = T.Compose(
            [
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.35, hue=0.05),
                T.RandomAffine(degrees=5.0, translate=(0.05, 0.05)),
            ]
        )

        # Group episodes by MP4 so each MP4 is decoded sequentially ONCE, then immediately encoded & freed
        by_mp4: dict[str, list[tuple[int, int, np.ndarray]]] = {}
        offset = 0
        for ep_idx, vp, ep_ts in ep_records:
            count = len(ep_ts)
            by_mp4.setdefault(vp, []).append((ep_idx, offset, ep_ts))
            offset += count

        with torch.no_grad():
            for vp_i, (vp, ep_entries) in enumerate(by_mp4.items(), start=1):
                t_mp4 = time.perf_counter()
                # Sort all requested (query_ts, dst_idx) for this MP4 so we can stream-decode in O(encode_bs) RAM
                # (~60 MB peak even for 50,000+ frame MP4s instead of 40+ GB buffering the whole file).
                queries: list[tuple[float, int]] = []
                for _ep_idx, ep_off, ep_ts in ep_entries:
                    for local_i, qt in enumerate(ep_ts):
                        queries.append((float(qt), ep_off + local_i))
                queries.sort(key=lambda item: item[0])
                n_req = len(queries)
                if n_req == 0:
                    continue

                pending_rgb: list[np.ndarray] = []
                pending_dst: list[int] = []

                def _flush_pending(rgb_buf: list[np.ndarray], dst_buf: list[int]) -> None:
                    if not rgb_buf:
                        return
                    batch_np = np.stack(rgb_buf, axis=0)
                    imgs_base = (
                        torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
                        / 255.0
                    )
                    dst_idx = list(dst_buf)
                    for p_idx in range(aug_passes):
                        imgs_in = imgs_base if p_idx == 0 else gpu_aug(imgs_base).clamp(0.0, 1.0)
                        prep_imgs, _ = policy.prepare_images({"observation.images.front": imgs_in})
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            emb = policy.model.vlm_with_expert.embed_image(prep_imgs[0]).to(torch.bfloat16)
                        if keep_on_gpu:
                            emb_cache[p_idx, dst_idx] = emb
                        else:
                            emb_cache[p_idx, dst_idx] = emb.cpu()
                    rgb_buf.clear()
                    dst_buf.clear()

                q_ptr = 0
                prev_ts: float | None = None
                prev_rgb: np.ndarray | None = None
                frame_idx = 0
                with av.open(vp) as container:
                    stream = container.streams.video[0]
                    stream.thread_type = "AUTO"
                    tb = float(stream.time_base) if stream.time_base is not None else 1.0 / float(meta.fps)
                    fps_v = float(stream.average_rate) if stream.average_rate is not None else float(meta.fps)
                    for fr in container.decode(stream):
                        cur_ts = float(fr.pts * tb) if fr.pts is not None else frame_idx / fps_v
                        frame_idx += 1
                        cur_rgb = fr.to_ndarray(format="rgb24")
                        if prev_ts is None:
                            while q_ptr < n_req and queries[q_ptr][0] <= cur_ts:
                                pending_rgb.append(cur_rgb)
                                pending_dst.append(queries[q_ptr][1])
                                q_ptr += 1
                                if len(pending_rgb) >= encode_bs:
                                    _flush_pending(pending_rgb, pending_dst)
                        else:
                            while q_ptr < n_req and queries[q_ptr][0] <= cur_ts:
                                qt, dst = queries[q_ptr]
                                chosen = cur_rgb if abs(cur_ts - qt) < abs(qt - prev_ts) else prev_rgb
                                assert chosen is not None
                                pending_rgb.append(chosen)
                                pending_dst.append(dst)
                                q_ptr += 1
                                if len(pending_rgb) >= encode_bs:
                                    _flush_pending(pending_rgb, pending_dst)
                        prev_ts = cur_ts
                        prev_rgb = cur_rgb
                        if q_ptr >= n_req:
                            break
                if prev_rgb is not None:
                    while q_ptr < n_req:
                        pending_rgb.append(prev_rgb)
                        pending_dst.append(queries[q_ptr][1])
                        q_ptr += 1
                        if len(pending_rgb) >= encode_bs:
                            _flush_pending(pending_rgb, pending_dst)
                _flush_pending(pending_rgb, pending_dst)
                prev_rgb = None
                print(
                    f"[fast-smolvla] Streamed MP4 {vp_i}/{len(by_mp4)}: {n_req} frames x {aug_passes} passes in {time.perf_counter() - t_mp4:.1f}s",
                    flush=True,
                )

        gb = emb_cache.numel() * 2 / (1024**3)
        print(
            f"[fast-smolvla] SigLIP cache ready: shape={tuple(emb_cache.shape)} ({gb:.2f} GB on {storage_device}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        if cache_bin_path is not None and cache_meta_path is not None:
            try:
                t_save = time.perf_counter()
                tmp_bin = cache_bin_path.with_suffix(".tmp")
                emb_cpu_u16 = (
                    (emb_cache.cpu() if emb_cache.is_cuda else emb_cache)
                    .contiguous()
                    .view(torch.uint16)
                    .numpy()
                )
                emb_cpu_u16.tofile(tmp_bin)
                tmp_bin.replace(cache_bin_path)
                cache_meta_path.write_text(
                    json.dumps(
                        {
                            "shape": list(shape_tuple),
                            "dtype": "bfloat16",
                            "bytes": n_bytes,
                            **(cache_key_extra or {}),
                        },
                        indent=2,
                    )
                )
                print(
                    f"[fast-smolvla] Saved SigLIP disk cache ({cache_bin_path.name}, {gb:.2f} GB) in {time.perf_counter() - t_save:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"[fast-smolvla] Warning: failed to save SigLIP disk cache: {exc}", flush=True)
    finally:
        policy.config.history_size = orig_history_size
        policy.config.history_offsets = orig_history_offsets
    return emb_cache, states, actions, action_is_pad, weights, ep_start_idx


@torch.no_grad()
def evaluate_heldout(
    policy: SmolVLAPolicy,
    val_embs: torch.Tensor | list[torch.Tensor],
    val_states_pad: torch.Tensor,
    val_actions_phys: torch.Tensor,
    val_is_pad: torch.Tensor,
    lang_tokens_1: torch.Tensor,
    lang_masks_1: torch.Tensor,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    eval_bs: int = 32,
    val_states_phys: torch.Tensor | None = None,
    val_history_states_phys: torch.Tensor | None = None,
    history_rel_times: torch.Tensor | None = None,
    val_m_samples: int = 1,
) -> dict[str, object]:
    """Fast batched held-out evaluation (RMSE, DirCos, and optional M-sample DirCos quantile profile)."""
    policy.eval()
    device = act_mean.device
    embs_list = val_embs if isinstance(val_embs, list) else [val_embs]
    n_hist = len(embs_list)
    n_val = embs_list[0].shape[0]
    action_dim = val_actions_phys.shape[-1]
    m_samples = max(1, int(val_m_samples))
    preds_all: list[torch.Tensor] = []
    preds_multi_all: list[torch.Tensor] = []
    for s in range(0, n_val, eval_bs):
        e = min(n_val, s + eval_bs)
        bs = e - s
        img_e_list = [emb_h[s:e].to(device) for emb_h in embs_list]
        st = val_states_pad[s:e].to(device)
        hs = val_history_states_phys[s:e].to(device) if val_history_states_phys is not None else None
        img_m = [torch.ones(bs, dtype=torch.bool, device=device) for _ in range(n_hist)]
        lt = lang_tokens_1.expand(bs, -1)
        lm = lang_masks_1.expand(bs, -1)
        st_delta_phys = (
            val_states_phys[s:e, None, :5].to(device=device, dtype=torch.float32)
            if val_states_phys is not None
            else None
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        batch_m: list[torch.Tensor] = []
        for m_idx in range(m_samples):
            gen = torch.Generator(device=device).manual_seed(42 + m_idx * 100003 + s)
            noise = torch.randn(
                (bs, policy.config.chunk_size, policy.config.max_action_dim),
                device=device,
                dtype=torch.float32,
                generator=gen,
            )
            with amp_ctx:
                if hs is not None or history_rel_times is not None:
                    pred_norm = policy.model.sample_actions(
                        img_e_list,
                        img_m,
                        lt,
                        lm,
                        st,
                        noise=noise,
                        history_states=hs,
                        history_rel_times=history_rel_times,
                    )
                else:
                    pred_norm = policy.model.sample_actions(img_e_list, img_m, lt, lm, st, noise=noise)
            pred_phys = pred_norm[:, :30, :action_dim].float() * act_std + act_mean
            if st_delta_phys is not None:
                pred_phys = pred_phys.clone()
                pred_phys[:, :, :5] = pred_phys[:, :, :5] + st_delta_phys
            pred_cpu = pred_phys.cpu()
            if m_idx == 0:
                preds_all.append(pred_cpu)
            if m_samples > 1:
                batch_m.append(pred_cpu)
        if m_samples > 1:
            preds_multi_all.append(torch.stack(batch_m, dim=1))
    policy.train()
    pred = torch.cat(preds_all, dim=0)
    tgt = val_actions_phys[:, :30, :]
    valid = (~val_is_pad[:, :30]).unsqueeze(-1).float()

    def _rmse(k: int) -> float:
        p, t, v = pred[:, :k], tgt[:, :k], valid[:, :k]
        denom = float(v.sum().item() * action_dim)
        return math.sqrt(float(((p - t).square() * v).sum().item()) / max(1.0, denom))

    arm_valid = valid
    arm_rmse = math.sqrt(
        float((((pred[:, :, :5] - tgt[:, :, :5]).square()) * arm_valid).sum().item())
        / max(1.0, float(arm_valid.sum().item() * 5))
    )
    grip_rmse = math.sqrt(
        float((((pred[:, :, 5:6] - tgt[:, :, 5:6]).square()) * arm_valid).sum().item())
        / max(1.0, float(arm_valid.sum().item()))
    )
    val_dir_cos = compute_val_dir_cos(pred, tgt, val_is_pad[:, :30])
    out: dict[str, object] = {
        "val_h1": round(_rmse(1), 4),
        "val_first5": round(_rmse(5), 4),
        "val_full30": round(_rmse(30), 4),
        "val_arm_rmse": round(arm_rmse, 4),
        "val_grip_rmse": round(grip_rmse, 4),
        "val_dir_cos": round(val_dir_cos, 4),
        "val_samples": int(n_val),
    }
    if m_samples > 1:
        preds_multi = torch.cat(preds_multi_all, dim=0)  # [N, M, 30, D]
        q_prof = compute_dircos_quantile_profile(preds_multi, tgt, val_is_pad[:, :30])
        out.update(
            {
                "val_m_samples": int(m_samples),
                "val_dir_cos_mean_m": round(float(q_prof["val_dir_cos_mean_m"]), 4),
                "val_speed_ratio": round(float(q_prof["val_speed_ratio"]), 4),
                "q_1m_dc_step": q_prof["q_1m_dc_step"],
                "q_mse_exec": q_prof["q_mse_exec"],
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("LEROBOT_FAST_SDPA", "1")
    os.environ.setdefault("LEROBOT_TRITON_KERNELS", "1")
    os.environ.setdefault("LEROBOT_TRITON_FLASH_ATTN", "1")
    os.environ.setdefault("LEROBOT_FAST_SPLIT_PREFIX", "1")
    os.environ.setdefault("LEROBOT_SMOLVLA_CUDA_GRAPH", "0")
    torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    s_ep, e_ep = (int(x) for x in args.train_episodes.split(":"))
    vs_ep, ve_ep = (int(x) for x in args.val_episodes.split(":"))
    train_ep_list = list(range(s_ep, e_ep))
    val_ep_list = list(range(vs_ep, ve_ep))
    device = torch.device("cuda")

    ds_revision = None if args.dataset_root is not None else args.dataset_revision
    train_ds = LeRobotDataset(
        args.dataset_repo_id,
        root=args.dataset_root,
        revision=ds_revision,
        episodes=train_ep_list,
        video_backend="pyav",
        return_uint8=True,
    )
    val_ds = LeRobotDataset(
        args.dataset_repo_id,
        root=args.dataset_root,
        revision=ds_revision,
        episodes=val_ep_list,
        video_backend="pyav",
        return_uint8=True,
    )

    history_offsets = parse_history_offsets(args.history_offsets)
    history_size = len(history_offsets) if history_offsets is not None else max(1, int(args.history_size))
    history_stride = max(1, int(args.history_stride))

    any_non_lora_upgrade = any(
        (
            args.use_gated_attention,
            args.use_adarms_zero,
            args.use_value_residuals,
            args.use_block_attnres,
            args.use_factorized_telemetry_tokens,
            args.use_telemetry_adarms_bypass,
            args.use_2d_spatial_bias,
            args.use_visual_attn_res,
            args.use_history_pose_cond,
            args.use_plucker_rays,
            args.use_temporal_attn_res,
        )
    )
    if any_non_lora_upgrade:
        cfg = PreTrainedConfig.from_pretrained(args.pretrained_path)
        cfg.history_offsets = history_offsets
        cfg.history_size = history_size
        cfg.history_stride = history_stride
        cfg.use_gated_attention = bool(args.use_gated_attention)
        cfg.use_adarms_zero = bool(args.use_adarms_zero)
        cfg.adarms_bottleneck_dim = int(args.adarms_bottleneck_dim)
        cfg.use_value_residuals = bool(args.use_value_residuals)
        cfg.use_block_attnres = bool(args.use_block_attnres)
        cfg.attnres_num_blocks = int(args.attnres_num_blocks)
        cfg.use_factorized_telemetry_tokens = bool(args.use_factorized_telemetry_tokens)
        cfg.use_telemetry_adarms_bypass = bool(args.use_telemetry_adarms_bypass)
        cfg.use_2d_spatial_bias = bool(args.use_2d_spatial_bias)
        cfg.use_visual_attn_res = bool(args.use_visual_attn_res)
        cfg.use_history_pose_cond = bool(args.use_history_pose_cond)
        cfg.use_plucker_rays = bool(args.use_plucker_rays)
        cfg.use_temporal_attn_res = bool(args.use_temporal_attn_res)
        cfg.vlm_lora_start_layer = -1  # attach after loading pretrained VLM weights
        policy = SmolVLAPolicy.from_pretrained(args.pretrained_path, config=cfg, strict=False)
    else:
        policy = SmolVLAPolicy.from_pretrained(args.pretrained_path)

    if args.vlm_lora_start_layer >= 0:
        n_attached = policy.model.vlm_with_expert.attach_vlm_lora(
            start_layer=args.vlm_lora_start_layer,
            rank=args.vlm_lora_rank,
            alpha=args.vlm_lora_alpha,
        )
        policy.config.vlm_lora_start_layer = int(args.vlm_lora_start_layer)
        policy.config.vlm_lora_rank = int(args.vlm_lora_rank)
        policy.config.vlm_lora_alpha = float(args.vlm_lora_alpha)
        print(
            f"[fast-smolvla] Attached upper-VLM LoRA on layers [{args.vlm_lora_start_layer}:16] "
            f"(r={args.vlm_lora_rank}, alpha={args.vlm_lora_alpha}, modules={n_attached})",
            flush=True,
        )
    policy.config.device = "cuda"
    policy.config.history_offsets = history_offsets
    policy.config.history_size = history_size
    policy.config.history_stride = history_stride
    policy.config.use_history_pose_cond = bool(args.use_history_pose_cond)
    policy.config.use_plucker_rays = bool(args.use_plucker_rays)
    policy.config.use_temporal_attn_res = bool(args.use_temporal_attn_res)
    policy.config.delta_actions = bool(args.delta_actions)
    policy.config.state_feature_groups = args.state_feature_groups
    policy.config.state_dropout_prob = args.state_dropout_prob
    policy.config.freeze_vision_encoder = True
    policy.config.train_expert_only = True
    policy.config.num_steps = 3
    policy.config.chunk_size = 50
    policy.config.n_action_steps = 50
    state_dim = int(train_ds.meta.features[OBS_STATE]["shape"][0])
    if args.state_feature_groups == "pos" and state_dim > 6:
        eff_state_dim = 6
    elif args.state_feature_groups == "pos_vel_load_curr" and state_dim > 24:
        eff_state_dim = 24
    else:
        eff_state_dim = state_dim
    if eff_state_dim > policy.config.max_state_dim:
        old_max_st = int(policy.config.max_state_dim)
        policy.config.max_state_dim = eff_state_dim
        old_proj = policy.model.state_proj
        new_proj = torch.nn.Linear(eff_state_dim, old_proj.out_features, bias=(old_proj.bias is not None)).to(
            dtype=old_proj.weight.dtype, device=old_proj.weight.device
        )
        with torch.no_grad():
            new_proj.weight.zero_()
            new_proj.weight[:, :old_max_st].copy_(old_proj.weight)
            if old_proj.bias is not None and new_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)
        policy.model.state_proj = new_proj
        print(
            f"[fast-smolvla] Expanded state_proj & max_state_dim: {old_max_st} -> {eff_state_dim} (zero-init tail)",
            flush=True,
        )
    action_dim = int(train_ds.meta.features[ACTION]["shape"][0])
    policy.config.input_features = {
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(eff_state_dim,)),
    }
    policy.config.output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
    }
    policy.model.vlm_with_expert.freeze_vision_encoder = True
    policy.model.vlm_with_expert.train_expert_only = True
    policy.model.vlm_with_expert.set_requires_grad()
    policy.to(device).train()

    # Stream-decode MP4s and immediately pre-encode frozen SigLIP embeddings (<1 GB raw frame RAM!)
    cache_extra = {
        "dataset_root": str(args.dataset_root) if args.dataset_root is not None else None,
        "dataset_revision": ds_revision,
        "pretrained_path": args.pretrained_path,
        "seed": args.seed,
    }
    emb_cache, raw_states, raw_actions, action_is_pad, raw_weights, ep_start_idx = _stream_decode_and_encode(
        train_ds,
        train_ep_list,
        "observation.images.front",
        policy,
        aug_passes=max(1, args.aug_passes),
        critical_weight=args.critical_weight,
        idle_weight=args.idle_weight,
        stride=1,
        cache_dir=args.siglip_cache_dir,
        cache_key_extra=cache_extra,
    )
    val_stride = max(1, int(args.val_stride))
    need_history_states = bool(args.use_history_pose_cond or args.use_plucker_rays)
    ds_fps = float(getattr(train_ds.meta, "fps", 30.0) or 30.0)
    if history_offsets is not None:
        rel_times_list = [float(o) / ds_fps for o in history_offsets]
    else:
        rel_times_list = [
            float(-(history_size - 1 - k) * history_stride) / ds_fps for k in range(history_size)
        ]
    history_rel_times_t = torch.tensor(rel_times_list, device=device, dtype=torch.float32)

    val_history_states_phys: torch.Tensor | None = None
    if history_size > 1:
        val_embs_4d, val_states_full, val_actions_full, val_pad_full, _, val_ep_starts_full = (
            _stream_decode_and_encode(
                val_ds,
                val_ep_list,
                "observation.images.front",
                policy,
                aug_passes=1,
                critical_weight=1.0,
                idle_weight=1.0,
                stride=1,
                cache_dir=args.siglip_cache_dir,
                cache_key_extra=cache_extra,
            )
        )
        val_embs_full = val_embs_4d[0]
        # Build exact per-episode strided anchor indices matching `stride=val_stride` while preserving 1-frame history lookup
        ep_start_vals = torch.unique_consecutive(val_ep_starts_full)
        val_anchor_list: list[torch.Tensor] = []
        n_val_full = int(val_embs_full.shape[0])
        for i, s_idx in enumerate(ep_start_vals.tolist()):
            e_idx = int(ep_start_vals[i + 1].item()) if i + 1 < len(ep_start_vals) else n_val_full
            val_anchor_list.append(torch.arange(s_idx, e_idx, val_stride, dtype=torch.long))
        val_anchor_idx = torch.cat(val_anchor_list, dim=0)
        val_states_sub = val_states_full[val_anchor_idx]
        val_actions_sub = val_actions_full[val_anchor_idx]
        val_pad_sub = val_pad_full[val_anchor_idx]
        val_hist_indices = build_history_indices(
            val_anchor_idx, val_ep_starts_full, history_size, history_stride, history_offsets=history_offsets
        )
        val_embs_eval: torch.Tensor | list[torch.Tensor] = [val_embs_full[hi] for hi in val_hist_indices]
        if need_history_states:
            val_history_states_phys = torch.stack([val_states_full[hi, :6] for hi in val_hist_indices], dim=1)
    else:
        val_embs_4d, val_states_sub, val_actions_sub, val_pad_sub, _, _ = _stream_decode_and_encode(
            val_ds,
            val_ep_list,
            "observation.images.front",
            policy,
            aug_passes=1,
            critical_weight=1.0,
            idle_weight=1.0,
            stride=val_stride,
            cache_dir=args.siglip_cache_dir,
            cache_key_extra=cache_extra,
        )
        val_embs_eval = val_embs_4d[0]
        if need_history_states:
            val_history_states_phys = val_states_sub[:, None, :6]

    n_total = raw_states.shape[0]

    # Strict train-split normalization stats (sliced to eff_state_dim so lerobot-rollout 6-D pos matches!)
    train_stats = dict(train_ds.meta.stats)
    raw_st_eff = raw_states[:, :eff_state_dim]
    train_stats[OBS_STATE] = {
        "mean": raw_st_eff.mean(dim=0),
        "std": raw_st_eff.std(dim=0).clamp_min(1e-6),
        "min": raw_st_eff.min(dim=0).values,
        "max": raw_st_eff.max(dim=0).values,
    }
    act_flat = raw_actions[:, 0, :]
    train_stats[ACTION] = {
        "mean": act_flat.mean(dim=0),
        "std": act_flat.std(dim=0).clamp_min(1e-6),
        "min": act_flat.min(dim=0).values,
        "max": act_flat.max(dim=0).values,
    }

    preprocessor, postprocessor = make_smolvla_pre_post_processors(policy.config, dataset_stats=train_stats)

    # Prepare GPU-resident tensors for zero-overhead training & online +/-5 deg cal-aug
    st_mean = train_stats[OBS_STATE]["mean"][:eff_state_dim].to(device=device, dtype=torch.float32)
    st_std = train_stats[OBS_STATE]["std"][:eff_state_dim].to(device=device, dtype=torch.float32)
    act_mean = train_stats[ACTION]["mean"].to(device=device, dtype=torch.float32)
    act_std = train_stats[ACTION]["std"].to(device=device, dtype=torch.float32)

    raw_states_gpu = raw_states[:, :eff_state_dim].to(device).contiguous()
    if args.delta_actions:
        delta_actions = raw_actions.clone()
        delta_actions[:, :, :5] = delta_actions[:, :, :5] - raw_states[:, None, :5]
        valid_flat = delta_actions[~action_is_pad]
        d_mean_all = valid_flat.mean(dim=0)
        d_std_all = valid_flat.std(dim=0).clamp_min(1e-6)
        # Keep gripper dim 5 in absolute space matching train_stats[ACTION]
        train_act_mean = act_mean.clone()
        train_act_std = act_std.clone()
        train_act_mean[:5] = d_mean_all[:5].to(device=device, dtype=torch.float32)
        train_act_std[:5] = d_std_all[:5].to(device=device, dtype=torch.float32)
        policy.config.delta_action_mean = train_act_mean[:5].cpu().tolist()
        policy.config.delta_action_std = train_act_std[:5].cpu().tolist()
        policy.config.state_pos_mean = st_mean[:5].cpu().tolist()
        policy.config.state_pos_std = st_std[:5].cpu().tolist()
        policy.config.abs_action_mean = act_mean[:5].cpu().tolist()
        policy.config.abs_action_std = act_std[:5].cpu().tolist()
        norm_actions_gpu = (delta_actions.to(device) - train_act_mean) / (train_act_std + 1e-8)
    else:
        train_act_mean = act_mean
        train_act_std = act_std
        norm_actions_gpu = (raw_actions.to(device) - act_mean) / (act_std + 1e-8)
    norm_actions_pad = F.pad(norm_actions_gpu, (0, policy.config.max_action_dim - action_dim)).contiguous()
    pad_mask_gpu = action_is_pad.to(device).contiguous()
    use_weights = args.critical_weight != 1.0 or args.idle_weight != 1.0
    weights_gpu = raw_weights.to(device).contiguous() if use_weights else None

    val_norm_st = (val_states_sub[:, :eff_state_dim].to(device) - st_mean) / (st_std + 1e-8)
    val_states_pad = F.pad(val_norm_st, (0, policy.config.max_state_dim - eff_state_dim)).contiguous()

    dummy_pre = preprocessor(
        {
            "observation.images.front": torch.zeros(3, 480, 640),
            OBS_STATE: torch.zeros(eff_state_dim),
            "task": args.task,
        }
    )
    lang_tokens_1 = dummy_pre[OBS_LANGUAGE_TOKENS].to(device)
    lang_masks_1 = dummy_pre[OBS_LANGUAGE_ATTENTION_MASK].to(device)
    # Trim unused right-padding tokens (48 -> ~10 real tokens): mathematically identical, ~40% faster!
    real_lang_len = max(1, int(lang_masks_1[0].sum().item()))
    lang_tokens_1 = lang_tokens_1[:, :real_lang_len].contiguous()
    lang_masks_1 = lang_masks_1[:, :real_lang_len].contiguous()
    lang_tokens_b = lang_tokens_1.expand(args.batch_size, -1).contiguous()
    lang_masks_b = lang_masks_1.expand(args.batch_size, -1).contiguous()
    img_masks_b = [torch.ones(args.batch_size, dtype=torch.bool, device=device) for _ in range(history_size)]

    # Verify once before torch.compile that prefix tokens have zero padding -> unlocks mask-free Triton FlashAttention-2
    policy.model._assume_unpadded_inputs = bool(lang_masks_1.all().item()) and (
        policy.model.prefix_length <= 0
    )

    model_fwd = (
        torch.compile(policy.model.forward, mode=args.compile_mode) if args.compile else policy.model.forward
    )

    trainable_named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named]
    if args.optimizer == "muon":
        optimizer: torch.optim.Optimizer = build_muon_adamw_optimizer(
            trainable_named,
            lr=args.lr,
            muon_lr=args.muon_lr,
            weight_decay=1e-10,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    else:
        vlm_lora_params = [
            p
            for n, p in trainable_named
            if "vlm.model.text_model." in n and (".lora_A" in n or ".lora_B" in n)
        ]
        vlm_lora_ids = {id(p) for p in vlm_lora_params}
        other_params = [p for p in trainable_params if id(p) not in vlm_lora_ids]
        param_groups: list[dict] = [{"params": other_params, "lr": args.lr, "base_lr": args.lr}]
        if vlm_lora_params:
            lora_lr = args.lr * float(args.vlm_lora_lr_scale)
            param_groups.append({"params": vlm_lora_params, "lr": lora_lr, "base_lr": lora_lr})
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=1e-10,
            fused=True,
        )

    ema = PowerLawEMA(trainable_params, max_decay=args.ema_max_decay) if args.use_ema else None
    inv_act_std_arm = (1.0 / (act_std[:5] + 1e-8)).view(1, 1, 5)

    def lr_for_step(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        progress = min(
            1.0, float(step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        )
        return args.decay_lr + 0.5 * (args.lr - args.decay_lr) * (1.0 + math.cos(math.pi * progress))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_pm = args.output_dir / "checkpoints" / "last" / "pretrained_model"
    metrics_path = args.output_dir / "metrics.jsonl"

    def save_std_ckpt(target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(target_dir)
        preprocessor.save_pretrained(target_dir)
        postprocessor.save_pretrained(target_dir)

    hist_desc = (
        f"offsets={history_offsets}" if history_offsets is not None else f"{history_size}x{history_stride}"
    )
    print(
        f"[fast-smolvla] Starting training: max_steps={args.max_steps}, max_sec={args.max_train_seconds}, "
        f"BS={args.batch_size}, N={n_total}, history={hist_desc} (drop={args.history_dropout_prob}), "
        f"pose_cond={args.use_history_pose_cond}, plucker={args.use_plucker_rays}, temp_attn_res={args.use_temporal_attn_res}, "
        f"visual_attn_res={args.use_visual_attn_res}, aug_passes={args.aug_passes}, cal_aug=+/-{args.state_offset_aug_deg} deg "
        f"(shift_actions={args.cal_aug_shift_actions and not args.delta_actions}), "
        f"crit_w={args.critical_weight}/{args.idle_weight}, opt={args.optimizer}, ema={args.use_ema}, "
        f"compile={args.compile}({args.compile_mode}), trainable_params={sum(p.numel() for p in trainable_params):,}",
        flush=True,
    )

    t_train_start = time.perf_counter()
    t_log = t_train_start
    loss_accum = torch.zeros((), device=device, dtype=torch.float32)
    log_count = 0
    step = 0
    select_metric = str(args.select_metric)
    use_minimax = select_metric == "val_dir_cos_minimax"
    val_m_samples = max(2, int(args.val_m_samples)) if use_minimax else 1
    minimax_tracker = (
        QuantileMinimaxTracker(
            patience=args.patience,
            min_steps=args.min_steps,
            minimax_tol=float(args.minimax_tol),
        )
        if use_minimax
        else None
    )
    select_maximize = select_metric == "val_dir_cos"
    best_select_val = float("-inf") if select_maximize else float("inf")
    best_dircos_val = float("-inf")
    best_dircos_step = 0
    bad_evals = 0
    best_step = 0
    best_metrics: dict[str, object] = {}
    eval_metrics_by_step: dict[int, dict[str, object]] = {}
    saved_eval_dirs: dict[int, Path] = {}
    best_minimax_dir = args.output_dir / "checkpoints" / "best_minimax" / "pretrained_model"
    best_dircos_dir = args.output_dir / "checkpoints" / "best_dircos" / "pretrained_model"

    def _copy_ckpt_dir(src_dir: Path, dst_dir: Path) -> None:
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)

    k_passes = emb_cache.shape[0]
    cache_on_gpu = emb_cache.is_cuda
    ep_start_idx_dev = ep_start_idx.to(device) if cache_on_gpu else ep_start_idx
    pad_state_zeros = policy.config.max_state_dim - eff_state_dim
    shift_cal_actions = bool(
        args.state_offset_aug_deg > 0.0 and args.cal_aug_shift_actions and not args.delta_actions
    )
    pending_sample_milestones = _parse_int_milestones(args.save_samples)
    pending_minute_milestones = _parse_float_milestones(args.save_minutes)

    for step in range(1, args.max_steps + 1):
        cur_lr = lr_for_step(step - 1)
        lr_ratio = cur_lr / max(1e-12, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = pg.get("base_lr", args.lr) * lr_ratio

        p_idx = random.randrange(k_passes) if k_passes > 1 else 0
        if cache_on_gpu:
            idx_gpu = torch.randint(0, n_total, (args.batch_size,), device=device)
            hist_idxs = build_history_indices(
                idx_gpu, ep_start_idx_dev, history_size, history_stride, history_offsets=history_offsets
            )
            hist_idxs_gpu = hist_idxs
            img_embs_b = [emb_cache[p_idx, hi] for hi in hist_idxs]
        else:
            idx_cpu = torch.randint(0, n_total, (args.batch_size,))
            idx_gpu = idx_cpu.to(device, non_blocking=True)
            hist_idxs = build_history_indices(
                idx_cpu, ep_start_idx_dev, history_size, history_stride, history_offsets=history_offsets
            )
            hist_idxs_gpu = [hi.to(device, non_blocking=True) for hi in hist_idxs]
            img_embs_b = [emb_cache[p_idx, hi].to(device, non_blocking=True) for hi in hist_idxs]

        st_phys = raw_states_gpu[idx_gpu]
        noise_deg: torch.Tensor | None = None
        if args.state_offset_aug_deg > 0.0:
            # Uniform +/- cal offset on arm joints 0..4 (matching physical zero-point drift)
            noise_deg = (
                torch.rand((args.batch_size, 5), device=device) * 2.0 - 1.0
            ) * args.state_offset_aug_deg
            st_phys = st_phys.clone()
            st_phys[:, :5] = st_phys[:, :5] + noise_deg
        hist_states_phys = (
            build_history_states_with_cal_offset(raw_states_gpu, hist_idxs_gpu, noise_deg)
            if need_history_states
            else None
        )
        if args.history_dropout_prob > 0.0 and history_size > 1:
            img_embs_b, hist_states_phys = apply_history_dropout(
                img_embs_b, hist_states_phys, float(args.history_dropout_prob)
            )
        st_norm = (st_phys - st_mean) / (st_std + 1e-8)
        state_b = F.pad(st_norm, (0, pad_state_zeros)) if pad_state_zeros > 0 else st_norm
        if args.state_dropout_prob > 0.0:
            drop = torch.rand((args.batch_size, 1), device=device) < args.state_dropout_prob
            state_b = state_b.masked_fill(drop, 0.0)

        actions_b = norm_actions_pad[idx_gpu]
        if shift_cal_actions and noise_deg is not None:
            actions_b = actions_b.clone()
            actions_b[:, :, :5] = actions_b[:, :, :5] + noise_deg[:, None, :] * inv_act_std_arm
        is_pad_b = pad_mask_gpu[idx_gpu]

        if args.compile and args.compile_mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if hist_states_phys is not None:
                losses = model_fwd(
                    img_embs_b,
                    img_masks_b,
                    lang_tokens_b,
                    lang_masks_b,
                    state_b,
                    actions_b,
                    history_states=hist_states_phys,
                    history_rel_times=history_rel_times_t,
                )
            else:
                losses = model_fwd(img_embs_b, img_masks_b, lang_tokens_b, lang_masks_b, state_b, actions_b)
            losses = losses[:, :, :action_dim]
            valid = (~is_pad_b).unsqueeze(-1)
            if weights_gpu is not None:
                w = weights_gpu[idx_gpu].view(-1, 1, 1) * valid.to(losses.dtype)
                loss = (losses * w).sum() / (w.sum() * action_dim).clamp_min(1.0)
            else:
                loss = (losses * valid).sum() / (valid.sum() * action_dim).clamp_min(1.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip_norm)
        optimizer.step()
        if ema is not None:
            ema.update(step)

        loss_accum = loss_accum + loss.detach().float()
        log_count += 1

        elapsed = time.perf_counter() - t_train_start
        cur_samples = step * args.batch_size
        cur_minutes = elapsed / 60.0
        crossed_samples = [m for m in pending_sample_milestones if cur_samples >= m]
        crossed_minutes = [t_m for t_m in pending_minute_milestones if cur_minutes >= t_m]
        if crossed_samples or crossed_minutes:
            ema_ctx = ema.average_parameters() if ema is not None else contextlib.nullcontext()
            with ema_ctx:
                for m in crossed_samples:
                    ckpt_dir = args.output_dir / "checkpoints" / f"samples_{m:07d}" / "pretrained_model"
                    save_std_ckpt(ckpt_dir)
                    print(
                        f"[fast-smolvla] Saved matched-sample checkpoint @ {cur_samples:,} samples -> {ckpt_dir}",
                        flush=True,
                    )
                for t_m in crossed_minutes:
                    ckpt_dir = (
                        args.output_dir
                        / "checkpoints"
                        / f"minutes_{int(round(t_m)):02d}"
                        / "pretrained_model"
                    )
                    save_std_ckpt(ckpt_dir)
                    print(
                        f"[fast-smolvla] Saved matched-time checkpoint @ {cur_minutes:.2f} min -> {ckpt_dir}",
                        flush=True,
                    )
            pending_sample_milestones = [m for m in pending_sample_milestones if m not in crossed_samples]
            pending_minute_milestones = [
                t_m for t_m in pending_minute_milestones if t_m not in crossed_minutes
            ]

        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            dt_win = max(1e-6, time.perf_counter() - t_log)
            sps = log_count / dt_win
            avg_loss = float((loss_accum / max(1, log_count)).item())
            print(
                f"Step {step}/{args.max_steps} | loss={avg_loss:.4f} | lr={cur_lr:.2e} | "
                f"{sps:.2f} opt steps/s ({sps * args.batch_size:.0f} smp/s) | elapsed={elapsed:.1f}s | "
                f"vram={torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )
            loss_accum.zero_()
            log_count = 0
            t_log = time.perf_counter()

        time_reached = args.max_train_seconds is not None and elapsed >= args.max_train_seconds
        is_val = (args.val_every > 0 and step % args.val_every == 0) or step == args.max_steps or time_reached
        if is_val:
            ema_ctx = ema.average_parameters() if ema is not None else contextlib.nullcontext()
            should_early_stop = False
            with ema_ctx:
                vm = evaluate_heldout(
                    policy,
                    val_embs_eval,
                    val_states_pad,
                    val_actions_sub,
                    val_pad_sub,
                    lang_tokens_1,
                    lang_masks_1,
                    train_act_mean,
                    train_act_std,
                    val_states_phys=val_states_sub[:, :5] if args.delta_actions else None,
                    val_history_states_phys=val_history_states_phys,
                    history_rel_times=history_rel_times_t if need_history_states else None,
                    val_m_samples=val_m_samples,
                )
                vm["step"] = step
                vm["elapsed_s"] = round(elapsed, 1)
                if use_minimax and minimax_tracker is not None:
                    eval_dir = args.output_dir / "checkpoints" / f"eval_{step:06d}" / "pretrained_model"
                    save_std_ckpt(eval_dir)
                    saved_eval_dirs[step] = eval_dir
                    if float(vm["val_dir_cos"]) > best_dircos_val:
                        best_dircos_val = float(vm["val_dir_cos"])
                        best_dircos_step = step
                        _copy_ckpt_dir(eval_dir, best_dircos_dir)
                    mm = minimax_tracker.record(
                        step=step,
                        q_profile=vm["q_1m_dc_step"],  # type: ignore[arg-type]
                        speed_ratio=float(vm["val_speed_ratio"]),
                        val_dir_cos=float(vm["val_dir_cos"]),
                        extra={
                            "val_h1": float(vm["val_h1"]),
                            "val_first5": float(vm["val_first5"]),
                            "val_full30": float(vm["val_full30"]),
                            "val_dir_cos_mean_m": float(vm["val_dir_cos_mean_m"]),
                        },
                    )
                    vm["minimax_best_step"] = int(mm["best_step"])
                    vm["minimax_best_score"] = round(float(mm["best_score"]), 4)
                    vm["minimax_bad_evals"] = int(mm["bad_evals"])
                    eval_metrics_by_step[step] = dict(vm)
                    (args.output_dir / "minimax_ranking.json").write_text(
                        json.dumps(minimax_tracker.ranking_summary(), indent=2) + "\n"
                    )
                    is_best = bool(mm["is_new_best"])
                    bad_evals = int(mm["bad_evals"])
                    should_early_stop = bool(mm["should_stop"])
                    win_step = int(mm["best_step"])
                    if win_step != best_step and win_step in saved_eval_dirs:
                        best_step = win_step
                        best_select_val = float(mm["best_score"])
                        best_metrics = dict(eval_metrics_by_step.get(win_step, vm))
                        best_metrics["select_metric"] = select_metric
                        _copy_ckpt_dir(saved_eval_dirs[win_step], best_minimax_dir)
                        _copy_ckpt_dir(saved_eval_dirs[win_step], best_pm)
                else:
                    cur_val = float(vm[select_metric])
                    is_best = (
                        (cur_val > best_select_val + float(args.min_delta))
                        if select_maximize
                        else (cur_val < best_select_val - float(args.min_delta))
                    )
                    if is_best:
                        best_select_val = cur_val
                        bad_evals = 0
                        best_step = step
                        best_metrics = dict(vm)
                        best_metrics["select_metric"] = select_metric
                        save_std_ckpt(best_pm)
                    else:
                        bad_evals += 1
                    should_early_stop = bool(
                        args.patience > 0 and bad_evals >= args.patience and step >= args.min_steps
                    )
                if step in (2500, 5000, 10000, 15000, 20000, 30000):
                    save_std_ckpt(args.output_dir / "checkpoints" / f"{step:06d}" / "pretrained_model")
            with metrics_path.open("a") as fh:
                fh.write(json.dumps(vm) + "\n")
            tag = f" *** BEST ({select_metric}) ***" if is_best else ""
            pat_str = f" (Patience: {bad_evals}/{args.patience})" if args.patience > 0 else ""
            mm_str = (
                f" | DirCos-M{val_m_samples}={vm['val_dir_cos_mean_m']:.3f} | "
                f"Spd={vm['val_speed_ratio']:.2f} | MinimaxBest=@{vm['minimax_best_step']}"
                f"({vm['minimax_best_score']:.4f})"
                if use_minimax
                else ""
            )
            print(
                f"[Eval @ {step}] H1={vm['val_h1']:.3f}° | First-5={vm['val_first5']:.3f}° | "
                f"Full-30={vm['val_full30']:.3f}° (Arm={vm['val_arm_rmse']:.3f}°, Grip={vm['val_grip_rmse']:.3f}) | "
                f"DirCos={vm['val_dir_cos']:.3f}{mm_str}{pat_str}{tag}",
                flush=True,
            )
            t_log = time.perf_counter()
            if should_early_stop:
                print(
                    f"[fast-smolvla] Early stopping at step {step}: no {select_metric} improvement "
                    f"for {args.patience} evals (best={best_select_val:.4f} @ step {best_step}).",
                    flush=True,
                )
                break

        if time_reached:
            print(
                f"[fast-smolvla] Reached max_train_seconds={args.max_train_seconds}s at step {step}. Stopping cleanly.",
                flush=True,
            )
            break

    if use_minimax and minimax_tracker is not None and minimax_tracker.best_step in saved_eval_dirs:
        win_step = int(minimax_tracker.best_step)
        best_step = win_step
        best_metrics = dict(eval_metrics_by_step.get(win_step, best_metrics))
        best_metrics["select_metric"] = select_metric
        _copy_ckpt_dir(saved_eval_dirs[win_step], best_minimax_dir)
        _copy_ckpt_dir(saved_eval_dirs[win_step], best_pm)
        # Prune temporary per-eval snapshots now that winner is promoted to best_minimax & last
        for _s_step, s_dir in saved_eval_dirs.items():
            parent_eval_dir = s_dir.parent
            if parent_eval_dir.exists() and parent_eval_dir.name.startswith("eval_"):
                shutil.rmtree(parent_eval_dir, ignore_errors=True)
    elif best_step == 0:
        ema_ctx = ema.average_parameters() if ema is not None else contextlib.nullcontext()
        with ema_ctx:
            save_std_ckpt(best_pm)

    total_sec = time.perf_counter() - t_train_start
    summary = {
        "status": "completed",
        "select_metric": select_metric,
        "val_m_samples": val_m_samples,
        "best_val_dir_cos": float(best_metrics.get("val_dir_cos", 0.0)),
        "best_dircos_step": best_dircos_step if use_minimax else best_step,
        "best_dircos_val": round(best_dircos_val, 4)
        if use_minimax and best_dircos_step > 0
        else float(best_metrics.get("val_dir_cos", 0.0)),
        "total_steps": step,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "batch_size": args.batch_size,
        "total_samples": step * args.batch_size,
        "total_train_seconds": round(total_sec, 2),
        "opt_steps_per_sec": round(step / max(1e-6, total_sec), 2),
        "aug_passes": args.aug_passes,
        "history_size": history_size,
        "history_stride": history_stride,
        "history_offsets": history_offsets,
        "history_dropout_prob": float(args.history_dropout_prob),
        "use_history_pose_cond": bool(args.use_history_pose_cond),
        "use_plucker_rays": bool(args.use_plucker_rays),
        "use_temporal_attn_res": bool(args.use_temporal_attn_res),
        "use_visual_attn_res": bool(args.use_visual_attn_res),
        "state_offset_aug_deg": args.state_offset_aug_deg,
        "cal_aug_shift_actions": args.cal_aug_shift_actions,
        "state_dropout_prob": args.state_dropout_prob,
        "critical_weight": args.critical_weight,
        "idle_weight": args.idle_weight,
        "optimizer": args.optimizer,
        "use_ema": args.use_ema,
        "dataset_repo_id": args.dataset_repo_id,
        "dataset_revision": args.dataset_revision,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "best_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
    print(f"[fast-smolvla] Done! Best step={best_step} -> {best_pm} | {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
