#!/usr/bin/env python3
"""Fast RTX 3050-ready X-VLA trainer (Florence-2-large DaViT + BART enc, `lerobot/xvla-base`, 0.90B).

Saves 100% standard LeRobot `XVLAPolicy` + `preprocessor` + `postprocessor` checkpoints directly
compatible with `lerobot-rollout` (native BF16 ~2.5 GB VRAM on RTX 3050), `eval_stress_suite.py`,
and `push_checkpoint_to_hf.py`.

Key engineering adaptations for SO-101 1-cam wrist control:
  1. Native BF16 deployment (`--dtype bfloat16`) with FP32 master weights + CUDA BF16 autocast
     during training (preventing AdamW BF16 underflow at low VLM LR) and BF16 weight export.
  2. Strict train-split normalization (`MEAN_STD` or `MIN_MAX`) on `STATE` and `ACTION` while
     keeping `VISUAL=IDENTITY` (since `XVLAImageNetNormalizeProcessorStep` handles ImageNet norm).
  3. Clean 6-D (`pos`) and 24-D (`pos_vel_load_curr`) proprioception support: automatically extends
     `SoftPromptedTransformer.action_encoder` (`DomainAwareLinear`) from `xvla-base`'s 20-D proprio
     to 24-D with zero-init extra channels preserving exact pretrained action/proprio/time layout,
     and switches `action_mode="auto"` (20-D model head -> 6-D real SO-101 action loss & trimming).
  4. Single wrist camera (`observation.images.front`, `num_image_views=1`, `empty_cameras=0`) and
     `tokenizer_max_length=64` (fixing `xvla-base`'s `1024 > max_len_seq=512` padding overflow).
  5. Sequential single-pass PyAV video decode into a content-addressed RAM/memmap uint8 frame cache
     with online GPU ColorJitter + RandomAffine, 4x/0.1x critical/idle frame weighting, +/-5 deg
     arm calibration-offset augmentation, 25% state dropout, differential VLM LR (0.1x), fused
     CUDA AdamW, gradient checkpointing (`--grad-ckpt`), optional `torch.compile`, and Power-Law
     EMA weights evaluated & exported as the best checkpoint.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import hashlib
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
import torchvision.transforms.functional as tvf
from torchvision.transforms import v2 as T  # noqa: N812

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.common.vla_utils import resize_with_pad
from lerobot.policies.vam.robustness import (
    PowerLawEMA,
    compute_episode_frame_weights,
    resolve_state_dim,
)
from lerobot.policies.xvla.configuration_xvla import XVLAConfig
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_LANGUAGE_TOKENS, OBS_STATE

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

_NORM_MODE_MAP: dict[str, NormalizationMode] = {
    "MEAN_STD": NormalizationMode.MEAN_STD,
    "MIN_MAX": NormalizationMode.MIN_MAX,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    # Dataset & splits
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
    p.add_argument("--camera-key", type=str, default="observation.images.front")
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument(
        "--state-feature-groups",
        type=str,
        default="pos_vel_load_curr",
        choices=("pos", "pos_vel_load_curr", "all"),
        help="STS3215 telemetry subset: 'pos' (6-D), 'pos_vel_load_curr' (24-D), or 'all'.",
    )

    # Model & XVLA specifics
    p.add_argument("--pretrained-path", type=str, default="lerobot/xvla-base")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "bf16", "float32", "fp32"))
    p.add_argument("--norm-mode", type=str, default="MEAN_STD", choices=("MEAN_STD", "MIN_MAX"))
    p.add_argument(
        "--action-mode", type=str, default="auto", help="XVLA action_mode ('auto' for 6-D SO-101)."
    )
    p.add_argument("--num-denoising-steps", type=int, default=10)
    p.add_argument("--domain-id", type=int, default=0)
    p.add_argument("--tokenizer-max-length", type=int, default=64)
    p.add_argument(
        "--resize-height", type=int, default=224, help="Height for resize_imgs_with_padding (0 to disable)."
    )
    p.add_argument(
        "--resize-width", type=int, default=224, help="Width for resize_imgs_with_padding (0 to disable)."
    )
    p.add_argument("--freeze-vision-encoder", action="store_true", default=False)
    p.add_argument("--freeze-language-encoder", action="store_true", default=False)

    # Robustness & data augmentation
    p.add_argument("--img-aug", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--state-dropout-prob", type=float, default=0.25)
    p.add_argument("--state-offset-aug-deg", type=float, default=5.0)
    p.add_argument("--critical-weight", type=float, default=4.0)
    p.add_argument("--idle-weight", type=float, default=0.1)

    # Optimization & EMA
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4, help="Base LR for action transformer & soft prompts.")
    p.add_argument(
        "--vlm-lr-scale", type=float, default=0.1, help="Differential LR multiplier for Florence-2 VLM."
    )
    p.add_argument("--soft-prompt-lr-scale", type=float, default=1.0)
    p.add_argument("--decay-lr", type=float, default=2.5e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--max-train-seconds", type=float, default=None)
    p.add_argument("--grad-clip-norm", type=float, default=10.0)
    p.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema-max-decay", type=float, default=0.999)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile-mode", type=str, default="default")

    # Eval, caching & outputs
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-stride", type=int, default=15)
    p.add_argument("--val-batch-size", type=int, default=32)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-steps", type=str, default="2500,5000,10000,15000,20000")
    p.add_argument(
        "--frame-cache-dir",
        type=str,
        default=os.path.join(
            os.environ.get("VAM_CACHE_DIR", os.path.expanduser("~/.cache/video-vam")), "frame_cache"
        ),
        help="Content-addressed disk cache for decoded uint8 RGB frames ('none' to disable).",
    )
    p.add_argument(
        "--ram-cache-max-gb", type=float, default=16.0, help="Load frame cache into RAM if <= this GB."
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--hf-repo-id", type=str, default=None, help="Optional target HF Hub repo ID for upload note."
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def _parse_episode_range(spec: str) -> list[int]:
    parts = [int(x) for x in spec.split(":")]
    if len(parts) != 2:
        raise ValueError(f"Expected episode range 'start:end', got {spec!r}")
    return list(range(parts[0], parts[1]))


def _parse_int_set(spec: str) -> set[int]:
    if not spec.strip():
        return set()
    return {int(tok.strip()) for tok in spec.split(",") if tok.strip()}


def resize_xvla_proprio_dim(policy: XVLAPolicy, new_proprio_dim: int) -> bool:
    """Cleanly extend XVLA's `action_encoder` proprioception channels while preserving pretrained weights.

    `SoftPromptedTransformer.action_encoder` is a `DomainAwareLinear` whose input layout is:
        `[action_with_noise (dim_action) | proprio (dim_proprio) | time_emb (dim_time)]`.
    When `new_proprio_dim > current_dim_proprio` (e.g. extending `xvla-base` 20-D -> SO-101 24-D),
    we insert zero-initialized rows right between existing `proprio` and `time_emb` so step-0
    outputs match the pretrained model identically while new telemetry channels receive gradients.

    Returns True if resizing was performed, False if `new_proprio_dim <= current_dim_proprio`.
    """
    model = policy.model
    old_proprio = int(model.dim_proprio)
    if new_proprio_dim <= old_proprio:
        return False

    enc = model.transformer.action_encoder
    dim_action = int(model.dim_action)
    dim_time = int(model.transformer.dim_time)
    old_in = int(enc.input_size)
    out_dim = int(enc.output_size)
    num_domains = int(enc.fc.num_embeddings)

    expected_old_in = dim_action + old_proprio + dim_time
    if old_in != expected_old_in:
        raise ValueError(
            f"Unexpected XVLA action_encoder.input_size={old_in}; "
            f"expected dim_action({dim_action}) + dim_proprio({old_proprio}) + dim_time({dim_time})={expected_old_in}."
        )

    extra = new_proprio_dim - old_proprio
    new_in = old_in + extra
    device = enc.fc.weight.device
    dtype = enc.fc.weight.dtype

    with torch.no_grad():
        w_old = enc.fc.weight.data.view(num_domains, old_in, out_dim)
        w_act = w_old[:, :dim_action, :]
        w_prop = w_old[:, dim_action : dim_action + old_proprio, :]
        w_time = w_old[:, dim_action + old_proprio :, :]
        w_extra = torch.zeros((num_domains, extra, out_dim), device=device, dtype=dtype)
        w_new = (
            torch.cat([w_act, w_prop, w_extra, w_time], dim=1)
            .reshape(num_domains, new_in * out_dim)
            .contiguous()
        )

        new_fc = nn.Embedding(num_domains, new_in * out_dim).to(device=device, dtype=dtype)
        new_fc.weight.data.copy_(w_new)
        enc.fc = new_fc
        enc.input_size = new_in

    model.dim_proprio = new_proprio_dim
    policy.config.max_state_dim = new_proprio_dim
    return True


def build_xvla_config_from_pretrained(
    base_cfg: XVLAConfig,
    *,
    camera_key: str,
    image_shape_chw: tuple[int, int, int],
    eff_state_dim: int,
    action_dim: int,
    norm_mode: NormalizationMode,
    action_mode: str = "auto",
    num_denoising_steps: int = 10,
    tokenizer_max_length: int = 64,
    resize_imgs_with_padding: tuple[int, int] | None = (224, 224),
    freeze_vision_encoder: bool = False,
    freeze_language_encoder: bool = False,
    device: str = "cuda",
) -> XVLAConfig:
    """Adapt a pretrained `XVLAConfig` (e.g. `lerobot/xvla-base`) for 1-cam SO-101 training.

    Preserves `base_cfg.max_state_dim` and `base_cfg.max_action_dim` so `XVLAPolicy.from_pretrained`
    loads pretrained weights with `strict=True`; call `resize_xvla_proprio_dim` right afterwards if
    `eff_state_dim > base_cfg.max_state_dim`.
    """
    base_cfg.device = device
    # Keep FP32 master weights during training; export uses --dtype (default bfloat16).
    base_cfg.dtype = torch.float32
    base_cfg.action_mode = action_mode
    base_cfg.num_denoising_steps = int(num_denoising_steps)
    base_cfg.num_image_views = 1
    base_cfg.empty_cameras = 0
    base_cfg.resize_imgs_with_padding = resize_imgs_with_padding
    # Fix xvla-base's tokenizer_max_length=1024 > max_len_seq=512 padding overflow.
    base_cfg.tokenizer_max_length = int(
        min(tokenizer_max_length, max(16, base_cfg.max_len_seq - base_cfg.chunk_size - 64))
    )
    base_cfg.pad_language_to = "max_length"
    base_cfg.freeze_vision_encoder = bool(freeze_vision_encoder)
    base_cfg.freeze_language_encoder = bool(freeze_language_encoder)
    base_cfg.train_policy_transformer = True
    base_cfg.train_soft_prompts = True

    # VISUAL MUST stay IDENTITY because XVLAImageNetNormalizeProcessorStep normalizes images!
    base_cfg.normalization_mapping = {
        "VISUAL": NormalizationMode.IDENTITY,
        "STATE": norm_mode,
        "ACTION": norm_mode,
    }
    base_cfg.input_features = {
        camera_key: PolicyFeature(type=FeatureType.VISUAL, shape=image_shape_chw),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(eff_state_dim,)),
    }
    base_cfg.output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
    }
    return base_cfg


def _enable_xvla_gradient_checkpointing(policy: XVLAPolicy) -> None:
    """Enable gradient checkpointing on Florence-2 BART encoder and SoftPromptedTransformer blocks."""
    lm = getattr(policy.model.vlm, "language_model", None)
    if lm is not None and hasattr(lm, "gradient_checkpointing_enable"):
        try:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            lm.gradient_checkpointing_enable()

    # Wrap each SoftPromptedTransformer block forward when training
    for block in policy.model.transformer.blocks:
        if getattr(block, "_xvla_gc_wrapped", False):
            continue
        orig_forward = block.forward

        def _make_ckpt_forward(fn: Any, mod: nn.Module) -> Any:
            def _ckpt_forward(x: torch.Tensor) -> torch.Tensor:
                if mod.training and torch.is_grad_enabled():
                    return torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)
                return fn(x)

            return _ckpt_forward

        block.forward = _make_ckpt_forward(orig_forward, block)  # type: ignore[method-assign]
        block._xvla_gc_wrapped = True  # type: ignore[attr-defined]


def _compute_store_hw(
    orig_hw: tuple[int, int],
    resize_with_pad_hw: tuple[int, int] | None,
) -> tuple[int, int]:
    """Compute exact aspect-preserving storage `(H, W)` so frames stay compact with zero distortion."""
    orig_h, orig_w = orig_hw
    if resize_with_pad_hw is None:
        return orig_h, orig_w
    rh, rw = resize_with_pad_hw
    scale = min(rw / float(orig_w), rh / float(orig_h))
    if scale >= 1.0:
        return orig_h, orig_w
    return max(1, int(round(orig_h * scale))), max(1, int(round(orig_w * scale)))


def _decode_split_frames_and_tabular(
    ds: LeRobotDataset,
    ep_list: list[int],
    cam_key: str,
    *,
    chunk_size: int,
    store_hw: tuple[int, int],
    critical_weight: float = 4.0,
    idle_weight: float = 0.1,
    stride: int = 1,
    cache_dir: str | None = None,
    cache_key_extra: dict[str, object] | None = None,
    ram_cache_max_gb: float = 16.0,
    device: torch.device | None = None,
) -> tuple[np.ndarray | torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequential single-pass PyAV video decode into a RAM tensor or OS page-cached uint8 memmap.

    Returns `(frames_u8_nhwc, states_phys, actions_phys_chunks, action_is_pad, frame_weights)`.
    """
    t0 = time.perf_counter()
    meta = ds.meta
    root = ds.root
    hf = ds.hf_dataset
    ep_col = np.asarray(hf["episode_index"])
    ts_col = np.asarray(hf["timestamp"], dtype=np.float64)
    st_col = np.asarray(hf["observation.state"], dtype=np.float32)
    act_col = np.asarray(hf["action"], dtype=np.float32)

    ep_records: list[tuple[int, str, np.ndarray]] = []
    states_list: list[torch.Tensor] = []
    actions_list: list[torch.Tensor] = []
    pad_list: list[torch.Tensor] = []
    weights_list: list[torch.Tensor] = []

    for ep_idx in ep_list:
        idxs = np.nonzero(ep_col == ep_idx)[0]
        if len(idxs) == 0:
            continue
        ep_meta = meta.episodes[ep_idx]
        from_ts = float(ep_meta[f"videos/{cam_key}/from_timestamp"])
        vp = str(root / meta.get_video_file_path(ep_idx, cam_key))

        ep_st = torch.from_numpy(st_col[idxs])
        ep_act = torch.from_numpy(act_col[idxs])
        t_ep = int(ep_st.shape[0])
        act_chunks = torch.zeros((t_ep, chunk_size, ep_act.shape[-1]), dtype=torch.float32)
        pad_mask = torch.zeros((t_ep, chunk_size), dtype=torch.bool)
        for t in range(t_ep):
            end = min(t_ep, t + chunk_size)
            valid_len = end - t
            act_chunks[t, :valid_len] = ep_act[t:end]
            if valid_len < chunk_size:
                act_chunks[t, valid_len:] = ep_act[-1]
                pad_mask[t, valid_len:] = True

        # Pass full telemetry state so contact load/current spikes also trigger critical weights.
        w = compute_episode_frame_weights(
            ep_st, act_chunks, critical_weight=critical_weight, idle_weight=idle_weight, fps=int(meta.fps)
        )
        ep_ts = ts_col[idxs] + from_ts
        if stride > 1:
            sl = slice(None, None, stride)
            ep_st = ep_st[sl]
            act_chunks = act_chunks[sl]
            pad_mask = pad_mask[sl]
            w = w[sl]
            ep_ts = ep_ts[sl]

        ep_records.append((ep_idx, vp, ep_ts))
        states_list.append(ep_st)
        actions_list.append(act_chunks)
        pad_list.append(pad_mask)
        weights_list.append(w)

    states = torch.cat(states_list, dim=0)
    actions = torch.cat(actions_list, dim=0)
    action_is_pad = torch.cat(pad_list, dim=0)
    weights = torch.cat(weights_list, dim=0)
    n_total = int(states.shape[0])
    sh, sw = store_hw
    shape_tuple = (n_total, sh, sw, 3)
    n_bytes = int(np.prod(shape_tuple))
    gb = n_bytes / (1024**3)
    load_into_ram = gb <= float(ram_cache_max_gb)

    cache_bin_path: Path | None = None
    if cache_dir and cache_dir.lower() != "none":
        key_payload = {
            "v": 1,
            "repo_id": getattr(ds, "repo_id", str(root)),
            "ep_list": ep_list,
            "cam_key": cam_key,
            "stride": stride,
            "store_hw": [sh, sw],
            "shape": list(shape_tuple),
            **(cache_key_extra or {}),
        }
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_bin_path = cdir / f"frames_{sh}x{sw}_{digest}.u8.bin"
        if cache_bin_path.is_file() and cache_bin_path.stat().st_size == n_bytes:
            t_load = time.perf_counter()
            if load_into_ram:
                arr = np.fromfile(cache_bin_path, dtype=np.uint8).reshape(shape_tuple)
                frames_out: np.ndarray | torch.Tensor = torch.from_numpy(arr)
                mode_str = "RAM"
            else:
                frames_out = np.memmap(cache_bin_path, dtype=np.uint8, mode="r", shape=shape_tuple)
                mode_str = "memmap"
            print(
                f"[fast-xvla] Frame cache HIT ({cache_bin_path.name}): shape={shape_tuple} "
                f"({gb:.2f} GB, {mode_str}) in {time.perf_counter() - t_load:.2f}s",
                flush=True,
            )
            return frames_out, states, actions, action_is_pad, weights

    if cache_bin_path is not None:
        tmp_path = cache_bin_path.with_suffix(".tmp")
        dst_arr: np.ndarray = np.memmap(tmp_path, dtype=np.uint8, mode="w+", shape=shape_tuple)
    else:
        tmp_path = None
        dst_arr = np.empty(shape_tuple, dtype=np.uint8)

    by_mp4: dict[str, list[tuple[int, int, np.ndarray]]] = {}
    offset = 0
    for ep_idx, vp, ep_ts in ep_records:
        count = len(ep_ts)
        by_mp4.setdefault(vp, []).append((ep_idx, offset, ep_ts))
        offset += count

    resize_device = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    for vp_i, (vp, ep_entries) in enumerate(by_mp4.items(), start=1):
        t_mp4 = time.perf_counter()
        frames_list: list[np.ndarray] = []
        ts_list: list[float] = []
        with av.open(vp) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            tb = float(stream.time_base) if stream.time_base is not None else 1.0 / float(meta.fps)
            fps_v = float(stream.average_rate) if stream.average_rate is not None else float(meta.fps)
            for fr in container.decode(stream):
                frames_list.append(fr.to_ndarray(format="rgb24"))
                ts_list.append(float(fr.pts * tb) if fr.pts is not None else len(ts_list) / fps_v)
        n_v = len(frames_list)

        req_fi: list[int] = []
        req_dst: list[int] = []
        for _ep_idx, ep_off, ep_ts in ep_entries:
            for local_i, qt in enumerate(ep_ts):
                pos = bisect.bisect_left(ts_list, float(qt))
                if pos <= 0:
                    fi = 0
                elif pos >= n_v:
                    fi = n_v - 1
                else:
                    fi = pos if abs(ts_list[pos] - qt) < abs(qt - ts_list[pos - 1]) else pos - 1
                req_fi.append(fi)
                req_dst.append(ep_off + local_i)

        n_req = len(req_fi)
        need_resize = (frames_list[0].shape[0], frames_list[0].shape[1]) != (sh, sw)
        for s in range(0, n_req, 128):
            e = min(n_req, s + 128)
            batch_np = np.stack([frames_list[fi] for fi in req_fi[s:e]], axis=0)
            if need_resize:
                t_u8 = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(resize_device)
                t_res = tvf.resize(
                    t_u8, [sh, sw], interpolation=tvf.InterpolationMode.BILINEAR, antialias=True
                )
                batch_np = t_res.permute(0, 2, 3, 1).cpu().numpy()
            dst_arr[req_dst[s:e]] = batch_np

        frames_list.clear()
        ts_list.clear()
        print(
            f"[fast-xvla] Decoded MP4 {vp_i}/{len(by_mp4)}: {n_req} frames -> {sh}x{sw} in {time.perf_counter() - t_mp4:.1f}s",
            flush=True,
        )

    if cache_bin_path is not None and tmp_path is not None:
        if isinstance(dst_arr, np.memmap):
            dst_arr.flush()
            del dst_arr
        tmp_path.replace(cache_bin_path)
        if load_into_ram:
            frames_out = torch.from_numpy(np.fromfile(cache_bin_path, dtype=np.uint8).reshape(shape_tuple))
            mode_str = "RAM"
        else:
            frames_out = np.memmap(cache_bin_path, dtype=np.uint8, mode="r", shape=shape_tuple)
            mode_str = "memmap"
    else:
        frames_out = torch.from_numpy(dst_arr)
        mode_str = "RAM"

    print(
        f"[fast-xvla] Frame cache ready: shape={shape_tuple} ({gb:.2f} GB, {mode_str}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return frames_out, states, actions, action_is_pad, weights


def _normalize_tensor(
    x: torch.Tensor,
    stats: dict[str, torch.Tensor],
    mode: NormalizationMode,
    eps: float = 1e-8,
) -> torch.Tensor:
    if mode == NormalizationMode.MEAN_STD:
        return (x - stats["mean"]) / (stats["std"] + eps)
    if mode == NormalizationMode.MIN_MAX:
        denom = stats["max"] - stats["min"]
        denom = torch.where(denom == 0, torch.full_like(denom, eps), denom)
        return 2.0 * (x - stats["min"]) / denom - 1.0
    raise ValueError(f"Unsupported norm mode: {mode}")


def _unnormalize_tensor(
    y: torch.Tensor,
    stats: dict[str, torch.Tensor],
    mode: NormalizationMode,
    eps: float = 1e-8,
) -> torch.Tensor:
    if mode == NormalizationMode.MEAN_STD:
        return y * stats["std"] + stats["mean"]
    if mode == NormalizationMode.MIN_MAX:
        denom = stats["max"] - stats["min"]
        denom = torch.where(denom == 0, torch.full_like(denom, eps), denom)
        return (y + 1.0) * 0.5 * denom + stats["min"]
    raise ValueError(f"Unsupported norm mode: {mode}")


def _fetch_images_01(
    frames_store: np.ndarray | torch.Tensor,
    idx_cpu: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(frames_store, torch.Tensor):
        batch_u8 = frames_store[idx_cpu]
    else:
        batch_u8 = torch.from_numpy(np.array(frames_store[idx_cpu.numpy()], copy=True))
    return batch_u8.to(device=device, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)


def _preprocess_images_gpu(
    imgs_01: torch.Tensor,
    imagenet_mean: torch.Tensor,
    imagenet_std: torch.Tensor,
    resize_hw: tuple[int, int] | None,
) -> torch.Tensor:
    """Apply exact XVLA ImageNet normalization + `resize_with_pad(..., pad_value=0.0)` on GPU."""
    imgs = (imgs_01 - imagenet_mean) / imagenet_std
    if resize_hw is not None:
        imgs = resize_with_pad(imgs, resize_hw[0], resize_hw[1], pad_value=0.0)
    return imgs.unsqueeze(1)  # (B, 1, C, H, W)


def build_xvla_param_groups(
    policy: XVLAPolicy,
    *,
    lr: float,
    vlm_lr_scale: float,
    soft_prompt_lr_scale: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Differential LR param groups matching XVLA's recipe (0.1x VLM, 1.0x head/soft prompts)."""
    vlm_decay: list[nn.Parameter] = []
    vlm_no_decay: list[nn.Parameter] = []
    soft_prompt_params: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no_decay: list[nn.Parameter] = []

    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim == 1 or name.endswith(".bias") or "norm" in name.lower()
        if "vlm." in name:
            (vlm_no_decay if is_no_decay else vlm_decay).append(param)
        elif "soft_prompt" in name:
            soft_prompt_params.append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    groups: list[dict[str, Any]] = []
    if vlm_decay:
        groups.append(
            {
                "params": vlm_decay,
                "lr": lr * vlm_lr_scale,
                "lr_scale": vlm_lr_scale,
                "weight_decay": weight_decay * 0.1,
            }
        )
    if vlm_no_decay:
        groups.append(
            {"params": vlm_no_decay, "lr": lr * vlm_lr_scale, "lr_scale": vlm_lr_scale, "weight_decay": 0.0}
        )
    if soft_prompt_params:
        groups.append(
            {
                "params": soft_prompt_params,
                "lr": lr * soft_prompt_lr_scale,
                "lr_scale": soft_prompt_lr_scale,
                "weight_decay": 0.0,
            }
        )
    if head_decay:
        groups.append({"params": head_decay, "lr": lr, "lr_scale": 1.0, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": lr, "lr_scale": 1.0, "weight_decay": 0.0})
    return groups


def save_xvla_standard_checkpoint(
    policy: XVLAPolicy,
    preprocessor: Any,
    postprocessor: Any,
    target_dir: Path,
    *,
    export_dtype: torch.dtype,
) -> None:
    """Save standard LeRobot `XVLAPolicy` + processors with `export_dtype` (BF16 for RTX 3050).

    Exports clean, uncompiled (`_orig_mod.`-free) safetensors weights in `export_dtype` alongside
    `config.json` with `dtype=export_dtype`, leaving FP32 master weights untouched on the live model.
    """
    from safetensors.torch import save_file

    target_dir.mkdir(parents=True, exist_ok=True)
    orig_cfg_dtype = policy.config.dtype
    try:
        policy.config.dtype = export_dtype
        policy.config.save_pretrained(target_dir)
        sd_export: dict[str, torch.Tensor] = {}
        for k, v in policy.state_dict().items():
            clean_k = k.replace("._orig_mod.", ".")
            out_dtype = export_dtype if v.is_floating_point() else v.dtype
            sd_export[clean_k] = v.detach().to(device="cpu", dtype=out_dtype).contiguous()
        # Deduplicate tied embedding weight (`shared.weight` vs `encoder.embed_tokens.weight`) for safetensors;
        # `XVLAPolicy.from_pretrained` restores the alias automatically.
        shared_key = "model.vlm.language_model.shared.weight"
        embed_key = "model.vlm.language_model.encoder.embed_tokens.weight"
        if shared_key in sd_export and embed_key in sd_export:
            sd_export.pop(embed_key)
        save_file(sd_export, str(target_dir / "model.safetensors"))
        preprocessor.save_pretrained(target_dir)
        postprocessor.save_pretrained(target_dir)
    finally:
        policy.config.dtype = orig_cfg_dtype


@torch.no_grad()
def evaluate_heldout_xvla(
    policy: XVLAPolicy,
    val_frames: np.ndarray | torch.Tensor,
    val_states_pad: torch.Tensor,
    val_actions_phys: torch.Tensor,
    val_is_pad: torch.Tensor,
    lang_tokens_1: torch.Tensor,
    domain_id: int,
    act_stats_gpu: dict[str, torch.Tensor],
    norm_mode: NormalizationMode,
    imagenet_mean: torch.Tensor,
    imagenet_std: torch.Tensor,
    *,
    eval_bs: int = 32,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Fast batched held-out evaluation (physical deg RMSE over H1, First-5, Full-30, Arm, Grip)."""
    was_training = policy.training
    policy.eval()
    device = lang_tokens_1.device
    n_val = int(val_states_pad.shape[0])
    action_dim = int(val_actions_phys.shape[-1])
    chunk_eval = min(30, int(policy.config.chunk_size), int(val_actions_phys.shape[1]))
    resize_hw = policy.config.resize_imgs_with_padding

    preds_all: list[torch.Tensor] = []
    for s in range(0, n_val, eval_bs):
        e = min(n_val, s + eval_bs)
        bs = e - s
        idx_cpu = torch.arange(s, e, dtype=torch.long)
        imgs_01 = _fetch_images_01(val_frames, idx_cpu, device)
        imgs_5d = _preprocess_images_gpu(imgs_01, imagenet_mean, imagenet_std, resize_hw)
        img_mask = torch.ones((bs, 1), dtype=torch.bool, device=device)
        st = val_states_pad[s:e].to(device)
        lt = lang_tokens_1.expand(bs, -1)
        dom = torch.full((bs,), int(domain_id), dtype=torch.long, device=device)
        gen = torch.Generator(device=device).manual_seed(42 + s)
        noise = torch.randn(
            (bs, policy.config.chunk_size, policy.model.dim_action),
            device=device,
            dtype=torch.float32,
            generator=gen,
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if (device.type == "cuda" and amp_dtype == torch.bfloat16)
            else contextlib.nullcontext()
        )
        with amp_ctx:
            pred_norm = policy.model.generate_actions(
                input_ids=lt,
                image_input=imgs_5d,
                image_mask=img_mask,
                domain_id=dom,
                proprio=st,
                steps=policy.config.num_denoising_steps,
                noise=noise,
            )
        pred_phys = _unnormalize_tensor(
            pred_norm[:, :chunk_eval, :action_dim].float(), act_stats_gpu, norm_mode
        )
        preds_all.append(pred_phys.cpu())

    if was_training:
        policy.train()

    pred = torch.cat(preds_all, dim=0)
    tgt = val_actions_phys[:, :chunk_eval, :]
    valid = (~val_is_pad[:, :chunk_eval]).unsqueeze(-1).float()

    def _rmse(k: int) -> float:
        kk = min(k, chunk_eval)
        p, t, v = pred[:, :kk], tgt[:, :kk], valid[:, :kk]
        denom = float(v.sum().item() * action_dim)
        return math.sqrt(float(((p - t).square() * v).sum().item()) / max(1.0, denom))

    arm_dim = min(5, action_dim)
    arm_rmse = math.sqrt(
        float((((pred[:, :, :arm_dim] - tgt[:, :, :arm_dim]).square()) * valid).sum().item())
        / max(1.0, float(valid.sum().item() * arm_dim))
    )
    grip_rmse = (
        math.sqrt(
            float((((pred[:, :, 5:6] - tgt[:, :, 5:6]).square()) * valid).sum().item())
            / max(1.0, float(valid.sum().item()))
        )
        if action_dim >= 6
        else 0.0
    )
    return {
        "val_h1": round(_rmse(1), 4),
        "val_first5": round(_rmse(5), 4),
        "val_full30": round(_rmse(30), 4),
        "val_arm_rmse": round(arm_rmse, 4),
        "val_grip_rmse": round(grip_rmse, 4),
        "val_samples": int(n_val),
    }


def _xvla_weighted_loss_step(
    policy: XVLAPolicy,
    *,
    input_ids: torch.Tensor,
    image_input: torch.Tensor,
    image_mask: torch.Tensor,
    domain_id: torch.Tensor,
    proprio: torch.Tensor,
    target_actions_pad: torch.Tensor,
    is_pad: torch.Tensor,
    action_dim: int,
    sample_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Compute XVLA flow-matching x0-prediction MSE with `action_is_pad` masking and per-frame weights."""
    model = policy.model
    enc = model.forward_vlm(input_ids, image_input, image_mask)
    batch_size = input_ids.shape[0]
    device = input_ids.device

    # Stratified uniform t in [0, 1) computed in fp32 (matches XVLAModel.forward).
    t = (
        torch.rand(1, device=device, dtype=torch.float32)
        + torch.arange(batch_size, device=device, dtype=torch.float32) / batch_size
    ) % (1.0 - 1e-5)

    noise = torch.randn_like(target_actions_pad, dtype=torch.float32)
    action_noisy = noise * t.view(-1, 1, 1) + target_actions_pad * (1.0 - t).view(-1, 1, 1)
    proprio_m, action_noisy_m = model.action_space.preprocess(proprio, action_noisy)

    pred_action = model.transformer(
        domain_id=domain_id,
        action_with_noise=action_noisy_m,
        t=t,
        proprio=proprio_m,
        **enc,
    )

    sq_err = (pred_action[:, :, :action_dim].float() - target_actions_pad[:, :, :action_dim].float()).square()
    valid = (~is_pad).unsqueeze(-1).float()
    if sample_weights is not None:
        w = sample_weights.view(-1, 1, 1).float() * valid
        return (sq_err * w).sum() / (w.sum() * action_dim).clamp_min(1.0)
    return (sq_err * valid).sum() / (valid.sum() * action_dim).clamp_min(1.0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    export_dtype = _DTYPE_MAP[args.dtype]
    norm_mode = _NORM_MODE_MAP[args.norm_mode]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ep_list = _parse_episode_range(args.train_episodes)
    val_ep_list = _parse_episode_range(args.val_episodes)
    save_steps = _parse_int_set(args.save_steps)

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

    raw_state_dim = int(train_ds.meta.features[OBS_STATE]["shape"][0])
    eff_state_dim = resolve_state_dim(raw_state_dim, args.state_feature_groups)
    action_dim = int(train_ds.meta.features[ACTION]["shape"][0])
    cam_shape_raw = tuple(int(x) for x in train_ds.meta.features[args.camera_key]["shape"])
    if len(cam_shape_raw) == 3 and cam_shape_raw[2] == 3 and cam_shape_raw[0] != 3:
        orig_h, orig_w = cam_shape_raw[0], cam_shape_raw[1]
    else:
        orig_h, orig_w = cam_shape_raw[1], cam_shape_raw[2]
    image_shape_chw = (3, orig_h, orig_w)
    resize_hw: tuple[int, int] | None = (
        (args.resize_height, args.resize_width) if args.resize_height > 0 and args.resize_width > 0 else None
    )

    # 1. Load pretrained XVLA config & weights (preserving base max_state_dim for strict weight load)
    base_cfg = PreTrainedConfig.from_pretrained(args.pretrained_path)
    if not isinstance(base_cfg, XVLAConfig):
        raise TypeError(f"Expected XVLAConfig from {args.pretrained_path}, got {type(base_cfg)}")

    pre_resize_state_dim = int(base_cfg.max_state_dim)
    base_cfg = build_xvla_config_from_pretrained(
        base_cfg,
        camera_key=args.camera_key,
        image_shape_chw=image_shape_chw,
        eff_state_dim=eff_state_dim,
        action_dim=action_dim,
        norm_mode=norm_mode,
        action_mode=args.action_mode,
        num_denoising_steps=args.num_denoising_steps,
        tokenizer_max_length=args.tokenizer_max_length,
        resize_imgs_with_padding=resize_hw,
        freeze_vision_encoder=args.freeze_vision_encoder,
        freeze_language_encoder=args.freeze_language_encoder,
        device=device.type,
    )
    policy = XVLAPolicy.from_pretrained(args.pretrained_path, config=base_cfg)

    # Extend proprioception projection cleanly if eff_state_dim > xvla-base's max_state_dim (e.g. 24 > 20)
    resized_proprio = resize_xvla_proprio_dim(policy, eff_state_dim)
    if resized_proprio:
        print(
            f"[fast-xvla] Extended XVLA proprio projection {pre_resize_state_dim} -> {eff_state_dim} "
            f"(zero-init extra telemetry rows, preserving pretrained action/proprio/time alignment).",
            flush=True,
        )

    policy.to(device=device, dtype=torch.float32).train()
    if args.grad_ckpt:
        _enable_xvla_gradient_checkpointing(policy)

    # 2. Fast sequential PyAV decode into compact aspect-preserving uint8 RAM/memmap cache
    store_hw = _compute_store_hw((orig_h, orig_w), resize_hw)
    chunk_size = int(policy.config.chunk_size)
    cache_extra = {
        "dataset_root": str(args.dataset_root) if args.dataset_root is not None else None,
        "dataset_revision": ds_revision,
    }
    train_frames, raw_states, raw_actions, action_is_pad, raw_weights = _decode_split_frames_and_tabular(
        train_ds,
        train_ep_list,
        args.camera_key,
        chunk_size=chunk_size,
        store_hw=store_hw,
        critical_weight=args.critical_weight,
        idle_weight=args.idle_weight,
        stride=1,
        cache_dir=args.frame_cache_dir,
        cache_key_extra=cache_extra,
        ram_cache_max_gb=args.ram_cache_max_gb,
        device=device,
    )
    val_frames, val_states_sub, val_actions_sub, val_pad_sub, _ = _decode_split_frames_and_tabular(
        val_ds,
        val_ep_list,
        args.camera_key,
        chunk_size=chunk_size,
        store_hw=store_hw,
        critical_weight=1.0,
        idle_weight=1.0,
        stride=max(1, args.val_stride),
        cache_dir=args.frame_cache_dir,
        cache_key_extra=cache_extra,
        ram_cache_max_gb=args.ram_cache_max_gb,
        device=device,
    )

    n_total = int(raw_states.shape[0])

    # 3. Strict train-split normalization stats (sliced to eff_state_dim & action_dim)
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

    preprocessor, postprocessor = make_xvla_pre_post_processors(policy.config, dataset_stats=train_stats)
    # Sync domain_id on XVLAAddDomainIdProcessorStep so lerobot-rollout matches training domain_id
    for step_obj in preprocessor.steps:
        if hasattr(step_obj, "domain_id"):
            step_obj.domain_id = int(args.domain_id)

    # Pre-tokenize fixed task prompt via preprocessor so train == lerobot-rollout bit-for-bit
    dummy_pre = preprocessor(
        {
            args.camera_key: torch.zeros((3, orig_h, orig_w), dtype=torch.float32),
            OBS_STATE: torch.zeros((eff_state_dim,), dtype=torch.float32),
            "task": args.task,
        }
    )
    lang_tokens_1 = dummy_pre[OBS_LANGUAGE_TOKENS].to(device=device, dtype=torch.long).contiguous()
    lang_tokens_b = lang_tokens_1.expand(args.batch_size, -1).contiguous()
    domain_ids_b = torch.full((args.batch_size,), int(args.domain_id), dtype=torch.long, device=device)
    img_mask_b = torch.ones((args.batch_size, 1), dtype=torch.bool, device=device)

    st_stats_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in train_stats[OBS_STATE].items()}
    act_stats_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in train_stats[ACTION].items()}
    imagenet_mean = torch.tensor(IMAGENET_STATS["mean"], device=device, dtype=torch.float32).unsqueeze(0)
    imagenet_std = torch.tensor(IMAGENET_STATS["std"], device=device, dtype=torch.float32).unsqueeze(0)

    raw_states_gpu = raw_st_eff.to(device=device, dtype=torch.float32).contiguous()
    norm_actions_gpu = _normalize_tensor(
        raw_actions.to(device=device, dtype=torch.float32), act_stats_gpu, norm_mode
    )
    pad_act_zeros = int(policy.model.dim_action) - action_dim
    norm_actions_pad = (
        F.pad(norm_actions_gpu, (0, pad_act_zeros)).contiguous()
        if pad_act_zeros > 0
        else norm_actions_gpu.contiguous()
    )
    pad_mask_gpu = action_is_pad.to(device=device).contiguous()
    use_weights = args.critical_weight != 1.0 or args.idle_weight != 1.0
    weights_gpu = raw_weights.to(device=device).contiguous() if use_weights else None

    pad_state_zeros = int(policy.model.dim_proprio) - eff_state_dim
    val_st_norm = _normalize_tensor(
        val_states_sub[:, :eff_state_dim].to(device=device, dtype=torch.float32), st_stats_gpu, norm_mode
    )
    val_states_pad = (
        F.pad(val_st_norm, (0, pad_state_zeros)).contiguous()
        if pad_state_zeros > 0
        else val_st_norm.contiguous()
    )

    gpu_aug = (
        T.Compose(
            [
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.35, hue=0.05),
                T.RandomAffine(degrees=5.0, translate=(0.05, 0.05)),
            ]
        )
        if args.img_aug
        else None
    )

    # 4. Differential-LR fused AdamW + Cosine schedule + Power-Law EMA
    param_groups = build_xvla_param_groups(
        policy,
        lr=args.lr,
        vlm_lr_scale=args.vlm_lr_scale,
        soft_prompt_lr_scale=args.soft_prompt_lr_scale,
        weight_decay=args.weight_decay,
    )
    trainable_params = [p for pg in param_groups for p in pg["params"]]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    ema = PowerLawEMA(trainable_params, max_decay=args.ema_max_decay) if args.use_ema else None

    if args.compile:
        policy.model.transformer = torch.compile(policy.model.transformer, mode=args.compile_mode)  # type: ignore[assignment]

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

    @contextlib.contextmanager
    def _eval_weights_ctx() -> Iterator[None]:
        if ema is not None:
            with ema.average_parameters():
                yield
        else:
            yield

    print(
        f"[fast-xvla] Starting training: pretrained={args.pretrained_path}, max_steps={args.max_steps}, "
        f"max_sec={args.max_train_seconds}, BS={args.batch_size}x{args.grad_accum_steps}, N={n_total}, "
        f"state={args.state_feature_groups}({eff_state_dim}D->model {policy.model.dim_proprio}D), "
        f"action={action_dim}D(mode={args.action_mode}), norm={args.norm_mode}, export_dtype={args.dtype}, "
        f"lr={args.lr:.2e} (vlm={args.vlm_lr_scale}x), ema={args.use_ema}, grad_ckpt={args.grad_ckpt}, "
        f"trainable_params={sum(p.numel() for p in trainable_params):,}",
        flush=True,
    )

    t_train_start = time.perf_counter()
    t_log = t_train_start
    loss_accum = 0.0
    log_count = 0
    step = 0
    best_val_first5 = float("inf")
    best_step = 0
    best_metrics: dict[str, float] = {}
    arm_dim = min(5, eff_state_dim)
    use_bf16_amp = device.type == "cuda" and export_dtype == torch.bfloat16

    for step in range(1, args.max_steps + 1):
        cur_lr = lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0

        for _micro in range(max(1, args.grad_accum_steps)):
            idx_cpu = torch.randint(0, n_total, (args.batch_size,), dtype=torch.long)
            idx_gpu = idx_cpu.to(device=device, non_blocking=True)

            imgs_01 = _fetch_images_01(train_frames, idx_cpu, device)
            if gpu_aug is not None:
                imgs_01 = gpu_aug(imgs_01).clamp(0.0, 1.0)
            imgs_5d = _preprocess_images_gpu(imgs_01, imagenet_mean, imagenet_std, resize_hw)

            st_phys = raw_states_gpu[idx_gpu]
            if args.state_offset_aug_deg > 0.0:
                noise_deg = (
                    torch.rand((args.batch_size, arm_dim), device=device) * 2.0 - 1.0
                ) * args.state_offset_aug_deg
                st_phys = st_phys.clone()
                st_phys[:, :arm_dim] = st_phys[:, :arm_dim] + noise_deg
            st_norm = _normalize_tensor(st_phys, st_stats_gpu, norm_mode)
            state_b = F.pad(st_norm, (0, pad_state_zeros)) if pad_state_zeros > 0 else st_norm
            if args.state_dropout_prob > 0.0:
                drop = torch.rand((args.batch_size, 1), device=device) < args.state_dropout_prob
                state_b = state_b.masked_fill(drop, 0.0)

            actions_b = norm_actions_pad[idx_gpu]
            is_pad_b = pad_mask_gpu[idx_gpu]
            w_b = weights_gpu[idx_gpu] if weights_gpu is not None else None

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16_amp else contextlib.nullcontext()
            )
            with amp_ctx:
                loss = _xvla_weighted_loss_step(
                    policy,
                    input_ids=lang_tokens_b,
                    image_input=imgs_5d,
                    image_mask=img_mask_b,
                    domain_id=domain_ids_b,
                    proprio=state_b,
                    target_actions_pad=actions_b,
                    is_pad=is_pad_b,
                    action_dim=action_dim,
                    sample_weights=w_b,
                )
                scaled_loss = loss / float(max(1, args.grad_accum_steps))

            scaled_loss.backward()
            step_loss_val += float(loss.detach().item()) / float(max(1, args.grad_accum_steps))

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip_norm)
        optimizer.step()
        if ema is not None:
            ema.update(step)

        loss_accum += step_loss_val
        log_count += 1
        elapsed = time.perf_counter() - t_train_start

        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            dt_win = max(1e-6, time.perf_counter() - t_log)
            sps = log_count / dt_win
            vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"Step {step}/{args.max_steps} | loss={loss_accum / log_count:.4f} | lr={cur_lr:.2e} | "
                f"{sps:.2f} opt steps/s ({sps * args.batch_size * args.grad_accum_steps:.0f} smp/s) | "
                f"elapsed={elapsed:.1f}s | vram={vram_gb:.2f} GB",
                flush=True,
            )
            loss_accum = 0.0
            log_count = 0
            t_log = time.perf_counter()

        time_reached = args.max_train_seconds is not None and elapsed >= args.max_train_seconds
        is_val = (args.val_every > 0 and step % args.val_every == 0) or step == args.max_steps or time_reached
        if is_val:
            with _eval_weights_ctx():
                vm = evaluate_heldout_xvla(
                    policy,
                    val_frames,
                    val_states_pad,
                    val_actions_sub,
                    val_pad_sub,
                    lang_tokens_1,
                    args.domain_id,
                    act_stats_gpu,
                    norm_mode,
                    imagenet_mean,
                    imagenet_std,
                    eval_bs=args.val_batch_size,
                    amp_dtype=export_dtype,
                )
                vm["step"] = step
                vm["elapsed_s"] = round(elapsed, 1)
                is_best = vm["val_first5"] < best_val_first5
                if is_best:
                    best_val_first5 = vm["val_first5"]
                    best_step = step
                    best_metrics = dict(vm)
                    save_xvla_standard_checkpoint(
                        policy, preprocessor, postprocessor, best_pm, export_dtype=export_dtype
                    )
                if step in save_steps:
                    save_xvla_standard_checkpoint(
                        policy,
                        preprocessor,
                        postprocessor,
                        args.output_dir / "checkpoints" / f"{step:06d}" / "pretrained_model",
                        export_dtype=export_dtype,
                    )
            with metrics_path.open("a") as fh:
                fh.write(json.dumps(vm) + "\n")
            tag = " *** BEST (val_first5) ***" if is_best else ""
            print(
                f"[Eval @ {step}] H1={vm['val_h1']:.3f}° | First-5={vm['val_first5']:.3f}° | "
                f"Full-30={vm['val_full30']:.3f}° (Arm={vm['val_arm_rmse']:.3f}°, Grip={vm['val_grip_rmse']:.3f}){tag}",
                flush=True,
            )
            t_log = time.perf_counter()

        if time_reached:
            print(
                f"[fast-xvla] Reached max_train_seconds={args.max_train_seconds}s at step {step}. Stopping cleanly.",
                flush=True,
            )
            break

    if best_step == 0:
        with _eval_weights_ctx():
            save_xvla_standard_checkpoint(
                policy, preprocessor, postprocessor, best_pm, export_dtype=export_dtype
            )

    total_sec = time.perf_counter() - t_train_start
    summary: dict[str, Any] = {
        "status": "completed",
        "policy_type": "xvla",
        "pretrained_path": args.pretrained_path,
        "export_dtype": args.dtype,
        "norm_mode": args.norm_mode,
        "state_feature_groups": args.state_feature_groups,
        "eff_state_dim": eff_state_dim,
        "model_dim_proprio": int(policy.model.dim_proprio),
        "action_dim": action_dim,
        "total_steps": step,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "total_samples": step * args.batch_size * args.grad_accum_steps,
        "total_train_seconds": round(total_sec, 2),
        "opt_steps_per_sec": round(step / max(1e-6, total_sec), 2),
        "use_ema": args.use_ema,
        "state_offset_aug_deg": args.state_offset_aug_deg,
        "state_dropout_prob": args.state_dropout_prob,
        "critical_weight": args.critical_weight,
        "idle_weight": args.idle_weight,
        "dataset_repo_id": args.dataset_repo_id,
        "dataset_root": str(args.dataset_root) if args.dataset_root is not None else None,
        "dataset_revision": ds_revision,
        "hf_repo_id": args.hf_repo_id,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "best_metrics.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
    if args.hf_repo_id:
        print(
            f"[fast-xvla] To upload best checkpoint to HF Hub:\n"
            f"  uv run python scripts/video_vam/push_checkpoint_to_hf.py --run-dir {args.output_dir} --repo-id {args.hf_repo_id}",
            flush=True,
        )
    print(f"[fast-xvla] Done! Best step={best_step} -> {best_pm} | {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
