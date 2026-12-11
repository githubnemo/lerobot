#!/usr/bin/env python3
"""Fast RTX 3050-ready EVO-1 trainer (`OpenGVLab/InternVL3-1B-hf`, 0.77B, 448x448, native 24-D + RTC).

Saves 100% standard LeRobot `Evo1Policy` + `preprocessor` + `postprocessor` checkpoints directly
compatible with `lerobot-rollout` (including `--inference.type=rtc` in native BF16 ~1.8 GB VRAM at
15-28 Hz on RTX 3050), `eval_stress_suite.py`, and `push_checkpoint_to_hf.py`.

Key engineering adaptations for SO-101 1-cam wrist control:
  1. Native 24-D state/action padding (`max_state_dim=24`, `max_action_dim=24`, `chunk_size=50`,
     `n_action_steps=50`) with `max_views=1`, `empty_cameras=0` (avoiding 3x wasted InternViT
     compute on empty camera slots!) and full RTC (`supports_rtc() == True`) preservation.
  2. Fast 10-step Euler flow inference (`--num-inference-steps 10` instead of slow 32) in native
     BF16 (`--dtype bfloat16`), running in ~35-65 ms (15-28 Hz) on RTX 3050 (~1.8 GB VRAM).
  3. Automatic 2-Stage SFT schedule matching the Evo-1 paper:
       - Stage 1 (`1..--stage1-steps`): train FlowmatchingActionHead with frozen InternVL3 VLM.
       - Stage 2 (`--stage1-steps+1..--max-steps`): automatically unfreeze InternVL3 VLM with
         differential LR (`--vlm-lr-scale 0.1`), gradient checkpointing, FP32 master weights +
         CUDA BF16 autocast, and EMA shadow preservation across the Stage 1 -> Stage 2 handoff.
       - Single-stage end-to-end mode when `--stage1-steps 0`.
  4. Fast sequential PyAV decode into content-addressed 448x448 uint8 RAM/memmap cache + online GPU
     ColorJitter/RandomAffine + 4x/0.1x critical/idle frame weighting + +/-5 deg arm calibration-offset
     aug + 25% state dropout + Power-Law EMA + exact held-out H1/First-5/Full-30/Arm/Grip RMSE.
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
from safetensors.torch import save_file
from torchvision.transforms import v2 as T  # noqa: N812

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.evo1.configuration_evo1 import Evo1Config
from lerobot.policies.evo1.modeling_evo1 import Evo1Policy
from lerobot.policies.evo1.processor_evo1 import make_evo1_pre_post_processors
from lerobot.policies.vam.robustness import (
    PowerLawEMA,
    compute_episode_frame_weights,
    resolve_state_dim,
)
from lerobot.utils.constants import ACTION, OBS_STATE

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

_NORM_MODE_MAP: dict[str, NormalizationMode] = {
    "MIN_MAX": NormalizationMode.MIN_MAX,
    "MEAN_STD": NormalizationMode.MEAN_STD,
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

    # Model & EVO-1 specifics
    p.add_argument("--vlm-model-name", type=str, default="OpenGVLab/InternVL3-1B-hf")
    p.add_argument(
        "--pretrained-path",
        type=str,
        default=None,
        help="Optional existing Evo1Policy checkpoint path/repo to initialize from (else fresh head + InternVL3).",
    )
    p.add_argument("--vlm-num-layers", type=int, default=14)
    p.add_argument(
        "--image-size", type=int, default=448, help="Square InternVL3 input resolution (448 native)."
    )
    p.add_argument("--max-state-dim", type=int, default=24)
    p.add_argument("--max-action-dim", type=int, default=24)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--n-action-steps", type=int, default=50)
    p.add_argument(
        "--num-inference-steps", type=int, default=10, help="Euler flow steps (10 for RTX 3050 15-28 Hz)."
    )
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "bf16", "float32", "fp32"))
    p.add_argument(
        "--norm-mode",
        type=str,
        default="MIN_MAX",
        choices=("MIN_MAX", "MEAN_STD"),
        help="MIN_MAX matches Evo-1's Uniform[-1, 1) flow noise distribution.",
    )
    p.add_argument(
        "--use-sdpa",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upgrade eager attn to SDPA when flash-attn is absent.",
    )

    # Robustness & data augmentation
    p.add_argument(
        "--delta-actions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train on relative 5-D arm deltas (action[:, :, :5] - state[:, None, :5]); gripper stays absolute.",
    )
    p.add_argument("--img-aug", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--state-dropout-prob", type=float, default=0.25)
    p.add_argument("--state-offset-aug-deg", type=float, default=5.0)
    p.add_argument("--critical-weight", type=float, default=4.0)
    p.add_argument("--idle-weight", type=float, default=0.1)

    # 2-Stage SFT Schedule & Optimization
    p.add_argument(
        "--stage1-steps",
        type=int,
        default=3000,
        help="Stage-1 frozen-VLM head-only steps (0 for single-stage).",
    )
    p.add_argument("--stage1-lr", type=float, default=1e-4, help="Peak LR for action head during Stage 1.")
    p.add_argument("--stage1-warmup-steps", type=int, default=200)
    p.add_argument(
        "--lr", type=float, default=5e-5, help="Peak action-head LR for Stage 2 (or single-stage)."
    )
    p.add_argument(
        "--vlm-lr-scale",
        type=float,
        default=0.1,
        help="Differential LR multiplier for InternVL3 VLM in Stage 2.",
    )
    p.add_argument(
        "--vlm-lora-rank",
        type=int,
        default=0,
        help="If >0, keep Stage-2 InternVL3 VLM base weights frozen in BF16 and attach zero-init LoRA adapters.",
    )
    p.add_argument(
        "--vlm-lora-alpha",
        type=float,
        default=32.0,
        help="LoRA scaling alpha when --vlm-lora-rank > 0 (default: 32.0).",
    )
    p.add_argument("--decay-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500, help="Stage 2 (or single-stage) warmup steps.")
    p.add_argument("--max-steps", type=int, default=20000, help="Total optimizer steps (Stage 1 + Stage 2).")
    p.add_argument("--max-train-seconds", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema-max-decay", type=float, default=0.999)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--fp32-master-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep FP32 VLM master weights during Stage 2 CUDA BF16 autocast to avoid BF16 LR underflow.",
    )
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--compile-action-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile the EVO-1 flow-matching action head via torch.compile(..., mode=args.compile_mode).",
    )
    p.add_argument("--compile-mode", type=str, default="default")

    # Eval, caching & outputs
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-stride", type=int, default=15)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument(
        "--select-metric",
        type=str,
        choices=("val_dir_cos", "val_first5", "val_full30"),
        default="val_dir_cos",
        help="Validation metric used for best-checkpoint selection and early stopping (default: val_dir_cos).",
    )
    p.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience in evaluations (0 = disabled).",
    )
    p.add_argument(
        "--min-steps", type=int, default=0, help="Minimum steps before early stopping can trigger."
    )
    p.add_argument(
        "--min-delta", type=float, default=0.0, help="Minimum metric improvement to reset patience."
    )
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-steps", type=str, default="3000,6000,10000,15000,20000")
    p.add_argument(
        "--save-samples",
        type=str,
        default="",
        help="Comma-separated sample milestones (e.g. '50000,200000') saved to checkpoints/samples_{M:07d}/pretrained_model.",
    )
    p.add_argument(
        "--save-minutes",
        type=str,
        default="",
        help="Comma-separated elapsed-minute milestones (e.g. '15,30') saved to checkpoints/minutes_{T:02d}/pretrained_model.",
    )
    p.add_argument(
        "--frame-cache-dir",
        type=str,
        default=os.path.join(
            os.environ.get("VAM_CACHE_DIR", os.path.expanduser("~/.cache/video-vam")), "frame_cache"
        ),
        help="Content-addressed disk cache for decoded uint8 RGB frames ('none' to disable).",
    )
    p.add_argument(
        "--ram-cache-max-gb",
        type=float,
        default=16.0,
        help="Load frame cache into RAM if <= this GB, else memmap.",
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


def _parse_sorted_int_list(spec: str) -> list[int]:
    if not spec.strip():
        return []
    return sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip()})


def _parse_sorted_float_list(spec: str) -> list[float]:
    if not spec.strip():
        return []
    return sorted({float(tok.strip()) for tok in spec.split(",") if tok.strip()})


EVO1_VLM_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def convert_actions_to_delta(
    states: torch.Tensor,
    actions: torch.Tensor,
    *,
    arm_dim: int = 5,
) -> torch.Tensor:
    """Subtract current arm joint positions ``states[:, :arm_dim]`` from ``actions[:, :, :arm_dim]``."""
    d = min(int(arm_dim), int(states.shape[-1]), int(actions.shape[-1]))
    out = actions.clone()
    out[:, :, :d] = out[:, :, :d] - states[:, None, :d].to(device=out.device, dtype=out.dtype)
    return out


def convert_delta_to_abs(
    states: torch.Tensor,
    delta_actions: torch.Tensor,
    *,
    arm_dim: int = 5,
) -> torch.Tensor:
    """Add current arm joint positions ``states[:, :arm_dim]`` back to relative ``delta_actions[:, :, :arm_dim]``."""
    d = min(int(arm_dim), int(states.shape[-1]), int(delta_actions.shape[-1]))
    out = delta_actions.clone()
    out[:, :, :d] = out[:, :, :d] + states[:, None, :d].to(device=out.device, dtype=out.dtype)
    return out


def compute_val_dir_cos(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    is_pad: torch.Tensor | None = None,
    *,
    moving_thresh_deg: float = 0.5,
) -> float:
    """Mean cosine similarity of 10-step 5-D arm velocities over moving anchors.

    Computes ``pred[:, 1:11, :5] - pred[:, 0:10, :5]`` vs ``tgt[:, 1:11, :5] - tgt[:, 0:10, :5]``,
    masks padded steps with ``~is_pad[:, 1:11]``, and averages cosine similarity across anchors
    where ``||gt_vel||_2 > moving_thresh_deg``.
    """
    arm_dim = min(5, int(pred.shape[-1]), int(tgt.shape[-1]))
    horizon = min(int(pred.shape[1]), int(tgt.shape[1]))
    steps = min(10, horizon - 1)
    if steps <= 0 or arm_dim <= 0 or int(pred.shape[0]) == 0:
        return 0.0
    pred_vel = (pred[:, 1 : 1 + steps, :arm_dim] - pred[:, 0:steps, :arm_dim]).float()
    gt_vel = (tgt[:, 1 : 1 + steps, :arm_dim] - tgt[:, 0:steps, :arm_dim]).float()
    if is_pad is not None:
        valid = (~is_pad[:, 1 : 1 + steps].to(device=pred.device, dtype=torch.bool)).unsqueeze(-1).float()
        pred_vel = pred_vel * valid
        gt_vel = gt_vel * valid
    pred_flat = pred_vel.reshape(pred_vel.shape[0], -1)
    gt_flat = gt_vel.reshape(gt_vel.shape[0], -1)
    gt_norm = gt_flat.norm(dim=-1)
    moving = gt_norm > float(moving_thresh_deg)
    if not moving.any().item():
        return 0.0
    pred_m = pred_flat[moving]
    gt_m = gt_flat[moving]
    pred_norm = pred_m.norm(dim=-1)
    dot = (pred_m * gt_m).sum(dim=-1)
    cos = dot / (pred_norm * gt_norm[moving]).clamp_min(1e-8)
    return float(cos.mean().item())


class Evo1LoRALinear(nn.Module):
    """Lightweight zero-init FP32 LoRA adapter around a frozen (typically BF16) ``nn.Linear``."""

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float = 32.0) -> None:
        super().__init__()
        if int(rank) <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, base.in_features), device=dev, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, self.rank), device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.merged: bool = False
        self._orig_weight_backup: torch.Tensor | None = None

    def merged_weight(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return ``base.weight + scaling * (lora_B @ lora_A)`` without mutating live weights."""
        if self.merged:
            w = self.base.weight.detach()
            return w.to(dtype=dtype) if dtype is not None else w.clone()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        w = self.base.weight.detach().float() + delta
        return w.to(dtype=(dtype if dtype is not None else self.base.weight.dtype))

    @torch.no_grad()
    def merge(self) -> None:
        """Merge LoRA delta into ``self.base.weight`` in-place, preserving exact backup for unmerge."""
        if self.merged:
            return
        self._orig_weight_backup = self.base.weight.detach().clone()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        self.base.weight.data.copy_(
            (self.base.weight.detach().float() + delta).to(dtype=self.base.weight.dtype)
        )
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        """Restore exact pre-merge ``self.base.weight``."""
        if not self.merged:
            return
        if self._orig_weight_backup is not None:
            self.base.weight.data.copy_(self._orig_weight_backup)
            self._orig_weight_backup = None
        else:
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            self.base.weight.data.copy_(
                (self.base.weight.detach().float() - delta).to(dtype=self.base.weight.dtype)
            )
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        x_f = x.to(dtype=self.lora_A.dtype)
        delta = F.linear(F.linear(x_f, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)


def attach_evo1_vlm_lora(
    vlm_module: nn.Module,
    *,
    rank: int,
    alpha: float = 32.0,
    target_names: tuple[str, ...] = EVO1_VLM_LORA_TARGET_MODULES,
) -> int:
    """Freeze ``vlm_module`` base weights and attach zero-init ``Evo1LoRALinear`` adapters."""
    for p in vlm_module.parameters():
        p.requires_grad_(False)
    target_set = set(target_names)
    replaced = 0
    for name, child in list(vlm_module.named_modules()):
        if not name or not isinstance(child, nn.Linear) or isinstance(child, Evo1LoRALinear):
            continue
        parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        if attr not in target_set:
            continue
        parent = vlm_module.get_submodule(parent_name) if parent_name else vlm_module
        if isinstance(parent, Evo1LoRALinear):
            continue
        setattr(parent, attr, Evo1LoRALinear(child, rank=rank, alpha=alpha))
        replaced += 1
    return replaced


def merge_evo1_vlm_lora(module: nn.Module) -> int:
    """Merge all ``Evo1LoRALinear`` adapters in-place and return count merged."""
    count = 0
    for mod in module.modules():
        if isinstance(mod, Evo1LoRALinear):
            mod.merge()
            count += 1
    return count


def unmerge_evo1_vlm_lora(module: nn.Module) -> int:
    """Unmerge all ``Evo1LoRALinear`` adapters back to exact original base weights."""
    count = 0
    for mod in module.modules():
        if isinstance(mod, Evo1LoRALinear):
            mod.unmerge()
            count += 1
    return count


def build_evo1_so101_config(
    *,
    vlm_model_name: str,
    vlm_num_layers: int,
    image_size: int,
    camera_key: str,
    image_shape_chw: tuple[int, int, int],
    eff_state_dim: int,
    action_dim: int,
    max_state_dim: int,
    max_action_dim: int,
    chunk_size: int,
    n_action_steps: int,
    num_inference_timesteps: int,
    norm_mode: NormalizationMode,
    training_stage: str,
    dtype: torch.dtype,
    enable_gradient_checkpointing: bool,
    device: str,
) -> Evo1Config:
    """Build an SO-101 1-cam 24-D RTC-compatible `Evo1Config`."""
    return Evo1Config(
        device=device,
        training_stage=training_stage,
        apply_training_stage_defaults=True,
        use_amp=(device == "cuda"),
        n_obs_steps=1,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        max_state_dim=max(max_state_dim, eff_state_dim),
        max_action_dim=max(max_action_dim, action_dim),
        max_views=1,
        empty_cameras=0,
        image_resolution=(image_size, image_size),
        vlm_model_name=vlm_model_name,
        vlm_num_layers=vlm_num_layers,
        dtype=dtype,
        num_inference_timesteps=num_inference_timesteps,
        enable_gradient_checkpointing=enable_gradient_checkpointing,
        gradient_checkpointing_use_reentrant=False,
        normalization_mapping={
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": norm_mode,
            "ACTION": norm_mode,
        },
        input_features={
            camera_key: PolicyFeature(type=FeatureType.VISUAL, shape=image_shape_chw),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(eff_state_dim,)),
        },
        output_features={
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        },
    )


def _maybe_upgrade_internvl_to_sdpa(policy: Evo1Policy) -> bool:
    """Upgrade InternVL3 attention from slow eager fallback to PyTorch SDPA when flash-attn is absent."""
    vlm_model = getattr(getattr(policy.model, "embedder", None), "model", None)
    if vlm_model is None:
        return False
    cur_impl = getattr(getattr(vlm_model, "config", None), "_attn_implementation", None)
    if (
        cur_impl == "eager"
        and getattr(vlm_model, "_supports_sdpa", False)
        and hasattr(vlm_model, "set_attn_implementation")
    ):
        vlm_model.set_attn_implementation("sdpa")
        return True
    return False


def _decode_split_frames_and_tabular(
    ds: LeRobotDataset,
    ep_list: list[int],
    cam_key: str,
    *,
    chunk_size: int,
    image_size: int,
    critical_weight: float = 4.0,
    idle_weight: float = 0.1,
    stride: int = 1,
    cache_dir: str | None = None,
    cache_key_extra: dict[str, object] | None = None,
    ram_cache_max_gb: float = 16.0,
    device: torch.device | None = None,
) -> tuple[np.ndarray | torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequential PyAV video decode into a RAM tensor or OS page-cached `image_size x image_size` uint8 memmap.

    Uses bicubic + antialias resize matching InternVL3's `_batched_resize_01` exactly.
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
    shape_tuple = (n_total, image_size, image_size, 3)
    n_bytes = int(np.prod(shape_tuple))
    gb = n_bytes / (1024**3)
    load_into_ram = gb <= float(ram_cache_max_gb)

    cache_bin_path: Path | None = None
    if cache_dir and cache_dir.lower() != "none":
        key_payload = {
            "v": 1,
            "interp": "bicubic_aa",
            "repo_id": getattr(ds, "repo_id", str(root)),
            "ep_list": ep_list,
            "cam_key": cam_key,
            "stride": stride,
            "image_size": image_size,
            "shape": list(shape_tuple),
            **(cache_key_extra or {}),
        }
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_bin_path = cdir / f"evo1_frames_{image_size}_{digest}.u8.bin"
        if cache_bin_path.is_file() and cache_bin_path.stat().st_size == n_bytes:
            t_load = time.perf_counter()
            if load_into_ram:
                frames_out: np.ndarray | torch.Tensor = torch.from_numpy(
                    np.fromfile(cache_bin_path, dtype=np.uint8).reshape(shape_tuple)
                )
                mode_str = "RAM"
            else:
                frames_out = np.memmap(cache_bin_path, dtype=np.uint8, mode="r", shape=shape_tuple)
                mode_str = "memmap"
            print(
                f"[fast-evo1] Frame cache HIT ({cache_bin_path.name}): shape={shape_tuple} "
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
        need_resize = (frames_list[0].shape[0], frames_list[0].shape[1]) != (image_size, image_size)
        for s in range(0, n_req, 64):
            e = min(n_req, s + 64)
            batch_np = np.stack([frames_list[fi] for fi in req_fi[s:e]], axis=0)
            if need_resize:
                t_u8 = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(resize_device)
                t_res = tvf.resize(
                    t_u8,
                    [image_size, image_size],
                    interpolation=tvf.InterpolationMode.BICUBIC,
                    antialias=True,
                )
                batch_np = t_res.permute(0, 2, 3, 1).cpu().numpy()
            dst_arr[req_dst[s:e]] = batch_np

        frames_list.clear()
        ts_list.clear()
        print(
            f"[fast-evo1] Decoded MP4 {vp_i}/{len(by_mp4)}: {n_req} frames -> {image_size}x{image_size} "
            f"in {time.perf_counter() - t_mp4:.1f}s",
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
        f"[fast-evo1] Frame cache ready: shape={shape_tuple} ({gb:.2f} GB, {mode_str}) in {time.perf_counter() - t0:.1f}s",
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


def build_evo1_param_groups(
    policy: Evo1Policy,
    *,
    lr: float,
    vlm_lr_scale: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build differential-LR AdamW param groups (`vlm_lr_scale * lr` on InternVL3, `1.0 * lr` on head)."""
    vlm_decay: list[nn.Parameter] = []
    vlm_no_decay: list[nn.Parameter] = []
    head_decay: list[nn.Parameter] = []
    head_no_decay: list[nn.Parameter] = []

    for name, param in policy.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim == 1 or name.endswith(".bias") or "norm" in name.lower()
        if "embedder." in name:
            (vlm_no_decay if is_no_decay else vlm_decay).append(param)
        else:
            (head_no_decay if is_no_decay else head_decay).append(param)

    groups: list[dict[str, Any]] = []
    if vlm_decay:
        groups.append(
            {
                "params": vlm_decay,
                "lr": lr * vlm_lr_scale,
                "lr_scale": vlm_lr_scale,
                "weight_decay": weight_decay,
            }
        )
    if vlm_no_decay:
        groups.append(
            {"params": vlm_no_decay, "lr": lr * vlm_lr_scale, "lr_scale": vlm_lr_scale, "weight_decay": 0.0}
        )
    if head_decay:
        groups.append({"params": head_decay, "lr": lr, "lr_scale": 1.0, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": lr, "lr_scale": 1.0, "weight_decay": 0.0})
    return groups


def transition_evo1_to_stage2(
    policy: Evo1Policy,
    *,
    enable_grad_ckpt: bool,
    fp32_master_weights: bool,
    device: torch.device,
    lr: float,
    vlm_lr_scale: float,
    weight_decay: float,
    prev_ema: PowerLawEMA | None,
    use_ema: bool,
    ema_max_decay: float,
    vlm_lora_rank: int = 0,
    vlm_lora_alpha: float = 32.0,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter], PowerLawEMA | None]:
    """Automatically transition EVO-1 from Stage 1 (frozen VLM) -> Stage 2 (unfrozen VLM or VLM LoRA + head).

    Preserves Stage-1 `action_head` EMA shadows while enrolling newly trainable VLM (or VLM LoRA) parameters.
    """
    policy.config.training_stage = "stage2"
    policy.config.finetune_vlm = True
    policy.config.finetune_language_model = True
    policy.config.finetune_vision_model = True
    policy.config.finetune_action_head = True
    policy.config.enable_gradient_checkpointing = bool(enable_grad_ckpt)

    embedder = policy.model.embedder
    if int(vlm_lora_rank) > 0:
        # Keep base VLM weights frozen in compact BF16/export dtype; attach zero-init FP32 LoRA adapters.
        for p in policy.model.action_head.parameters():
            p.requires_grad_(True)
        n_lora = attach_evo1_vlm_lora(embedder.model, rank=int(vlm_lora_rank), alpha=float(vlm_lora_alpha))
        print(
            f"[fast-evo1] Attached zero-init VLM LoRA adapters (rank={vlm_lora_rank}, alpha={vlm_lora_alpha}) "
            f"to {n_lora} InternVL3 linear layers (base weights kept frozen in {next(embedder.model.parameters()).dtype}).",
            flush=True,
        )
    else:
        policy.model.set_finetune_flags()
        if fp32_master_weights and device.type == "cuda":
            embedder.model.to(dtype=torch.float32)
    embedder.enable_gradient_checkpointing = bool(enable_grad_ckpt)
    embedder._configure_memory_features()
    policy.train()

    param_groups = build_evo1_param_groups(
        policy, lr=lr, vlm_lr_scale=vlm_lr_scale, weight_decay=weight_decay
    )
    trainable_params = [p for pg in param_groups for p in pg["params"]]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    new_ema: PowerLawEMA | None = None
    if use_ema:
        old_shadow_by_id: dict[int, torch.Tensor] = {}
        if prev_ema is not None:
            for p, s in zip(prev_ema.params, prev_ema.shadow, strict=True):
                old_shadow_by_id[id(p)] = s
        new_ema = PowerLawEMA(trainable_params, max_decay=ema_max_decay)
        with torch.no_grad():
            for idx, p in enumerate(new_ema.params):
                if id(p) in old_shadow_by_id:
                    new_ema.shadow[idx].copy_(old_shadow_by_id[id(p)].to(device=p.device, dtype=p.dtype))

    return optimizer, trainable_params, new_ema


def save_evo1_standard_checkpoint(
    policy: Evo1Policy,
    preprocessor: Any,
    postprocessor: Any,
    target_dir: Path,
    *,
    export_dtype: torch.dtype,
    delta_actions: bool = False,
) -> None:
    """Save standard LeRobot `Evo1Policy` + processors compatible with `lerobot-rollout --inference.type=rtc`.

    Exports clean, uncompiled (`_orig_mod.`-free) safetensors weights (`embedder` cast to `export_dtype`,
    e.g. BF16 for ~1.8 GB VRAM on RTX 3050) without mutating FP32 master weights during training.
    If inline `Evo1LoRALinear` adapters are attached to the VLM, merges them cleanly into standard
    `Evo1Policy` weights (`*.weight` / `*.bias`, zero LoRA overhead at inference).
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    is_delta = bool(delta_actions) or bool(getattr(policy.config, "delta_actions", False))
    orig_cfg_dtype = policy.config.dtype
    orig_tags = list(policy.config.tags) if policy.config.tags is not None else None
    try:
        policy.config.dtype = export_dtype
        if is_delta:
            tags = list(policy.config.tags or [])
            if "delta_actions" not in tags:
                tags.append("delta_actions")
            policy.config.tags = tags
        policy.config.save_pretrained(target_dir)
        if is_delta:
            (target_dir / "evo1_training_meta.json").write_text(
                json.dumps({"delta_actions": True}, indent=2) + "\n"
            )

        # Collect any inline VLM LoRA wrappers to export merged standard Linear weights cleanly.
        lora_modules: dict[str, Evo1LoRALinear] = {}
        for mod_name, mod in policy.named_modules():
            if isinstance(mod, Evo1LoRALinear):
                clean_prefix = mod_name.replace("._orig_mod.", ".")
                lora_modules[clean_prefix] = mod

        sd_export: dict[str, torch.Tensor] = {}
        skip_prefixes = tuple(f"{p}." for p in lora_modules)
        for k, v in policy.state_dict().items():
            clean_k = k.replace("._orig_mod.", ".")
            if skip_prefixes and clean_k.startswith(skip_prefixes):
                continue
            if v.is_floating_point():
                sd_export[clean_k] = v.detach().to(device="cpu", dtype=export_dtype).contiguous()
            else:
                sd_export[clean_k] = v.detach().to(device="cpu").contiguous()

        for clean_prefix, lora_mod in lora_modules.items():
            sd_export[f"{clean_prefix}.weight"] = (
                lora_mod.merged_weight(dtype=export_dtype).detach().to(device="cpu").contiguous()
            )
            if lora_mod.base.bias is not None:
                sd_export[f"{clean_prefix}.bias"] = (
                    lora_mod.base.bias.detach().to(device="cpu", dtype=export_dtype).contiguous()
                )

        save_file(sd_export, str(target_dir / "model.safetensors"))
        preprocessor.save_pretrained(target_dir)
        postprocessor.save_pretrained(target_dir)
    finally:
        policy.config.dtype = orig_cfg_dtype
        policy.config.tags = orig_tags


@torch.no_grad()
def evaluate_heldout_evo1(
    policy: Evo1Policy,
    val_frames: np.ndarray | torch.Tensor,
    val_states_pad: torch.Tensor,
    val_actions_phys: torch.Tensor,
    val_is_pad: torch.Tensor,
    task: str,
    act_stats_gpu: dict[str, torch.Tensor],
    norm_mode: NormalizationMode,
    *,
    eval_bs: int = 16,
    val_states_phys: torch.Tensor | None = None,
    delta_actions: bool = False,
) -> dict[str, float]:
    """Fast batched held-out evaluation (physical deg RMSE over H1, First-5, Full-30, Arm, Grip, DirCos)."""
    was_training = policy.training
    policy.eval()
    device = val_states_pad.device
    n_val = int(val_states_pad.shape[0])
    action_dim = int(val_actions_phys.shape[-1])
    chunk_eval = min(30, int(policy.config.chunk_size), int(val_actions_phys.shape[1]))
    arm_dim = min(5, action_dim)

    preds_all: list[torch.Tensor] = []
    for s in range(0, n_val, eval_bs):
        e = min(n_val, s + eval_bs)
        bs = e - s
        idx_cpu = torch.arange(s, e, dtype=torch.long)
        imgs_01 = _fetch_images_01(val_frames, idx_cpu, device)
        img_mask = torch.ones((bs, 1), dtype=torch.bool, device=device)
        st = val_states_pad[s:e].to(device=device, dtype=policy._compute_dtype)
        emb_ids = torch.full((bs,), policy.config.default_embodiment_id, dtype=torch.long, device=device)
        act_mask = torch.zeros((bs, policy.config.max_action_dim), dtype=torch.bool, device=device)
        act_mask[:, :action_dim] = True

        # Deterministic Uniform[-1, 1) noise matching Evo-1's flow_matching.sample_noise
        gen = torch.Generator(device=device).manual_seed(42 + s)
        noise = (
            torch.rand(
                (bs, policy.config.chunk_size, policy.config.max_action_dim),
                device=device,
                dtype=torch.float32,
                generator=gen,
            )
            * 2.0
            - 1.0
        )

        with policy._maybe_autocast():
            fused_tokens, context_mask = policy.model.get_vl_embeddings(
                images=[imgs_01],
                image_mask=img_mask,
                prompt=[task] * bs,
                return_cls_only=policy.config.return_cls_only,
            )
            fused_tokens = fused_tokens.to(device=device, dtype=policy._compute_dtype)
            if context_mask is not None:
                context_mask = context_mask.to(device=device)
            pred_flat = policy.model(
                fused_tokens,
                state=st,
                action_mask=act_mask,
                embodiment_ids=emb_ids,
                context_mask=context_mask,
                noise=noise,
            )
        pred_chunk = pred_flat.view(bs, policy.config.chunk_size, policy.config.max_action_dim)
        pred_phys = _unnormalize_tensor(
            pred_chunk[:, :chunk_eval, :action_dim].float(), act_stats_gpu, norm_mode
        )
        if delta_actions:
            if val_states_phys is None:
                raise ValueError("val_states_phys is required when delta_actions=True")
            pred_phys = convert_delta_to_abs(val_states_phys[s:e], pred_phys, arm_dim=arm_dim)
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
    val_dir_cos = compute_val_dir_cos(pred, tgt, val_is_pad[:, :chunk_eval])
    return {
        "val_h1": round(_rmse(1), 4),
        "val_first5": round(_rmse(5), 4),
        "val_full30": round(_rmse(30), 4),
        "val_arm_rmse": round(arm_rmse, 4),
        "val_grip_rmse": round(grip_rmse, 4),
        "val_dir_cos": round(val_dir_cos, 4),
        "val_samples": int(n_val),
    }


def _evo1_weighted_loss_step(
    policy: Evo1Policy,
    *,
    imgs_01: torch.Tensor,
    image_mask: torch.Tensor,
    prompts: list[str],
    state_pad: torch.Tensor,
    actions_gt_pad: torch.Tensor,
    action_mask: torch.Tensor,
    embodiment_ids: torch.Tensor,
    sample_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Compute EVO-1 flow-matching velocity MSE in FP32 with action_is_pad masking and per-frame weights."""
    device = state_pad.device
    compute_dtype = policy._compute_dtype
    with policy._maybe_autocast():
        fused_tokens, context_mask = policy._compute_fused_tokens(prompts, [imgs_01], image_mask)
        pred_velocity, noise = policy.model(
            fused_tokens,
            state=state_pad.to(dtype=compute_dtype),
            actions_gt=actions_gt_pad.to(dtype=compute_dtype),
            action_mask=action_mask.to(device=device, dtype=compute_dtype),
            embodiment_ids=embodiment_ids,
            context_mask=context_mask,
        )

    pred_v = pred_velocity.float()
    noise_f = noise.float()
    flat_mask = action_mask.view(action_mask.shape[0], -1).float()
    target_v = (actions_gt_pad.float() - noise_f).view(actions_gt_pad.shape[0], -1) * flat_mask
    sq_err = ((pred_v - target_v) * flat_mask).square()
    per_sample_active = flat_mask.sum(dim=1).clamp_min(1.0)
    per_sample_loss = sq_err.sum(dim=1) / per_sample_active

    if sample_weights is not None:
        w = sample_weights.float()
        return (per_sample_loss * w).sum() / w.sum().clamp_min(1e-6)
    return per_sample_loss.mean()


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
    save_samples = _parse_sorted_int_list(args.save_samples)
    save_minutes = _parse_sorted_float_list(args.save_minutes)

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

    stage1_steps = max(0, min(int(args.stage1_steps), int(args.max_steps)))
    initial_stage = "stage1" if stage1_steps > 0 else "stage2"

    # 1. Build or load Evo1Policy (1-cam, native 24-D, RTC-compatible, 10 inference steps)
    if args.pretrained_path:
        cfg = PreTrainedConfig.from_pretrained(args.pretrained_path)
        if not isinstance(cfg, Evo1Config):
            raise TypeError(f"Expected Evo1Config from {args.pretrained_path}, got {type(cfg)}")
        cfg.device = device.type
        cfg.training_stage = initial_stage
        cfg.apply_training_stage_defaults = True
        cfg.num_inference_timesteps = int(args.num_inference_steps)
        cfg.max_views = 1
        cfg.empty_cameras = 0
        cfg.dtype = export_dtype
        cfg.enable_gradient_checkpointing = bool(args.grad_ckpt)
        cfg.normalization_mapping = {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": norm_mode,
            "ACTION": norm_mode,
        }
        cfg.input_features = {
            args.camera_key: PolicyFeature(type=FeatureType.VISUAL, shape=image_shape_chw),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(eff_state_dim,)),
        }
        cfg.output_features = {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        }
        cfg.__post_init__()
        policy = Evo1Policy.from_pretrained(args.pretrained_path, config=cfg)
    else:
        cfg = build_evo1_so101_config(
            vlm_model_name=args.vlm_model_name,
            vlm_num_layers=args.vlm_num_layers,
            image_size=args.image_size,
            camera_key=args.camera_key,
            image_shape_chw=image_shape_chw,
            eff_state_dim=eff_state_dim,
            action_dim=action_dim,
            max_state_dim=args.max_state_dim,
            max_action_dim=args.max_action_dim,
            chunk_size=args.chunk_size,
            n_action_steps=args.n_action_steps,
            num_inference_timesteps=args.num_inference_steps,
            norm_mode=norm_mode,
            training_stage=initial_stage,
            dtype=export_dtype,
            enable_gradient_checkpointing=args.grad_ckpt,
            device=device.type,
        )
        policy = Evo1Policy(cfg)

    if args.use_sdpa and _maybe_upgrade_internvl_to_sdpa(policy):
        print("[fast-evo1] Upgraded InternVL3 attention from eager -> PyTorch SDPA.", flush=True)

    policy.to(device)
    if args.delta_actions:
        policy.config.delta_actions = True  # type: ignore[attr-defined]
        tags = list(policy.config.tags or [])
        if "delta_actions" not in tags:
            tags.append("delta_actions")
        policy.config.tags = tags
    if initial_stage == "stage2":
        if int(args.vlm_lora_rank) > 0:
            for p in policy.model.action_head.parameters():
                p.requires_grad_(True)
            n_lora = attach_evo1_vlm_lora(
                policy.model.embedder.model,
                rank=int(args.vlm_lora_rank),
                alpha=float(args.vlm_lora_alpha),
            )
            policy.model.embedder.enable_gradient_checkpointing = bool(args.grad_ckpt)
            policy.model.embedder._configure_memory_features()
            print(
                f"[fast-evo1] Single-stage Stage-2 VLM LoRA attached (rank={args.vlm_lora_rank}, "
                f"alpha={args.vlm_lora_alpha}) to {n_lora} InternVL3 layers.",
                flush=True,
            )
        elif args.fp32_master_weights and device.type == "cuda":
            policy.model.embedder.model.to(dtype=torch.float32)
    policy.train()

    # 2. Fast sequential PyAV decode into content-addressed 448x448 uint8 RAM/memmap cache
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
        image_size=args.image_size,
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
        image_size=args.image_size,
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
    arm_dim = min(5, eff_state_dim, action_dim)
    train_actions_target = (
        convert_actions_to_delta(raw_states, raw_actions, arm_dim=arm_dim)
        if args.delta_actions
        else raw_actions
    )
    train_stats = dict(train_ds.meta.stats)
    raw_st_eff = raw_states[:, :eff_state_dim]
    train_stats[OBS_STATE] = {
        "mean": raw_st_eff.mean(dim=0),
        "std": raw_st_eff.std(dim=0).clamp_min(1e-6),
        "min": raw_st_eff.min(dim=0).values,
        "max": raw_st_eff.max(dim=0).values,
    }
    act_flat = train_actions_target[~action_is_pad] if args.delta_actions else train_actions_target[:, 0, :]
    train_stats[ACTION] = {
        "mean": act_flat.mean(dim=0),
        "std": act_flat.std(dim=0).clamp_min(1e-6),
        "min": act_flat.min(dim=0).values,
        "max": act_flat.max(dim=0).values,
    }

    preprocessor, postprocessor = make_evo1_pre_post_processors(policy.config, dataset_stats=train_stats)

    st_stats_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in train_stats[OBS_STATE].items()}
    act_stats_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in train_stats[ACTION].items()}

    raw_states_gpu = raw_st_eff.to(device=device, dtype=torch.float32).contiguous()
    norm_actions_gpu = _normalize_tensor(
        train_actions_target.to(device=device, dtype=torch.float32), act_stats_gpu, norm_mode
    )
    pad_act_zeros = int(policy.config.max_action_dim) - action_dim
    norm_actions_pad = (
        F.pad(norm_actions_gpu, (0, pad_act_zeros)).contiguous()
        if pad_act_zeros > 0
        else norm_actions_gpu.contiguous()
    )
    pad_mask_gpu = action_is_pad.to(device=device).contiguous()
    use_weights = args.critical_weight != 1.0 or args.idle_weight != 1.0
    weights_gpu = raw_weights.to(device=device).contiguous() if use_weights else None

    pad_state_zeros = int(policy.config.max_state_dim) - eff_state_dim
    val_st_norm = _normalize_tensor(
        val_states_sub[:, :eff_state_dim].to(device=device, dtype=torch.float32), st_stats_gpu, norm_mode
    )
    val_states_pad = (
        F.pad(val_st_norm, (0, pad_state_zeros)).contiguous()
        if pad_state_zeros > 0
        else val_st_norm.contiguous()
    )

    # Pre-allocated action dimension mask template: (B, chunk_size, max_action_dim)
    act_dim_mask_1 = torch.zeros((1, 1, policy.config.max_action_dim), dtype=torch.bool, device=device)
    act_dim_mask_1[:, :, :action_dim] = True
    emb_ids_b = torch.full(
        (args.batch_size,), policy.config.default_embodiment_id, dtype=torch.long, device=device
    )
    img_mask_b = torch.ones((args.batch_size, 1), dtype=torch.bool, device=device)
    prompts_b = [args.task] * args.batch_size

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

    if args.compile or args.compile_action_head:
        policy.model.action_head = torch.compile(policy.model.action_head, mode=args.compile_mode)  # type: ignore[assignment]

    # 4. Initial Optimizer + Power-Law EMA
    init_lr = args.stage1_lr if initial_stage == "stage1" else args.lr
    param_groups = build_evo1_param_groups(
        policy, lr=init_lr, vlm_lr_scale=args.vlm_lr_scale, weight_decay=args.weight_decay
    )
    trainable_params = [p for pg in param_groups for p in pg["params"]]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=init_lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    ema: PowerLawEMA | None = (
        PowerLawEMA(trainable_params, max_decay=args.ema_max_decay) if args.use_ema else None
    )

    def lr_for_stage_step(stage_name: str, step_in_stage: int, total_stage_steps: int) -> float:
        peak = args.stage1_lr if stage_name == "stage1" else args.lr
        warmup = args.stage1_warmup_steps if stage_name == "stage1" else args.warmup_steps
        min_lr = args.lr if stage_name == "stage1" else args.decay_lr
        if step_in_stage < warmup:
            return peak * float(step_in_stage + 1) / float(max(1, warmup))
        progress = min(1.0, float(step_in_stage - warmup) / float(max(1, total_stage_steps - warmup)))
        return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * progress))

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

    stage2_total = max(1, args.max_steps - stage1_steps)
    cur_stage = initial_stage
    print(
        f"[fast-evo1] Starting training: vlm={args.vlm_model_name} (layers={args.vlm_num_layers}, "
        f"vlm_lora_r={args.vlm_lora_rank}), delta_actions={args.delta_actions}, "
        f"stage1_steps={stage1_steps}, max_steps={args.max_steps}, max_sec={args.max_train_seconds}, "
        f"BS={args.batch_size}x{args.grad_accum_steps}, N={n_total}, state={args.state_feature_groups}({eff_state_dim}D), "
        f"action={action_dim}D, chunk={chunk_size}, infer_steps={args.num_inference_steps}, norm={args.norm_mode}, "
        f"export_dtype={args.dtype}, rtc=True, ema={args.use_ema}, grad_ckpt={args.grad_ckpt}, "
        f"stage={cur_stage}, trainable_params={sum(p.numel() for p in trainable_params):,}",
        flush=True,
    )

    t_train_start = time.perf_counter()
    t_log = t_train_start
    loss_accum = 0.0
    log_count = 0
    step = 0
    select_metric = str(args.select_metric)
    select_maximize = select_metric == "val_dir_cos"
    best_select_val = float("-inf") if select_maximize else float("inf")
    bad_evals = 0
    best_step = 0
    best_metrics: dict[str, float] = {}
    saved_sample_milestones: set[int] = set()
    saved_minute_milestones: set[float] = set()
    saved_step_milestones: set[int] = set()

    for step in range(1, args.max_steps + 1):
        # Automatic Stage 1 -> Stage 2 handoff
        if stage1_steps > 0 and step == stage1_steps + 1 and cur_stage == "stage1":
            cur_stage = "stage2"
            optimizer, trainable_params, ema = transition_evo1_to_stage2(
                policy,
                enable_grad_ckpt=args.grad_ckpt,
                fp32_master_weights=args.fp32_master_weights,
                device=device,
                lr=args.lr,
                vlm_lr_scale=args.vlm_lr_scale,
                weight_decay=args.weight_decay,
                prev_ema=ema,
                use_ema=args.use_ema,
                ema_max_decay=args.ema_max_decay,
                vlm_lora_rank=int(args.vlm_lora_rank),
                vlm_lora_alpha=float(args.vlm_lora_alpha),
            )
            mode_desc = (
                f"attached VLM LoRA (r={args.vlm_lora_rank}, alpha={args.vlm_lora_alpha})"
                if int(args.vlm_lora_rank) > 0
                else "unfroze InternVL3 VLM"
            )
            print(
                f"[fast-evo1] === Transitioned to STAGE 2 @ step {step}: {mode_desc} "
                f"(lr={args.lr:.2e}, vlm_lr={args.lr * args.vlm_lr_scale:.2e}, "
                f"trainable_params={sum(p.numel() for p in trainable_params):,}) ===",
                flush=True,
            )

        if cur_stage == "stage1":
            cur_lr = lr_for_stage_step("stage1", step - 1, max(1, stage1_steps))
        else:
            cur_lr = lr_for_stage_step("stage2", step - stage1_steps - 1, stage2_total)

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
            action_mask_b = act_dim_mask_1 & (~is_pad_b).unsqueeze(-1)
            w_b = weights_gpu[idx_gpu] if weights_gpu is not None else None

            loss = _evo1_weighted_loss_step(
                policy,
                imgs_01=imgs_01,
                image_mask=img_mask_b,
                prompts=prompts_b,
                state_pad=state_b,
                actions_gt_pad=actions_b,
                action_mask=action_mask_b,
                embodiment_ids=emb_ids_b,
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
        samples_seen = step * args.batch_size * max(1, args.grad_accum_steps)
        elapsed_min = elapsed / 60.0

        # Matched-sample & matched-time standard checkpointing (with EMA + clean LoRA merge)
        for m_samples in save_samples:
            if m_samples not in saved_sample_milestones and samples_seen >= m_samples:
                ckpt_dir = args.output_dir / "checkpoints" / f"samples_{m_samples:07d}" / "pretrained_model"
                with _eval_weights_ctx():
                    save_evo1_standard_checkpoint(
                        policy,
                        preprocessor,
                        postprocessor,
                        ckpt_dir,
                        export_dtype=export_dtype,
                        delta_actions=bool(args.delta_actions),
                    )
                saved_sample_milestones.add(m_samples)
                print(
                    f"[fast-evo1] Saved matched-sample checkpoint ({samples_seen:,} >= {m_samples:,} samples) -> {ckpt_dir}",
                    flush=True,
                )

        for t_min in save_minutes:
            if t_min not in saved_minute_milestones and elapsed_min >= t_min:
                ckpt_dir = (
                    args.output_dir / "checkpoints" / f"minutes_{int(round(t_min)):02d}" / "pretrained_model"
                )
                with _eval_weights_ctx():
                    save_evo1_standard_checkpoint(
                        policy,
                        preprocessor,
                        postprocessor,
                        ckpt_dir,
                        export_dtype=export_dtype,
                        delta_actions=bool(args.delta_actions),
                    )
                saved_minute_milestones.add(t_min)
                print(
                    f"[fast-evo1] Saved matched-time checkpoint ({elapsed_min:.2f} >= {t_min:g} min) -> {ckpt_dir}",
                    flush=True,
                )

        if step % args.log_every == 0 or step == 1 or step == stage1_steps or step == args.max_steps:
            dt_win = max(1e-6, time.perf_counter() - t_log)
            sps = log_count / dt_win
            vram_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"Step {step}/{args.max_steps} [{cur_stage}] | loss={loss_accum / log_count:.4f} | lr={cur_lr:.2e} | "
                f"{sps:.2f} opt steps/s ({sps * args.batch_size * args.grad_accum_steps:.0f} smp/s) | "
                f"elapsed={elapsed:.1f}s | vram={vram_gb:.2f} GB",
                flush=True,
            )
            loss_accum = 0.0
            log_count = 0
            t_log = time.perf_counter()

        time_reached = args.max_train_seconds is not None and elapsed >= args.max_train_seconds
        is_val = (
            (args.val_every > 0 and step % args.val_every == 0)
            or (stage1_steps > 0 and step == stage1_steps)
            or step == args.max_steps
            or time_reached
        )
        if is_val:
            with _eval_weights_ctx():
                vm = evaluate_heldout_evo1(
                    policy,
                    val_frames,
                    val_states_pad,
                    val_actions_sub,
                    val_pad_sub,
                    args.task,
                    act_stats_gpu,
                    norm_mode,
                    eval_bs=args.val_batch_size,
                    val_states_phys=val_states_sub,
                    delta_actions=bool(args.delta_actions),
                )
                vm["step"] = step
                vm["stage"] = cur_stage
                vm["elapsed_s"] = round(elapsed, 1)
                vm["samples_seen"] = int(samples_seen)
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
                    save_evo1_standard_checkpoint(
                        policy,
                        preprocessor,
                        postprocessor,
                        best_pm,
                        export_dtype=export_dtype,
                        delta_actions=bool(args.delta_actions),
                    )
                else:
                    bad_evals += 1
                if step in save_steps:
                    save_evo1_standard_checkpoint(
                        policy,
                        preprocessor,
                        postprocessor,
                        args.output_dir / "checkpoints" / f"{step:06d}" / "pretrained_model",
                        export_dtype=export_dtype,
                        delta_actions=bool(args.delta_actions),
                    )
                    saved_step_milestones.add(step)
            with metrics_path.open("a") as fh:
                fh.write(json.dumps(vm) + "\n")
            tag = f" *** BEST ({select_metric}) ***" if is_best else ""
            pat_str = f" (Patience: {bad_evals}/{args.patience})" if args.patience > 0 else ""
            print(
                f"[Eval @ {step} ({cur_stage})] H1={vm['val_h1']:.3f}° | First-5={vm['val_first5']:.3f}° | "
                f"Full-30={vm['val_full30']:.3f}° (Arm={vm['val_arm_rmse']:.3f}°, Grip={vm['val_grip_rmse']:.3f}) | "
                f"DirCos={vm['val_dir_cos']:.3f}{pat_str}{tag}",
                flush=True,
            )
            t_log = time.perf_counter()
            if args.patience > 0 and bad_evals >= args.patience and step >= args.min_steps:
                print(
                    f"[fast-evo1] Early stopping at step {step}: no {select_metric} improvement "
                    f"for {args.patience} evals (best={best_select_val:.4f} @ step {best_step}).",
                    flush=True,
                )
                break
        elif step in save_steps and step not in saved_step_milestones:
            with _eval_weights_ctx():
                save_evo1_standard_checkpoint(
                    policy,
                    preprocessor,
                    postprocessor,
                    args.output_dir / "checkpoints" / f"{step:06d}" / "pretrained_model",
                    export_dtype=export_dtype,
                    delta_actions=bool(args.delta_actions),
                )
            saved_step_milestones.add(step)

        if time_reached:
            print(
                f"[fast-evo1] Reached max_train_seconds={args.max_train_seconds}s at step {step}. Stopping cleanly.",
                flush=True,
            )
            break

    if best_step == 0:
        with _eval_weights_ctx():
            save_evo1_standard_checkpoint(
                policy,
                preprocessor,
                postprocessor,
                best_pm,
                export_dtype=export_dtype,
                delta_actions=bool(args.delta_actions),
            )

    total_sec = time.perf_counter() - t_train_start
    summary: dict[str, Any] = {
        "status": "completed",
        "policy_type": "evo1",
        "select_metric": select_metric,
        "best_val_dir_cos": float(best_metrics.get("val_dir_cos", 0.0)),
        "vlm_model_name": args.vlm_model_name,
        "vlm_num_layers": args.vlm_num_layers,
        "vlm_lora_rank": int(args.vlm_lora_rank),
        "vlm_lora_alpha": float(args.vlm_lora_alpha),
        "delta_actions": bool(args.delta_actions),
        "compile_action_head": bool(args.compile or args.compile_action_head),
        "export_dtype": args.dtype,
        "norm_mode": args.norm_mode,
        "state_feature_groups": args.state_feature_groups,
        "eff_state_dim": eff_state_dim,
        "action_dim": action_dim,
        "chunk_size": chunk_size,
        "num_inference_timesteps": args.num_inference_steps,
        "rtc_compatible": True,
        "stage1_steps": stage1_steps,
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
            f"[fast-evo1] To upload best checkpoint to HF Hub:\n"
            f"  uv run python scripts/video_vam/push_checkpoint_to_hf.py --run-dir {args.output_dir} --repo-id {args.hf_repo_id}",
            flush=True,
        )
    print(f"[fast-evo1] Done! Best step={best_step} -> {best_pm} | {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
