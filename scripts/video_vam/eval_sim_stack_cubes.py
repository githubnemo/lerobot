#!/usr/bin/env python3
"""Universal Closed-Loop MuJoCo Evaluator for SO-101 Two-Cube Stacking (`SO101StackCubes-v0`).

Evaluates one or more checkpoints of ANY supported policy family (`smolvla`, `video_vam` /
Cosmos 3 Edge/Nano/Super, `xvla`, `evo1`) — 6-D `pos` or 24-D `pos_vel_load_curr`, absolute or
`--delta-actions`, single-frame (`h=1`) or multi-frame temporal history (`h=9`) — over N seeded
randomized trials and reports exact grasp, lift, and stable stack success rates.

Also exports `UniversalPolicyWrapper`, a black-box policy loader & inference adapter reused by
`eval_universal_val_metric.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.configs.types import NormalizationMode
from lerobot.envs.so101_stack_cubes import CUBE_REST_Z, SO101StackCubesEnv
from lerobot.policies.common.vla_utils import pad_vector, resize_with_pad
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import (
    ACTION,
    IMAGENET_STATS,
    OBS_IMAGES,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

SUPPORTED_POLICY_TYPES = ("smolvla", "video_vam", "xvla", "evo1")


def _normalize_policy_type(raw_type: str | None) -> str:
    t = (raw_type or "").strip().lower()
    if t in ("video_vam", "cosmos3", "cosmos", "cosmos3_edge", "cosmos3_nano", "cosmos3_super", "ltx"):
        return "video_vam"
    if t in ("smolvla", "xvla", "evo1"):
        return t
    return t


def detect_checkpoint_type(ckpt_path: str | Path) -> tuple[str, str, Path | None]:
    """Auto-detect policy type (`smolvla`, `video_vam`, `xvla`, `evo1`) and resolve directory/weights.

    Returns ``(policy_type, resolved_path_str, explicit_weights_file)``.
    Handles:
      - Standard LeRobot checkpoints (`config.json` directly or under `pretrained_model/`)
      - `train_smolexpert.py` Video-VAM layouts (`config.json` with `type="video_vam"`, or direct
        `best.safetensors` / `last.safetensors` / `decoder.pt` + `normalizer.safetensors` +
        `metadata.json` / `run_manifest.json`)
      - Hugging Face Hub repo IDs
    """
    raw_str = str(ckpt_path)
    p = Path(raw_str).expanduser()
    explicit_weights: Path | None = None

    if p.exists():
        if p.is_file():
            explicit_weights = p
            p = p.parent

        if p.is_dir():
            if not (p / "config.json").is_file() and (p / "pretrained_model" / "config.json").is_file():
                p = p / "pretrained_model"

            cfg_file = p / "config.json"
            if cfg_file.is_file():
                cfg_data = json.loads(cfg_file.read_text())
                ptype = _normalize_policy_type(cfg_data.get("type"))
                if ptype in SUPPORTED_POLICY_TYPES:
                    return ptype, str(p), explicit_weights

            # Fallback detection for raw train_smolexpert.py directories without config.json
            if any(
                (p / fname).is_file() for fname in ("best.safetensors", "last.safetensors", "decoder.pt")
            ) and ((p / "normalizer.safetensors").is_file() or (p / "normalizer.json").is_file()):
                return "video_vam", str(p), explicit_weights

            raise ValueError(
                f"Unable to detect checkpoint policy type in directory {p}. "
                f"Expected config.json with type in {SUPPORTED_POLICY_TYPES} or Video-VAM decoder artifacts."
            )

    # Not an existing local path -> treat as Hugging Face Hub repo ID
    from huggingface_hub import hf_hub_download

    cfg_local = Path(hf_hub_download(repo_id=raw_str, filename="config.json"))
    cfg_data = json.loads(cfg_local.read_text())
    ptype = _normalize_policy_type(cfg_data.get("type"))
    if ptype not in SUPPORTED_POLICY_TYPES:
        raise ValueError(f"Unsupported policy type {ptype!r} in HF repo {raw_str}")
    return ptype, raw_str, None


def _extract_processor_stats(
    pipeline: Any,
    key: str,
    device: torch.device,
    fallback_mode: NormalizationMode | None = None,
) -> tuple[dict[str, torch.Tensor] | None, NormalizationMode]:
    """Extract tensor stats dict and `NormalizationMode` for `key` from a pre/post processor pipeline."""
    for step in getattr(pipeline, "steps", ()):
        t_stats = getattr(step, "_tensor_stats", None)
        if isinstance(t_stats, dict) and key in t_stats:
            raw = t_stats[key]
            stats = {k: v.detach().to(device=device, dtype=torch.float32) for k, v in raw.items()}
            mode = fallback_mode
            norm_map = getattr(step, "norm_map", None)
            if isinstance(norm_map, dict):
                feat_key = "ACTION" if key == ACTION else "STATE"
                if feat_key in norm_map:
                    m_val = norm_map[feat_key]
                    mode = NormalizationMode(m_val) if isinstance(m_val, str) else m_val
            if mode is None:
                if "min" in stats and "max" in stats and "mean" not in stats:
                    mode = NormalizationMode.MIN_MAX
                else:
                    mode = NormalizationMode.MEAN_STD
            return stats, mode
    return None, fallback_mode or NormalizationMode.IDENTITY


def _apply_norm(
    x: torch.Tensor,
    stats: dict[str, torch.Tensor] | None,
    mode: NormalizationMode,
    eps: float = 1e-8,
) -> torch.Tensor:
    if stats is None or mode == NormalizationMode.IDENTITY:
        return x
    d = x.shape[-1]
    if mode == NormalizationMode.MEAN_STD:
        return (x - stats["mean"][:d]) / (stats["std"][:d] + eps)
    if mode == NormalizationMode.MIN_MAX:
        lo = stats["min"][:d]
        hi = stats["max"][:d]
        denom = hi - lo
        denom = torch.where(denom == 0, torch.full_like(denom, eps), denom)
        return 2.0 * (x - lo) / denom - 1.0
    raise ValueError(f"Unsupported normalization mode: {mode}")


def _apply_unnorm(
    y: torch.Tensor,
    stats: dict[str, torch.Tensor] | None,
    mode: NormalizationMode,
    eps: float = 1e-8,
) -> torch.Tensor:
    if stats is None or mode == NormalizationMode.IDENTITY:
        return y
    d = y.shape[-1]
    if mode == NormalizationMode.MEAN_STD:
        return y * stats["std"][:d] + stats["mean"][:d]
    if mode == NormalizationMode.MIN_MAX:
        lo = stats["min"][:d]
        hi = stats["max"][:d]
        denom = hi - lo
        denom = torch.where(denom == 0, torch.full_like(denom, eps), denom)
        return (y + 1.0) * 0.5 * denom + lo
    raise ValueError(f"Unsupported normalization mode: {mode}")


def _resolve_norm_mode(cfg: Any, feat_key: str) -> NormalizationMode | None:
    nmap = getattr(cfg, "normalization_mapping", None)
    if not isinstance(nmap, dict):
        return None
    for k in (feat_key, feat_key.upper(), feat_key.lower()):
        if k in nmap:
            v = nmap[k]
            return NormalizationMode(v) if isinstance(v, str) else v
    # Also handle FeatureType enum keys
    for k, v in nmap.items():
        if str(k).upper().endswith(feat_key.upper()):
            return NormalizationMode(v) if isinstance(v, str) else v
    return None


def _ensure_min_horizon(chunks: torch.Tensor, min_horizon: int = 30) -> torch.Tensor:
    """Pad trailing horizon steps by repeating the last predicted action if `H < min_horizon`."""
    h = int(chunks.shape[-2])
    if h >= min_horizon:
        return chunks
    pad_n = min_horizon - h
    last = chunks[..., -1:, :].expand(*chunks.shape[:-2], pad_n, chunks.shape[-1])
    return torch.cat([chunks, last], dim=-2)


class UniversalPolicyWrapper:
    """Unified black-box policy adapter for SmolVLA, Video-VAM (Cosmos 3), XVLA, and Evo-1.

    Provides both single-step closed-loop inference (`observe` + `predict_chunk`) and fast
    batched K-sample inference (`predict_chunk_batch`) returning physical degrees `[..., 30, 6]`.
    """

    def __init__(self, ckpt_path: str | Path, *, device: str | torch.device = "cuda") -> None:
        self.raw_ckpt_path = str(ckpt_path)
        self.device = torch.device(device)
        ptype, resolved_path, explicit_weights = detect_checkpoint_type(ckpt_path)
        self.policy_type: str = ptype
        self.resolved_path: str = resolved_path
        self.camera_key: str = "observation.images.front"
        self.eff_state_dim: int = 6
        self.is_delta: bool = False
        self.history_size: int = 1
        self.history_stride: int = 1
        self.history_offsets: list[int] | None = None

        self.policy: Any = None
        self.pre: Any = None
        self.post: Any = None

        # Video-VAM specific handles
        self._vam_decoder: Any = None
        self._vam_extractor: Any = None
        self._vam_backend: str = "cosmos3_edge"
        self._vam_img_h: int = 480
        self._vam_img_w: int = 640
        self._vam_policy_ref: Any = None
        self._vam_tap_layers: tuple[int, ...] | None = None

        # Ring buffers for multi-frame policies during closed-loop rollouts
        self._frame_ring: deque[np.ndarray] = deque(maxlen=1)
        self._state_ring: deque[np.ndarray] = deque(maxlen=1)
        self._observed_this_step: bool = False
        self._observed_state_this_step: bool = False

        # Cached vision features & tokenized prompts for fast batched probes
        self._lang_cache: dict[str, Any] = {}
        self._vis_cache_ref: torch.Tensor | None = None
        self._vis_cache_ver: int = -1
        self._vis_cache_task: str = ""
        self._vis_cache_payload: Any = None

        if self.policy_type == "smolvla":
            self._load_smolvla(resolved_path)
        elif self.policy_type == "xvla":
            self._load_xvla(resolved_path)
        elif self.policy_type == "evo1":
            self._load_evo1(resolved_path)
        elif self.policy_type == "video_vam":
            self._load_video_vam(resolved_path, explicit_weights=explicit_weights)
        else:
            raise ValueError(f"Unsupported policy_type: {self.policy_type!r}")

        if self.history_offsets is not None and len(self.history_offsets) > 0:
            ring_len = max(1, max(abs(int(o)) for o in self.history_offsets) + 1)
        else:
            ring_len = max(1, (self.history_size - 1) * self.history_stride + 1)
        self._frame_ring = deque(maxlen=ring_len)
        self._state_ring = deque(maxlen=ring_len)
        self.reset()

    def _detect_camera_key(self, input_features: dict[str, Any] | None) -> str:
        if isinstance(input_features, dict):
            if "observation.images.front" in input_features:
                return "observation.images.front"
            for k in input_features:
                if k.startswith(f"{OBS_IMAGES}."):
                    return k
        return "observation.images.front"

    def _load_smolvla(self, path: str) -> None:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        policy = SmolVLAPolicy.from_pretrained(path).to(self.device).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
        self.policy = policy
        self.pre = pre
        self.post = post
        self.camera_key = self._detect_camera_key(policy.config.input_features)
        state_feat = (policy.config.input_features or {}).get(OBS_STATE)
        self.eff_state_dim = int(state_feat.shape[0]) if state_feat is not None else 6
        self.is_delta = bool(getattr(policy.config, "delta_actions", False))
        raw_offsets = getattr(policy.config, "history_offsets", None)
        if raw_offsets is not None and len(raw_offsets) > 0:
            self.history_offsets = [int(o) for o in raw_offsets]
            self.history_size = len(self.history_offsets)
        else:
            self.history_offsets = None
            self.history_size = max(1, int(getattr(policy.config, "history_size", 1)))
        self.history_stride = max(1, int(getattr(policy.config, "history_stride", 1)))
        self._st_stats, self._st_mode = _extract_processor_stats(
            pre, OBS_STATE, self.device, _resolve_norm_mode(policy.config, "STATE")
        )
        self._act_stats, self._act_mode = _extract_processor_stats(
            post, ACTION, self.device, _resolve_norm_mode(policy.config, "ACTION")
        )

    def _load_xvla(self, path: str) -> None:
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

        policy = XVLAPolicy.from_pretrained(path)
        policy.config.device = str(self.device)
        policy = policy.to(self.device).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
        self.policy = policy
        self.pre = pre
        self.post = post
        self.camera_key = self._detect_camera_key(policy.config.input_features)
        state_feat = (policy.config.input_features or {}).get(OBS_STATE)
        self.eff_state_dim = int(state_feat.shape[0]) if state_feat is not None else 6
        self.is_delta = bool(getattr(policy.config, "delta_actions", False))
        raw_offsets = getattr(policy.config, "history_offsets", None)
        if raw_offsets is not None and len(raw_offsets) > 0:
            self.history_offsets = [int(o) for o in raw_offsets]
            self.history_size = len(self.history_offsets)
        else:
            self.history_offsets = None
            self.history_size = max(1, int(getattr(policy.config, "history_size", 1)))
        self.history_stride = max(1, int(getattr(policy.config, "history_stride", 1)))
        self._st_stats, self._st_mode = _extract_processor_stats(
            pre, OBS_STATE, self.device, _resolve_norm_mode(policy.config, "STATE")
        )
        self._act_stats, self._act_mode = _extract_processor_stats(
            post, ACTION, self.device, _resolve_norm_mode(policy.config, "ACTION")
        )
        self._imagenet_mean = torch.tensor(
            IMAGENET_STATS["mean"], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._imagenet_std = torch.tensor(
            IMAGENET_STATS["std"], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def _load_evo1(self, path: str) -> None:
        from lerobot.policies.evo1.modeling_evo1 import Evo1Policy

        policy = Evo1Policy.from_pretrained(path)
        policy.config.device = str(self.device)
        policy = policy.to(self.device).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
        self.policy = policy
        self.pre = pre
        self.post = post
        self.camera_key = self._detect_camera_key(policy.config.input_features)
        state_feat = (policy.config.input_features or {}).get(OBS_STATE)
        self.eff_state_dim = int(state_feat.shape[0]) if state_feat is not None else 6
        tags = getattr(policy.config, "tags", None) or []
        meta_delta = False
        local_dir = Path(path)
        meta_file = local_dir / "evo1_training_meta.json"
        if meta_file.is_file():
            try:
                meta_delta = bool(json.loads(meta_file.read_text()).get("delta_actions", False))
            except Exception:  # noqa: BLE001
                meta_delta = False
        self.is_delta = (
            bool(getattr(policy.config, "delta_actions", False)) or ("delta_actions" in tags) or meta_delta
        )
        self.history_size = 1
        self.history_stride = 1
        self._st_stats, self._st_mode = _extract_processor_stats(
            pre, OBS_STATE, self.device, _resolve_norm_mode(policy.config, "STATE")
        )
        self._act_stats, self._act_mode = _extract_processor_stats(
            post, ACTION, self.device, _resolve_norm_mode(policy.config, "ACTION")
        )

    def _load_video_vam(self, path: str, *, explicit_weights: Path | None = None) -> None:
        from lerobot.policies.vam.configuration_video_vam import VideoVAMConfig
        from lerobot.policies.vam.cosmos3_features import Cosmos3ExtractorConfig, Cosmos3FeatureExtractor
        from lerobot.policies.vam.modeling_video_vam import (
            VideoVAMPolicy,
            _load_normalizer,
            _resolve_cosmos3_checkpoint_path,
        )
        from lerobot.policies.vam.smol_expert import SmolExpertActionDecoder

        local_dir = Path(path)
        if not local_dir.exists():
            from huggingface_hub import snapshot_download

            local_dir = Path(snapshot_download(path))

        cfg_path = local_dir / "config.json"
        best_st = local_dir / "best.safetensors"
        vis_attnres_meta_path = local_dir / "visual_attnres_meta.json"
        vis_attnres_meta: dict[str, Any] = (
            json.loads(vis_attnres_meta_path.read_text()) if vis_attnres_meta_path.is_file() else {}
        )
        use_vis_attnres = bool(vis_attnres_meta.get("use_visual_attn_res", False))

        # Fast path: standard VideoVAMPolicy checkpoint (`config.json` + `best.safetensors`)
        if explicit_weights is None and not use_vis_attnres and cfg_path.is_file() and best_st.is_file():
            cfg = VideoVAMConfig.from_pretrained(local_dir)
            cfg.device = str(self.device)
            vam_policy = VideoVAMPolicy.from_pretrained(local_dir, config=cfg)
            self.policy = vam_policy
            self._vam_policy_ref = vam_policy
            self._vam_decoder = vam_policy.decoder.eval()
            self._vam_extractor = vam_policy.extractor
            self._vam_backend = str(cfg.backend)
            self.camera_key = str(getattr(cfg, "camera_key", "observation.images.front"))
            self.eff_state_dim = int(getattr(self._vam_decoder, "state_dim", getattr(cfg, "state_dim", 6)))
            self.is_delta = bool(getattr(cfg, "delta_actions", False))
            self.history_size = max(1, int(getattr(cfg, "history_size", 1)))
            self.history_stride = max(1, int(getattr(cfg, "history_stride", 1)))
            self._vam_img_h = int(getattr(cfg, "cosmos3_image_height", 480) or 480)
            self._vam_img_w = int(getattr(cfg, "cosmos3_image_width", 640) or 640)
            return

        # Direct train_smolexpert.py checkpoint layout (`last.safetensors`, `decoder.pt`, `metadata.json`, etc.)
        cfg_json: dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
        manifest: dict[str, Any] = (
            json.loads((local_dir / "run_manifest.json").read_text())
            if (local_dir / "run_manifest.json").is_file()
            else {}
        )
        metadata: dict[str, Any] = (
            json.loads((local_dir / "metadata.json").read_text())
            if (local_dir / "metadata.json").is_file()
            else {}
        )
        m_args = manifest.get("arguments", {})

        backend = str(
            cfg_json.get("backend") or metadata.get("backend") or m_args.get("backbone") or "cosmos3_edge"
        ).replace("-", "_")
        if backend in ("cosmos3_edge", "cosmos"):
            input_channels, backbone_name, default_layer = 2048, "cosmos3-edge", 20
        elif backend == "cosmos3_nano":
            input_channels, backbone_name, default_layer = 4096, "cosmos3-nano", 18
        elif backend == "cosmos3_super":
            input_channels, backbone_name, default_layer = 5120, "cosmos3-super", 42
        else:
            input_channels, backbone_name, default_layer = 2048, "cosmos3-edge", 20

        normalizer = _load_normalizer(local_dir, metadata)
        self.eff_state_dim = int(normalizer.state_mean.shape[0])
        self.is_delta = bool(
            cfg_json.get("delta_actions", metadata.get("delta_actions", m_args.get("delta_actions", False)))
        )
        self.history_size = max(
            1, int(cfg_json.get("history_size", metadata.get("history_size", m_args.get("history_size", 1))))
        )
        self.history_stride = max(
            1,
            int(
                cfg_json.get(
                    "history_stride", metadata.get("history_stride", m_args.get("history_stride", 1))
                )
            ),
        )
        raw_offs = cfg_json.get(
            "history_offsets", metadata.get("history_offsets", m_args.get("history_offsets"))
        )
        if isinstance(raw_offs, str) and raw_offs.strip():
            raw_offs = [int(tok.strip()) for tok in raw_offs.split(",") if tok.strip()]
        if isinstance(raw_offs, (list, tuple)) and len(raw_offs) > 0:
            self.history_offsets = [int(o) for o in raw_offs]
            self.history_size = len(self.history_offsets)
        self._vam_use_history_poses = False
        self._vam_img_h = int(
            cfg_json.get(
                "cosmos3_image_height", metadata.get("image_height", m_args.get("image_height", 480))
            )
            or 480
        )
        self._vam_img_w = int(
            cfg_json.get("cosmos3_image_width", metadata.get("image_width", m_args.get("image_width", 640)))
            or 640
        )
        self._vam_backend = backend

        w_file = explicit_weights
        if w_file is None:
            for cand_name in ("best.safetensors", "last.safetensors", "decoder.pt"):
                cand = local_dir / cand_name
                if cand.is_file():
                    w_file = cand
                    break
        if w_file is None:
            raise FileNotFoundError(f"No decoder checkpoint found in {local_dir}")

        if w_file.suffix == ".safetensors":
            decoder = SmolExpertActionDecoder.from_training_checkpoint(
                w_file,
                normalizer=normalizer,
                device=self.device,
                input_channels=input_channels,
            ).eval()
        else:
            raw_pt = torch.load(str(w_file), map_location="cpu", weights_only=False)
            sd = raw_pt.get("model") or raw_pt.get("state_dict") or raw_pt.get("decoder") or raw_pt
            decoder = SmolExpertActionDecoder(
                normalizer=normalizer,
                input_channels=input_channels,
            ).to(self.device)
            decoder.load_state_dict(sd, strict=True)
            decoder.eval()

        lora_file: Path | None = None
        cfg_lora = cfg_json.get("cosmos3_lora_weights")
        if cfg_lora:
            if (local_dir / Path(cfg_lora).name).is_file():
                lora_file = local_dir / Path(cfg_lora).name
            elif Path(cfg_lora).is_file():
                lora_file = Path(cfg_lora)
        if lora_file is None:
            stem = w_file.stem
            for cand_name in (
                f"{stem}_backbone_lora.safetensors",
                "best_backbone_lora.safetensors",
                "last_backbone_lora.safetensors",
            ):
                cand = local_dir / cand_name
                if cand.is_file():
                    lora_file = cand
                    break

        tap_layer = int(
            cfg_json.get("cosmos3_layer")
            or metadata.get("backbone_layer")
            or m_args.get("backbone_layer")
            or default_layer
        )
        raw_tap_layers = vis_attnres_meta.get("backbone_tap_layers")
        if use_vis_attnres and isinstance(raw_tap_layers, list) and len(raw_tap_layers) > 1:
            hidden_layers = tuple(int(x) for x in raw_tap_layers)
            self._vam_tap_layers = hidden_layers
        else:
            hidden_layers = (tap_layer,)
            self._vam_tap_layers = None
        prompt = str(
            cfg_json.get("cosmos3_prompt")
            or metadata.get("backbone_prompt")
            or m_args.get("backbone_prompt")
            or "Stack the cubes on top of each other"
        )
        fps = float(cfg_json.get("cosmos3_fps", metadata.get("fps", 30.0)))
        quant_mode = cfg_json.get("cosmos3_quantization")
        if quant_mode == "none":
            quant_mode = None
        ckpt_default = f"~/.cache/video-vam/{backbone_name}"
        c3_ckpt = _resolve_cosmos3_checkpoint_path(
            Path(cfg_json.get("cosmos3_checkpoint", ckpt_default)).expanduser(),
            backend=backend,
        )
        extractor = Cosmos3FeatureExtractor(
            Cosmos3ExtractorConfig(
                backbone_name=backbone_name,
                checkpoint_path=c3_ckpt,
                hidden_layers=hidden_layers,
                device=str(self.device),
                dtype="bfloat16",
                fps=fps,
                prompt=prompt,
                lora_checkpoint=lora_file,
                lora_rank=cfg_json.get("cosmos3_lora_rank") or m_args.get("backbone_lora_rank") or 16,
                lora_alpha=cfg_json.get("cosmos3_lora_alpha") or m_args.get("backbone_lora_alpha") or 32.0,
                lora_use_dora=bool(
                    cfg_json.get("cosmos3_lora_use_dora", m_args.get("backbone_lora_dora", False))
                ),
                quantization=quant_mode,
            )
        )
        self._vam_decoder = decoder
        self._vam_use_history_poses = int(getattr(decoder, "history_pose_dim", 0)) > 0
        self._vam_extractor = extractor
        self.policy = decoder

    def reset(self) -> None:
        self._frame_ring.clear()
        self._state_ring.clear()
        self._observed_this_step = False
        self._observed_state_this_step = False
        self._vis_cache_ref = None
        self._vis_cache_ver = -1
        self._vis_cache_task = ""
        self._vis_cache_payload = None
        if self.policy is not None and hasattr(self.policy, "reset"):
            self.policy.reset()

    def observe(self, img_hwc_uint8: np.ndarray, state_full_48d: np.ndarray | None = None) -> None:
        """Record the current camera frame (and optional physical state) into causal ring buffers."""
        if self.policy_type in ("video_vam", "smolvla") and self.history_size > 1:
            self._frame_ring.append(np.ascontiguousarray(img_hwc_uint8))
            self._observed_this_step = True
        if self.policy_type == "smolvla" and state_full_48d is not None:
            needs_st_ring = (
                self.history_size > 1
                or bool(getattr(self.policy.config, "use_history_pose_cond", False))
                or bool(getattr(self.policy.config, "use_plucker_rays", False))
            )
            if needs_st_ring:
                self._state_ring.append(np.asarray(state_full_48d, dtype=np.float32).reshape(-1)[:6].copy())
                self._observed_state_this_step = True
        elif (
            self.policy_type == "video_vam"
            and state_full_48d is not None
            and getattr(self, "_vam_use_history_poses", False)
        ):
            self._state_ring.append(np.asarray(state_full_48d, dtype=np.float32).reshape(-1)[:6].copy())
            self._observed_state_this_step = True

    def _ring_sample_indices(self, n_buf: int) -> list[int]:
        if self.history_offsets is not None:
            return [max(0, n_buf - 1 + int(off)) for off in self.history_offsets]
        return [
            max(0, n_buf - 1 - (self.history_size - 1 - k) * self.history_stride)
            for k in range(self.history_size)
        ]

    def _get_ring_frames_np(self, img_hwc_uint8: np.ndarray) -> np.ndarray:
        """Return `[T, H, W, 3]` uint8 frames from the causal ring buffer."""
        if self.history_size <= 1:
            return img_hwc_uint8[None, ...]  # [1, H, W, 3]
        if not self._observed_this_step or len(self._frame_ring) == 0:
            self._frame_ring.append(np.ascontiguousarray(img_hwc_uint8))
        self._observed_this_step = False
        buf = list(self._frame_ring)
        frames = [buf[i] for i in self._ring_sample_indices(len(buf))]
        return np.stack(frames, axis=0)  # [T, H, W, 3]

    def _get_ring_states_np(self, state_6d: np.ndarray) -> np.ndarray:
        """Return `[T, 6]` float32 physical joint states aligned with `_get_ring_frames_np`."""
        s6 = np.asarray(state_6d, dtype=np.float32).reshape(-1)[:6]
        if self.history_size <= 1:
            return s6[None, :].copy()
        if not self._observed_state_this_step or len(self._state_ring) == 0:
            self._state_ring.append(s6.copy())
        self._observed_state_this_step = False
        buf = list(self._state_ring)
        states = [buf[i] for i in self._ring_sample_indices(len(buf))]
        return np.stack(states, axis=0)  # [T, 6]

    def _build_vam_ring_tensor(self, img_hwc_uint8: np.ndarray) -> torch.Tensor:
        """Return `[1, 3, T, H_tgt, W_tgt]` uint8 tensor from the causal ring buffer."""
        frames_np = self._get_ring_frames_np(img_hwc_uint8)

        t_frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2)  # [T, 3, H, W] uint8
        if t_frames.shape[2] != self._vam_img_h or t_frames.shape[3] != self._vam_img_w:
            t_f = F.interpolate(
                t_frames.float().to(self.device),
                size=(self._vam_img_h, self._vam_img_w),
                mode="bilinear",
                align_corners=False,
            )
            t_frames = t_f.round().clamp(0, 255).to(torch.uint8)
        else:
            t_frames = t_frames.to(self.device)
        # [1, 3, T, H, W] uint8
        return t_frames.permute(1, 0, 2, 3).unsqueeze(0).contiguous()

    def _extract_vam_context(self, rgb_bcthw: torch.Tensor) -> torch.Tensor:
        if self._vam_backend in ("cosmos3_edge", "cosmos3_nano", "cosmos3_super"):
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = self._vam_extractor.extract(rgb_frames=rgb_bcthw)
                if (
                    self._vam_tap_layers is not None
                    and len(self._vam_tap_layers) > 1
                    and getattr(self._vam_decoder, "use_visual_attn_res", False)
                ):
                    return torch.stack(
                        [out.features_by_layer[lyr] for lyr in self._vam_tap_layers], dim=1
                    ).to(device=self.device, dtype=torch.bfloat16)
                return out.features.to(device=self.device, dtype=torch.bfloat16)
        # Fallback for cosmos2 / ltx via VideoVAMPolicy._extract_context (batch size 1)
        if self._vam_policy_ref is not None:
            outs = [
                self._vam_policy_ref._extract_context(rgb_bcthw[i : i + 1], feature_seed=0)
                for i in range(rgb_bcthw.shape[0])
            ]
            return torch.cat(outs, dim=0)
        raise RuntimeError(f"Unsupported Video-VAM backend without VideoVAMPolicy: {self._vam_backend}")

    def _get_cached_lang_smolvla(self, task: str) -> tuple[torch.Tensor, torch.Tensor]:
        if task not in self._lang_cache:
            dummy = self.pre(
                {
                    self.camera_key: torch.zeros((3, 480, 640), dtype=torch.float32),
                    OBS_STATE: torch.zeros((self.eff_state_dim,), dtype=torch.float32),
                    "task": task,
                }
            )
            lt = dummy[OBS_LANGUAGE_TOKENS].to(self.device)
            lm = dummy[OBS_LANGUAGE_ATTENTION_MASK].to(self.device)
            real_len = max(1, int(lm[0].sum().item()))
            self._lang_cache[task] = (lt[:, :real_len].contiguous(), lm[:, :real_len].contiguous())
        return self._lang_cache[task]

    def _get_cached_lang_xvla(self, task: str) -> tuple[torch.Tensor, int]:
        if task not in self._lang_cache:
            dummy = self.pre(
                {
                    self.camera_key: torch.zeros((3, 224, 224), dtype=torch.float32),
                    OBS_STATE: torch.zeros((self.eff_state_dim,), dtype=torch.float32),
                    "task": task,
                }
            )
            lt = dummy[OBS_LANGUAGE_TOKENS].to(self.device)
            dom = int(dummy["domain_id"].reshape(-1)[0].item()) if "domain_id" in dummy else 0
            self._lang_cache[task] = (lt.contiguous(), dom)
        return self._lang_cache[task]

    @torch.no_grad()
    def predict_chunk(
        self,
        img_hwc_uint8: np.ndarray,
        state_full_48d: np.ndarray,
        task: str,
        seed: int | None = None,
    ) -> np.ndarray:
        """Predict a single physical-degree action chunk `[H_pred, 6]` (`H_pred >= 30`, float32)."""
        st_np = np.asarray(state_full_48d, dtype=np.float32).reshape(-1)
        st_eff = st_np[: self.eff_state_dim]

        if self.policy_type == "video_vam":
            rgb_bcthw = self._build_vam_ring_tensor(img_hwc_uint8)
            ctx = self._extract_vam_context(rgb_bcthw)
            st_t = torch.from_numpy(st_eff).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            hist_poses_t: torch.Tensor | None = None
            hist_rel_t: torch.Tensor | None = None
            if getattr(self, "_vam_use_history_poses", False):
                st_hist_np = self._get_ring_states_np(st_np[:6])  # [T, 6]
                hist_poses_t = (
                    torch.from_numpy(st_hist_np).unsqueeze(0).to(device=self.device, dtype=torch.float32)
                )
                if self.history_offsets is not None:
                    offs = [float(o) / 30.0 for o in self.history_offsets]
                else:
                    offs = [
                        float(-(self.history_size - 1 - k) * self.history_stride) / 30.0
                        for k in range(self.history_size)
                    ]
                hist_rel_t = torch.tensor(offs, device=self.device, dtype=torch.float32)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                pred = self._vam_decoder.sample_actions(
                    st_t,
                    ctx,
                    seed=0 if seed is None else int(seed),
                    use_cuda_graph=(self.device.type == "cuda" and hist_poses_t is None),
                    history_poses=hist_poses_t,
                    history_rel_times=hist_rel_t,
                )
            pred = pred.float()
            if self.is_delta:
                pred = pred.clone()
                pred[:, :, :5] = pred[:, :, :5] + st_t[:, None, :5]
            pred = _ensure_min_horizon(pred, 30)
            return pred[0, :, :6].detach().cpu().numpy().astype(np.float32)

        img_hist_t: torch.Tensor | None = None
        st_hist_t: torch.Tensor | None = None
        if self.policy_type == "smolvla" and self.history_size > 1:
            frames_np = self._get_ring_frames_np(img_hwc_uint8)  # [T, H, W, 3]
            img_hist_t = (
                torch.from_numpy(frames_np)
                .permute(0, 3, 1, 2)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float32)
                / 255.0
            )  # [1, T, 3, H, W]
            img_t = img_hist_t[:, -1]
        else:
            img_t = (
                torch.from_numpy(np.ascontiguousarray(img_hwc_uint8))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float32)
                / 255.0
            )
        if self.policy_type == "smolvla" and (
            self.history_size > 1
            or bool(getattr(self.policy.config, "use_history_pose_cond", False))
            or bool(getattr(self.policy.config, "use_plucker_rays", False))
        ):
            states_hist_np = self._get_ring_states_np(st_np[:6])  # [T, 6]
            st_hist_t = (
                torch.from_numpy(states_hist_np).unsqueeze(0).to(device=self.device, dtype=torch.float32)
            )
        st_t = torch.from_numpy(st_eff).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        batch = self.pre({self.camera_key: img_t, OBS_STATE: st_t, "task": task})
        if img_hist_t is not None:
            batch[f"{self.camera_key}.history"] = img_hist_t
        if st_hist_t is not None:
            batch[f"{OBS_STATE}.history"] = st_hist_t

        noise: torch.Tensor | None = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            if self.policy_type == "smolvla":
                noise = torch.randn(
                    (1, self.policy.config.chunk_size, self.policy.config.max_action_dim),
                    device=self.device,
                    dtype=torch.float32,
                    generator=gen,
                )
            elif self.policy_type == "xvla":
                noise = torch.randn(
                    (1, self.policy.config.chunk_size, self.policy.model.dim_action),
                    device=self.device,
                    dtype=torch.float32,
                    generator=gen,
                )
            elif self.policy_type == "evo1":
                noise = (
                    torch.rand(
                        (1, self.policy.config.chunk_size, self.policy.config.max_action_dim),
                        device=self.device,
                        dtype=torch.float32,
                        generator=gen,
                    )
                    * 2.0
                    - 1.0
                )

        chunk_norm = self.policy.predict_action_chunk(batch, noise=noise)
        chunk_phys = self.post(chunk_norm)
        if chunk_phys.ndim == 2:
            chunk_phys = chunk_phys.unsqueeze(0)
        chunk_phys = chunk_phys.float()
        if self.policy_type == "evo1" and self.is_delta:
            chunk_phys = chunk_phys.clone()
            chunk_phys[:, :, :5] = chunk_phys[:, :, :5] + st_t[:, None, :5].to(
                device=chunk_phys.device, dtype=chunk_phys.dtype
            )
        chunk_phys = _ensure_min_horizon(chunk_phys, 30)
        return chunk_phys[0, :, :6].detach().cpu().numpy().astype(np.float32)

    def _try_vis_cache(self, imgs_tensor: torch.Tensor, task: str) -> Any | None:
        if (
            self._vis_cache_ref is imgs_tensor
            and self._vis_cache_ver == imgs_tensor._version
            and self._vis_cache_task == task
        ):
            return self._vis_cache_payload
        return None

    def _store_vis_cache(self, imgs_tensor: torch.Tensor, task: str, payload: Any) -> None:
        self._vis_cache_ref = imgs_tensor
        self._vis_cache_ver = imgs_tensor._version
        self._vis_cache_task = task
        self._vis_cache_payload = payload

    @torch.no_grad()
    def predict_chunk_batch(
        self,
        imgs_bchw_float01: torch.Tensor,
        states_b_48d: torch.Tensor,
        task: str,
        k_samples: int = 1,
        seed: int = 42,
        batch_size: int = 16,
        history_states_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fast batched inference returning physical degrees `[B, K, 30, 6]` float32 on CPU.

        Accepts `imgs_bchw_float01` as either `[B, 3, H, W]` or `[B, T, 3, H, W]` in `[0, 1]`.
        """
        n_total = int(imgs_bchw_float01.shape[0])
        if n_total == 0:
            return torch.empty((0, k_samples, 30, 6), dtype=torch.float32)

        if self.policy_type == "smolvla":
            return self._predict_batch_smolvla(
                imgs_bchw_float01,
                states_b_48d,
                task,
                k_samples,
                seed,
                batch_size,
                history_states_in=history_states_in,
            )
        if self.policy_type == "xvla":
            return self._predict_batch_xvla(
                imgs_bchw_float01, states_b_48d, task, k_samples, seed, batch_size
            )
        if self.policy_type == "evo1":
            return self._predict_batch_evo1(
                imgs_bchw_float01, states_b_48d, task, k_samples, seed, batch_size
            )
        if self.policy_type == "video_vam":
            return self._predict_batch_video_vam(
                imgs_bchw_float01,
                states_b_48d,
                task,
                k_samples,
                seed,
                min(batch_size, 8),
                history_states_in=history_states_in,
            )
        raise ValueError(f"Unsupported policy_type: {self.policy_type!r}")

    def _predict_batch_smolvla(
        self,
        imgs_in: torch.Tensor,
        states_in: torch.Tensor,
        task: str,
        k_samples: int,
        seed: int,
        batch_size: int,
        history_states_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_total = int(imgs_in.shape[0])
        lt1, lm1 = self._get_cached_lang_smolvla(task)
        use_hist = self.history_size > 1

        img_embs_all = self._try_vis_cache(imgs_in, task)
        if img_embs_all is None:
            embs_list: list[torch.Tensor] = []
            enc_bs = max(1, (max(batch_size, 32) // self.history_size) if use_hist else max(batch_size, 32))
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if self.device.type == "cuda"
                else contextlib.nullcontext()
            )
            for s in range(0, n_total, enc_bs):
                b = imgs_in[s : s + enc_bs].to(device=self.device, dtype=torch.float32)
                if use_hist:
                    if b.ndim == 5:
                        prep, _ = self.policy.prepare_images(
                            {f"{self.camera_key}.history": b, self.camera_key: b[:, -1]}
                        )
                    else:
                        prep, _ = self.policy.prepare_images({self.camera_key: b})
                    with amp_ctx:
                        embs_t = [self.policy.model.vlm_with_expert.embed_image(p) for p in prep]
                    emb = torch.stack(embs_t, dim=1)  # [bs, T, 64, D]
                else:
                    b_curr = b[:, -1] if b.ndim == 5 else b
                    prep, _ = self.policy.prepare_images({self.camera_key: b_curr})
                    with amp_ctx:
                        emb = self.policy.model.vlm_with_expert.embed_image(prep[0])  # [bs, 64, D]
                embs_list.append(
                    emb.to(torch.bfloat16 if self.device.type == "cuda" else torch.float32).cpu()
                )
            img_embs_all = torch.cat(embs_list, dim=0)
            self._store_vis_cache(imgs_in, task, img_embs_all)

        if states_in.ndim == 3:
            states_curr = states_in[:, -1, :]
            st_hist_all: torch.Tensor | None = (
                history_states_in if history_states_in is not None else states_in[:, :, :6]
            )
        else:
            states_curr = states_in
            st_hist_all = history_states_in
            if st_hist_all is None and (
                bool(getattr(self.policy.config, "use_history_pose_cond", False))
                or bool(getattr(self.policy.config, "use_plucker_rays", False))
            ):
                st_hist_all = states_curr[:, None, :6].expand(-1, self.history_size, -1)

        st_eff = states_curr[:, : self.eff_state_dim].to(device=self.device, dtype=torch.float32)
        st_norm = _apply_norm(st_eff, self._st_stats, self._st_mode)
        st_pad = F.pad(st_norm, (0, max(0, int(self.policy.config.max_state_dim) - self.eff_state_dim)))

        use_delta = self.is_delta and getattr(self.policy.config, "delta_action_mean", None) is not None
        act_stats_eff = self._act_stats
        if use_delta and self._act_stats is not None and self._act_mode == NormalizationMode.MEAN_STD:
            act_stats_eff = {k: v.clone() for k, v in self._act_stats.items()}
            act_stats_eff["mean"][:5] = torch.tensor(
                self.policy.config.delta_action_mean, device=self.device, dtype=torch.float32
            )
            act_stats_eff["std"][:5] = torch.tensor(
                self.policy.config.delta_action_std, device=self.device, dtype=torch.float32
            )

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        preds_k: list[torch.Tensor] = []
        for k in range(k_samples):
            preds_n: list[torch.Tensor] = []
            for s in range(0, n_total, batch_size):
                e = min(n_total, s + batch_size)
                bs = e - s
                im = img_embs_all[s:e].to(self.device)
                st = st_pad[s:e]
                if im.ndim == 4:
                    im_list = [im[:, t] for t in range(im.shape[1])]
                    img_m = [torch.ones(bs, dtype=torch.bool, device=self.device) for _ in range(im.shape[1])]
                else:
                    im_list = [im]
                    img_m = [torch.ones(bs, dtype=torch.bool, device=self.device)]
                lt = lt1.expand(bs, -1)
                lm = lm1.expand(bs, -1)
                gen = torch.Generator(device=self.device).manual_seed(seed + k * 10007 + s)
                noise = torch.randn(
                    (bs, self.policy.config.chunk_size, self.policy.config.max_action_dim),
                    device=self.device,
                    dtype=torch.float32,
                    generator=gen,
                )
                hs = (
                    st_hist_all[s:e].to(device=self.device, dtype=torch.float32)
                    if st_hist_all is not None
                    else None
                )
                with amp_ctx:
                    if hs is not None:
                        pred_norm = self.policy.model.sample_actions(
                            im_list, img_m, lt, lm, st, noise=noise, history_states=hs
                        )
                    else:
                        pred_norm = self.policy.model.sample_actions(im_list, img_m, lt, lm, st, noise=noise)
                pred_phys = _apply_unnorm(pred_norm[:, :, :6].float(), act_stats_eff, self._act_mode)
                if use_delta:
                    pred_phys = pred_phys.clone()
                    pred_phys[:, :, :5] = pred_phys[:, :, :5] + st_eff[s:e, None, :5]
                pred_phys = _ensure_min_horizon(pred_phys, 30)[:, :30, :6]
                preds_n.append(pred_phys.cpu())
            preds_k.append(torch.cat(preds_n, dim=0))
        return torch.stack(preds_k, dim=1)

    def _predict_batch_xvla(
        self,
        imgs_in: torch.Tensor,
        states_in: torch.Tensor,
        task: str,
        k_samples: int,
        seed: int,
        batch_size: int,
    ) -> torch.Tensor:
        imgs = imgs_in[:, -1] if imgs_in.ndim == 5 else imgs_in
        n_total = int(imgs.shape[0])
        lt1, domain_id = self._get_cached_lang_xvla(task)
        model = self.policy.model
        target_dtype = next(model.transformer.parameters()).dtype
        resize_hw = self.policy.config.resize_imgs_with_padding
        steps = max(1, int(self.policy.config.num_denoising_steps))

        enc_all = self._try_vis_cache(imgs_in, task)
        if enc_all is None:
            vlm_feats_list: list[torch.Tensor] = []
            aux_feats_list: list[torch.Tensor] = []
            for s in range(0, n_total, batch_size):
                e = min(n_total, s + batch_size)
                bs = e - s
                b_imgs = imgs[s:e].to(device=self.device, dtype=torch.float32)
                b_imgs = (b_imgs - self._imagenet_mean) / self._imagenet_std
                if resize_hw is not None:
                    b_imgs = resize_with_pad(b_imgs, resize_hw[0], resize_hw[1], pad_value=0.0)
                b_imgs_5d = b_imgs.unsqueeze(1).to(dtype=target_dtype)
                img_mask = torch.ones((bs, 1), dtype=torch.bool, device=self.device)
                lt = lt1.expand(bs, -1)
                enc = model.forward_vlm(lt, b_imgs_5d, img_mask)
                vlm_feats_list.append(enc["vlm_features"].cpu())
                aux_feats_list.append(enc["aux_visual_inputs"].cpu())
            enc_all = (torch.cat(vlm_feats_list, dim=0), torch.cat(aux_feats_list, dim=0))
            self._store_vis_cache(imgs_in, task, enc_all)
        vlm_all, aux_all = enc_all

        st_eff = states_in[:, : self.eff_state_dim].to(device=self.device, dtype=torch.float32)
        st_norm = _apply_norm(st_eff, self._st_stats, self._st_mode)
        st_pad = pad_vector(st_norm, int(model.dim_proprio), truncate=True).to(dtype=target_dtype)

        preds_k: list[torch.Tensor] = []
        for k in range(k_samples):
            preds_n: list[torch.Tensor] = []
            for s in range(0, n_total, batch_size):
                e = min(n_total, s + batch_size)
                bs = e - s
                vlm_f = vlm_all[s:e].to(device=self.device, dtype=target_dtype)
                aux_f = aux_all[s:e].to(device=self.device, dtype=target_dtype)
                dom = torch.full((bs,), domain_id, dtype=torch.long, device=self.device)
                proprio = st_pad[s:e]
                gen = torch.Generator(device=self.device).manual_seed(seed + k * 10007 + s)
                x1 = torch.randn(
                    (bs, model.chunk_size, model.dim_action),
                    device=self.device,
                    dtype=torch.float32,
                    generator=gen,
                ).to(dtype=target_dtype)
                action = torch.zeros_like(x1)
                for step_i in range(steps, 0, -1):
                    t = torch.full((bs,), step_i / steps, device=self.device, dtype=target_dtype)
                    x_t = x1 * t.view(-1, 1, 1) + action * (1.0 - t).view(-1, 1, 1)
                    proprio_m, x_t_m = model.action_space.preprocess(proprio, x_t)
                    action = model.transformer(
                        domain_id=dom,
                        action_with_noise=x_t_m,
                        proprio=proprio_m,
                        t=t,
                        vlm_features=vlm_f,
                        aux_visual_inputs=aux_f,
                    )
                pred_norm = model.action_space.postprocess(action)
                pred_phys = _apply_unnorm(pred_norm[:, :, :6].float(), self._act_stats, self._act_mode)
                pred_phys = _ensure_min_horizon(pred_phys, 30)[:, :30, :6]
                preds_n.append(pred_phys.cpu())
            preds_k.append(torch.cat(preds_n, dim=0))
        return torch.stack(preds_k, dim=1)

    def _predict_batch_evo1(
        self,
        imgs_in: torch.Tensor,
        states_in: torch.Tensor,
        task: str,
        k_samples: int,
        seed: int,
        batch_size: int,
    ) -> torch.Tensor:
        imgs = imgs_in[:, -1] if imgs_in.ndim == 5 else imgs_in
        n_total = int(imgs.shape[0])
        policy = self.policy
        compute_dtype = policy._compute_dtype

        vl_all = self._try_vis_cache(imgs_in, task)
        if vl_all is None:
            tok_list: list[torch.Tensor] = []
            mask_list: list[torch.Tensor | None] = []
            for s in range(0, n_total, batch_size):
                e = min(n_total, s + batch_size)
                bs = e - s
                b_imgs = imgs[s:e].to(device=self.device, dtype=torch.float32)
                img_mask = torch.ones((bs, 1), dtype=torch.bool, device=self.device)
                with policy._maybe_autocast():
                    fused_tokens, ctx_mask = policy._compute_fused_tokens([task] * bs, [b_imgs], img_mask)
                tok_list.append(fused_tokens.cpu())
                mask_list.append(ctx_mask.cpu() if ctx_mask is not None else None)
            vl_all = (tok_list, mask_list, batch_size)
            self._store_vis_cache(imgs_in, task, vl_all)
        tok_list, mask_list, cached_bs = vl_all
        # Re-encode if batch_size changed vs cached chunks
        if cached_bs != batch_size:
            self._vis_cache_ref = None
            return self._predict_batch_evo1(imgs_in, states_in, task, k_samples, seed, batch_size)

        st_eff = states_in[:, : self.eff_state_dim].to(device=self.device, dtype=torch.float32)
        st_norm = _apply_norm(st_eff, self._st_stats, self._st_mode)
        pad_zeros = max(0, int(policy.config.max_state_dim) - self.eff_state_dim)
        st_pad = (F.pad(st_norm, (0, pad_zeros)) if pad_zeros > 0 else st_norm).to(dtype=compute_dtype)

        env_act_dim = int(policy._env_action_dim)
        preds_k: list[torch.Tensor] = []
        for k in range(k_samples):
            preds_n: list[torch.Tensor] = []
            for b_idx, s in enumerate(range(0, n_total, batch_size)):
                e = min(n_total, s + batch_size)
                bs = e - s
                fused_tokens = tok_list[b_idx].to(device=self.device, dtype=compute_dtype)
                ctx_mask = mask_list[b_idx].to(device=self.device) if mask_list[b_idx] is not None else None
                st = st_pad[s:e]
                emb_ids = torch.full(
                    (bs,), int(policy.config.default_embodiment_id), dtype=torch.long, device=self.device
                )
                act_mask = torch.zeros(
                    (bs, policy.config.max_action_dim), dtype=torch.bool, device=self.device
                )
                act_mask[:, :env_act_dim] = True
                gen = torch.Generator(device=self.device).manual_seed(seed + k * 10007 + s)
                noise = (
                    torch.rand(
                        (bs, policy.config.chunk_size, policy.config.max_action_dim),
                        device=self.device,
                        dtype=torch.float32,
                        generator=gen,
                    )
                    * 2.0
                    - 1.0
                )
                with policy._maybe_autocast():
                    pred_flat = policy.model(
                        fused_tokens,
                        state=st,
                        action_mask=act_mask,
                        embodiment_ids=emb_ids,
                        context_mask=ctx_mask,
                        noise=noise,
                    )
                pred_chunk = pred_flat.view(bs, policy.config.chunk_size, policy.config.max_action_dim)
                pred_phys = _apply_unnorm(pred_chunk[:, :, :6].float(), self._act_stats, self._act_mode)
                if self.is_delta:
                    pred_phys = pred_phys.clone()
                    pred_phys[:, :, :5] = pred_phys[:, :, :5] + st_eff[s:e, None, :5]
                pred_phys = _ensure_min_horizon(pred_phys, 30)[:, :30, :6]
                preds_n.append(pred_phys.cpu())
            preds_k.append(torch.cat(preds_n, dim=0))
        return torch.stack(preds_k, dim=1)

    def _predict_batch_video_vam(
        self,
        imgs_in: torch.Tensor,
        states_in: torch.Tensor,
        task: str,
        k_samples: int,
        seed: int,
        batch_size: int,
        history_states_in: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_total = int(imgs_in.shape[0])
        ctx_all = self._try_vis_cache(imgs_in, task)
        if ctx_all is None:
            ctx_list: list[torch.Tensor] = []
            for s in range(0, n_total, batch_size):
                e = min(n_total, s + batch_size)
                b = imgs_in[s:e].to(device=self.device, dtype=torch.float32)
                if b.ndim == 4:
                    b = b.unsqueeze(2)  # [B, 3, 1, H, W]
                    if self.history_size > 1:
                        b = b.expand(-1, -1, self.history_size, -1, -1).contiguous()
                elif b.ndim == 5:
                    # [B, T, 3, H, W] -> [B, 3, T, H, W]
                    b = b.permute(0, 2, 1, 3, 4).contiguous()
                else:
                    raise ValueError(f"Expected 4D or 5D image tensor, got {tuple(b.shape)}")

                if b.shape[-2] != self._vam_img_h or b.shape[-1] != self._vam_img_w:
                    bn, bc, bt, bh, bw = b.shape
                    b = (
                        F.interpolate(
                            b.permute(0, 2, 1, 3, 4).reshape(bn * bt, bc, bh, bw),
                            size=(self._vam_img_h, self._vam_img_w),
                            mode="bilinear",
                            align_corners=False,
                        )
                        .reshape(bn, bt, bc, self._vam_img_h, self._vam_img_w)
                        .permute(0, 2, 1, 3, 4)
                        .contiguous()
                    )
                feat = self._extract_vam_context(b)
                ctx_list.append(feat.cpu())
            ctx_all = torch.cat(ctx_list, dim=0)
            self._store_vis_cache(imgs_in, task, ctx_all)

        st_eff = states_in[:, : self.eff_state_dim].to(device=self.device, dtype=torch.float32)
        hist_poses_all: torch.Tensor | None = None
        hist_rel_t: torch.Tensor | None = None
        if getattr(self, "_vam_use_history_poses", False):
            if history_states_in is not None:
                hist_poses_all = history_states_in[:, :, :6].to(device=self.device, dtype=torch.float32)
            else:
                hist_poses_all = st_eff[:, None, :6].expand(-1, self.history_size, -1).contiguous()
            if self.history_offsets is not None:
                offs = [float(o) / 30.0 for o in self.history_offsets]
            else:
                offs = [
                    float(-(self.history_size - 1 - k) * self.history_stride) / 30.0
                    for k in range(self.history_size)
                ]
            hist_rel_t = torch.tensor(offs, device=self.device, dtype=torch.float32)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        dec_bs = max(batch_size, 16)
        preds_k: list[torch.Tensor] = []
        for k in range(k_samples):
            preds_n: list[torch.Tensor] = []
            for s in range(0, n_total, dec_bs):
                e = min(n_total, s + dec_bs)
                st = st_eff[s:e]
                cx = ctx_all[s:e].to(
                    device=self.device, dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32
                )
                hp = hist_poses_all[s:e] if hist_poses_all is not None else None
                with amp_ctx:
                    pred = self._vam_decoder.sample_actions(
                        st,
                        cx,
                        seed=seed + k * 10007 + s,
                        use_cuda_graph=False,
                        history_poses=hp,
                        history_rel_times=hist_rel_t,
                    )
                pred = pred.float()
                if self.is_delta:
                    pred = pred.clone()
                    pred[:, :, :5] = pred[:, :, :5] + st[:, None, :5]
                pred = _ensure_min_horizon(pred, 30)[:, :30, :6]
                preds_n.append(pred.cpu())
            preds_k.append(torch.cat(preds_n, dim=0))
        return torch.stack(preds_k, dim=1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="List of `label=path` (or plain `path`) checkpoint specs to evaluate.",
    )
    p.add_argument("--num-trials", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=600, help="Max 30 Hz steps per trial (600 = 20 s).")
    p.add_argument(
        "--exec-horizon",
        type=int,
        default=10,
        help="Number of actions executed from each predicted chunk before replanning (10 = 0.33 s @ 30 Hz).",
    )
    p.add_argument(
        "--realism",
        type=str,
        default="training_nominal",
        choices=("clean", "training_nominal", "realistic_bench", "domain_rand"),
    )
    p.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument(
        "--save-videos-dir", type=Path, default=None, help="Optional dir to save sample MP4 rollouts."
    )
    p.add_argument("--num-videos", type=int, default=2, help="Number of trials per policy to save as MP4.")
    return p.parse_args(argv)


def _save_mp4(frames: list[np.ndarray], path: Path, fps: int = 30) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for fr in frames:
            vframe = av.VideoFrame.from_ndarray(fr, format="rgb24")
            for pkt in stream.encode(vframe):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def evaluate_policy_in_sim(
    label: str,
    ckpt_path: str,
    *,
    num_trials: int,
    seed_start: int,
    max_steps: int,
    exec_horizon: int,
    realism: str,
    randomize: bool,
    task: str,
    device: str,
    save_videos_dir: Path | None = None,
    num_videos: int = 2,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    wrapper = UniversalPolicyWrapper(ckpt_path, device=dev)
    eff_state_dim = wrapper.eff_state_dim
    is_delta = wrapper.is_delta
    policy_type = wrapper.policy_type

    env = SO101StackCubesEnv(
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=640,
        observation_height=480,
        max_episode_steps=max_steps,
        randomize=randomize,
        reward_mode="dense",
        task_instruction=task,
        realism=realism,
        record_all_telemetry=True,
    )

    trials: list[dict[str, Any]] = []
    infer_times_ms: list[float] = []

    try:
        for t_idx in range(num_trials):
            seed = seed_start + t_idx
            obs, info = env.reset(seed=seed)
            wrapper.reset()
            wrapper.observe(obs["pixels"]["front"], obs["agent_pos"])
            torch.manual_seed(1000 + seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed(1000 + seed)

            record_vid = save_videos_dir is not None and t_idx < num_videos
            vid_frames: list[np.ndarray] = []

            ever_grasped = False
            ever_lifted = False
            ever_stacked_now = False
            is_success = False
            min_dist_m = float(info.get("dist_to_cube", 1.0))
            max_lift_m = 0.0
            max_dense_reward = float(info.get("dense_reward", 0.0))
            first_grasp_step: int | None = None
            first_lift_step: int | None = None
            success_step: int | None = None

            action_queue: list[np.ndarray] = []
            step = 0
            chunk_idx = 0
            while step < max_steps:
                if not action_queue:
                    img_hwc = obs["pixels"]["front"]
                    st_full = np.asarray(obs["agent_pos"], dtype=np.float32)
                    t_inf = time.perf_counter()
                    chunk_phys = wrapper.predict_chunk(
                        img_hwc,
                        st_full,
                        task=task,
                        seed=1000 + seed * 1009 + chunk_idx,
                    )
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    infer_times_ms.append((time.perf_counter() - t_inf) * 1000.0)
                    chunk_idx += 1
                    k_take = min(exec_horizon, len(chunk_phys))
                    action_queue = [chunk_phys[i, :6].astype(np.float32) for i in range(k_take)]

                act = action_queue.pop(0)
                obs, _rew, terminated, truncated, info = env.step(act)
                step += 1
                wrapper.observe(obs["pixels"]["front"], obs["agent_pos"])

                if record_vid and (step % 2 == 0):
                    wrist = obs["pixels"]["front"]
                    overview = env.render_camera(
                        "overview_cam", width=640, height=480, apply_brightness=False
                    )
                    vid_frames.append(np.concatenate([wrist, overview], axis=1))

                dist = float(info.get("dist_to_cube", 1.0))
                top_z = max(
                    float(info["cube_top_pos"][2]),
                    float(info.get("cube_base_pos", info["cube_top_pos"])[2]),
                )
                lift_m = max(0.0, top_z - CUBE_REST_Z)
                min_dist_m = min(min_dist_m, dist)
                max_lift_m = max(max_lift_m, lift_m)
                max_dense_reward = max(max_dense_reward, float(info.get("dense_reward", 0.0)))

                if info.get("is_grasped", False):
                    if not ever_grasped:
                        first_grasp_step = step
                    ever_grasped = True
                if info.get("is_lifted", False):
                    if not ever_lifted:
                        first_lift_step = step
                    ever_lifted = True
                if info.get("is_stacked_now", False):
                    ever_stacked_now = True
                if info.get("is_success", False):
                    is_success = True
                    success_step = step
                    break
                if terminated or truncated:
                    break

            if record_vid and vid_frames and save_videos_dir is not None:
                tag = (
                    "SUCCESS"
                    if is_success
                    else ("LIFT" if ever_lifted else ("GRASP" if ever_grasped else "FAIL"))
                )
                _save_mp4(vid_frames, save_videos_dir / f"{label}_seed{seed:02d}_{tag}.mp4", fps=15)

            trials.append(
                {
                    "trial": t_idx,
                    "seed": seed,
                    "steps": step,
                    "ever_grasped": ever_grasped,
                    "ever_lifted": ever_lifted,
                    "ever_stacked_now": ever_stacked_now,
                    "is_success": is_success,
                    "first_grasp_step": first_grasp_step,
                    "first_lift_step": first_lift_step,
                    "success_step": success_step,
                    "min_dist_cm": round(min_dist_m * 100.0, 2),
                    "max_lift_cm": round(max_lift_m * 100.0, 2),
                    "max_dense_reward": round(max_dense_reward, 4),
                }
            )
            status = (
                "STACK!" if is_success else ("LIFT" if ever_lifted else ("GRASP" if ever_grasped else "miss"))
            )
            print(
                f"[{label}|{policy_type}] trial {t_idx + 1:2d}/{num_trials} (seed={seed:2d}) -> {status:6s} | "
                f"min_d={min_dist_m * 100:5.2f} cm | max_lift={max_lift_m * 100:5.2f} cm | "
                f"rew={max_dense_reward:.3f} | steps={step}",
                flush=True,
            )
    finally:
        env.close()

    n_grasp = sum(int(t["ever_grasped"]) for t in trials)
    n_lift = sum(int(t["ever_lifted"]) for t in trials)
    n_stack_any = sum(int(t["ever_stacked_now"]) for t in trials)
    n_success = sum(int(t["is_success"]) for t in trials)

    summary = {
        "label": label,
        "policy_type": policy_type,
        "checkpoint": ckpt_path,
        "eff_state_dim": eff_state_dim,
        "delta_actions": is_delta,
        "history_size": wrapper.history_size,
        "history_offsets": wrapper.history_offsets,
        "realism": realism,
        "randomize": randomize,
        "num_trials": num_trials,
        "exec_horizon": exec_horizon,
        "max_steps": max_steps,
        "grasp_count": n_grasp,
        "grasp_rate": round(n_grasp / max(1, num_trials), 4),
        "lift_count": n_lift,
        "lift_rate": round(n_lift / max(1, num_trials), 4),
        "stacked_any_count": n_stack_any,
        "stack_success_count": n_success,
        "stack_success_rate": round(n_success / max(1, num_trials), 4),
        "mean_min_dist_cm": round(float(np.mean([t["min_dist_cm"] for t in trials])), 2),
        "mean_max_lift_cm": round(float(np.mean([t["max_lift_cm"] for t in trials])), 2),
        "mean_max_dense_reward": round(float(np.mean([t["max_dense_reward"] for t in trials])), 4),
        "median_infer_ms": round(float(np.median(infer_times_ms)) if infer_times_ms else 0.0, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "trials": trials,
    }
    print(
        f"=== [{label}|{policy_type}] SUMMARY ({num_trials} trials, {realism}) === "
        f"Grasp: {n_grasp}/{num_trials} ({100 * summary['grasp_rate']:.1f}%) | "
        f"Lift: {n_lift}/{num_trials} ({100 * summary['lift_rate']:.1f}%) | "
        f"Stack: {n_success}/{num_trials} ({100 * summary['stack_success_rate']:.1f}%) | "
        f"min_d={summary['mean_min_dist_cm']:.2f} cm | max_lift={summary['mean_max_lift_cm']:.2f} cm | "
        f"rew={summary['mean_max_dense_reward']:.3f} | infer={summary['median_infer_ms']:.1f} ms | "
        f"elapsed={summary['elapsed_s']:.1f}s\n",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    results: list[dict[str, Any]] = []
    for spec in args.checkpoints:
        if "=" in spec:
            label, ckpt = spec.split("=", 1)
        else:
            ckpt = spec
            p = Path(ckpt)
            label = p.parent.name if p.name == "pretrained_model" else p.name
        res = evaluate_policy_in_sim(
            label=label,
            ckpt_path=ckpt,
            num_trials=args.num_trials,
            seed_start=args.seed_start,
            max_steps=args.max_steps,
            exec_horizon=args.exec_horizon,
            realism=args.realism,
            randomize=args.randomize,
            task=args.task,
            device=args.device,
            save_videos_dir=args.save_videos_dir,
            num_videos=args.num_videos,
        )
        results.append(res)

    print(
        "\n| Policy | Type | State / Mode | Grasp | Lift | Stack (Success) | Mean Min Dist | Mean Max Lift | Mean Rew |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        mode = f"{r['eff_state_dim']}-D {'delta' if r['delta_actions'] else 'abs'}"
        if r.get("history_size", 1) > 1:
            mode += f" h={r['history_size']}"
        print(
            f"| `{r['label']}` | `{r['policy_type']}` | {mode} | "
            f"{r['grasp_count']}/{r['num_trials']} ({100 * r['grasp_rate']:.0f}%) | "
            f"{r['lift_count']}/{r['num_trials']} ({100 * r['lift_rate']:.0f}%) | "
            f"**{r['stack_success_count']}/{r['num_trials']} ({100 * r['stack_success_rate']:.0f}%)** | "
            f"{r['mean_min_dist_cm']:.2f} cm | {r['mean_max_lift_cm']:.2f} cm | {r['mean_max_dense_reward']:.3f} |"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved full JSON report -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
