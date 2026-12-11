#!/usr/bin/env python3
"""Unified SmolExpert Action Policy Trainer for Video Action Models.

Trains SmolVLA's action expert head on intermediate spatiotemporal features from
any video diffusion/flow-matching backbone (Cosmos 2B, Cosmos 7B, Cosmos 14B,
LTX-2.5, FLUX.2, etc.).

Guarantees:
1. Protocol 1.0 / Scale-100 Split Enforcement: Prevents frame-level data leakage;
   enforces strictly disjoint episode splits (Protocol 1: 0-31 train, 32-39 val;
   Scale-100 Eval-Set 2: strictly 90-99).
2. Strict Cache Invariants: Required state, target_action, action_is_pad, features,
   cryptographic SHA-256 checks, finite tensor validation, and no zero fallbacks.
   Handles legacy state tensor shapes [6], [1, 6], [1, 1, 6] safely.
   Single-pass file integrity verification in constructor avoids repeated per-epoch hash overhead.
3. Train-only Normalization: Derives SmolVLA normalizer exclusively from train episodes;
   eval-only requires pre-existing checkpoint normalizer without recomputation.
4. Independent & Invariant Evaluation: Per-sample seeded noise via SHA256(dataset_id:sample_id:seed),
   deterministic flow t/epsilon, batch-size / order invariance, separate arm_rmse_deg
   and gripper_rmse metrics, and legacy mean first-5 alongside pooled first-5 RMSE.
5. Exact Gradient Accumulation: Optimizer update steps encompass full microbatch loops.
6. Feature Signature Consistency: Strict verification against mixed base vs LoRA caches.
7. Fail-Closed Model Loading: Real model loading fails closed without toy fallback unless --dry-run.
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
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torchvision.transforms import functional as tf_f

from lerobot.common.run_artifacts import (
    atomic_write_json,
    code_identity,
    default_run_dir,
    save_weights_artifact,
)
from lerobot.datasets.vam import CUBE_OUT_OF_BOX_CONTRACT
from lerobot.policies.common.dircos_minimax import (
    QuantileMinimaxTracker,
    compute_dircos_quantile_profile,
)
from lerobot.policies.vam.base.split_guard import (
    validate_manifests_for_protocol,
)
from lerobot.policies.vam.robustness import (
    STATE_FEATURE_GROUP_DIMS,
    PowerLawEMA,
    apply_calibration_and_dropout,
    build_muon_adamw_optimizer,
    compute_episode_frame_weights,
    sample_history_window_indices,
    slice_state_features,
)
from lerobot.policies.vam.smol_expert import (
    ACTION_DIM,
    ACTION_HORIZON,
    SMOLVLA_CHECKPOINT,
    SmolExpertActionDecoder,
    SmolVLANormalizer,
)
from lerobot.utils.rotation import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def stable_sample_seed(dataset_id: str, sample_id: str, base_seed: int, offset: int = 0) -> int:
    """Derive a stable 31-bit integer seed from dataset identity, sample_id, and base seed."""
    seed_str = f"{dataset_id}:{sample_id}:{base_seed}:{offset}"
    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True, slots=True)
class UnifiedCacheItem:
    """Standardized cached observation sample."""

    sample_id: str
    episode_index: int
    frame_index: int
    context: Tensor  # [S, C]
    state: Tensor  # [ACTION_DIM]
    action: Tensor  # [ACTION_HORIZON, ACTION_DIM]
    action_is_pad: Tensor  # [ACTION_HORIZON] boolean


class UnifiedFeatureCacheDataset:
    """Unified dataset loading cached features with strict schema and finiteness validation.

    Integrity checks (SHA-256 and file existence/finiteness) are executed once per unique
    file path during initialization, preventing catastrophic per-step hash overhead.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        context_transform: str = "auto",
        verify_hashes: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with open(self.manifest_path, encoding="utf-8") as f:
            self.payload = json.load(f)

        if "entries" not in self.payload or not isinstance(self.payload["entries"], list):
            raise ValueError(f"Manifest {self.manifest_path} must contain an 'entries' list")

        self.entries = self.payload["entries"]
        self.context_transform = context_transform
        self.root_dir = self.manifest_path.parent
        self.dataset_id = str(
            self.payload.get("dataset", {}).get("repo_id")
            or self.payload.get("provenance", {}).get("backbone")
            or self.manifest_path.parent.name
        )

        # Pre-verify file existence, duplicate paths, and SHA-256 hashes once in constructor
        seen_sample_ids: set[str] = set()
        seen_files: dict[str, str | None] = {}

        for idx, entry in enumerate(self.entries):
            file_key = entry.get("safetensors") or entry.get("artifact_file")
            if not file_key:
                raise ValueError(f"Entry {idx} missing 'safetensors' or 'artifact_file' key: {entry}")

            sample_id = str(entry.get("sample_id", f"sample_{idx}"))
            if sample_id in seen_sample_ids:
                raise ValueError(f"Duplicate sample_id detected in manifest: {sample_id}")
            seen_sample_ids.add(sample_id)

            expected_hash = entry.get("sha256") or entry.get("safetensors_sha256") or entry.get("hash")
            if file_key not in seen_files:
                tensor_path = self.root_dir / file_key
                if not tensor_path.is_file():
                    raise FileNotFoundError(f"Artifact file not found: {tensor_path}")
                if verify_hashes and expected_hash:
                    actual_hash = sha256_file(tensor_path)
                    if actual_hash != expected_hash:
                        raise ValueError(
                            f"SHA-256 mismatch for {tensor_path}: expected {expected_hash}, got {actual_hash}"
                        )
                seen_files[file_key] = expected_hash

        # Cache of parsed tensors per unique file_key to avoid re-reading and re-verifying
        self._verified_files: set[str] = set()

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> UnifiedCacheItem:
        entry = self.entries[idx]
        file_key = entry.get("safetensors") or entry.get("artifact_file")
        tensor_path = self.root_dir / file_key

        data = load_file(str(tensor_path))

        # 1. Resolve context / features (Strict requirement: no fallback)
        raw_context = data.get("context") if "context" in data else data.get("features")
        if raw_context is None:
            raise KeyError(f"Artifact {tensor_path} does not contain required 'context' or 'features' tensor")

        if raw_context.ndim == 3 and raw_context.shape[0] == 1:
            raw_context = raw_context.squeeze(0)

        # Apply spatial pooling if requested and applicable
        if self.context_transform == "pool2" and raw_context.shape[0] == 19200:
            from lerobot.policies.vam.context_transform import apply_context_transform

            raw_context = apply_context_transform(raw_context.unsqueeze(0), "pool2").squeeze(0)

        # 2. Resolve state (Strict requirement: no zero fallback, supports [6], [1, 6], [1, 1, 6])
        state = data.get("state")
        if state is None:
            raise KeyError(f"Artifact {tensor_path} does not contain required 'state' tensor")
        if state.ndim > 1:
            state = state.squeeze()
        state = state.float()

        # 3. Resolve target action (Strict requirement: no zero fallback)
        action = data.get("target_action") if "target_action" in data else data.get("action")
        if action is None:
            raise KeyError(
                f"Artifact {tensor_path} does not contain required 'target_action' or 'action' tensor"
            )
        if action.ndim == 3 and action.shape[0] == 1:
            action = action.squeeze(0)
        action = action.float()

        # 4. Resolve action_is_pad (Strict requirement: no zero fallback)
        action_is_pad = data.get("action_is_pad")
        if action_is_pad is None:
            raise KeyError(f"Artifact {tensor_path} does not contain required 'action_is_pad' tensor")
        if action_is_pad.ndim > 1:
            action_is_pad = action_is_pad.squeeze()
        action_is_pad = action_is_pad.to(dtype=torch.bool)

        # Validate tensor shapes and finiteness (checked once per file path)
        if file_key not in self._verified_files:
            if raw_context.ndim != 2 or raw_context.shape[0] == 0 or raw_context.shape[1] == 0:
                raise ValueError(
                    f"Context tensor in {tensor_path} must have shape [S, C] with S>0, C>0; got {raw_context.shape}"
                )
            if not torch.isfinite(raw_context).all().item():
                raise ValueError(f"Context tensor in {tensor_path} contains non-finite values (NaN / Inf)")

            if state.shape != (ACTION_DIM,):
                raise ValueError(
                    f"State tensor in {tensor_path} must have shape [{ACTION_DIM}], got {state.shape}"
                )
            if not torch.isfinite(state).all().item():
                raise ValueError(f"State tensor in {tensor_path} contains non-finite values (NaN / Inf)")

            if action.shape != (ACTION_HORIZON, ACTION_DIM):
                raise ValueError(
                    f"Action tensor in {tensor_path} must have shape [{ACTION_HORIZON}, {ACTION_DIM}], got {action.shape}"
                )
            if not torch.isfinite(action).all().item():
                raise ValueError(f"Action tensor in {tensor_path} contains non-finite values (NaN / Inf)")

            if action_is_pad.shape != (ACTION_HORIZON,):
                raise ValueError(
                    f"action_is_pad in {tensor_path} must have shape [{ACTION_HORIZON}], got {action_is_pad.shape}"
                )
            self._verified_files.add(file_key)

        sample_id = str(entry.get("sample_id", f"sample_{idx}"))
        episode_index = int(entry.get("episode_index", 0))
        frame_index = int(entry.get("frame_index", 0))

        return UnifiedCacheItem(
            sample_id=sample_id,
            episode_index=episode_index,
            frame_index=frame_index,
            context=raw_context,
            state=state,
            action=action,
            action_is_pad=action_is_pad,
        )


COSMOS3_CHECKPOINT_DIR = (
    Path(os.environ.get("VAM_CACHE_DIR", str(Path.home() / ".cache/video-vam"))) / "cosmos3-edge"
)
COSMOS3_CACHE_BUILDER = "scripts/video_vam/extract_cosmos3_edge_pure_vision.py"


# Snapshot used by every Scale-100 run so far. NOTE: this snapshot's metadata declares 100 episodes /
# 12,163 frames while 140 episodes / 15,998 rows are present (see docs/video_vam_status.md).
SCALE100_V2_REVISION = "5d0325cc1412f4774223a0beb528958108814962"


def is_cosmos3(backbone: str | None) -> bool:
    return backbone is not None and backbone.replace("-", "_").lower() in {
        "cosmos3",
        "cosmos3_edge",
        "cosmos3_nano",
        "cosmos3_super",
    }


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _require_sha256(value: Any, source: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Missing or invalid SHA-256: {source}")
    return value


def cosmos3_eval_identity(
    *,
    checkpoint_path: Path,
    lora_checkpoint: Path | None,
    lora_rank: int,
    lora_alpha: float,
    hidden_layer: int,
    prompt: str,
    backbone_name: str = "cosmos3-edge",
) -> dict[str, Any]:
    """Resolve current file identity without constructing a backbone or using a GPU."""
    from lerobot.policies.vam.cosmos3_features import checkpoint_digest

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    transformer_dir = checkpoint_path / "transformer"
    if not transformer_dir.is_dir():
        transformer_dir = checkpoint_path
    # The directory digest also includes JSON: metadata alone is not a backbone.
    for component, directory in (("transformer", transformer_dir), ("VAE", checkpoint_path / "vae")):
        if not any(
            path.is_file() and path.stat().st_size > 0
            for pattern in ("diffusion_pytorch_model*.safetensors", "diffusion_pytorch_model*.bin")
            for path in directory.glob(pattern)
        ):
            raise FileNotFoundError(f"Cosmos3 checkpoint lacks nonempty {component} weights: {directory}")

    b_key = backbone_name.replace("-", "_").lower()
    if b_key == "cosmos3_super":
        max_layers = 64
    elif b_key == "cosmos3_nano":
        max_layers = 36
    else:
        max_layers = 28
    if type(hidden_layer) is not int or not 1 <= hidden_layer <= max_layers or not isinstance(prompt, str):
        raise ValueError("Invalid Cosmos3 layer or prompt")
    lora_sha = None
    rank = None
    alpha = None
    if lora_checkpoint is not None:
        from lerobot.policies.vam.cosmos3_lora import (
            cosmos3_adapter_weights_file,
            read_cosmos3_adapter_hyperparameters,
        )

        lora_checkpoint = Path(lora_checkpoint).expanduser().resolve()
        lora_sha = sha256_file(cosmos3_adapter_weights_file(lora_checkpoint))
        # The loader gives adapter metadata precedence over CLI values. Do not
        # reproduce its silent fallback for malformed metadata in an identity check.
        try:
            recorded = read_cosmos3_adapter_hyperparameters(lora_checkpoint)
            rank, alpha = recorded if recorded is not None else (int(lora_rank), float(lora_alpha))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Invalid Cosmos3 LoRA rank/alpha metadata: {lora_checkpoint}") from exc
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"Invalid Cosmos3 LoRA rank/alpha: {lora_checkpoint}")
    if b_key == "cosmos3_super":
        canonical_bb, ctx_dim = "cosmos3-super", 5120
    elif b_key == "cosmos3_nano":
        canonical_bb, ctx_dim = "cosmos3-nano", 4096
    else:
        canonical_bb, ctx_dim = "cosmos3-edge", 2048
    return {
        "backbone": canonical_bb,
        # This producer's legacy field is a directory digest, NOT the single
        # transformer-file hash returned by Cosmos3FeatureExtractor.get_provenance().
        "transformer_sha256": checkpoint_digest(checkpoint_path),
        "lora_sha256": lora_sha,
        "lora_rank": rank,
        "lora_alpha": alpha,
        "hidden_layer": hidden_layer,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "fps": 10.0,
        "base_fps": 24.0,
        "context_tokens": 600,
        "context_dim": ctx_dim,
    }


def read_adapter_hyperparameters(path: Path) -> tuple[int, float] | None:
    """Return the (rank, alpha) an adapter was trained with, from safetensors metadata or sidecar."""

    from lerobot.policies.vam.cosmos3_lora import is_peft_adapter, read_cosmos3_adapter_hyperparameters
    from lerobot.policies.vam.cosmos_lora import read_lora_sidecar_hyperparameters

    if is_peft_adapter(path):
        return read_cosmos3_adapter_hyperparameters(path)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
    for rank_key, alpha_key in (("rank", "alpha"), ("lora_rank", "lora_alpha")):
        if rank_key in meta and alpha_key in meta:
            return int(meta[rank_key]), float(meta[alpha_key])
    return read_lora_sidecar_hyperparameters(path)


def resolve_backbone_lora_hyperparameters(args: argparse.Namespace) -> None:
    """Fill ``--backbone-lora-rank/alpha`` from the adapter and reject contradicting CLI values.

    Passing an alpha different from the one the adapter was trained with silently rescales the
    LoRA delta (this happened for the Cosmos 2B step-6000 adapter: trained alpha=16, loaded as 32).
    """
    if args.backbone_lora_weights is None:
        args.backbone_lora_rank = args.backbone_lora_rank or 16
        args.backbone_lora_alpha = args.backbone_lora_alpha or 32.0
        return
    from lerobot.policies.vam.cosmos3_lora import is_peft_adapter

    path = Path(args.backbone_lora_weights).expanduser()
    if not (path.is_file() or is_peft_adapter(path)):
        raise FileNotFoundError(f"--backbone-lora-weights not found (file or PEFT adapter dir): {path}")
    try:
        recorded = read_adapter_hyperparameters(path)
    except Exception as exc:  # noqa: BLE001 - unreadable header: fall back to explicit values
        if args.backbone_lora_rank is None or args.backbone_lora_alpha is None:
            raise ValueError(f"Cannot read rank/alpha from adapter {path}: {exc}") from exc
        return
    if recorded is None:
        if args.backbone_lora_rank is None or args.backbone_lora_alpha is None:
            raise ValueError(
                f"Adapter {path} has no rank/alpha metadata or sidecar; pass "
                "--backbone-lora-rank and --backbone-lora-alpha explicitly."
            )
        return
    rank, alpha = recorded
    if args.backbone_lora_rank is not None and args.backbone_lora_rank != rank:
        raise ValueError(f"--backbone-lora-rank {args.backbone_lora_rank} != adapter rank {rank} ({path})")
    if args.backbone_lora_alpha is not None and not math.isclose(args.backbone_lora_alpha, alpha):
        raise ValueError(
            f"--backbone-lora-alpha {args.backbone_lora_alpha} != adapter alpha {alpha} ({path})"
        )
    args.backbone_lora_rank, args.backbone_lora_alpha = rank, alpha


def _find_lora_record(provenance: dict[str, Any]) -> dict[str, Any] | None:
    """Locate the LoRA provenance record across the manifest layouts written by our cache builders."""
    for key in ("lora_weights", "lora"):
        value = provenance.get(key)
        if isinstance(value, dict):
            return value
    weights = provenance.get("weights")
    if isinstance(weights, dict) and isinstance(weights.get("lora"), dict):
        return weights["lora"]
    return None


def validate_online_eval_cache_identity(path: Path, args: argparse.Namespace, *, source: str) -> None:
    """Fail if an offline eval cache was not produced by the same feature extractor as online training.

    Applies to non-Cosmos3 online backbones (Cosmos3 has its own stricter preflight). Checks the
    fields that previously differed silently: LoRA file hash, LoRA alpha/rank, Cosmos 2B sigma and
    tapped layer, and augmentation.
    """
    payload = _read_json_object(path)
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{source} cache has no provenance; cannot verify online feature identity: {path}")
    problems: list[str] = []

    lora = _find_lora_record(provenance)
    lora_sha = lora.get("sha256") if lora else provenance.get("lora_sha256")
    if args.backbone_lora_weights is None:
        if lora_sha:
            problems.append("cache was built WITH a LoRA but online training uses none")
    else:
        from lerobot.policies.vam.cosmos3_lora import cosmos3_adapter_weights_file

        expected_sha = sha256_file(
            cosmos3_adapter_weights_file(Path(args.backbone_lora_weights).expanduser())
        )
        if lora_sha != expected_sha:
            problems.append(f"LoRA sha256 {lora_sha!r} != online adapter {expected_sha!r}")
        if lora is not None:
            if "alpha" in lora and not math.isclose(float(lora["alpha"]), float(args.backbone_lora_alpha)):
                problems.append(f"LoRA alpha {lora['alpha']} != online {args.backbone_lora_alpha}")
            if "rank" in lora and int(lora["rank"]) != int(args.backbone_lora_rank):
                problems.append(f"LoRA rank {lora['rank']} != online {args.backbone_lora_rank}")

    b_key = (args.online_backbone or "").replace("-", "_").lower()
    if "cosmos" in b_key:
        sigma = provenance.get("high_noise_sigma")
        if sigma is None or not math.isclose(float(sigma), float(args.high_noise_sigma)):
            problems.append(f"high_noise_sigma {sigma!r} != online {args.high_noise_sigma}")
        state_t = provenance.get("state_t")
        if state_t is not None and int(state_t) != 2:
            problems.append(f"state_t {state_t} != online 2")
        layer = provenance.get("hidden_layer")
        expected_layer = args.backbone_layer if args.backbone_layer is not None else 20
        if layer is not None and int(layer) != int(expected_layer):
            problems.append(f"hidden_layer {layer} != online {expected_layer}")
    for key in ("augment", "augmented"):
        if provenance.get(key):
            problems.append(f"evaluation cache is augmented ({key})")
    if problems:
        raise ValueError(
            f"{source} cache {path} does not match the online feature extractor:\n  - "
            + "\n  - ".join(problems)
            + "\nRebuild the cache with matching settings or omit it to validate with the online extractor."
        )


def _default_vam_cache_dir() -> Path:
    return Path(os.environ.get("VAM_CACHE_DIR", str(Path.home() / ".cache/video-vam")))


def _default_cosmos3_checkpoint(backbone: str | bool) -> Path:
    cache_dir = _default_vam_cache_dir()
    if isinstance(backbone, bool):
        return cache_dir / ("cosmos3-nano" if backbone else "cosmos3-edge")
    b_key = backbone.replace("-", "_").lower()
    if b_key == "cosmos3_super":
        return cache_dir / "cosmos3-super"
    if b_key == "cosmos3_nano":
        return cache_dir / "cosmos3-nano"
    return cache_dir / "cosmos3-edge"


def _cosmos3_identity_from_args(args: argparse.Namespace) -> dict[str, Any]:
    b_key = (args.online_backbone or "").replace("-", "_").lower()
    if b_key == "cosmos3_super":
        canonical, default_ckpt = "cosmos3-super", _default_cosmos3_checkpoint("cosmos3_super")
    elif b_key == "cosmos3_nano":
        canonical, default_ckpt = "cosmos3-nano", _default_cosmos3_checkpoint("cosmos3_nano")
    else:
        canonical, default_ckpt = "cosmos3-edge", COSMOS3_CHECKPOINT_DIR
    return cosmos3_eval_identity(
        checkpoint_path=args.backbone_checkpoint or default_ckpt,
        lora_checkpoint=args.backbone_lora_weights,
        lora_rank=args.backbone_lora_rank,
        lora_alpha=args.backbone_lora_alpha,
        hidden_layer=args.backbone_layer,
        prompt=args.backbone_prompt,
        backbone_name=canonical,
    )


def validate_cosmos3_cache_identity(
    payload: dict[str, Any], expected: dict[str, Any], *, source: str
) -> None:
    """Only the known, unaugmented pure-vision producer has supported cache semantics."""
    provenance = payload.get("provenance")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError(f"Unsupported Cosmos3 cache schema: {source}")
    if not isinstance(provenance, dict) or provenance.get("builder") != COSMOS3_CACHE_BUILDER:
        raise ValueError(f"Unknown Cosmos3 pure-vision cache producer: {source}")
    for key, value in expected.items():
        if key not in provenance:
            raise ValueError(f"Missing Cosmos3 cache identity field {key}: {source}")
        actual = provenance[key]
        valid_type = type(actual) is type(value) or (
            isinstance(value, float) and type(actual) in (int, float)
        )
        if not valid_type or actual != value:
            raise ValueError(
                f"Cosmos3 cache identity mismatch for {key}: {source}; expected {value!r}, got {actual!r}"
            )
    if (
        "lora_checkpoint" not in provenance
        or (expected["lora_sha256"] is None and provenance["lora_checkpoint"] is not None)
        or (
            expected["lora_sha256"] is not None
            and (not isinstance(provenance["lora_checkpoint"], str) or not provenance["lora_checkpoint"])
        )
    ):
        raise ValueError(f"Missing or inconsistent Cosmos3 lora_checkpoint identity: {source}")
    # Legacy schema 1 has no augmentation flag; its supported producer always
    # extracts the unaugmented five-frame window. Never infer this for other builders.
    for key in ("augment", "augmented"):
        if key in provenance and provenance[key] is not False:
            raise ValueError(f"Cosmos3 evaluation cache must be unaugmented ({key}): {source}")
    if provenance.get("preprocessing_version", "cosmos3_native_v2") != "cosmos3_native_v2":
        raise ValueError(f"Unknown Cosmos3 cache preprocessing: {source}")
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict) or runtime.get("dtype") != "bfloat16":
        raise ValueError(f"Missing or mismatched Cosmos3 cache dtype: {source}")


def load_cosmos3_eval_cache(
    path: Path, expected: dict[str, Any], *, context_transform: str, split: str
) -> UnifiedFeatureCacheDataset:
    payload = _read_json_object(path)
    validate_cosmos3_cache_identity(payload, expected, source=str(path))
    dataset_metadata = payload.get("dataset", {})
    if not isinstance(dataset_metadata, dict) or not all(
        isinstance(dataset_metadata.get(k), str) and dataset_metadata[k] for k in ("repo_id", "revision")
    ):
        raise ValueError(f"Missing Cosmos3 cache dataset identity: {path}")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Cosmos3 evaluation cache requires nonempty entries: {path}")
    episodes = range(32, 40) if split == "val" else range(90, 100)
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or type(entry.get("episode_index")) is not int
            or entry["episode_index"] not in episodes
        ):
            raise ValueError(f"Invalid {split} episode in Cosmos3 cache: {path}")
        if not isinstance(entry.get("sample_id"), str) or not entry["sample_id"]:
            raise ValueError(f"Missing Cosmos3 evaluation sample_id: {path}")
        _require_sha256(entry.get("safetensors_sha256"), str(path))
    dataset = UnifiedFeatureCacheDataset(path, context_transform=context_transform)
    if dataset.payload != payload:
        raise ValueError(f"Cosmos3 manifest changed during validation: {path}")
    expected_ctx_dim = int(expected.get("context_dim", 2048))
    for index in range(len(dataset)):
        context = dataset[index].context
        if tuple(context.shape) != (600, expected_ctx_dim) or context.dtype != torch.bfloat16:
            raise ValueError(f"Cosmos3 cache context must be bfloat16 [600, {expected_ctx_dim}]: {path}")
    return dataset


def preflight_cosmos3_eval_caches(
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, dict[str, UnifiedFeatureCacheDataset]]:
    paths = {"val": args.val_manifest, "eval2": args.eval2_manifest}
    if not is_cosmos3(args.online_backbone) or not any(path is not None for path in paths.values()):
        return None, {}
    for path in paths.values():
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(f"Supplied Cosmos3 evaluation manifest not found: {path}")
    identity = _cosmos3_identity_from_args(args)
    datasets = {
        split: load_cosmos3_eval_cache(
            Path(path), identity, context_transform=args.context_transform, split=split
        )
        for split, path in paths.items()
        if path is not None
    }
    return identity, datasets


def compute_training_normalizer(
    train_dataset: UnifiedFeatureCacheDataset,
    train_episodes: Sequence[int],
    output_dir: Path,
) -> SmolVLANormalizer:
    """Compute SmolVLA normalization statistics strictly from training episodes."""
    states: list[Tensor] = []
    actions: list[Tensor] = []
    paddings: list[Tensor] = []

    for idx in range(len(train_dataset)):
        item = train_dataset[idx]
        states.append(item.state)
        actions.append(item.action)
        paddings.append(item.action_is_pad)

    all_states = torch.stack(states, dim=0)
    all_actions = torch.stack(actions, dim=0)
    all_paddings = torch.stack(paddings, dim=0)

    # action_is_pad ensures padded actions are excluded from population mean/std
    normalizer = SmolVLANormalizer.from_training_tensors(
        state=all_states,
        action=all_actions,
        action_is_pad=all_paddings,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    norm_path = output_dir / "normalizer.safetensors"
    save_file(
        normalizer.state_dict(),
        str(norm_path),
        metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
    )

    meta_payload = {
        "artifact": "smolvla_mean_std_normalizer",
        "source_split": "train",
        "train_episodes": list(train_episodes),
        "anchor_count": len(train_dataset),
        "padded_actions_excluded": True,
        "state_mean": normalizer.state_mean.tolist(),
        "state_std": normalizer.state_std.tolist(),
        "action_mean": normalizer.action_mean.tolist(),
        "action_std": normalizer.action_std.tolist(),
    }
    (output_dir / "normalizer.json").write_text(json.dumps(meta_payload, indent=2) + "\n")
    return normalizer


def parse_history_offsets(
    spec: str | Sequence[int] | None,
    *,
    allow_future: bool = False,
) -> tuple[int, ...] | None:
    """Parse multi-scale history frame offsets (e.g. ``'-150,-75,-30,-10,0'``) into a validated tuple.

    Enforces strictly non-decreasing ordering and (unless ``allow_future=True``) strictly causal
    offsets ending at ``0``.
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        cleaned = spec.strip()
        if not cleaned:
            return None
        try:
            parsed = tuple(int(tok.strip()) for tok in cleaned.split(",") if tok.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid --history-offsets specification {spec!r}: {exc}") from exc
    else:
        parsed = tuple(int(x) for x in spec)
    if not parsed:
        return None
    for idx in range(1, len(parsed)):
        if parsed[idx] < parsed[idx - 1]:
            raise ValueError(f"history_offsets must be non-decreasing (past -> present), got {list(parsed)}")
    if not allow_future:
        if any(o > 0 for o in parsed):
            raise ValueError(f"Causal history_offsets cannot contain positive offsets: {list(parsed)}")
        if parsed[-1] != 0:
            raise ValueError(f"Causal history_offsets must end at 0 (current frame), got {list(parsed)}")
    return parsed


def clamp_history_window_indices(
    frame: int,
    ep_len: int,
    offsets: Sequence[int],
    *,
    jitter_frames: int = 0,
    static_prob: float = 0.0,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Resolve per-episode clamped frame indices ``clamp(frame + offset_k, 0, ep_len - 1)``."""
    if ep_len <= 0:
        raise ValueError(f"ep_len must be positive, got {ep_len}")
    curr = max(0, min(ep_len - 1, int(frame)))
    n_off = len(offsets)
    if n_off == 0:
        raise ValueError("offsets must be non-empty")
    if static_prob > 0.0 and n_off > 1:
        eff_prob = min(0.5, static_prob * 3.0) if curr < 15 else static_prob
        u = float(torch.rand(1, generator=generator).item())
        if u < eff_prob:
            return [curr] * n_off
    if jitter_frames > 0 and n_off > 1:
        raw: list[int] = []
        for off in offsets[:-1]:
            j = int(torch.randint(-jitter_frames, jitter_frames + 1, (1,), generator=generator).item())
            raw.append(max(0, min(curr, curr + int(off) + j)))
        raw.append(max(0, min(ep_len - 1, curr + int(offsets[-1]))))
        raw.sort()
        return raw
    return [max(0, min(ep_len - 1, curr + int(off))) for off in offsets]


def apply_history_calibration_and_dropout(
    states: Tensor,
    actions: Tensor | None,
    history_states: Tensor | None = None,
    *,
    delta_actions: bool = False,
    offset_aug_deg: float = 0.0,
    state_dropout_prob: float = 0.0,
    history_dropout_prob: float = 0.0,
    arm_dim: int = 5,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Apply delta conversion, shared-constant calibration offset, history dropout, and state dropout.

    Crucially, when ``offset_aug_deg > 0`` the SAME constant offset ``c`` per sample is added
    across ``states``, all ``T`` frames of ``history_states``, and (when non-delta) ``actions``.
    When ``history_dropout_prob > 0``, with probability ``p`` per sample, past poses
    ``history_states[:, :-1]`` are replaced with ``history_states[:, -1:]``.
    """
    out_states = states
    out_actions = actions
    out_hist = history_states

    if delta_actions and out_actions is not None:
        out_actions = out_actions.clone()
        out_actions[..., :arm_dim] = out_actions[..., :arm_dim] - out_states[:, None, :arm_dim]

    if offset_aug_deg > 0.0:
        b = out_states.shape[0]
        cal_off = (
            torch.rand((b, arm_dim), device=out_states.device, dtype=out_states.dtype, generator=generator)
            * 2.0
            - 1.0
        ) * float(offset_aug_deg)
        out_states = out_states.clone()
        out_states[:, :arm_dim] = out_states[:, :arm_dim] + cal_off
        if out_hist is not None:
            out_hist = out_hist.clone()
            out_hist[:, :, :arm_dim] = out_hist[:, :, :arm_dim] + cal_off[:, None, :].to(
                device=out_hist.device, dtype=out_hist.dtype
            )
        if out_actions is not None and not delta_actions:
            out_actions = out_actions.clone()
            out_actions[..., :arm_dim] = out_actions[..., :arm_dim] + cal_off[:, None, :]

    if history_dropout_prob > 0.0 and out_hist is not None and out_hist.shape[1] > 1:
        b = out_hist.shape[0]
        h_drop = torch.rand((b, 1, 1), device=out_hist.device, generator=generator) < float(
            history_dropout_prob
        )
        out_hist = out_hist.clone()
        curr_pose = out_hist[:, -1:, :].expand_as(out_hist[:, :-1, :])
        out_hist[:, :-1, :] = torch.where(h_drop, curr_pose, out_hist[:, :-1, :])

    if state_dropout_prob > 0.0:
        b = out_states.shape[0]
        drop_shape = (b,) + (1,) * (out_states.ndim - 1)
        drop = torch.rand(drop_shape, device=out_states.device, generator=generator) < float(
            state_dropout_prob
        )
        out_states = out_states.masked_fill(drop, 0.0)
        if out_hist is not None:
            out_hist = out_hist.masked_fill(drop.view(b, 1, 1).to(device=out_hist.device), 0.0)

    return out_states, out_actions, out_hist


def load_init_backbone_lora(
    transformer: nn.Module,
    path: str | Path,
    *,
    rank: int | None = None,
    alpha: float | None = None,
    use_dora: bool | None = None,
    require_nonzero: bool = True,
) -> dict[str, Any]:
    """Load pretrained Stage-1/Stage-2 Cosmos 3 LoRA weights into a trainable LoRA transformer.

    Gracefully handles layer-count truncation (e.g. loading 28-layer Stage-1 LoRA into a 20-layer
    Stage-2/Stage-3 backbone) and verifies that non-zero adapter weights were actually loaded.
    """
    from lerobot.policies.vam.cosmos3_lora import (
        cosmos3_adapter_weights_file,
        load_cosmos3_lora,
    )

    lora_path = Path(path).expanduser().resolve()
    weights_file = cosmos3_adapter_weights_file(lora_path)
    if not weights_file.is_file():
        raise FileNotFoundError(f"--init-backbone-lora weights file not found: {lora_path}")

    prev_grad = {
        name: param.requires_grad
        for name, param in transformer.named_parameters()
        if name.endswith(("lora_A", "lora_B", "dora_magnitude"))
    }
    load_cosmos3_lora(
        transformer,
        weights_file,
        rank=int(rank) if rank is not None else 16,
        alpha=float(alpha) if alpha is not None else 32.0,
        block_indices=range(len(transformer.layers)) if hasattr(transformer, "layers") else None,
        use_dora=use_dora,
    )

    loaded_count = 0
    max_abs_a = 0.0
    max_abs_b = 0.0
    total_sq_norm = 0.0
    for name, param in transformer.named_parameters():
        if not name.endswith(("lora_A", "lora_B", "dora_magnitude")):
            continue
        if name in prev_grad:
            param.requires_grad_(prev_grad[name])
        loaded_count += 1
        val_max = float(param.detach().float().abs().max().item())
        total_sq_norm += float(param.detach().float().square().sum().item())
        if name.endswith("lora_A"):
            max_abs_a = max(max_abs_a, val_max)
        elif name.endswith("lora_B"):
            max_abs_b = max(max_abs_b, val_max)

    if loaded_count == 0:
        raise ValueError(f"--init-backbone-lora loaded 0 LoRA parameters from {weights_file}")
    total_norm = math.sqrt(total_sq_norm)
    if require_nonzero and (total_norm <= 0.0 or max_abs_b <= 0.0):
        raise ValueError(
            f"--init-backbone-lora loaded zero/untrained LoRA weights from {weights_file} "
            f"(loaded_tensors={loaded_count}, max_abs_lora_A={max_abs_a:.3e}, max_abs_lora_B={max_abs_b:.3e})"
        )
    return {
        "path": str(weights_file),
        "loaded_tensors": loaded_count,
        "total_l2_norm": total_norm,
        "max_abs_lora_A": max_abs_a,
        "max_abs_lora_B": max_abs_b,
    }


def load_init_decoder_weights(decoder: nn.Module, path: str | Path) -> dict[str, list[str]]:
    """Load compatible non-head weights from Stage-2 ``stage2_decoder.safetensors`` with ``strict=False``."""
    ckpt_path = Path(path).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"--init-decoder-weights file not found: {ckpt_path}")

    raw_sd = load_file(str(ckpt_path), device="cpu")
    target_sd = decoder.state_dict()
    compatible: dict[str, Tensor] = {}
    skipped_head_or_unexpected: list[str] = []
    skipped_shape: list[str] = []

    for raw_k, tensor in raw_sd.items():
        clean_k = raw_k[6:] if raw_k.startswith("model.") else raw_k
        if clean_k.startswith(("state_pred_head.", "state_pred_pool.")) and clean_k not in target_sd:
            skipped_head_or_unexpected.append(clean_k)
            continue
        if clean_k not in target_sd:
            skipped_head_or_unexpected.append(clean_k)
            continue
        if tuple(tensor.shape) != tuple(target_sd[clean_k].shape):
            skipped_shape.append(f"{clean_k} ({tuple(tensor.shape)} != {tuple(target_sd[clean_k].shape)})")
            continue
        compatible[clean_k] = tensor.to(device=target_sd[clean_k].device, dtype=target_sd[clean_k].dtype)

    if not compatible:
        raise ValueError(f"--init-decoder-weights matched 0 compatible tensors in {ckpt_path}")

    incompat = decoder.load_state_dict(compatible, strict=False)
    matched = sorted(compatible.keys())
    missing = sorted(incompat.missing_keys)
    print(
        f"[init-decoder] Loaded {len(matched)} compatible tensors from {ckpt_path} "
        f"(missing={len(missing)}, skipped_head_or_unexpected={len(skipped_head_or_unexpected)}, "
        f"skipped_shape={len(skipped_shape)})",
        flush=True,
    )
    if skipped_head_or_unexpected:
        print(f"  skipped (head/unexpected): {skipped_head_or_unexpected[:10]}", flush=True)
    if skipped_shape:
        print(f"  skipped (shape mismatch): {skipped_shape[:10]}", flush=True)
    return {
        "matched": matched,
        "missing": missing,
        "skipped_head_or_unexpected": sorted(skipped_head_or_unexpected),
        "skipped_shape": sorted(skipped_shape),
    }


class OnlineVideoItem:
    """Individual sample item streamed from an online video dataset."""

    __slots__ = (
        "rgb",
        "state",
        "action",
        "action_is_pad",
        "sample_id",
        "episode_index",
        "frame_index",
        "context",
        "sample_weight",
        "history_states",
    )

    def __init__(
        self,
        rgb: Tensor,
        state: Tensor,
        action: Tensor,
        action_is_pad: Tensor,
        sample_id: str,
        episode_index: int,
        frame_index: int,
        sample_weight: float = 1.0,
        history_states: Tensor | None = None,
    ) -> None:
        self.rgb = rgb
        self.state = state
        self.action = action
        self.action_is_pad = action_is_pad
        self.sample_id = sample_id
        self.episode_index = episode_index
        self.frame_index = frame_index
        self.context: Tensor | None = None
        self.sample_weight = float(sample_weight)
        self.history_states = history_states


def joints_to_cartesian(joints: torch.Tensor, kin: Any) -> torch.Tensor:
    """Convert joint positions [B, T, 6] or [B, 6] to Cartesian end-effector targets [x, y, z, wx, wy, wz, grip]."""
    orig_ndim = joints.ndim
    if orig_ndim == 2:
        joints = joints.unsqueeze(1)
    b_size, t_size, _ = joints.shape
    q_np = joints.detach().cpu().numpy()
    out = np.zeros((b_size, t_size, 7), dtype=np.float32)
    for b in range(b_size):
        for t in range(t_size):
            pose = kin.forward_kinematics(q_np[b, t])
            xyz = pose[:3, 3]
            tw = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
            grip = q_np[b, t, 5]
            out[b, t] = [xyz[0], xyz[1], xyz[2], tw[0], tw[1], tw[2], grip]
    res = torch.from_numpy(out).to(device=joints.device, dtype=torch.float32)
    return res.squeeze(1) if orig_ndim == 2 else res


def cartesian_to_joints_ik(
    q_current: torch.Tensor,
    cart_chunk: torch.Tensor,
    kin: Any,
    num_iters: int = 5,
    orientation_weight: float = 0.01,
) -> torch.Tensor:
    """Convert Cartesian predictions [B, 30, 7] back to joint angles [B, 30, 6] via iterative differential IK."""
    b_size, t_size, _ = cart_chunk.shape
    q_curr_np = q_current.detach().cpu().numpy()
    cart_np = cart_chunk.detach().cpu().numpy()
    out_joints = np.zeros((b_size, t_size, 6), dtype=np.float32)

    # Enforce physical servo limits (+/- 110 deg) so the QP never jumps to unphysical backward branches.
    # Resolve q-vector indices by joint name instead of assuming placo's floating-base offset.
    model = kin.robot.model
    for joint_name in (name for name in kin.joint_names if name != "gripper"):
        q_idx = model.joints[model.getJointId(joint_name)].idx_q
        model.lowerPositionLimit[q_idx] = -np.deg2rad(110.0)
        model.upperPositionLimit[q_idx] = np.deg2rad(110.0)
    kin.solver.enable_joint_limits(True)

    for b in range(b_size):
        q_step = q_curr_np[b].copy()
        for t in range(t_size):
            xyz = cart_np[b, t, :3]
            tw = cart_np[b, t, 3:6]
            grip = cart_np[b, t, 6]

            target_pose = np.eye(4)
            target_pose[:3, :3] = Rotation.from_rotvec(tw).as_matrix()
            target_pose[:3, 3] = xyz

            for _ in range(num_iters):
                q_step = kin.inverse_kinematics(
                    q_step, target_pose, position_weight=1.0, orientation_weight=orientation_weight
                )
            q_step[5] = grip
            out_joints[b, t] = q_step
    return torch.from_numpy(out_joints).to(device=cart_chunk.device, dtype=torch.float32)


class OnlineVideoDataset(torch.utils.data.Dataset[OnlineVideoItem]):
    """Online video dataset streaming consecutive temporal windows directly from LeRobotDataset."""

    def __init__(
        self,
        repo_id: str,
        *,
        root: Path | str | None = None,
        episodes: Sequence[int],
        stride: int = 1,
        contract: Any = CUBE_OUT_OF_BOX_CONTRACT,
        ram_headroom_gb: int = 26,
        history_size: int = 5,
        history_stride: int = 1,
        history_min_stride: int = 0,
        history_max_stride: int = 0,
        history_jitter_frames: int = 0,
        static_history_prob: float = 0.0,
        history_offsets: Sequence[int] | None = None,
        history_dropout_prob: float = 0.0,
        critical_weight: float = 1.0,
        idle_weight: float = 1.0,
        state_feature_groups: str = "pos",
        skip_video_preload: bool = False,
    ) -> None:
        self.repo_id = repo_id
        self.root = Path(root).expanduser().resolve() if root is not None else None
        self.episodes = tuple(sorted(episodes))
        self.stride = stride
        self.contract = contract
        self.ram_headroom_gb = ram_headroom_gb
        self.history_offsets: tuple[int, ...] | None = parse_history_offsets(history_offsets)
        self.history_size = (
            len(self.history_offsets) if self.history_offsets is not None else int(history_size)
        )
        self.history_stride = max(1, int(history_stride))
        self.history_min_stride = max(0, int(history_min_stride))
        self.history_max_stride = max(0, int(history_max_stride))
        self.history_jitter_frames = max(0, int(history_jitter_frames))
        self.static_history_prob = float(static_history_prob)
        self.history_dropout_prob = float(history_dropout_prob)
        self.critical_weight = float(critical_weight)
        self.idle_weight = float(idle_weight)
        self.state_feature_groups = str(state_feature_groups)
        self.manifest_path = Path(f"online://{repo_id}?stride={stride}&episodes={len(episodes)}")
        revision = getattr(contract, "revision", None) if contract.repo_id == repo_id else None
        self.payload: dict[str, Any] = {
            "source": "online_video_dataset",
            "repo_id": repo_id,
            "revision": revision,
            "stride": stride,
            "episodes": list(self.episodes),
        }
        if self.history_offsets is not None:
            self.payload["history_offsets"] = list(self.history_offsets)

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds_delta_timestamps = dict(self.contract.delta_timestamps())
        if self.history_offsets is not None:
            cam_offsets = list(self.history_offsets)
        else:
            cam_offsets = [
                -(self.history_size - 1 - k) * self.history_stride for k in range(self.history_size)
            ]
        if (
            self.history_offsets is not None or self.history_size != 5 or self.history_stride != 1
        ) and self.contract.camera_key in ds_delta_timestamps:
            step_s = 1.0 / float(self.contract.fps)
            ds_delta_timestamps[self.contract.camera_key] = [
                round(offset * step_s, 6) for offset in cam_offsets
            ]

        self.lerobot_ds = LeRobotDataset(
            self.repo_id,
            root=str(self.root) if self.root is not None else None,
            revision=None if self.root is not None else revision,
            delta_timestamps=ds_delta_timestamps,
            episodes=list(self.episodes),
            return_uint8=True,
            download_videos=False,
        )

        self.ep_starts: dict[int, int] = {}
        cum = 0
        for ep in self.episodes:
            self.ep_starts[ep] = cum
            cum += int(self.lerobot_ds.meta.episodes[ep]["length"])

        self.index_map: list[tuple[int, int, int]] = []
        min_start_frame = self.history_size - 1
        for ep in self.episodes:
            ep_len = int(self.lerobot_ds.meta.episodes[ep]["length"])
            for f in range(min_start_frame, ep_len, self.stride):
                local_idx = self.ep_starts[ep] + f
                self.index_map.append((ep, f, local_idx))

        self._ram_preloaded = False
        self._tabular_preloaded = False
        self._ram_ep_frames: dict[int, Tensor] = {}
        self._ram_ep_frame_pos: dict[int, dict[int, int]] = {}
        self._ram_ep_states: dict[int, Tensor] = {}
        self._ram_states: list[Tensor] = []
        self._ram_actions: list[Tensor] = []
        self._ram_paddings: list[Tensor] = []
        self._ram_sample_weights: list[float] = []
        self._ep_video_info: dict[int, tuple[Path, float, list[float]]] = {}
        self._cam_delta_indices: list[int] = (
            list(self.history_offsets)
            if self.history_offsets is not None
            else [-(self.history_size - 1 - k) * self.history_stride for k in range(self.history_size)]
        )
        self._tolerance_s: float = 1e-4
        self._video_backend: str | None = None
        self._skip_video_preload: bool = bool(skip_video_preload)
        self._maybe_preload_to_ram()

    @staticmethod
    def _get_available_ram_bytes() -> int:
        avail_bytes = 0
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    avail_bytes = int(line.split()[1]) * 1024
                    break
        elif (
            hasattr(os, "sysconf")
            and "SC_PAGE_SIZE" in os.sysconf_names
            and "SC_AVPHYS_PAGES" in os.sysconf_names
        ):
            avail_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_AVPHYS_PAGES"))

        for cg_lim_p, cg_stat_p, cg_cur_p in (
            (
                Path("/sys/fs/cgroup/memory.max"),
                Path("/sys/fs/cgroup/memory.stat"),
                Path("/sys/fs/cgroup/memory.current"),
            ),
            (
                Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                Path("/sys/fs/cgroup/memory/memory.stat"),
                Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            ),
        ):
            if cg_lim_p.is_file():
                raw = cg_lim_p.read_text().strip()
                if raw.isdigit():
                    cg_lim = int(raw)
                    if 0 < cg_lim < (1 << 50):
                        used_rss = 0
                        if cg_stat_p.is_file():
                            for sline in cg_stat_p.read_text().splitlines():
                                if sline.startswith("total_rss ") or sline.startswith("anon "):
                                    used_rss = max(used_rss, int(sline.split()[1]))
                        if used_rss == 0 and cg_cur_p.is_file():
                            cur_raw = cg_cur_p.read_text().strip()
                            if cur_raw.isdigit():
                                used_rss = int(cur_raw)
                        cg_avail = max(0, cg_lim - used_rss)
                        avail_bytes = min(avail_bytes, cg_avail) if avail_bytes > 0 else cg_avail
        return avail_bytes

    def _maybe_preload_to_ram(self) -> None:
        from collections import defaultdict

        from lerobot.datasets.utils import shift_timestamps
        from lerobot.datasets.video_utils import decode_video_frames

        t0 = time.perf_counter()
        reader = self.lerobot_ds._ensure_reader()
        self._tolerance_s = reader._tolerance_s
        self._video_backend = reader._video_backend
        hf_ds = reader.hf_dataset if reader.hf_dataset is not None else reader.load_and_activate()
        vid_key = self.contract.camera_key
        if self.history_offsets is not None:
            self._cam_delta_indices = list(self.history_offsets)
        elif reader.delta_indices is not None and vid_key in reader.delta_indices:
            self._cam_delta_indices = list(reader.delta_indices[vid_key])[-self.history_size :]

        rel_indices = [local_idx for _, _, local_idx in self.index_map]
        base = hf_ds[rel_indices]
        ep_idxs = [int(base["episode_index"][i]) for i in range(len(rel_indices))]
        abs_idxs = [int(base["index"][i]) for i in range(len(rel_indices))]
        query_indices_per_item = []
        paddings_per_item = []
        for abs_i, ep_i in zip(abs_idxs, ep_idxs, strict=True):
            q_idx, pad = reader._get_query_indices(abs_i, ep_i)
            query_indices_per_item.append(q_idx)
            paddings_per_item.append(pad)
        tabular_list = reader._query_hf_dataset(query_indices_per_item)
        raw_states_by_ep: dict[int, list[tuple[int, Tensor, Tensor]]] = defaultdict(list)
        for item_pos, (tab, pad) in enumerate(zip(tabular_list, paddings_per_item, strict=True)):
            raw_st = tab[self.contract.state_key].squeeze(0).contiguous()
            act = tab[self.contract.action_key].contiguous()
            self._ram_states.append(slice_state_features(raw_st, self.state_feature_groups))
            self._ram_actions.append(act)
            self._ram_paddings.append(pad[f"{self.contract.action_key}_is_pad"].contiguous())
            ep_k, _, _ = self.index_map[item_pos]
            raw_states_by_ep[ep_k].append((item_pos, raw_st, act))

        self._ram_sample_weights = [1.0] * len(self._ram_states)
        if self.critical_weight != 1.0 or self.idle_weight != 1.0:
            ds_fps = int(round(float(getattr(self.contract, "fps", 30))))
            for ep_items in raw_states_by_ep.values():
                ep_st_t = torch.stack([x[1] for x in ep_items], dim=0)
                ep_act_t = torch.stack([x[2] for x in ep_items], dim=0)
                w_ep = compute_episode_frame_weights(
                    ep_st_t,
                    ep_act_t,
                    critical_weight=self.critical_weight,
                    idle_weight=self.idle_weight,
                    fps=max(1, ds_fps // max(1, self.stride)),
                )
                for (item_pos, _, _), w_val in zip(ep_items, w_ep.tolist(), strict=True):
                    self._ram_sample_weights[item_pos] = float(w_val)

        ts_col_all = reader._column_view("timestamp")[list(range(len(hf_ds)))]["timestamp"]
        state_col_all = reader._column_view(self.contract.state_key)[list(range(len(hf_ds)))][
            self.contract.state_key
        ]
        for ep in self.episodes:
            ep_meta = reader._meta.episodes[ep]
            ep_len = int(ep_meta["length"])
            start_rel = self.ep_starts[ep]
            query_ts = [float(t) for t in ts_col_all[start_rel : start_rel + ep_len]]
            ep_st_raw = state_col_all[start_rel : start_rel + ep_len]
            if isinstance(ep_st_raw, Tensor):
                ep_st_t = ep_st_raw.to(dtype=torch.float32)
            else:
                ep_st_t = torch.stack(
                    [
                        s.to(dtype=torch.float32)
                        if isinstance(s, Tensor)
                        else torch.as_tensor(s, dtype=torch.float32)
                        for s in ep_st_raw
                    ],
                    dim=0,
                )
            self._ram_ep_states[ep] = ep_st_t[:, :ACTION_DIM].contiguous()
            from_ts = float(ep_meta[f"videos/{vid_key}/from_timestamp"])
            video_path = reader.root / reader._meta.get_video_file_path(ep, vid_key)
            self._ep_video_info[ep] = (video_path, from_ts, query_ts)
        self._tabular_preloaded = True
        if self._skip_video_preload:
            print(
                f"[OnlineVideoDataset] Tabular preloaded ({len(self._ram_states)} items) in {time.perf_counter() - t0:.1f}s; skipping raw RGB preload for streaming VAE latent precache.",
                flush=True,
            )
            return

        sparse_windows = self.stride > len(self._cam_delta_indices)
        ep_needed_frames: dict[int, list[int]] = {}
        if sparse_windows:
            for ep in self.episodes:
                ep_len = int(reader._meta.episodes[ep]["length"])
                ep_needed_frames[ep] = sorted(
                    {
                        max(0, min(ep_len - 1, f + d))
                        for f in range(self.history_size - 1, ep_len, self.stride)
                        for d in self._cam_delta_indices
                    }
                )
            total_frames = sum(len(v) for v in ep_needed_frames.values())
        else:
            total_frames = sum(int(self.lerobot_ds.meta.episodes[ep]["length"]) for ep in self.episodes)
        cam_h, cam_w, cam_c = getattr(self.contract, "camera_shape", (480, 640, 3))
        frame_bytes = cam_h * cam_w * cam_c
        required_bytes = total_frames * frame_bytes
        avail_ram_bytes = self._get_available_ram_bytes()
        ram_headroom_bytes = self.ram_headroom_gb * (1024**3)
        usable_ram_bytes = max(0, avail_ram_bytes - ram_headroom_bytes)

        usable_vram_bytes = 0
        req_gb = required_bytes / (1024**3)
        avail_gb = avail_ram_bytes / (1024**3)
        usable_total_gb = (usable_ram_bytes + usable_vram_bytes) / (1024**3)
        print(
            f"[OnlineVideoDataset] Memory check for {len(self.episodes)} episodes ({total_frames} frames): "
            f"requires {req_gb:.2f} GB, free RAM {avail_gb:.2f} GB, usable RAM+VRAM budget {usable_total_gb:.2f} GB.",
            flush=True,
        )
        if usable_ram_bytes + usable_vram_bytes < frame_bytes * min(500, max(1, total_frames)):
            print("[OnlineVideoDataset] Insufficient RAM headroom; streaming videos from disk.", flush=True)
            return

        selected_eps: dict[int, str] = {}
        rem_ram = usable_ram_bytes
        rem_vram = usable_vram_bytes
        preload_frames_count = 0
        for ep in self.episodes:
            ep_frame_cnt = (
                len(ep_needed_frames[ep]) if sparse_windows else int(reader._meta.episodes[ep]["length"])
            )
            ep_b = ep_frame_cnt * frame_bytes
            if ep_b <= rem_ram:
                selected_eps[ep] = "cpu"
                rem_ram -= ep_b
                preload_frames_count += ep_frame_cnt
            elif ep_b <= rem_vram:
                selected_eps[ep] = "cuda"
                rem_vram -= ep_b
                preload_frames_count += ep_frame_cnt

        if not selected_eps:
            return

        file_groups: dict[Path, list[tuple[int, int, list[float]]]] = defaultdict(list)
        for ep in selected_eps:
            video_path, from_ts, query_ts = self._ep_video_info[ep]
            if sparse_windows:
                needed = ep_needed_frames[ep]
                self._ram_ep_frame_pos[ep] = {orig_f: pos for pos, orig_f in enumerate(needed)}
                ep_ts_sel = [query_ts[w] for w in needed]
            else:
                ep_ts_sel = query_ts
            shifted_ts = shift_timestamps(ep_ts_sel, from_ts)
            file_groups[video_path].append((ep, len(ep_ts_sel), shifted_ts))

        chunk_ep_count = 6
        for v_path, ep_entries in file_groups.items():
            ep_entries_sorted = sorted(ep_entries, key=lambda x: x[2][0] if x[2] else 0.0)
            for start_i in range(0, len(ep_entries_sorted), chunk_ep_count):
                sub_entries = ep_entries_sorted[start_i : start_i + chunk_ep_count]
                combined_ts: list[float] = []
                for _, _, s_ts in sub_entries:
                    combined_ts.extend(s_ts)
                all_frames = decode_video_frames(
                    v_path,
                    combined_ts,
                    reader._tolerance_s,
                    reader._video_backend,
                    return_uint8=True,
                ).squeeze(0)
                offset = 0
                for ep_id, ep_len, _ in sub_entries:
                    target_dev = selected_eps[ep_id]
                    ep_slice = all_frames[offset : offset + ep_len]
                    self._ram_ep_frames[ep_id] = (
                        ep_slice.to(device="cuda", non_blocking=True)
                        if target_dev == "cuda"
                        else ep_slice.clone()
                    )
                    offset += ep_len
                del all_frames

        self._ram_preloaded = len(self._ram_ep_frames) == len(self.episodes)
        elapsed = time.perf_counter() - t0
        cpu_eps = sum(1 for d in selected_eps.values() if d == "cpu")
        gpu_eps = sum(1 for d in selected_eps.values() if d == "cuda")
        print(
            f"[OnlineVideoDataset] Preloaded {len(selected_eps)}/{len(self.episodes)} episodes "
            f"(CPU: {cpu_eps}, VRAM: {gpu_eps}, {preload_frames_count} frames) in {elapsed:.1f}s.",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> OnlineVideoItem:
        ep, frame, local_idx = self.index_map[idx]
        sample_id = f"episode-{ep:04d}-frame-{frame:06d}"
        if ep in self._ram_ep_frames and self._tabular_preloaded:
            ep_frames = self._ram_ep_frames[ep]
            frame_pos = self._ram_ep_frame_pos.get(ep)
            if frame_pos is not None:
                ep_len = len(self._ep_video_info[ep][2])
                raw_win = clamp_history_window_indices(frame, ep_len, self._cam_delta_indices)
                win = [frame_pos[w] for w in raw_win]
            else:
                ep_len = ep_frames.shape[0]
                if self.history_offsets is not None:
                    raw_win = clamp_history_window_indices(
                        frame,
                        ep_len,
                        self.history_offsets,
                        jitter_frames=self.history_jitter_frames,
                        static_prob=self.static_history_prob,
                    )
                else:
                    raw_win = sample_history_window_indices(
                        frame=frame,
                        ep_len=ep_len,
                        history_size=self.history_size,
                        base_stride=self.history_stride,
                        min_stride=self.history_min_stride,
                        max_stride=self.history_max_stride,
                        jitter_frames=self.history_jitter_frames,
                        static_prob=self.static_history_prob,
                    )
                win = raw_win
            camera = ep_frames[win]
            hist_states = self._ram_ep_states[ep][raw_win] if ep in self._ram_ep_states else None
            w_sample = self._ram_sample_weights[idx] if self._ram_sample_weights else 1.0
            return OnlineVideoItem(
                rgb=camera,
                state=self._ram_states[idx],
                action=self._ram_actions[idx],
                action_is_pad=self._ram_paddings[idx],
                sample_id=sample_id,
                episode_index=ep,
                frame_index=frame,
                sample_weight=w_sample,
                history_states=hist_states,
            )

        if self._tabular_preloaded and ep in self._ep_video_info:
            from lerobot.datasets.utils import shift_timestamps
            from lerobot.datasets.video_utils import decode_video_frames

            video_path, from_ts, ep_ts = self._ep_video_info[ep]
            ep_len = len(ep_ts)
            if self.history_offsets is not None:
                win = clamp_history_window_indices(
                    frame,
                    ep_len,
                    self.history_offsets,
                    jitter_frames=self.history_jitter_frames,
                    static_prob=self.static_history_prob,
                )
            else:
                win = sample_history_window_indices(
                    frame=frame,
                    ep_len=ep_len,
                    history_size=self.history_size,
                    base_stride=self.history_stride,
                    min_stride=self.history_min_stride,
                    max_stride=self.history_max_stride,
                    jitter_frames=self.history_jitter_frames,
                    static_prob=self.static_history_prob,
                )
            win_ts = shift_timestamps([ep_ts[w] for w in win], from_ts)
            camera = decode_video_frames(
                video_path,
                win_ts,
                self._tolerance_s,
                self._video_backend,
                return_uint8=True,
            ).squeeze(0)
            hist_states = self._ram_ep_states[ep][win] if ep in self._ram_ep_states else None
            w_sample = self._ram_sample_weights[idx] if self._ram_sample_weights else 1.0
            return OnlineVideoItem(
                rgb=camera,
                state=self._ram_states[idx],
                action=self._ram_actions[idx],
                action_is_pad=self._ram_paddings[idx],
                sample_id=sample_id,
                episode_index=ep,
                frame_index=frame,
                sample_weight=w_sample,
                history_states=hist_states,
            )

        sample = self.lerobot_ds[local_idx]
        camera = sample[self.contract.camera_key]
        state = slice_state_features(
            sample[self.contract.state_key].squeeze(0).contiguous(), self.state_feature_groups
        )
        action = sample[self.contract.action_key].contiguous()
        action_is_pad = sample[f"{self.contract.action_key}_is_pad"].contiguous()

        return OnlineVideoItem(
            rgb=camera,
            state=state,
            action=action,
            action_is_pad=action_is_pad,
            sample_id=sample_id,
            episode_index=ep,
            frame_index=frame,
            sample_weight=1.0,
        )


def augment_temporal_window_gpu(
    batch_frames: Tensor,
    *,
    spatial_crop: bool = False,
    p_blur: float = 0.3,
) -> Tensor:
    """Apply visually coherent data augmentation identically across all T=5 frames.

    Args:
        batch_frames: Tensor [B, T, C, H, W] in uint8 [0, 255] or float [0, 1] on CUDA.

    Returns:
        Augmented tensor [B, 3, T, H, W] in float32 in [0, 1] on CUDA.
    """
    out: list[Tensor] = []
    b_size, t_size, c_size, h_size, w_size = batch_frames.shape
    for i in range(b_size):
        x = batch_frames[i]
        x_float = x.float() / 255.0 if x.dtype == torch.uint8 else x.clone()

        # 1. Photometric Jitter (applied to all T frames identically)
        b = 1.0 + random.uniform(-0.15, 0.15)
        c = 1.0 + random.uniform(-0.15, 0.15)
        s = 1.0 + random.uniform(-0.15, 0.15)
        h = random.uniform(-0.05, 0.05)

        x_jitter = tf_f.adjust_brightness(x_float, b)
        x_jitter = tf_f.adjust_contrast(x_jitter, c)
        x_jitter = tf_f.adjust_saturation(x_jitter, s)
        x_jitter = tf_f.adjust_hue(x_jitter, h)

        # 2. Spatial Translation / Crop of 4-6% (applied only if requested)
        if spatial_crop:
            crop_frac = random.uniform(0.94, 0.96)
            crop_h = int(h_size * crop_frac)
            crop_w = int(w_size * crop_frac)
            top = random.randint(0, h_size - crop_h)
            left = random.randint(0, w_size - crop_w)
            x_crop = tf_f.resized_crop(
                x_jitter, top, left, crop_h, crop_w, size=[h_size, w_size], antialias=True
            )
        else:
            x_crop = x_jitter

        # 3. Sensor Noise / Blur: low-probability mild Gaussian blur sigma in [0.1, 0.8]
        if random.random() < p_blur:
            sigma = random.uniform(0.1, 0.8)
            x_crop = tf_f.gaussian_blur(x_crop, kernel_size=[3, 3], sigma=[sigma, sigma])

        x_clamped = torch.clamp(x_crop, 0.0, 1.0)
        # Permute from [T, C, H, W] to [C, T, H, W] for VAM extractors
        out.append(x_clamped.permute(1, 0, 2, 3))

    return torch.stack(out, dim=0)


_TARGET_IMAGE_HW: tuple[int, int] | None = None


def _resize_bcthw_if_needed(x: Tensor) -> Tensor:
    """Bilinearly resize [B, C, T, H, W] on GPU when --image-height/--image-width differs from native."""
    if _TARGET_IMAGE_HW is None:
        return x
    tgt_h, tgt_w = _TARGET_IMAGE_HW
    if x.shape[-2] == tgt_h and x.shape[-1] == tgt_w:
        return x
    b, c, t, h, w = x.shape
    flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    resized = F.interpolate(flat, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
    return resized.reshape(b, t, c, tgt_h, tgt_w).permute(0, 2, 1, 3, 4).contiguous()


def physics_augment_temporal_window_gpu(
    batch_frames: Tensor,
    *,
    temp_range: tuple[float, float] = (-0.10, 0.10),
    p_shadow: float = 0.5,
    gamma_range: tuple[float, float] = (0.90, 1.10),
) -> Tensor:
    """Vectorized batched GPU physics augmentation: [B, T, C, H, W] -> [B, C, T, H, W] in [0, 1]."""
    b_size, t_size, _c, h_size, w_size = batch_frames.shape
    device = batch_frames.device
    x = (
        batch_frames.float().mul_(1.0 / 255.0)
        if batch_frames.dtype == torch.uint8
        else batch_frames.float().clone()
    )
    # [B, T, C, H, W] -> [B, C, T, H, W]
    x = _resize_bcthw_if_needed(x.permute(0, 2, 1, 3, 4).contiguous())
    _h_size, w_size = int(x.shape[-2]), int(x.shape[-1])

    # 1. Planckian Illuminant Jitter (vectorized across B, zero CPU-GPU syncs)
    temp = torch.empty((b_size,), device=device, dtype=x.dtype).uniform_(temp_range[0], temp_range[1])
    scale = torch.stack([1.0 + temp, 1.0 - 0.2 * temp, 1.0 - temp], dim=1).view(b_size, 3, 1, 1, 1)
    x = x * scale

    # 2. Smooth Cast Shadow (vectorized across B)
    if p_shadow > 0.0:
        has_shadow = (torch.rand((b_size,), device=device) < p_shadow).view(b_size, 1, 1)
        opacity = torch.empty((b_size, 1, 1), device=device, dtype=x.dtype).uniform_(0.20, 0.35)
        x_start = torch.randint(0, max(1, w_size // 3), (b_size, 1, 1), device=device)
        x_end = torch.randint(w_size // 2, w_size + 1, (b_size, 1, 1), device=device)
        # Build mask at 1/16 width then bilinear-smooth in one batched call
        w_lo = max(2, w_size // 16)
        cols_lo = (torch.arange(w_lo, device=device) * (w_size / float(w_lo))).view(1, 1, w_lo)
        in_shadow = has_shadow & (cols_lo >= x_start) & (cols_lo < x_end)
        mask_lo = torch.where(in_shadow, 1.0 - opacity, torch.ones((1, 1, 1), device=device, dtype=x.dtype))
        mask_w = F.interpolate(mask_lo.unsqueeze(1), size=(1, w_size), mode="bilinear", align_corners=False)
        x = x * mask_w.view(b_size, 1, 1, 1, w_size)

    # 3. Gamma / Auto-Exposure Variation (vectorized across B)
    gamma = torch.empty((b_size, 1, 1, 1, 1), device=device, dtype=x.dtype).uniform_(
        gamma_range[0], gamma_range[1]
    )
    x = torch.pow(torch.clamp(x, 1e-4, 1.0), gamma)
    return torch.clamp(x, 0.0, 1.0)


def unaugmented_temporal_window_gpu(batch_frames: Tensor) -> Tensor:
    """Format unaugmented frames [B, T, C, H, W] -> [B, 3, T, H, W] in [0, 1] on CUDA."""
    x = batch_frames.float() / 255.0 if batch_frames.dtype == torch.uint8 else batch_frames
    return torch.clamp(_resize_bcthw_if_needed(x.permute(0, 2, 1, 3, 4)), 0.0, 1.0)


def compute_online_training_normalizer(
    train_dataset: OnlineVideoDataset,
    train_episodes: Sequence[int],
    output_dir: Path,
    kinematics: Any | None = None,
    delta_actions: bool = False,
) -> SmolVLANormalizer:
    """Compute SmolVLA normalization statistics from online training dataset."""
    states: list[Tensor] = []
    actions: list[Tensor] = []
    paddings: list[Tensor] = []

    # Iterate with stride to sample states and actions representative of the split
    sample_stride = max(1, len(train_dataset) // 2000)
    if getattr(train_dataset, "_tabular_preloaded", False):
        for idx in range(0, len(train_dataset), sample_stride):
            states.append(train_dataset._ram_states[idx])
            actions.append(train_dataset._ram_actions[idx])
            paddings.append(train_dataset._ram_paddings[idx])
    else:
        for idx in range(0, len(train_dataset), sample_stride):
            item = train_dataset[idx]
            states.append(item.state)
            actions.append(item.action)
            paddings.append(item.action_is_pad)

    all_states = torch.stack(states, dim=0)
    all_actions = torch.stack(actions, dim=0)
    all_paddings = torch.stack(paddings, dim=0)

    if kinematics is not None:
        all_states = joints_to_cartesian(all_states, kinematics)
        all_actions = joints_to_cartesian(all_actions, kinematics)
    elif delta_actions:
        all_actions = all_actions.clone()
        all_actions[:, :, :5] = all_actions[:, :, :5] - all_states[:, None, :5]

    normalizer = SmolVLANormalizer.from_training_tensors(
        state=all_states,
        action=all_actions,
        action_is_pad=all_paddings,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    norm_path = output_dir / "normalizer.safetensors"
    save_file(
        normalizer.state_dict(),
        str(norm_path),
        metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
    )

    meta_payload = {
        "artifact": "smolvla_mean_std_normalizer",
        "source_split": "train",
        "train_episodes": list(train_episodes),
        "anchor_count": len(states),
        "padded_actions_excluded": True,
        "state_mean": normalizer.state_mean.tolist(),
        "state_std": normalizer.state_std.tolist(),
        "action_mean": normalizer.action_mean.tolist(),
        "action_std": normalizer.action_std.tolist(),
    }
    (output_dir / "normalizer.json").write_text(json.dumps(meta_payload, indent=2) + "\n")
    return normalizer


def build_synthetic_tiny_decoder(
    input_channels: int,
    normalizer: SmolVLANormalizer | None = None,
    device: str | torch.device = "cpu",
    *,
    num_visual_layers: int = 1,
    use_visual_attn_res: bool = False,
    history_pose_dim: int = 0,
    history_offsets: Sequence[int] | None = None,
    history_fps: float = 30.0,
    enable_state_pred_head: bool = False,
) -> SmolExpertActionDecoder:
    """Build a fast, lightweight SmolExpertActionDecoder for testing and explicit CPU dry-runs."""

    class _TinyAttention(nn.Module):
        def __init__(self, hidden: int = 16, kv: int = 8) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.k_proj = nn.Linear(hidden, kv, bias=False)
            self.v_proj = nn.Linear(hidden, kv, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)

    class _TinyLayer(nn.Module):
        def __init__(self, cross: bool) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(16)
            self.self_attn = _TinyAttention()
            if cross:
                self.self_attn.k_proj = nn.Linear(8, 8, bias=False)
                self.self_attn.v_proj = nn.Linear(8, 8, bias=False)
            self.post_attention_layernorm = nn.LayerNorm(16)
            self.mlp = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16))

    class _TinyExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TinyLayer(cross=i % 2 == 1) for i in range(2)])
            self.norm = nn.LayerNorm(16)

    if normalizer is None:
        normalizer = SmolVLANormalizer(
            state_mean=torch.zeros(ACTION_DIM),
            state_std=torch.ones(ACTION_DIM),
            action_mean=torch.zeros(ACTION_DIM),
            action_std=torch.ones(ACTION_DIM),
        )

    decoder = SmolExpertActionDecoder(
        normalizer,
        expert=_TinyExpert(),
        prefix_hidden_size=16,
        expert_hidden_size=16,
        kv_dim=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_steps=2,
        input_channels=input_channels,
        max_action_dim=32,
        max_state_dim=32,
        num_visual_layers=num_visual_layers,
        use_visual_attn_res=use_visual_attn_res,
        history_pose_dim=history_pose_dim,
        history_offsets=tuple(history_offsets) if history_offsets is not None else None,
        history_fps=history_fps,
        enable_state_pred_head=enable_state_pred_head,
    )
    return decoder.to(device=device)


def _accumulate_dir_cos_stats(
    pred: Tensor,
    tgt: Tensor,
    is_pad: Tensor | None = None,
    *,
    moving_thresh_deg: float = 0.5,
) -> tuple[float, int]:
    """Return ``(sum_cos, count_moving)`` for 10-step 5-D arm velocity cosine similarity."""
    arm_dim = min(5, int(pred.shape[-1]), int(tgt.shape[-1]))
    horizon = min(int(pred.shape[1]), int(tgt.shape[1]))
    steps = min(10, horizon - 1)
    if steps <= 0 or arm_dim <= 0 or int(pred.shape[0]) == 0:
        return 0.0, 0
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
    n_moving = int(moving.sum().item())
    if n_moving == 0:
        return 0.0, 0
    pred_m = pred_flat[moving]
    gt_m = gt_flat[moving]
    pred_norm = pred_m.norm(dim=-1)
    dot = (pred_m * gt_m).sum(dim=-1)
    cos = dot / (pred_norm * gt_norm[moving]).clamp_min(1e-8)
    return float(cos.sum().item()), n_moving


def compute_val_dir_cos(
    pred: Tensor,
    tgt: Tensor,
    is_pad: Tensor | None = None,
    *,
    moving_thresh_deg: float = 0.5,
) -> float:
    """Mean cosine similarity of 10-step 5-D arm velocities over moving anchors."""
    cos_sum, count = _accumulate_dir_cos_stats(pred, tgt, is_pad, moving_thresh_deg=moving_thresh_deg)
    return float(cos_sum / count) if count > 0 else 0.0


def _parse_sorted_int_list(spec: str) -> list[int]:
    if not spec.strip():
        return []
    return sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip()})


def _parse_sorted_float_list(spec: str) -> list[float]:
    if not spec.strip():
        return []
    return sorted({float(tok.strip()) for tok in spec.split(",") if tok.strip()})


def _resolve_backbone_tap_layers(args: argparse.Namespace) -> tuple[int, ...]:
    raw = str(getattr(args, "backbone_tap_layers", "") or "").strip()
    if raw:
        layers = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
        if layers:
            return layers
    primary = int(getattr(args, "backbone_layer", 20))
    if bool(getattr(args, "use_visual_attn_res", False)):
        if primary >= 20:
            return (primary - 10, primary - 5, primary)
        return tuple(sorted({max(1, primary // 2), max(1, (3 * primary) // 4), primary}))
    return (primary,)


def _extract_tapped_context(
    tapped: dict[int, Tensor],
    tap_layers: tuple[int, ...],
    *,
    use_visual_attn_res: bool,
    device: torch.device,
) -> Tensor:
    if use_visual_attn_res and len(tap_layers) > 1:
        return torch.stack([tapped[lyr] for lyr in tap_layers], dim=1).to(device=device)
    return tapped[tap_layers[-1]].to(device=device)


@torch.no_grad()
def evaluate_validation(
    decoder: SmolExpertActionDecoder,
    val_dataset: Any,
    *,
    device: torch.device,
    batch_size: int = 8,
    num_steps: int = 10,
    seed: int = 42,
    val_flow_num_t: int = 1,
    val_m_samples: int = 1,
    extractor: Any | None = None,
    kinematics: Any | None = None,
) -> dict[str, Any]:
    """Evaluate policy on validation dataset with strict per-sample noise and global masked metrics.

    Guarantees:
    - Stable per-sample seeded noise: SHA256(dataset_id:sample_id:seed) guarantees batch-size and order invariance.
    - Explicit flow t and epsilon: Deterministic flow loss independent of global train RNG.
    - Masked per-joint & aggregate RMSE: Strictly unpadded scalar accounting.
    - Separate metrics: arm_rmse_deg (joints 0..4), gripper_rmse (joint 5), legacy mean first-5, and pooled first-5.
    """
    if len(val_dataset) == 0:
        raise ValueError("Validation dataset contains no samples.")

    cosmos3_cached = False
    config = getattr(extractor, "config", None)
    if (
        config is not None
        and is_cosmos3(getattr(config, "backbone_name", None))
        and val_dataset[0].context is not None
    ):
        if (
            len(config.hidden_layers) != 1
            or config.fps != 10.0
            or config.base_fps != 24.0
            or config.dtype != "bfloat16"
            or config.pool_spatial not in (None, 1)
            or config.vae_path is not None
        ):
            raise ValueError("Unsupported Cosmos3 extractor configuration for cached evaluation")
        identity = getattr(extractor, "_smolexpert_eval_identity", None)
        if identity is None:
            identity = cosmos3_eval_identity(
                checkpoint_path=config.checkpoint_path,
                lora_checkpoint=config.lora_checkpoint,
                lora_rank=config.lora_rank,
                lora_alpha=config.lora_alpha,
                hidden_layer=config.hidden_layers[0],
                prompt=config.prompt,
                backbone_name=getattr(config, "backbone_name", "cosmos3-edge"),
            )
            cast(Any, extractor)._smolexpert_eval_identity = identity
        validate_cosmos3_cache_identity(
            getattr(val_dataset, "payload", {}),
            identity,
            source=str(getattr(val_dataset, "manifest_path", "dataset")),
        )
        cosmos3_cached = True

    was_training = decoder.training
    decoder.eval()

    try:
        squared_by_joint = torch.zeros(ACTION_DIM, dtype=torch.float64, device=device)
        prefix_squared_by_step = [
            torch.zeros(ACTION_DIM, dtype=torch.float64, device=device) for _ in range(5)
        ]
        prefix_tokens_by_step = [0 for _ in range(5)]

        valid_tokens_count = 0
        flow_total = 0.0
        flow_tokens = 0
        total_cart_pos_err_mm = 0.0
        dir_cos_sum = 0.0
        dir_cos_count = 0
        m_samples = max(1, int(val_m_samples))
        preds_multi_all: list[Tensor] = []
        tgts_multi_all: list[Tensor] = []
        pads_multi_all: list[Tensor] = []

        max_action_dim = decoder.max_action_dim
        dtype = (
            decoder.action_in_proj.weight.dtype
            if hasattr(decoder, "action_in_proj") and decoder.action_in_proj is not None
            else torch.float32
        )

        dataset_id = getattr(val_dataset, "dataset_id", "default_dataset")

        for start in range(0, len(val_dataset), batch_size):
            end = min(start + batch_size, len(val_dataset))
            batch_items = [val_dataset[i] for i in range(start, end)]

            states = torch.stack([item.state for item in batch_items]).to(device=device, dtype=torch.float32)
            actions = torch.stack([item.action for item in batch_items]).to(
                device=device, dtype=torch.float32
            )
            if batch_items[0].context is not None:
                contexts = torch.stack([item.context for item in batch_items]).to(device=device)
                expected_ctx_dim = decoder.context_adapter.input_channels
                if cosmos3_cached and (
                    tuple(contexts.shape[1:]) != (600, expected_ctx_dim) or contexts.dtype != torch.bfloat16
                ):
                    raise ValueError(f"Cosmos3 cache context must be bfloat16 [600, {expected_ctx_dim}]")
            elif extractor is not None:
                has_trainable_bb = hasattr(extractor, "parameters") and any(
                    p.requires_grad for p in extractor.parameters()
                )
                if not hasattr(extractor, "_val_context_cache"):
                    cast(Any, extractor)._val_context_cache = {}
                if not hasattr(extractor, "_val_latent_cache"):
                    cast(Any, extractor)._val_latent_cache = {}
                val_cache: dict[str, Tensor] = cast(Any, extractor)._val_context_cache
                val_lat_cache: dict[str, Tensor] = cast(Any, extractor)._val_latent_cache
                if not has_trainable_bb and all(item.sample_id in val_cache for item in batch_items):
                    contexts = torch.stack([val_cache[item.sample_id] for item in batch_items]).to(
                        device=device
                    )
                elif (
                    has_trainable_bb
                    and hasattr(extractor, "forward_transformer_blocks")
                    and all(item.sample_id in val_lat_cache for item in batch_items)
                ):
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        lat_b = torch.stack([val_lat_cache[item.sample_id] for item in batch_items]).to(
                            device=device, non_blocking=True
                        )
                        tap_b = extractor.forward_transformer_blocks(lat_b)
                        ext_layers = tuple(getattr(getattr(extractor, "config", None), "hidden_layers", ()))
                        if getattr(decoder, "use_visual_attn_res", False) and len(ext_layers) > 1:
                            contexts = torch.stack([tap_b[lyr] for lyr in ext_layers], dim=1).to(
                                device=device
                            )
                        else:
                            lyr_k = ext_layers[-1] if ext_layers else next(iter(tap_b.keys()))
                            contexts = tap_b[lyr_k].to(device=device)
                else:
                    raw_rgb = torch.stack(
                        [item.rgb.to(device=device, non_blocking=True) for item in batch_items]
                    )
                    rgb_in = unaugmented_temporal_window_gpu(raw_rgb)
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        if hasattr(extractor, "encode_latents") and hasattr(
                            extractor, "forward_transformer_blocks"
                        ):
                            lat_b = extractor.encode_latents(rgb_in)
                            for b_item, lat_t in zip(batch_items, lat_b, strict=False):
                                val_lat_cache[b_item.sample_id] = lat_t.detach().cpu()
                            tap_b = extractor.forward_transformer_blocks(lat_b)
                            ext_layers = tuple(
                                getattr(getattr(extractor, "config", None), "hidden_layers", ())
                            )
                            if getattr(decoder, "use_visual_attn_res", False) and len(ext_layers) > 1:
                                contexts = torch.stack([tap_b[lyr] for lyr in ext_layers], dim=1).to(
                                    device=device
                                )
                            else:
                                lyr_k = ext_layers[-1] if ext_layers else next(iter(tap_b.keys()))
                                contexts = tap_b[lyr_k].to(device=device)
                        else:
                            extracted_eval = []
                            for b_i in range(rgb_in.shape[0]):
                                out_f = extractor.extract(rgb_frames=rgb_in[b_i : b_i + 1])
                                extracted_eval.append(out_f.features)
                            contexts = torch.cat(extracted_eval, dim=0).to(device=device)
                        if not has_trainable_bb:
                            for b_item, ctx_t in zip(batch_items, contexts, strict=False):
                                val_cache[b_item.sample_id] = ctx_t.detach().cpu()
            else:
                raise ValueError(
                    "Evaluation requires cached context or an extractor; random features are forbidden"
                )
            paddings = torch.stack([item.action_is_pad for item in batch_items]).to(
                device=device, dtype=torch.bool
            )
            val_history_poses: Tensor | None = None
            val_history_rel_times: Tensor | None = None
            if (
                getattr(decoder, "history_pose_dim", 0) > 0
                and getattr(batch_items[0], "history_states", None) is not None
            ):
                val_history_poses = torch.stack([item.history_states for item in batch_items]).to(
                    device=device, dtype=torch.float32
                )
                offs = getattr(decoder, "history_offsets", ()) or tuple(
                    getattr(val_dataset, "_cam_delta_indices", ())
                )
                if offs and len(offs) == val_history_poses.shape[1]:
                    fps_h = float(getattr(decoder, "history_fps", 30.0) or 30.0)
                    val_history_rel_times = torch.tensor(
                        [float(o) / fps_h for o in offs], device=device, dtype=torch.float32
                    )

            use_delta = bool(getattr(decoder, "_delta_actions", False))
            if kinematics is not None:
                true_joint_actions = actions
                true_joint_states = states
                actions = joints_to_cartesian(actions, kinematics)
                states = joints_to_cartesian(states, kinematics)
            elif use_delta:
                true_abs_actions = actions
                actions = actions.clone()
                actions[:, :, :5] = actions[:, :, :5] - states[:, None, :5]

            # 1-2. Deterministic per-sample seeded noise + action sampling (reuses contexts across M draws)
            valid = (~paddings).unsqueeze(-1)  # [B, 30, 1]
            valid_b = valid.squeeze(-1)  # [B, 30]
            batch_preds_m: list[Tensor] = []
            tgt_for_dir: Tensor | None = None

            for m_idx in range(m_samples):
                noise_offset = 0 if m_idx == 0 else (500_000 + m_idx * 1000)
                sample_noises = []
                for item in batch_items:
                    s_seed = stable_sample_seed(dataset_id, item.sample_id, seed, offset=noise_offset)
                    gen_noise = torch.Generator(device=device).manual_seed(s_seed)
                    n = torch.randn(
                        (1, ACTION_HORIZON, max_action_dim), device=device, dtype=dtype, generator=gen_noise
                    )
                    sample_noises.append(n)
                noise = torch.cat(sample_noises, dim=0)

                pred_actions = decoder.sample_actions(
                    states,
                    contexts,
                    noise=noise,
                    num_steps=num_steps,
                    history_poses=val_history_poses,
                    history_rel_times=val_history_rel_times,
                )

                if kinematics is not None:
                    pred_joint_actions = cartesian_to_joints_ik(true_joint_states, pred_actions, kinematics)
                    pred_for_dir = pred_joint_actions
                    tgt_for_dir = true_joint_actions
                elif use_delta:
                    pred_abs = pred_actions.clone()
                    pred_abs[:, :, :5] = pred_abs[:, :, :5] + states[:, None, :5]
                    pred_for_dir = pred_abs
                    tgt_for_dir = true_abs_actions
                else:
                    pred_for_dir = pred_actions
                    tgt_for_dir = actions

                if m_samples > 1:
                    batch_preds_m.append(pred_for_dir.detach().float().cpu())

                if m_idx == 0:
                    if kinematics is not None:
                        cart_pos_err = torch.norm(pred_actions[..., :3] - actions[..., :3], dim=-1) * 1000.0
                        total_cart_pos_err_mm += float((cart_pos_err * valid_b).sum().item())
                    squared_err = (pred_for_dir.double() - tgt_for_dir.double()).square() * valid
                    b_cos_sum, b_cos_cnt = _accumulate_dir_cos_stats(
                        pred_for_dir, tgt_for_dir, paddings, moving_thresh_deg=0.5
                    )
                    dir_cos_sum += b_cos_sum
                    dir_cos_count += b_cos_cnt

                    squared_by_joint += squared_err.sum(dim=(0, 1))
                    batch_valid_tokens = int(valid_b.sum().item())
                    valid_tokens_count += batch_valid_tokens

                    # Step-by-step horizons for first 5 steps
                    for h in range(5):
                        vh = valid_b[:, h : h + 1].unsqueeze(-1)
                        prefix_squared_by_step[h] += (squared_err[:, h : h + 1] * vh).sum(dim=(0, 1))
                        prefix_tokens_by_step[h] += int(vh.sum().item())

            if m_samples > 1 and tgt_for_dir is not None:
                preds_multi_all.append(torch.stack(batch_preds_m, dim=1))
                tgts_multi_all.append(tgt_for_dir.detach().float().cpu())
                pads_multi_all.append(paddings.detach().cpu())

            # 4. Explicit Flow-matching loss computation (optionally stratified across K deterministic t)
            num_t_samples = max(int(val_flow_num_t), 1)
            for t_idx in range(num_t_samples):
                sample_epsilons = []
                sample_ts = []
                for item in batch_items:
                    # Deterministic epsilon & t for flow-matching loss (Beta(1.5, 1.0) * 0.999 + 0.001)
                    eps_seed = stable_sample_seed(dataset_id, item.sample_id, seed, offset=100_000 + t_idx)
                    gen_eps = torch.Generator(device=device).manual_seed(eps_seed)
                    eps = torch.randn(
                        (1, ACTION_HORIZON, max_action_dim), device=device, dtype=dtype, generator=gen_eps
                    )
                    sample_epsilons.append(eps)

                    t_seed = stable_sample_seed(dataset_id, item.sample_id, seed, offset=200_000 + t_idx)
                    gen_t = torch.Generator(device="cpu").manual_seed(t_seed)
                    u_raw = torch.rand(1, generator=gen_t).item()
                    u = u_raw if num_t_samples == 1 else (t_idx + u_raw) / num_t_samples
                    t_val = (u ** (2.0 / 3.0)) * 0.999 + 0.001
                    sample_ts.append(t_val)

                epsilon_tensor = torch.cat(sample_epsilons, dim=0)
                t_tensor = torch.tensor(sample_ts, dtype=torch.float32, device=device)
                flow_loss = decoder.flow_matching_loss(
                    state=states,
                    action=actions,
                    context=contexts,
                    t=t_tensor,
                    epsilon=epsilon_tensor,
                    action_is_pad=paddings,
                    history_poses=val_history_poses,
                    history_rel_times=val_history_rel_times,
                )
                flow_total += float(flow_loss.float().item()) * max(batch_valid_tokens, 1)
                flow_tokens += max(batch_valid_tokens, 1)

    finally:
        decoder.train(was_training)

    valid_scalars = valid_tokens_count * ACTION_DIM
    if valid_scalars == 0:
        raise ValueError("Evaluation contains zero valid action tokens.")

    per_joint_rmse = torch.sqrt(squared_by_joint / max(valid_tokens_count, 1)).cpu().tolist()
    agg_rmse = math.sqrt(float(squared_by_joint.sum().item()) / max(valid_scalars, 1))

    # Arm joints 0..4 (degrees) vs Gripper joint 5 (range 0..100)
    arm_squared = float(squared_by_joint[:5].sum().item())
    arm_valid_scalars = valid_tokens_count * 5
    arm_rmse_deg = math.sqrt(arm_squared / max(arm_valid_scalars, 1))

    gripper_squared = float(squared_by_joint[5].item())
    gripper_valid_scalars = valid_tokens_count * 1
    gripper_rmse = math.sqrt(gripper_squared / max(gripper_valid_scalars, 1))

    # Horizon 1 (First step)
    h1_rmse = (
        math.sqrt(
            float(prefix_squared_by_step[0].sum().item()) / max(prefix_tokens_by_step[0] * ACTION_DIM, 1)
        )
        if prefix_tokens_by_step[0] > 0
        else agg_rmse
    )

    # Legacy Mean per-horizon RMSE across horizons 0..4
    per_step_rmses = []
    prefix_5_total_sq = 0.0
    prefix_5_total_tokens = 0
    for h in range(5):
        if prefix_tokens_by_step[h] > 0:
            step_sq = float(prefix_squared_by_step[h].sum().item())
            step_scalars = prefix_tokens_by_step[h] * ACTION_DIM
            per_step_rmses.append(math.sqrt(step_sq / step_scalars))
            prefix_5_total_sq += step_sq
            prefix_5_total_tokens += prefix_tokens_by_step[h]

    legacy_first5_mean_rmse = (
        sum(per_step_rmses) / max(len(per_step_rmses), 1) if per_step_rmses else agg_rmse
    )
    pooled_first5_rmse = (
        math.sqrt(prefix_5_total_sq / max(prefix_5_total_tokens * ACTION_DIM, 1))
        if prefix_5_total_tokens > 0
        else agg_rmse
    )

    val_dir_cos = float(dir_cos_sum / dir_cos_count) if dir_cos_count > 0 else 0.0
    res = {
        "val_rmse": agg_rmse,
        "val_h1": h1_rmse,
        "val_first5": legacy_first5_mean_rmse,
        "val_first5_pooled_rmse": pooled_first5_rmse,
        "arm_rmse_deg": arm_rmse_deg,
        "gripper_rmse": gripper_rmse,
        "val_dir_cos": val_dir_cos,
        "val_flow_loss": flow_total / max(flow_tokens, 1),
        "per_joint_rmse_deg": [float(v) for v in per_joint_rmse],
        "per_joint_units": ["degrees", "degrees", "degrees", "degrees", "degrees", "range_0_100"],
        "aggregate_rmse_deg": agg_rmse,
        "n_valid_action_tokens": valid_tokens_count,
        "n_valid_scalars": valid_scalars,
        "val_samples": len(val_dataset),
    }
    if kinematics is not None:
        res["cart_pos_mm"] = total_cart_pos_err_mm / max(valid_tokens_count, 1)
    if m_samples > 1 and preds_multi_all:
        q_prof = compute_dircos_quantile_profile(
            torch.cat(preds_multi_all, dim=0),
            torch.cat(tgts_multi_all, dim=0),
            torch.cat(pads_multi_all, dim=0),
        )
        res.update(
            {
                "val_m_samples": int(m_samples),
                "val_dir_cos_mean_m": float(q_prof["val_dir_cos_mean_m"]),
                "val_speed_ratio": float(q_prof["val_speed_ratio"]),
                "q_1m_dc_step": q_prof["q_1m_dc_step"],
                "q_mse_exec": q_prof["q_mse_exec"],
            }
        )
    return res


class EarlyStoppingTracker:
    """Tracks validation performance and signals early stopping when patience runs out.

    Supports ``mode="min"`` (RMSE / flow loss) and ``mode="max"`` (``val_dir_cos``).
    """

    def __init__(
        self,
        patience: int = 15,
        min_steps: int = 0,
        min_delta: float = 0.0,
        mode: str = "min",
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError(f"EarlyStoppingTracker mode must be 'min' or 'max', got {mode!r}")
        self.patience = patience
        self.min_steps = min_steps
        self.min_delta = min_delta
        self.mode = mode
        self.best_metric = float("inf") if mode == "min" else float("-inf")
        self.best_step = -1
        self.bad_evaluations = 0
        self.should_stop = False

    def update(self, metric: float, step: int) -> bool:
        """Update tracker with new validation metric. Returns True if metric improved."""
        improved = (
            (metric < self.best_metric - self.min_delta)
            if self.mode == "min"
            else (metric > self.best_metric + self.min_delta)
        )
        if improved:
            self.best_metric = metric
            self.best_step = step
            self.bad_evaluations = 0
            return True
        self.bad_evaluations += 1
        if self.bad_evaluations >= self.patience and step >= self.min_steps:
            self.should_stop = True
        return False


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build unified LR scheduler: cosine decay with linear warmup or constant."""
    if scheduler_type == "cosine":

        def factor(step: int) -> float:
            if step < warmup_steps:
                return max(step, 1) / max(warmup_steps, 1)
            progress = min(1.0, (step - warmup_steps) / max(max_steps - warmup_steps, 1))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    elif scheduler_type == "constant":

        def factor(step: int) -> float:
            if step < warmup_steps:
                return max(step, 1) / max(warmup_steps, 1)
            return 1.0

    else:
        raise ValueError(f"Unsupported lr_scheduler: {scheduler_type!r}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_own_artifacts(output_dir: Path) -> None:
    """Clean only known trainer artifacts when --overwrite is set."""
    own_filenames = {
        "best.safetensors",
        "last.safetensors",
        "best_backbone_lora.safetensors",
        "last_backbone_lora.safetensors",
        "run_manifest.json",
        "normalizer.safetensors",
        "normalizer.json",
        "best_metrics.json",
        "metrics.jsonl",
        "training_summary.json",
        "final_dual_eval_metrics.json",
        "eval_metrics.json",
    }
    for file_name in own_filenames:
        target = output_dir / file_name
        if target.is_file():
            target.unlink()


def parse_episodes(ep_str: str) -> tuple[int, ...]:
    """Parse episode range string like '0:68' or '0,1,2' into a tuple of ints."""
    if ":" in ep_str:
        start, end = map(int, ep_str.split(":"))
        return tuple(range(start, end))
    return tuple(map(int, ep_str.split(",")))


def _normalize_negative_list_args(argv: list[str] | None) -> list[str]:
    """Allow ``--history-offsets "-150,-75,-30,-10,0"`` without argparse mistaking leading '-' for a flag."""
    raw = list(sys.argv[1:]) if argv is None else list(argv)
    out: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok in ("--history-offsets", "--future-offsets") and i + 1 < len(raw):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train unified SmolExpert action decoder across Video Action Model backbones."
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="cosmos",
        help="Backbone identifier (e.g. cosmos, cosmos7b, cosmos14b, flux2_klein, ltx).",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=None,
        help="Path to training manifest.json (Protocol 1.0 / scale100 train episodes).",
    )
    parser.add_argument(
        "--val-manifest",
        type=Path,
        default=None,
        help="Path to validation manifest.json (Protocol 1.0 val episodes / Eval-Set 1).",
    )
    parser.add_argument(
        "--online-backbone",
        type=str,
        default=None,
        help="Online backbone identifier (e.g. cosmos3_edge). When set, streams raw frames from dataset.",
    )
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        default=None,
        help="Path to online backbone checkpoint directory (e.g. /home/anton/.cache/video-vam/cosmos3-edge).",
    )
    parser.add_argument(
        "--backbone-lora-weights",
        type=Path,
        default=None,
        help="Optional path to LoRA weights safetensors for online backbone.",
    )
    parser.add_argument(
        "--init-backbone-lora",
        type=Path,
        default=None,
        help="Optional path to Stage-1 or Stage-2 pretrained backbone LoRA safetensors to initialize trainable Cosmos 3 LoRA.",
    )
    parser.add_argument(
        "--init-decoder-weights",
        type=Path,
        default=None,
        help="Optional path to Stage-2 pretrained decoder safetensors (loaded with strict=False, skipping state-pred head).",
    )
    parser.add_argument(
        "--backbone-lora-rank",
        type=int,
        default=None,
        help="LoRA rank for online backbone. Default: read from the adapter's metadata/sidecar; "
        "an explicit value must match it.",
    )
    parser.add_argument(
        "--backbone-lora-alpha",
        type=float,
        default=None,
        help="LoRA alpha for online backbone. Default: read from the adapter's metadata/sidecar; "
        "an explicit value must match it.",
    )
    parser.add_argument(
        "--train-backbone-lora",
        action="store_true",
        help="Enable joint end-to-end LoRA/DoRA training of the online Cosmos 3 backbone alongside SmolExpert.",
    )
    parser.add_argument(
        "--backbone-lora-dora",
        "--dora",
        dest="backbone_lora_dora",
        action="store_true",
        help="Use DoRA (Weight-Decomposed Low-Rank Adaptation) when training Cosmos 3 backbone adapters.",
    )
    parser.add_argument(
        "--backbone-quantize",
        type=str,
        choices=["none", "nf4"],
        default="none",
        help="Optional backbone weight quantization for Cosmos 3 ('nf4' enables streaming 4-bit NF4 QLoRA).",
    )
    parser.add_argument(
        "--history-size",
        type=int,
        choices=[1, 3, 5, 9, 13],
        default=5,
        help="Number of input camera frames per observation window (1, 3, 5, 9, or 13; default: 5).",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=480,
        help="Target input image height for online video backbone (multiple of 32 for Cosmos 3; default: 480).",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=640,
        help="Target input image width for online video backbone (multiple of 32 for Cosmos 3; default: 640).",
    )
    parser.add_argument(
        "--history-stride",
        type=int,
        default=1,
        help="Nominal frame stride between history frames in dataset ticks (e.g. 3 for 10 Hz history from a 30 fps recording).",
    )
    parser.add_argument(
        "--history-min-stride",
        type=int,
        default=0,
        help="Minimum random stride for variable-FPS history training (e.g. 1; 0 = fixed --history-stride).",
    )
    parser.add_argument(
        "--history-max-stride",
        type=int,
        default=0,
        help="Maximum random stride for variable-FPS history training (e.g. 4; 0 = fixed --history-stride).",
    )
    parser.add_argument(
        "--history-jitter-frames",
        type=int,
        default=0,
        help="Random +/- frame jitter applied to past history frames during training (e.g. 1-2 frames @ 30 fps = +/-0.03-0.07s).",
    )
    parser.add_argument(
        "--static-history-prob",
        type=float,
        default=0.0,
        help="Probability of replacing multi-frame history with repeated current frame (trains against rest-pose initiation failure).",
    )
    parser.add_argument(
        "--history-offsets",
        type=str,
        default="",
        help="Comma-separated logarithmic/multi-scale causal frame offsets ending at 0 (e.g. '-150,-75,-30,-10,0'). Overrides --history-size.",
    )
    parser.add_argument(
        "--history-dropout-prob",
        type=float,
        default=0.0,
        help="Probability during training of replacing past history poses history_states[:, :-1] with current pose history_states[:, -1:].",
    )
    parser.add_argument(
        "--use-history-poses",
        action="store_true",
        default=False,
        help="Enable zero-init per-frame past-pose conditioning (history_pose_proj) in SmolExpertActionDecoder.",
    )
    parser.add_argument(
        "--delta-actions",
        action="store_true",
        default=False,
        help="Predict relative arm joint deltas (q_{t+k} - q_t) for joints 0..4 (gripper 5 stays absolute) to be robust to calibration offsets.",
    )
    parser.add_argument(
        "--state-offset-aug-deg",
        type=float,
        default=0.0,
        help="Random per-sample calibration-offset augmentation +/-deg on arm joints 0..4 during training (e.g. 5.0).",
    )
    parser.add_argument(
        "--state-dropout-prob",
        type=float,
        default=0.0,
        help="Random per-sample proprioception zeroing probability during training (e.g. 0.25) to force wrist-camera visual servoing.",
    )
    parser.add_argument(
        "--critical-weight",
        type=float,
        default=1.0,
        help="Loss weight multiplier on critical grasp/release/contact windows (+/-0.5s around gripper transitions or load spikes; e.g. 4.0).",
    )
    parser.add_argument(
        "--idle-weight",
        type=float,
        default=1.0,
        help="Loss weight multiplier on static/idle frames (e.g. 0.1 to prevent idle-copying / initiation failure).",
    )
    parser.add_argument(
        "--state-feature-groups",
        type=str,
        choices=sorted(STATE_FEATURE_GROUP_DIMS.keys()),
        default="pos",
        help="Subset of observation.state channels to feed into the policy ('pos'=6D, 'pos_vel_load_curr'=24D, 'all'=full).",
    )
    parser.add_argument(
        "--backbone-lora-lr",
        type=float,
        default=1e-4,
        help="Learning rate for trainable online backbone LoRA/DoRA adapters (default: 1e-4).",
    )
    parser.add_argument(
        "--backbone-lora-pathway",
        type=str,
        choices=("gen_only", "dual", "und_only"),
        default="gen_only",
        help="Target pathway for trainable Cosmos 3 LoRA/DoRA: 'gen_only' (visual DiT blocks, fastest), 'dual', or 'und_only'.",
    )
    parser.add_argument(
        "--backbone-grad-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use activation checkpointing across Cosmos 3 blocks when --train-backbone-lora is enabled (default: True).",
    )
    parser.add_argument(
        "--backbone-layer",
        type=int,
        default=20,
        help="Hidden layer index to tap from backbone (default: 20).",
    )
    parser.add_argument(
        "--use-visual-attn-res",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable zero-init Cross-Layer Visual AttnRes across multiple Cosmos 3 tap layers in SmolExpert.",
    )
    parser.add_argument(
        "--backbone-tap-layers",
        type=str,
        default="",
        help="Comma-separated Cosmos 3 layer indices for Cross-Layer Visual AttnRes (e.g. '10,15,20').",
    )
    parser.add_argument(
        "--backbone-prompt",
        type=str,
        default="take cube out of box",
        help="Conditioning prompt text for online backbone.",
    )
    parser.add_argument(
        "--backbone-fps",
        type=float,
        default=None,
        help="Temporal FPS passed to Cosmos 3 mRoPE modulation (default: dataset FPS in online mode, or 10.0 for cached Protocol 1.0).",
    )
    parser.add_argument(
        "--backbone-tokenizer",
        type=Path,
        default=None,
        help="Path to tokenizer for online backbone (e.g. Cosmos 2B tokenizer.pth).",
    )
    parser.add_argument(
        "--backbone-vae",
        type=Path,
        default=None,
        help="Native VAE directory for online FLUX.2 klein (required for --online-backbone flux2_klein).",
    )
    parser.add_argument(
        "--backbone-prompt-embedding",
        type=Path,
        default=None,
        help="Path to precomputed prompt embedding for online backbone (e.g. Cosmos 2B t5-11b.safetensors).",
    )
    parser.add_argument(
        "--high-noise-sigma",
        type=float,
        default=80.0,
        help="High noise sigma for Cosmos 2B video backbone (default: 80.0).",
    )
    parser.add_argument(
        "--compile-dit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override torch.compile on Cosmos 3 DiT (default: True when frozen, False when LoRA unless forced).",
    )
    parser.add_argument(
        "--triton-kernels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Patch SmolExpert RMSNorm/SwiGLU/RoPE with fused Triton kernels on CUDA (default: True).",
    )
    parser.add_argument(
        "--compile-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="torch.compile flow_matching_loss (default: True).",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default="reduce-overhead",
        help="torch.compile mode for flow_matching_loss (default: reduce-overhead).",
    )
    parser.add_argument(
        "--num-flow-timesteps",
        type=int,
        default=1,
        help="Number of stratified Beta(1.5,1.0) flow timesteps per observation (default: 1; e.g. 4 or 8).",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Track power-law EMA shadow weights via _foreach_lerp_ for validation and checkpoint saving (default: False).",
    )
    parser.add_argument(
        "--ema-max-decay",
        type=float,
        default=0.999,
        help="Maximum decay for power-law EMA (default: 0.999).",
    )
    parser.add_argument(
        "--precache-vae-latents",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Stream-encode K augmented passes through frozen WanVAE once (supports h=1 and h>1, e.g. h=9) and offload VAE during training (0 ms VAE/step).",
    )
    parser.add_argument(
        "--vae-aug-passes",
        type=int,
        default=6,
        help="Number of augmented passes for --precache-vae-latents (pass 0 clean, 1..K-1 GPU physics aug).",
    )
    parser.add_argument(
        "--vae-cache-dir",
        type=str,
        default=str(_default_vam_cache_dir() / "vae_cache"),
        help="Content-addressed disk cache directory for --precache-vae-latents ('none' to disable).",
    )
    parser.add_argument(
        "--gpu-resident-latents",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep precached WanVAE latents / Stage-2 features directly on CUDA when < 5.5 GB (0 ms H2D); otherwise pin CPU memory.",
    )
    parser.add_argument(
        "--dump-features-dir",
        type=Path,
        default=None,
        help="Stage-1 Two-Stage Cosmos 3: run DiT forward-only and save [K, N, S_vis, D] bf16 adapted features + val features to this directory, then exit.",
    )
    parser.add_argument(
        "--dump-aug-passes",
        type=int,
        default=4,
        help="Number of augmented passes K to save when --dump-features-dir is set (default: 4).",
    )
    parser.add_argument(
        "--cached-features-dir",
        type=Path,
        default=None,
        help="Stage-2 Two-Stage Cosmos 3: train pure SmolExpert directly from dumped features without loading Cosmos 3 DiT/VAE.",
    )
    parser.add_argument(
        "--feature-token-dropout",
        type=float,
        default=0.05,
        help="Random visual token dropout probability during Stage-2 --cached-features-dir training (default: 0.05).",
    )
    parser.add_argument(
        "--feature-jitter-std",
        type=float,
        default=0.01,
        help="Additive Gaussian feature jitter std during Stage-2 --cached-features-dir training (default: 0.01).",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=("adamw", "muon"),
        default="adamw",
        help="Optimizer choice: 'adamw' (default) or 'muon' (5-step BF16 Newton-Schulz for 2D SmolExpert weights + AdamW for 1D/proj/LoRA).",
    )
    parser.add_argument(
        "--muon-lr",
        type=float,
        default=None,
        help="Optional LR override for Muon 2D weight groups (default: --lr with Moonlight RMS scaling).",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable coherent visual data augmentations on 5-frame temporal window during training.",
    )
    parser.add_argument(
        "--aug-strategy",
        type=str,
        choices=("physics", "legacy"),
        default="physics",
        help="Augmentation strategy when --augment is enabled: 'physics' (Planckian jitter + smooth cast shadow + gamma) or 'legacy' (naive color jitter + blur).",
    )
    parser.add_argument(
        "--spatial-crop",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply spatial translation/crop during visual augmentations (default: False, photometric only).",
    )
    parser.add_argument(
        "--dataset-repo-id",
        type=str,
        default=None,
        help="LeRobot dataset repository ID for online mode (e.g. Orellius/cube_out_of_box_v2).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional local path to dataset root.",
    )
    parser.add_argument(
        "--dataset-revision",
        type=str,
        default=None,
        help="Pinned dataset commit sha. Required for online mode on datasets other than the canonical "
        "cube_out_of_box v1 (whose revision is fixed by the contract).",
    )
    parser.add_argument(
        "--train-stride",
        type=int,
        default=1,
        help="Frame sampling stride for training episodes in online mode (default: 1).",
    )
    parser.add_argument(
        "--train-episodes",
        type=str,
        default=None,
        help="Optional comma-separated or range for train episodes (e.g. '0:68' or '0,1,2').",
    )
    parser.add_argument(
        "--val-episodes",
        type=str,
        default=None,
        help="Optional comma-separated or range for val episodes (e.g. '68:77' or '32:40').",
    )
    parser.add_argument(
        "--use-cartesian-actions",
        action="store_true",
        help="Train policy on Cartesian end-effector targets and evaluate via inverse kinematics.",
    )
    parser.add_argument(
        "--urdf-path",
        type=Path,
        default=Path("assets/so101_kinematics.urdf"),
        help="Path to robot URDF for kinematics.",
    )
    parser.add_argument(
        "--normalizer-path",
        type=Path,
        default=None,
        help="Optional path to pre-existing normalizer.safetensors to avoid recomputing.",
    )
    parser.add_argument(
        "--eval2-manifest",
        type=Path,
        default=None,
        help="Optional path to Eval-Set 2 manifest.json (New Benchmark episodes).",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        choices=("protocol1", "scale100"),
        default="protocol1",
        help="Benchmark protocol (protocol1 or scale100).",
    )
    parser.add_argument(
        "--require-identity",
        action="store_true",
        help="Enforce exact manifest dataset repo_id and revision identity.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run evaluation only without training, loading trained model from --model-checkpoint or --checkpoint-path.",
    )
    parser.add_argument(
        "--eval-run-dir", type=Path, help="Reevaluate a completed online Cosmos3 run without modifying it."
    )
    parser.add_argument(
        "--eval-report", type=Path, help="New, separate JSON report; existing paths are never overwritten."
    )
    parser.add_argument("--eval-checkpoint", choices=("best", "last"), default="best")
    parser.add_argument(
        "--model-checkpoint",
        type=Path,
        default=None,
        help="Optional path to trained model safetensors checkpoint for evaluation.",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=None,
        help="Optional path to strict Protocol 1.0 VAMSplit JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Artifact directory (default: fresh repository outputs/train/smolexpert-* run).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=SMOLVLA_CHECKPOINT,
        help="SmolVLA pretrained checkpoint name or path.",
    )
    parser.add_argument(
        "--context-transform",
        choices=("auto", "none", "pool2"),
        default="auto",
        help="Context transform (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Training batch size (default: 8).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for AdamW optimizer (default: 1e-4).",
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=("cosine", "constant"),
        default="cosine",
        help="Learning rate schedule type (default: cosine).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1000,
        help="Warmup steps for LR scheduler (default: 1000).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-10,
        help="Weight decay for AdamW (default: 1e-10).",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=10.0,
        help="Max gradient norm for clipping (default: 10.0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50000,
        help="Maximum training optimizer steps (default: 50000).",
    )
    parser.add_argument(
        "--min-steps",
        type=int,
        default=0,
        help="Minimum training steps before early stopping can trigger (default: 0).",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=1000,
        help="Evaluation interval in optimizer steps (default: 1000).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in evaluations (default: 15).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="Minimum improvement required to reset early-stopping patience (e.g. 0.005 for val_dir_cos).",
    )
    parser.add_argument(
        "--select-metric",
        type=str,
        choices=("val_dir_cos", "val_dir_cos_minimax", "val_first5", "val_rmse", "val_flow_loss"),
        default="val_dir_cos",
        help="Validation metric used for best-checkpoint selection and early stopping (default: val_dir_cos).",
    )
    parser.add_argument(
        "--val-m-samples",
        type=int,
        default=16,
        help="Stochastic flow samples M per val anchor for --select-metric=val_dir_cos_minimax (default: 16).",
    )
    parser.add_argument(
        "--minimax-tol",
        type=float,
        default=0.02,
        help="Relative tolerance around minimax frontier for Quantile-Profile Minimax (default: 0.02).",
    )
    parser.add_argument(
        "--val-flow-num-t",
        type=int,
        default=1,
        help="Number of stratified deterministic flow timesteps per anchor for val_flow_loss (default: 1).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="Flow-matching action sampling steps for validation (default: 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on ('cuda' or 'cpu').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run CPU dry-run using architecture-matched synthetic tiny decoder.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite own artifacts in output directory if non-empty.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="video-vam-world2action",
        help="W&B project name.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional W&B run name.",
    )
    parser.add_argument(
        "--save-last-every",
        type=int,
        default=1000,
        help="Last-weight save interval in optimizer steps; <=0 saves only at end.",
    )
    parser.add_argument(
        "--save-samples",
        type=str,
        default="",
        help="Comma-separated sample milestones (e.g. '50000,200000') saved to output_dir/samples_{M:07d}.",
    )
    parser.add_argument(
        "--save-minutes",
        type=str,
        default="",
        help="Comma-separated elapsed-minute milestones (e.g. '15,30') saved to output_dir/minutes_{T:02d}.",
    )
    parser.add_argument(
        "--max-train-seconds",
        type=float,
        default=None,
        help="Optional wall-clock training time limit in seconds; triggers clean final eval and save when reached.",
    )
    norm_argv = _normalize_negative_list_args(argv)
    args = parser.parse_args(norm_argv)
    if args.eval_run_dir is not None:
        allowed = {
            "--eval-run-dir",
            "--eval-report",
            "--eval-checkpoint",
            "--eval-only",
            "--val-manifest",
            "--eval2-manifest",
            "--device",
            "--batch-size",
            "--val-flow-num-t",
        }
        explicit = {
            arg.split("=", 1)[0] for arg in (sys.argv[1:] if argv is None else argv) if arg.startswith("--")
        }
        if explicit - allowed:
            parser.error(f"--eval-run-dir does not permit overrides: {sorted(explicit - allowed)}")
        if args.eval_report is None:
            parser.error("--eval-run-dir requires --eval-report")
        args.eval_only = True
        args.eval_batch_size_override = args.batch_size if "--batch-size" in explicit else None
        return args
    if args.eval_report is not None or args.eval_checkpoint != "best":
        parser.error("--eval-report and --eval-checkpoint require --eval-run-dir")
    if args.output_dir is None:
        if args.eval_only:
            parser.error("--eval-only requires --output-dir")
        args.output_dir = default_run_dir(Path(__file__).resolve().parents[2], "smolexpert")
    try:
        parsed_offs = parse_history_offsets(getattr(args, "history_offsets", ""))
    except ValueError as exc:
        parser.error(str(exc))
    if parsed_offs is not None:
        args.history_size = len(parsed_offs)
    if args.init_backbone_lora is not None and args.backbone_lora_weights is None:
        init_lora_p = Path(args.init_backbone_lora).expanduser()
        if init_lora_p.is_file():
            try:
                rec = read_adapter_hyperparameters(init_lora_p)
                if rec is not None:
                    if args.backbone_lora_rank is None:
                        args.backbone_lora_rank = rec[0]
                    if args.backbone_lora_alpha is None:
                        args.backbone_lora_alpha = rec[1]
            except Exception:  # noqa: BLE001 - fall back to explicit/default rank/alpha
                pass
    try:
        resolve_backbone_lora_hyperparameters(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    return args


def build_run_manifest(
    args: argparse.Namespace,
    train_dataset: Any,
    val_dataset: Any,
    eval2_dataset: Any | None,
    protocol: str,
) -> dict[str, Any]:
    """Preserve source metadata without inventing missing configuration or revisions."""
    datasets = {}
    for name, dataset in (("train", train_dataset), ("val", val_dataset), ("eval2", eval2_dataset)):
        if dataset is None:
            continue
        if isinstance(dataset, OnlineVideoDataset):
            b_key = (args.online_backbone or "").replace("-", "_").lower()
            online_ctx_dim = 5120 if b_key == "cosmos3_super" else (4096 if b_key == "cosmos3_nano" else 2048)
            datasets[name] = {
                "manifest_sha256": "online_video_dataset",
                "source_path_hint": str(dataset.manifest_path),
                "metadata": dataset.payload,
                "episodes": list(dataset.episodes),
                "context_shape": [600, online_ctx_dim],
            }
        else:
            datasets[name] = {
                "manifest_sha256": sha256_file(dataset.manifest_path),
                "source_path_hint": str(dataset.manifest_path),
                "metadata": {k: v for k, v in dataset.payload.items() if k != "entries"},
                "episodes": sorted({int(e["episode_index"]) for e in dataset.entries}),
                "context_shape": list(dataset[0].context.shape),
            }
    norm_path = args.output_dir / "normalizer.safetensors"
    norm_meta = (
        json.loads((args.output_dir / "normalizer.json").read_text())
        if (args.output_dir / "normalizer.json").exists()
        else {}
    )
    action_dim = (
        len(norm_meta["action_mean"])
        if "action_mean" in norm_meta and isinstance(norm_meta["action_mean"], list)
        else ACTION_DIM
    )
    return {
        "schema_version": 1,
        "status": "running",
        "trainer": "scripts/video_vam/train_smolexpert.py",
        "code": code_identity(Path(__file__).resolve().parents[2]),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "policy": {
            "type": "synthetic_tiny_smolexpert" if args.dry_run else "SmolExpertActionDecoder",
            "pretrained_source": args.checkpoint_path,
            "pretrained_revision": None,
            "action_dim": action_dim,
            "action_horizon": ACTION_HORIZON,
            "num_steps": args.num_steps,
            "backbone": args.backbone,
            "context_transform_requested": args.context_transform,
            "history_offsets": list(parse_history_offsets(getattr(args, "history_offsets", "")) or ()),
            "use_history_poses": bool(getattr(args, "use_history_poses", False)),
            "history_pose_dim": ACTION_DIM if bool(getattr(args, "use_history_poses", False)) else 0,
            "history_dropout_prob": float(getattr(args, "history_dropout_prob", 0.0)),
        },
        "protocol": protocol,
        "datasets": datasets,
        "normalizer": {
            "path": norm_path.name,
            "sha256": sha256_file(norm_path),
            "metadata": norm_meta,
        },
        "selection": {"metric": "val_rmse", "split": "val", "direction": "min"},
        "checkpoints": {"best": None, "last": None},
        "limitations": [
            "Weights only: no optimizer, scheduler, RNG or data-order state; no training resume.",
            "External datasets/backbones/LoRA are not bundled; source paths are hints only.",
            "Missing source metadata/revisions are unknown; dirty code is not reproduced by commit alone.",
            "Individual files are atomic, not the bundle; verify hashes after interruption.",
        ],
    }


def _restore_eval_run_args(manifest: dict[str, Any]) -> argparse.Namespace:
    """Restore only head, feature, and evaluation settings; never training/output controls."""
    saved = manifest.get("arguments")
    if not isinstance(saved, dict):
        raise ValueError("Run manifest is missing original arguments")
    values: dict[str, Any] = {}
    fields = {
        "online_backbone": str,
        "checkpoint_path": str,
        "backbone_prompt": str,
        "protocol": str,
        "context_transform": str,
        "backbone_layer": int,
        "backbone_lora_rank": int,
        "num_steps": int,
        "seed": int,
        "batch_size": int,
    }
    for name, expected_type in fields.items():
        if type(saved.get(name)) is not expected_type:
            raise ValueError(f"Missing or invalid saved run argument: {name}")
        values[name] = saved[name]
    alpha = cast(int | float, saved.get("backbone_lora_alpha"))
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Missing or invalid saved run argument: backbone_lora_alpha")
    values["backbone_lora_alpha"] = float(alpha)
    repo_root = Path(__file__).resolve().parents[2]
    for name in ("backbone_checkpoint", "backbone_lora_weights", "val_manifest", "eval2_manifest"):
        if name not in saved or (
            saved[name] is not None and (not isinstance(saved[name], str) or not saved[name])
        ):
            raise ValueError(f"Missing or invalid saved run argument: {name}")
        path = Path(saved[name]).expanduser() if saved[name] is not None else None
        values[name] = repo_root / path if path is not None and not path.is_absolute() else path
    if (
        not is_cosmos3(values["online_backbone"])
        or values["protocol"] not in ("protocol1", "scale100")
        or values["context_transform"] not in ("auto", "none", "pool2")
        or values["num_steps"] <= 0
        or values["batch_size"] <= 0
    ):
        raise ValueError("Isolated reevaluation requires a valid online Cosmos3 run configuration")
    policy = manifest.get("policy", {})
    if (
        policy.get("type") != "SmolExpertActionDecoder"
        or policy.get("action_dim") != ACTION_DIM
        or policy.get("action_horizon") != ACTION_HORIZON
        or policy.get("pretrained_source") != values["checkpoint_path"]
        or policy.get("num_steps") != values["num_steps"]
    ):
        raise ValueError("Saved SmolExpert head architecture/source does not match run arguments")
    checkpoint_source = Path(values["checkpoint_path"]).expanduser()
    if (repo_root / checkpoint_source).exists():
        values["checkpoint_path"] = str((repo_root / checkpoint_source).resolve())
    return argparse.Namespace(**values)


def _verified_run_artifact(run_dir: Path, record: Any, filename: str) -> tuple[Path, str]:
    if not isinstance(record, dict) or record.get("path") != filename:
        raise ValueError(f"Run manifest must record its own {filename}")
    digest = _require_sha256(record.get("sha256"), filename)
    path = run_dir / filename
    if path.resolve().parent != run_dir:
        raise ValueError(f"Run artifact must remain inside the source run: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Recorded run artifact not found: {path}")
    if sha256_file(path) != digest:
        raise ValueError(f"SHA-256 mismatch for recorded run artifact: {path}")
    return path, digest


def verify_reevaluation_samples(
    run_manifest: dict[str, Any], datasets: dict[str, UnifiedFeatureCacheDataset]
) -> dict[str, Any]:
    """Bind replacement data to the run's original, hash-verified ordered benchmarks."""
    records = run_manifest.get("datasets")
    if not isinstance(records, dict):
        raise ValueError("Run manifest lacks original evaluation dataset records")
    summary = {}
    anchor_fields = ("sample_id", "episode_index", "frame_index", "window_indices")
    for split in ("val", "eval2"):
        record = records.get(split)
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("source_path_hint"), str)
            or not record["source_path_hint"]
        ):
            raise ValueError(f"Missing original {split} manifest source_path_hint")
        path = Path(record["source_path_hint"]).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        path = path.resolve(strict=True)
        digest = _require_sha256(record.get("manifest_sha256"), f"original {split} manifest")
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for original {split} manifest: {path}")
        original_payload = json.loads(contents)
        if not isinstance(original_payload, dict) or record.get("metadata") != {
            key: value for key, value in original_payload.items() if key != "entries"
        }:
            raise ValueError(f"Original {split} manifest metadata does not match the run record")
        replacement = datasets[split]
        old_data = original_payload.get("dataset")
        new_data = replacement.payload.get("dataset")
        if (
            not isinstance(old_data, dict)
            or not isinstance(new_data, dict)
            or not all(
                isinstance(data.get(key), str) and data[key]
                for data in (old_data, new_data)
                for key in ("repo_id", "revision")
            )
        ):
            raise ValueError(f"Missing original/replacement {split} dataset identity")
        if {key: value for key, value in old_data.items() if key != "revision"} != {
            key: value for key, value in new_data.items() if key != "revision"
        } or replacement.dataset_id != old_data["repo_id"]:
            raise ValueError(
                f"Replacement {split} dataset identity changed; only revision metadata may differ"
            )
        if original_payload.get("subset") != replacement.payload.get("subset"):
            raise ValueError(f"Replacement {split} subset metadata changed")
        entries = original_payload.get("entries")
        if not isinstance(entries, list) or not entries or len(entries) != len(replacement):
            raise ValueError(f"Original/replacement {split} anchor counts differ or are missing")
        original_file_hashes: dict[str, str] = {}
        for index, (old_entry, new_entry) in enumerate(zip(entries, replacement.entries, strict=True)):
            for entry in (old_entry, new_entry):
                if (
                    not isinstance(entry, dict)
                    or not isinstance(entry.get("sample_id"), str)
                    or not entry["sample_id"]
                    or type(entry.get("episode_index")) is not int
                    or type(entry.get("frame_index")) is not int
                    or not isinstance(entry.get("window_indices"), list)
                    or len(entry["window_indices"]) != 5
                    or any(type(frame) is not int for frame in entry["window_indices"])
                ):
                    raise ValueError(f"Missing or invalid {split} anchor identity at position {index}")
            if any(old_entry[key] != new_entry[key] for key in anchor_fields):
                raise ValueError(f"Replacement {split} ordered anchor mismatch at position {index}")
            artifact_hash = _require_sha256(
                old_entry.get("safetensors_sha256"), f"original {split} artifact {index}"
            )
            filename = old_entry.get("safetensors")
            if not isinstance(filename, str) or not filename:
                raise ValueError(f"Missing original {split} artifact filename at position {index}")
            if filename in original_file_hashes and original_file_hashes[filename] != artifact_hash:
                raise ValueError(f"Conflicting original {split} artifact hashes: {filename}")
            original_file_hashes[filename] = artifact_hash
        original = UnifiedFeatureCacheDataset(path, context_transform=replacement.context_transform)
        if original.payload != original_payload:
            raise ValueError(f"Original {split} manifest changed during verification: {path}")
        for index in range(len(original)):
            old_item, new_item = original[index], replacement[index]
            for field in ("state", "action", "action_is_pad"):
                if not torch.equal(getattr(old_item, field), getattr(new_item, field)):
                    raise ValueError(f"Replacement {split} {field} mismatch for {old_item.sample_id}")
        summary[split] = {
            "original_manifest": {"path": str(path), "sha256": digest},
            "replacement_manifest": {
                "path": str(replacement.manifest_path),
                "sha256": sha256_file(replacement.manifest_path),
            },
            "dataset_id": old_data["repo_id"],
            "samples_verified": len(original),
            "ordered_anchor_fields": list(anchor_fields),
            "ordered_anchors_equal": True,
            "original_metadata_and_artifact_hashes_verified": True,
            "labels_equal": dict.fromkeys(("state", "action", "action_is_pad"), True),
            "revision_correction": {
                "old": old_data["revision"],
                "new": new_data["revision"],
                "changed": old_data["revision"] != new_data["revision"],
                "independently_verified": False,
            },
        }
    return summary


def write_new_eval_report(path: Path, payload: dict[str, Any]) -> None:
    """Publish a complete JSON file atomically, without replacing even a racing writer."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Same-directory hard linking is atomic and fails if the destination exists,
        # unlike rename/replace. It also refuses existing or dangling symlinks.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def evaluate_saved_run(cli: argparse.Namespace) -> int:
    """Evaluate verified caches with the original head/normalizer; write only a new report."""
    run_dir = cli.eval_run_dir.expanduser().resolve(strict=True)
    requested_report = cli.eval_report.expanduser().absolute()
    if requested_report.exists() or requested_report.is_symlink():
        raise FileExistsError(f"Evaluation report already exists: {requested_report}")
    report = requested_report.parent.resolve(strict=True) / requested_report.name
    if report.is_relative_to(run_dir):
        raise ValueError("Evaluation report must be outside the source run directory")
    manifest_path = run_dir / "run_manifest.json"
    manifest = _read_json_object(manifest_path)
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("status") != "completed"
        or manifest.get("trainer") != "scripts/video_vam/train_smolexpert.py"
    ):
        raise ValueError("Isolated reevaluation requires a completed train_smolexpert run manifest")
    manifest_sha = sha256_file(manifest_path)
    args = _restore_eval_run_args(manifest)
    for name in ("val_manifest", "eval2_manifest"):
        override = getattr(cli, name)
        if override is not None:
            setattr(args, name, override.expanduser().resolve())
        if getattr(args, name) is None:
            raise ValueError(f"Isolated dual reevaluation requires an explicit {name} cache")
    if cli.eval_batch_size_override is not None:
        args.batch_size = cli.eval_batch_size_override
    if args.batch_size <= 0:
        raise ValueError("Evaluation batch size must be positive")
    checkpoint_record = manifest.get("checkpoints", {}).get(cli.eval_checkpoint)
    checkpoint, checkpoint_sha = _verified_run_artifact(
        run_dir, checkpoint_record, f"{cli.eval_checkpoint}.safetensors"
    )
    normalizer_record = manifest.get("normalizer")
    normalizer_path, normalizer_sha = _verified_run_artifact(
        run_dir, normalizer_record, "normalizer.safetensors"
    )
    normalizer_record = cast(dict[str, Any], normalizer_record)
    if normalizer_record.get("metadata", {}).get("source_split") != "train":
        raise ValueError("Run normalizer must have recorded train-split provenance")
    identity, datasets = preflight_cosmos3_eval_caches(args)
    identity = cast(dict[str, Any], identity)
    recorded_identity = manifest.get("online_feature_identity")
    if recorded_identity is not None and recorded_identity != identity:
        raise ValueError(
            "Current Cosmos3 files do not match the online feature identity recorded by this run"
        )
    sample_verification = verify_reevaluation_samples(manifest, datasets)
    norm_sd = load_file(str(normalizer_path), device="cpu")
    normalizer = SmolVLANormalizer(
        state_mean=norm_sd["state_mean"],
        state_std=norm_sd["state_std"],
        action_mean=norm_sd["action_mean"],
        action_std=norm_sd["action_std"],
        eps=1e-8,
        source_split="train",
    )
    source_manifests = {
        split: {
            "path": str(dataset.manifest_path),
            "sha256": sha256_file(dataset.manifest_path),
            "dataset": dataset.payload["dataset"],
            "dataset_revision_verified": False,
            "samples": len(dataset),
            "sample_ids": [entry["sample_id"] for entry in dataset.entries],
            "episodes": sorted({entry["episode_index"] for entry in dataset.entries}),
            "provenance": dataset.payload["provenance"],
        }
        for split, dataset in datasets.items()
    }
    device = torch.device(cli.device)
    set_seed(args.seed)
    saved_ctx_dim = int(datasets["val"][0].context.shape[-1])
    decoder = SmolExpertActionDecoder.from_training_checkpoint(
        checkpoint,
        normalizer=normalizer,
        expert_checkpoint=args.checkpoint_path,
        device=device,
        num_steps=args.num_steps,
        input_channels=saved_ctx_dim,
    )
    results = {}
    for split, seed in (("val", args.seed), ("eval2", args.seed + 1000)):
        results[split] = evaluate_validation(
            decoder,
            datasets[split],
            device=device,
            batch_size=args.batch_size,
            num_steps=args.num_steps,
            seed=seed,
            val_flow_num_t=cli.val_flow_num_t,
        )
    original_val = manifest.get("datasets", {}).get("val", {}).get("metadata", {})
    try:
        validate_cosmos3_cache_identity(original_val, identity, source="original validation cache")
        original_selection_matches = True
    except ValueError:
        original_selection_matches = False
    limits = [
        "Original checkpoint selection is unchanged; reevaluation does not reselect the best head or repair early stopping.",
        "Revision corrections are reported, not independently authenticated against dataset snapshots. Ordered cached anchors and labels were verified against original manifests; RGB/video contents were not compared.",
        "Original dirty training code cannot be reconstructed from its commit alone.",
    ]
    if recorded_identity is None:
        limits.append(
            "Historical online adapter digest was not recorded by the original trainer; current file hashes do not prove training-time identity."
        )
    if not original_selection_matches:
        limits.append(
            "Original best was selected using cached validation features whose identity does not match or cannot be verified against the current online backbone."
        )
    payload = {
        "schema_version": 1,
        "mode": "isolated_smolexpert_reevaluation",
        "source_run": {"path": str(run_dir), "manifest_sha256": manifest_sha, "code": manifest.get("code")},
        "code": code_identity(Path(__file__).resolve().parents[2]),
        "checkpoint": {
            **checkpoint_record,
            "path": str(checkpoint),
            "sha256": checkpoint_sha,
            "role": cli.eval_checkpoint,
        },
        "normalizer": {
            "path": str(normalizer_path),
            "sha256": normalizer_sha,
            "metadata": normalizer_record["metadata"],
        },
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": str(device),
        "backbone": args.online_backbone,
        "protocol": args.protocol,
        "current_backbone_identity": identity,
        "evaluation_augmented": False,
        "seeds": {"val": args.seed, "eval2": args.seed + 1000},
        "source_manifests": source_manifests,
        "sample_verification": sample_verification,
        "original_selection_cache_matches_current_identity": original_selection_matches,
        "eval1_historical": results["val"],
        "eval2_new_benchmark": results["eval2"],
        "limitations": limits,
    }
    write_new_eval_report(report, payload)
    print(f"Reevaluation report written without modifying the source run: {report}")
    return 0


class _Stage2FeatureDataset:
    """Lightweight in-memory dataset wrapper for Stage-2 cached Cosmos 3 features."""

    def __init__(
        self,
        features: Tensor,
        states: Tensor,
        actions: Tensor,
        action_is_pad: Tensor,
        sample_ids: list[str],
        *,
        dataset_id: str,
        manifest_path: Path,
    ) -> None:
        self.features = features
        self.states = states
        self.actions = actions
        self.action_is_pad = action_is_pad
        self.sample_ids = sample_ids
        self.dataset_id = dataset_id
        self.manifest_path = manifest_path
        self.payload: dict[str, Any] = {"source": "stage2_cached_features", "repo_id": dataset_id}

    def __len__(self) -> int:
        return int(self.states.shape[0])

    def __getitem__(self, idx: int) -> UnifiedCacheItem:
        return UnifiedCacheItem(
            sample_id=self.sample_ids[idx],
            episode_index=0,
            frame_index=idx,
            context=self.features[idx],
            state=self.states[idx],
            action=self.actions[idx],
            action_is_pad=self.action_is_pad[idx],
        )


@torch.no_grad()
def dump_cosmos3_adapted_features(
    args: argparse.Namespace,
    *,
    backbone_extractor: Any,
    train_dataset: Any,
    val_dataset: Any,
    normalizer: SmolVLANormalizer,
    device: torch.device,
    pre_latents: Tensor | None,
    train_eps: tuple[int, ...],
    val_eps: tuple[int, ...],
) -> None:
    """Stage-1 Two-Stage Cosmos 3: run DiT forward-only and save [K, N, S_vis, D] bf16 features to disk."""
    dump_dir = Path(args.dump_features_dir).expanduser().resolve()
    dump_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    backbone_extractor.eval()

    n_train = len(train_dataset)
    n_val = len(val_dataset)
    req_k = max(1, int(getattr(args, "dump_aug_passes", 4)))
    dump_bs = max(int(args.batch_size), 16)

    # Probe feature shape once
    if pre_latents is not None:
        k_passes = min(req_k, int(pre_latents.shape[0]))
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            probe_lat = pre_latents[0, :1].to(device=device, non_blocking=True)
            probe_feat = backbone_extractor.forward_transformer_blocks(probe_lat)[args.backbone_layer]
    else:
        k_passes = req_k if args.augment else 1
        item0 = train_dataset[0]
        raw0 = item0.rgb.unsqueeze(0).to(device=device)
        rgb0 = unaugmented_temporal_window_gpu(raw0)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            if hasattr(backbone_extractor, "encode_latents") and hasattr(
                backbone_extractor, "forward_transformer_blocks"
            ):
                lat0 = backbone_extractor.encode_latents(rgb0)
                probe_feat = backbone_extractor.forward_transformer_blocks(lat0)[args.backbone_layer]
            else:
                probe_feat = backbone_extractor.extract(rgb_frames=rgb0).features

    s_vis, d_feat = int(probe_feat.shape[1]), int(probe_feat.shape[2])
    train_feat_shape = (k_passes, n_train, s_vis, d_feat)
    train_gb = (k_passes * n_train * s_vis * d_feat * 2) / (1024**3)
    print(
        f"[two-stage] Dumping Stage-1 Cosmos 3 features to {dump_dir}: "
        f"train={train_feat_shape} ({train_gb:.2f} GB bf16), val=({n_val}, {s_vis}, {d_feat})",
        flush=True,
    )

    train_feats = torch.empty(train_feat_shape, dtype=torch.bfloat16, device="cpu")
    for p_i in range(k_passes):
        t_pass = time.perf_counter()
        for s in range(0, n_train, dump_bs):
            e = min(n_train, s + dump_bs)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                if pre_latents is not None:
                    lat_b = pre_latents[p_i, s:e].to(device=device, non_blocking=True)
                    feat_b = backbone_extractor.forward_transformer_blocks(lat_b)[args.backbone_layer]
                else:
                    batch_items = [train_dataset[i] for i in range(s, e)]
                    raw_rgb = torch.stack([it.rgb.to(device=device, non_blocking=True) for it in batch_items])
                    if p_i == 0 or not args.augment:
                        rgb_in = unaugmented_temporal_window_gpu(raw_rgb)
                    elif getattr(args, "aug_strategy", "physics") == "physics":
                        rgb_in = physics_augment_temporal_window_gpu(raw_rgb)
                    else:
                        rgb_in = augment_temporal_window_gpu(
                            raw_rgb, spatial_crop=getattr(args, "spatial_crop", False)
                        )
                    if hasattr(backbone_extractor, "encode_latents") and hasattr(
                        backbone_extractor, "forward_transformer_blocks"
                    ):
                        lat_b = backbone_extractor.encode_latents(rgb_in)
                        feat_b = backbone_extractor.forward_transformer_blocks(lat_b)[args.backbone_layer]
                    else:
                        feat_b = torch.cat(
                            [
                                backbone_extractor.extract(rgb_frames=rgb_in[j : j + 1]).features
                                for j in range(rgb_in.shape[0])
                            ],
                            dim=0,
                        )
            train_feats[p_i, s:e] = feat_b.to(dtype=torch.bfloat16).cpu()
        print(
            f"[two-stage] Dumped train pass {p_i + 1}/{k_passes} ({n_train} frames) in {time.perf_counter() - t_pass:.1f}s",
            flush=True,
        )

    # Tabular train tensors
    if getattr(train_dataset, "_tabular_preloaded", False):
        tr_states = torch.stack(train_dataset._ram_states, dim=0).to(dtype=torch.float32).contiguous()
        tr_actions = torch.stack(train_dataset._ram_actions, dim=0).to(dtype=torch.float32).contiguous()
        tr_pad = torch.stack(train_dataset._ram_paddings, dim=0).to(dtype=torch.bool).contiguous()
        tr_weights = torch.tensor(train_dataset._ram_sample_weights, dtype=torch.float32).contiguous()
    else:
        tr_items = [train_dataset[i] for i in range(n_train)]
        tr_states = torch.stack([it.state for it in tr_items], dim=0).to(dtype=torch.float32).contiguous()
        tr_actions = torch.stack([it.action for it in tr_items], dim=0).to(dtype=torch.float32).contiguous()
        tr_pad = torch.stack([it.action_is_pad for it in tr_items], dim=0).to(dtype=torch.bool).contiguous()
        tr_weights = torch.tensor(
            [float(getattr(it, "sample_weight", 1.0)) for it in tr_items], dtype=torch.float32
        ).contiguous()

    # Dump validation features (clean pass 0)
    val_feats = torch.empty((n_val, s_vis, d_feat), dtype=torch.bfloat16, device="cpu")
    val_states_list: list[Tensor] = []
    val_actions_list: list[Tensor] = []
    val_pad_list: list[Tensor] = []
    val_sample_ids: list[str] = []
    for s in range(0, n_val, dump_bs):
        e = min(n_val, s + dump_bs)
        batch_items = [val_dataset[i] for i in range(s, e)]
        for it in batch_items:
            val_states_list.append(it.state.cpu().to(dtype=torch.float32))
            val_actions_list.append(it.action.cpu().to(dtype=torch.float32))
            val_pad_list.append(it.action_is_pad.cpu().to(dtype=torch.bool))
            val_sample_ids.append(str(it.sample_id))
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            if batch_items[0].context is not None:
                feat_v = torch.stack([it.context for it in batch_items]).to(dtype=torch.bfloat16)
            else:
                raw_rgb = torch.stack([it.rgb.to(device=device, non_blocking=True) for it in batch_items])
                rgb_in = unaugmented_temporal_window_gpu(raw_rgb)
                if hasattr(backbone_extractor, "encode_latents") and hasattr(
                    backbone_extractor, "forward_transformer_blocks"
                ):
                    lat_v = backbone_extractor.encode_latents(rgb_in)
                    feat_v = backbone_extractor.forward_transformer_blocks(lat_v)[args.backbone_layer]
                else:
                    feat_v = torch.cat(
                        [
                            backbone_extractor.extract(rgb_frames=rgb_in[j : j + 1]).features
                            for j in range(rgb_in.shape[0])
                        ],
                        dim=0,
                    )
        val_feats[s:e] = feat_v.to(dtype=torch.bfloat16).cpu()

    # Atomic binary + safetensors writes
    tr_bin = dump_dir / "train_features.bf16.bin"
    tr_tmp = dump_dir / "train_features.bf16.tmp"
    train_feats.contiguous().view(torch.uint16).numpy().tofile(tr_tmp)
    tr_tmp.replace(tr_bin)

    va_bin = dump_dir / "val_features.bf16.bin"
    va_tmp = dump_dir / "val_features.bf16.tmp"
    val_feats.contiguous().view(torch.uint16).numpy().tofile(va_tmp)
    va_tmp.replace(va_bin)

    save_file(
        {
            "states": tr_states,
            "actions": tr_actions,
            "action_is_pad": tr_pad,
            "sample_weights": tr_weights,
        },
        str(dump_dir / "train_tabular.safetensors"),
    )
    save_file(
        {
            "states": torch.stack(val_states_list, dim=0).contiguous(),
            "actions": torch.stack(val_actions_list, dim=0).contiguous(),
            "action_is_pad": torch.stack(val_pad_list, dim=0).contiguous(),
        },
        str(dump_dir / "val_tabular.safetensors"),
    )
    save_file(
        normalizer.state_dict(),
        str(dump_dir / "normalizer.safetensors"),
        metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
    )

    meta = {
        "schema_version": 1,
        "dtype": "bfloat16",
        "train_features_shape": list(train_feat_shape),
        "val_features_shape": [n_val, s_vis, d_feat],
        "backbone": args.backbone,
        "online_backbone": args.online_backbone,
        "backbone_layer": int(args.backbone_layer),
        "backbone_checkpoint": str(args.backbone_checkpoint) if args.backbone_checkpoint else None,
        "backbone_lora_weights": str(args.backbone_lora_weights) if args.backbone_lora_weights else None,
        "backbone_lora_rank": args.backbone_lora_rank,
        "backbone_lora_alpha": args.backbone_lora_alpha,
        "backbone_lora_dora": bool(getattr(args, "backbone_lora_dora", False)),
        "backbone_prompt": args.backbone_prompt,
        "backbone_fps": (
            float(backbone_extractor.config.fps)
            if hasattr(backbone_extractor, "config") and hasattr(backbone_extractor.config, "fps")
            else float(getattr(args, "backbone_fps", 30.0) or 30.0)
        ),
        "dataset_repo_id": args.dataset_repo_id,
        "dataset_revision": args.dataset_revision,
        "protocol": args.protocol,
        "train_episodes": list(train_eps),
        "val_episodes": list(val_eps),
        "history_size": int(args.history_size),
        "history_stride": int(args.history_stride),
        "image_height": int(getattr(args, "image_height", 480)),
        "image_width": int(getattr(args, "image_width", 640)),
        "delta_actions": bool(args.delta_actions),
        "state_feature_groups": str(args.state_feature_groups),
        "val_sample_ids": val_sample_ids,
    }
    atomic_write_json(dump_dir / "metadata.json", meta)
    print(
        f"[two-stage] Stage-1 feature dump complete in {time.perf_counter() - t0:.1f}s -> {dump_dir}",
        flush=True,
    )


def run_stage2_cached_features_training(args: argparse.Namespace) -> int:
    """Stage-2 Two-Stage Cosmos 3: train pure SmolExpert on dumped bf16 features without loading DiT/VAE."""
    feat_dir = Path(args.cached_features_dir).expanduser().resolve()
    meta_path = feat_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Stage-2 cached features metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    set_seed(args.seed)

    if args.output_dir.exists():
        existing_files = list(args.output_dir.iterdir())
        if existing_files:
            if not args.overwrite:
                raise FileExistsError(
                    f"Output directory {args.output_dir} is not empty (contains {len(existing_files)} files). "
                    f"Pass --overwrite to overwrite own artifacts."
                )
            clean_own_artifacts(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    tr_shape = tuple(int(x) for x in meta["train_features_shape"])
    va_shape = tuple(int(x) for x in meta["val_features_shape"])
    tr_raw = np.memmap(feat_dir / "train_features.bf16.bin", dtype=np.uint16, mode="r", shape=tr_shape)
    va_raw = np.fromfile(feat_dir / "val_features.bf16.bin", dtype=np.uint16).reshape(va_shape)
    train_feats = torch.from_numpy(tr_raw).view(torch.bfloat16)
    val_feats = torch.from_numpy(va_raw).view(torch.bfloat16)

    tr_tab = load_file(str(feat_dir / "train_tabular.safetensors"), device="cpu")
    va_tab = load_file(str(feat_dir / "val_tabular.safetensors"), device="cpu")

    train_states_gpu = tr_tab["states"].to(device=device, dtype=torch.float32).contiguous()
    train_actions_gpu = tr_tab["actions"].to(device=device, dtype=torch.float32).contiguous()
    train_paddings_gpu = tr_tab["action_is_pad"].to(device=device, dtype=torch.bool).contiguous()
    use_weights = args.critical_weight != 1.0 or args.idle_weight != 1.0
    train_weights_gpu = (
        tr_tab["sample_weights"].to(device=device, dtype=torch.float32).contiguous()
        if (use_weights and "sample_weights" in tr_tab)
        else None
    )

    feat_gb = train_feats.numel() * 2 / (1024**3)
    feats_on_gpu = False
    if device.type == "cuda" and getattr(args, "gpu_resident_latents", True) and feat_gb < 5.5:
        try:
            train_feats = train_feats.to(device=device)
            feats_on_gpu = True
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            feats_on_gpu = False
    if not feats_on_gpu and device.type == "cuda" and feat_gb <= 10.0:
        train_feats = train_feats.pin_memory()

    print(
        f"[stage2] Loaded cached features in {time.perf_counter() - t_load:.2f}s: "
        f"train={tr_shape} ({feat_gb:.2f} GB on {'cuda' if feats_on_gpu else 'pinned-cpu'}), val={va_shape}",
        flush=True,
    )

    norm_src = (
        args.normalizer_path
        if (args.normalizer_path and args.normalizer_path.is_file())
        else (feat_dir / "normalizer.safetensors")
    )
    if norm_src.is_file():
        norm_sd = load_file(str(norm_src), device="cpu")
        normalizer = SmolVLANormalizer(
            state_mean=norm_sd["state_mean"],
            state_std=norm_sd["state_std"],
            action_mean=norm_sd["action_mean"],
            action_std=norm_sd["action_std"],
            eps=1e-8,
            source_split="train",
        )
    else:
        act_for_norm = tr_tab["actions"].clone()
        if args.delta_actions:
            act_for_norm[:, :, :5] = act_for_norm[:, :, :5] - tr_tab["states"][:, None, :5]
        normalizer = SmolVLANormalizer.from_training_tensors(
            state=tr_tab["states"],
            action=act_for_norm,
            action_is_pad=tr_tab["action_is_pad"],
        )
    save_file(
        normalizer.state_dict(),
        str(args.output_dir / "normalizer.safetensors"),
        metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
    )

    k_passes, n_train, _s_vis, input_channels = tr_shape
    val_dataset = _Stage2FeatureDataset(
        features=val_feats,
        states=va_tab["states"],
        actions=va_tab["actions"],
        action_is_pad=va_tab["action_is_pad"],
        sample_ids=list(meta.get("val_sample_ids", [f"val-{i:06d}" for i in range(va_shape[0])])),
        dataset_id=str(meta.get("dataset_repo_id") or "stage2"),
        manifest_path=meta_path,
    )

    if args.dry_run:
        decoder = build_synthetic_tiny_decoder(
            input_channels=input_channels, normalizer=normalizer, device=device
        )
    else:
        decoder = SmolExpertActionDecoder.from_pretrained(
            args.checkpoint_path,
            normalizer=normalizer,
            device=device,
            num_steps=args.num_steps,
            input_channels=input_channels,
        )
    decoder._delta_actions = bool(args.delta_actions)
    if args.model_checkpoint and args.model_checkpoint.is_file():
        warm_sd = {k.replace("model.", ""): v for k, v in load_file(str(args.model_checkpoint)).items()}
        decoder.load_state_dict(warm_sd)

    if getattr(args, "triton_kernels", True) and device.type == "cuda":
        from lerobot.policies.vam.triton_kernels import patch_model_with_triton_kernels

        triton_counts = patch_model_with_triton_kernels(decoder)
        print(f"[stage2] Patched SmolExpert with fused Triton kernels: {triton_counts}", flush=True)

    trainable_params = [p for p in decoder.parameters() if p.requires_grad]
    if args.optimizer == "muon":
        optimizer: torch.optim.Optimizer = build_muon_adamw_optimizer(
            decoder.named_parameters(),
            lr=args.lr,
            muon_lr=args.muon_lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )

    scheduler = build_scheduler(
        optimizer,
        scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
    )
    ema = PowerLawEMA(trainable_params, max_decay=args.ema_max_decay) if args.use_ema else None
    early_stopping = EarlyStoppingTracker(
        patience=args.patience,
        min_steps=args.min_steps,
        min_delta=float(getattr(args, "min_delta", 0.0)),
        mode="max" if args.select_metric == "val_dir_cos" else "min",
    )

    compile_mode = getattr(args, "compile_mode", "reduce-overhead")
    if args.compile_loss and device.type == "cuda" and not args.dry_run:
        print(f"[stage2] Compiling flow_matching_loss with mode='{compile_mode}'...", flush=True)
        flow_matching_loss_fn = torch.compile(decoder.flow_matching_loss, mode=compile_mode)
    else:
        flow_matching_loss_fn = decoder.flow_matching_loss

    run_manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "trainer": "scripts/video_vam/train_smolexpert.py",
        "mode": "stage2_cached_features",
        "source_features_dir": str(feat_dir),
        "source_metadata": {k: v for k, v in meta.items() if k != "val_sample_ids"},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    atomic_write_json(args.output_dir / "run_manifest.json", run_manifest)

    decoder.train()
    opt_step = 0
    best_checkpoint_path = args.output_dir / "best.safetensors"
    tok_drop_p = float(getattr(args, "feature_token_dropout", 0.05))
    feat_jitter_std = float(getattr(args, "feature_jitter_std", 0.01))
    num_flow_t = max(1, int(getattr(args, "num_flow_timesteps", 1)))
    use_cudagraph_mark = bool(
        args.compile_loss and device.type == "cuda" and not args.dry_run and compile_mode == "reduce-overhead"
    )
    log_interval = max(1, min(200, args.val_every // 5))
    log_loss_accum = torch.zeros((), device=device, dtype=torch.float32)
    log_steps = 0
    start_time = time.time()
    t_log = time.perf_counter()

    print(
        f"[stage2] Starting Stage-2 SmolExpert training: max_steps={args.max_steps}, BS={args.batch_size}, "
        f"K_flow={num_flow_t}, opt={args.optimizer}, ema={args.use_ema}, tok_drop={tok_drop_p}, jitter={feat_jitter_std}",
        flush=True,
    )

    while opt_step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        for _micro in range(args.grad_accum_steps):
            p_idx = random.randrange(k_passes) if k_passes > 1 else 0
            if feats_on_gpu:
                b_idx_t = torch.randint(0, n_train, (args.batch_size,), device=device)
                contexts = train_feats[p_idx, b_idx_t]
            else:
                b_idx_cpu = torch.randint(0, n_train, (args.batch_size,))
                b_idx_t = b_idx_cpu.to(device=device, non_blocking=True)
                contexts = train_feats[p_idx, b_idx_cpu].to(device=device, non_blocking=True)

            if tok_drop_p > 0.0:
                drop_mask = torch.rand((contexts.shape[0], contexts.shape[1], 1), device=device) < tok_drop_p
                contexts = contexts.masked_fill(drop_mask, 0.0)
            if feat_jitter_std > 0.0:
                contexts = contexts + torch.randn_like(contexts) * feat_jitter_std

            states = train_states_gpu[b_idx_t]
            actions = train_actions_gpu[b_idx_t]
            action_is_pad = train_paddings_gpu[b_idx_t]
            sample_w = train_weights_gpu[b_idx_t] if train_weights_gpu is not None else None
            states, actions_out = apply_calibration_and_dropout(
                states,
                actions,
                delta_actions=bool(args.delta_actions),
                offset_aug_deg=float(args.state_offset_aug_deg),
                state_dropout_prob=float(args.state_dropout_prob),
            )
            assert actions_out is not None
            actions = actions_out

            if use_cudagraph_mark:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                loss_kwargs: dict[str, Any] = {
                    "state": states,
                    "action": actions,
                    "context": contexts,
                    "action_is_pad": action_is_pad,
                    "sample_weight": sample_w,
                }
                if num_flow_t > 1:
                    loss_kwargs["num_flow_timesteps"] = num_flow_t
                loss = flow_matching_loss_fn(**loss_kwargs)
            (loss / args.grad_accum_steps).backward()
            log_loss_accum = log_loss_accum + loss.detach().float() / args.grad_accum_steps

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        scheduler.step()
        opt_step += 1
        if ema is not None:
            ema.update(opt_step)
        log_steps += 1

        if opt_step % log_interval == 0 or opt_step == 1 or opt_step == args.max_steps:
            avg_loss = float((log_loss_accum / max(1, log_steps)).item())
            dt_win = max(1e-6, time.perf_counter() - t_log)
            sps = log_steps / dt_win
            eff_smp = sps * args.batch_size * args.grad_accum_steps * num_flow_t
            print(
                f"[stage2] Step {opt_step}/{args.max_steps} | Loss: {avg_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e} | {sps:.1f} step/s ({eff_smp:.0f} flow-smp/s) | "
                f"Elapsed: {time.time() - start_time:.1f}s",
                flush=True,
            )
            log_loss_accum.zero_()
            log_steps = 0
            t_log = time.perf_counter()

        max_sec = getattr(args, "max_train_seconds", None)
        time_limit_reached = max_sec is not None and (time.time() - start_time) >= float(max_sec)
        if opt_step % args.val_every == 0 or opt_step == args.max_steps or time_limit_reached:
            ema_ctx = ema.average_parameters() if ema is not None else contextlib.nullcontext()
            with ema_ctx:
                val_metrics = evaluate_validation(
                    decoder,
                    val_dataset,
                    device=device,
                    batch_size=args.batch_size,
                    num_steps=args.num_steps,
                    seed=args.seed,
                    val_flow_num_t=args.val_flow_num_t,
                )
                select_val = float(val_metrics[args.select_metric])
                is_best = early_stopping.update(select_val, opt_step)
                if is_best:
                    save_weights_artifact(
                        args.output_dir,
                        "best",
                        decoder.state_dict(),
                        opt_step,
                        run_manifest,
                        metric=select_val,
                    )
                    best_meta = {
                        "step": opt_step,
                        "select_metric": args.select_metric,
                        "val_rmse": float(val_metrics["val_rmse"]),
                        "val_h1": float(val_metrics["val_h1"]),
                        "val_first5": float(val_metrics["val_first5"]),
                        "val_first5_pooled_rmse": float(val_metrics["val_first5_pooled_rmse"]),
                        "arm_rmse_deg": float(val_metrics["arm_rmse_deg"]),
                        "gripper_rmse": float(val_metrics["gripper_rmse"]),
                        "val_dir_cos": float(val_metrics["val_dir_cos"]),
                        "val_flow_loss": float(val_metrics["val_flow_loss"]),
                        "backbone": meta.get("backbone", args.backbone),
                        "protocol": meta.get("protocol", args.protocol),
                        "train_episodes": meta.get("train_episodes", []),
                        "val_episodes": meta.get("val_episodes", []),
                    }
                    (args.output_dir / "best_metrics.json").write_text(json.dumps(best_meta, indent=2) + "\n")
            marker = f" *** BEST ({args.select_metric}) ***" if is_best else ""
            print(
                f"[stage2 Eval @ {opt_step}] Val Loss: {val_metrics['val_flow_loss']:.4f} | "
                f"RMSE: {val_metrics['val_rmse']:.3f} (Arm: {val_metrics['arm_rmse_deg']:.3f}°, "
                f"Grip: {val_metrics['gripper_rmse']:.3f}) | H1: {val_metrics['val_h1']:.3f} | "
                f"First-5: {val_metrics['val_first5']:.3f} | DirCos: {val_metrics['val_dir_cos']:.3f}{marker}",
                flush=True,
            )
            with open(args.output_dir / "metrics.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": opt_step, **val_metrics, "is_best": is_best}) + "\n")
            decoder.train()
            t_log = time.perf_counter()
            if early_stopping.should_stop or time_limit_reached:
                break

    total_time = time.time() - start_time
    ema_ctx = ema.average_parameters() if ema is not None else contextlib.nullcontext()
    with ema_ctx:
        save_weights_artifact(args.output_dir, "last", decoder.state_dict(), opt_step, run_manifest)

    if best_checkpoint_path.is_file():
        decoder.load_state_dict(load_file(str(best_checkpoint_path)))
    final_eval = evaluate_validation(
        decoder,
        val_dataset,
        device=device,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        seed=args.seed,
        val_flow_num_t=args.val_flow_num_t,
    )
    summary = {
        "status": "completed",
        "mode": "stage2_cached_features",
        "total_steps": opt_step,
        "best_step": early_stopping.best_step,
        "select_metric": args.select_metric,
        "best_select_metric": early_stopping.best_metric,
        "best_val_rmse": float(final_eval["val_rmse"]),
        "best_val_first5": float(final_eval["val_first5"]),
        "best_val_flow_loss": float(final_eval["val_flow_loss"]),
        "total_time_seconds": total_time,
        "num_flow_timesteps": num_flow_t,
        "optimizer": args.optimizer,
        "use_ema": args.use_ema,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    run_manifest["status"] = "completed"
    atomic_write_json(args.output_dir / "run_manifest.json", run_manifest)

    backend_val = str(meta.get("online_backbone") or meta.get("backbone") or "cosmos3_edge")
    deployment_cfg: dict[str, Any] = {
        "type": "video_vam",
        "backend": backend_val,
        "device": "cuda",
        "input_features": {
            "observation.images.front": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.state": {"type": "STATE", "shape": [int(normalizer.state_mean.shape[0])]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [int(normalizer.action_mean.shape[0])]}},
        "camera_key": "observation.images.front",
        "action_seed": 0,
        "online_trained": True,
        "online_backbone": backend_val,
        "cosmos3_checkpoint": meta.get("backbone_checkpoint")
        or str(_default_cosmos3_checkpoint(backend_val)),
        "cosmos3_layer": int(meta.get("backbone_layer", 20)),
        "cosmos3_lora_weights": meta.get("backbone_lora_weights"),
        "cosmos3_lora_rank": meta.get("backbone_lora_rank"),
        "cosmos3_lora_alpha": meta.get("backbone_lora_alpha"),
        "cosmos3_lora_use_dora": bool(meta.get("backbone_lora_dora", False)),
        "cosmos3_prompt": meta.get("backbone_prompt", args.backbone_prompt),
        "cosmos3_fps": float(meta.get("backbone_fps", 30.0)),
        "cosmos3_image_height": int(meta.get("image_height", 480)),
        "cosmos3_image_width": int(meta.get("image_width", 640)),
        "history_size": int(meta.get("history_size", 1)),
        "history_stride": int(meta.get("history_stride", 1)),
        "delta_actions": bool(args.delta_actions),
        "state_dim": int(normalizer.state_mean.shape[0]),
        "state_feature_groups": str(meta.get("state_feature_groups", args.state_feature_groups)),
    }
    (args.output_dir / "config.json").write_text(json.dumps(deployment_cfg, indent=2) + "\n")
    print(
        f"[stage2] Training finished in {total_time:.1f}s. Summary written to {args.output_dir}", flush=True
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cached_features_dir is not None:
        return run_stage2_cached_features_training(args)
    if args.eval_run_dir is not None:
        return evaluate_saved_run(args)
    if args.eval_only and is_cosmos3(args.online_backbone):
        raise ValueError("Online Cosmos3 reevaluation requires --eval-run-dir and --eval-report")
    cosmos3_identity, cosmos3_datasets = preflight_cosmos3_eval_caches(args)
    global _TARGET_IMAGE_HW
    img_h = int(getattr(args, "image_height", 480))
    img_w = int(getattr(args, "image_width", 640))
    _TARGET_IMAGE_HW = (img_h, img_w) if (img_h != 480 or img_w != 640) else None
    if _TARGET_IMAGE_HW is not None:
        print(f"Resizing online backbone inputs on GPU to {img_h}x{img_w}...", flush=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    set_seed(args.seed)

    effective_protocol = args.protocol
    is_online = args.online_backbone is not None
    if is_online:
        args.backbone = args.online_backbone

    print("=== Unified SmolExpert Action Policy Trainer ===")
    print(f"Backbone: {args.backbone}")
    print(f"Device: {device}")
    print(f"Protocol: {effective_protocol}")
    print(f"Online Mode: {is_online} (Augment: {args.augment})")
    print(f"Output Directory: {args.output_dir}")

    kinematics: Any | None = None
    if getattr(args, "use_cartesian_actions", False):
        from lerobot.model.kinematics import RobotKinematics

        urdf_file = args.urdf_path if args.urdf_path.is_absolute() else (REPO_ROOT / args.urdf_path)
        kinematics = RobotKinematics(str(urdf_file), target_frame_name="gripper_frame_link")
        kinematics.solver.enable_joint_limits(False)
        print(f"Enabled Cartesian end-effector actions + IK (URDF: {urdf_file})")

    # Output directory safety check
    if not args.eval_only:
        if args.train_manifest is None and not is_online:
            raise ValueError("--train-manifest is required for offline training.")
        if args.output_dir.exists():
            existing_files = list(args.output_dir.iterdir())
            if existing_files:
                if not args.overwrite:
                    raise FileExistsError(
                        f"Output directory {args.output_dir} is not empty (contains {len(existing_files)} files). "
                        f"Pass --overwrite to overwrite own artifacts."
                    )
                clean_own_artifacts(args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validation & Split Enforcement Guard
    train_eps: tuple[int, ...] = ()
    val_eps: tuple[int, ...] = ()
    eval2_eps: tuple[int, ...] = ()
    require_identity = args.require_identity or (not args.dry_run)

    if is_online:
        if effective_protocol == "scale100":
            train_eps = tuple(sorted(list(range(32)) + list(range(40, 90))))
            val_eps = tuple(range(32, 40))
            eval2_eps = tuple(range(90, 100))
            if args.dataset_repo_id is None:
                args.dataset_repo_id = "Orellius/cube_out_of_box_v2"
            if args.dataset_repo_id == "Orellius/cube_out_of_box_v2" and args.dataset_revision is None:
                args.dataset_revision = SCALE100_V2_REVISION
            if args.dataset_root is None:
                args.dataset_root = Path(
                    f"/home/anton/.cache/huggingface/lerobot/hub/datasets--Orellius--cube_out_of_box_v2/snapshots/{SCALE100_V2_REVISION}"
                )
        else:
            train_eps = tuple(range(32))
            val_eps = tuple(range(32, 40))

        if args.train_episodes is not None:
            train_eps = parse_episodes(args.train_episodes)
        if args.val_episodes is not None:
            val_eps = parse_episodes(args.val_episodes)
        overlap = set(train_eps) & (set(val_eps) | set(eval2_eps))
        if overlap:
            raise ValueError(f"Train/eval episode overlap is forbidden: {sorted(overlap)}")

        dataset_contract = CUBE_OUT_OF_BOX_CONTRACT
        if args.dataset_repo_id and args.dataset_repo_id != CUBE_OUT_OF_BOX_CONTRACT.repo_id:
            from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
            from lerobot.datasets.vam.config import VideoVAMDatasetConfig

            if args.dataset_revision is None and args.dataset_root is None:
                raise ValueError(
                    f"--dataset-revision (a commit sha) is required for non-canonical dataset "
                    f"{args.dataset_repo_id}; unpinned 'main' makes results irreproducible."
                )
            ds_rev = None if args.dataset_root is not None else args.dataset_revision
            meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root, revision=ds_rev)
            task_str = args.backbone_prompt
            if getattr(meta, "tasks", None) is not None and len(meta.tasks) > 0:
                task_str = meta.tasks.index[0] if hasattr(meta.tasks, "index") else str(meta.tasks[0])
            dataset_contract = VideoVAMDatasetConfig(
                repo_id=args.dataset_repo_id,
                revision=args.dataset_revision or "local",
                fps=meta.fps,
                total_episodes=meta.total_episodes,
                total_frames=meta.total_frames,
                task=task_str,
            )
        elif args.dataset_repo_id is None:
            args.dataset_repo_id = "hubnemo/cube_out_of_box_dataset"
            if args.dataset_root is None:
                args.dataset_root = Path("/home/anton/.cache/video-vam/cube-out-of-box-dataset")

        print(f"Online Backbone ({args.online_backbone}) Split Protocol ({effective_protocol}) Verified:")
        print(f"  Train episodes ({len(train_eps)}): {list(train_eps)}")
        print(f"  Val episodes   ({len(val_eps)}): {list(val_eps)}")
        print(f"  Dataset Repo ID: {args.dataset_repo_id}")
        print(f"  Train Stride: {args.train_stride}")
        print(f"  Augmentation: {'ENABLED' if args.augment else 'DISABLED'}")

        # No cross-run auto-discovery of evaluation caches: a cache built with a different LoRA,
        # alpha or sigma silently evaluates a different feature space. Without explicit manifests the
        # online extractor itself is used for validation (see OnlineVideoDataset below).
        if not is_cosmos3(args.online_backbone):
            for name in ("val_manifest", "eval2_manifest"):
                path = getattr(args, name)
                if path is None:
                    continue
                if args.dry_run:
                    print(f"[dry-run] Skipping online feature-identity check for {name}: {path}")
                else:
                    validate_online_eval_cache_identity(Path(path), args, source=name)

    elif args.train_manifest is not None:
        with open(args.val_manifest, encoding="utf-8") as f:
            val_manifest_data = json.load(f)
        print("Loading manifests:")
        print(f"  Train: {args.train_manifest}")
        print(f"  Val:   {args.val_manifest}")
        with open(args.train_manifest, encoding="utf-8") as f:
            train_manifest_data = json.load(f)

        loaded_split = None
        if args.split is not None:
            from lerobot.policies.vam.vam_split import load_vam_split

            loaded_split = load_vam_split(args.split, args.train_manifest, allow_partial=True)

        # Strictly enforce Split Protocol (Prevent Data Leakage!)
        train_eps, val_eps = validate_manifests_for_protocol(
            train_manifest_data,
            val_manifest_data,
            split=loaded_split,
            allow_subset=True,
            protocol=effective_protocol,
            require_identity=require_identity,
        )
        print(f"Protocol ({effective_protocol}) Verification PASSED.")
        print(f"  Train episodes ({len(train_eps)}): {list(train_eps)}")
        print(f"  Val episodes   ({len(val_eps)}): {list(val_eps)}")
    else:
        with open(args.val_manifest, encoding="utf-8") as f:
            val_manifest_data = json.load(f)
        from lerobot.policies.vam.base.split_guard import extract_episodes_from_manifest

        val_eps = tuple(sorted(extract_episodes_from_manifest(val_manifest_data)))
        if not set(val_eps) <= set(range(32, 40)):
            raise ValueError("Historical evaluation requires episodes 32..39")
        print(f"Eval-only Val episodes ({len(val_eps)}): {list(val_eps)}")

    # Auto-discover Eval-Set 2 (V2 held-out) if not explicitly supplied (offline mode)
    if not is_online and args.eval2_manifest is None and args.val_manifest is not None:
        val_p = Path(args.val_manifest).resolve()
        candidate1 = val_p.parent.parent / "eval2/manifest.json"
        # Only the sibling split of the same cache build is safe to auto-discover.
        if candidate1.is_file():
            args.eval2_manifest = str(candidate1)
            print(f"Auto-discovered Eval-Set 2 manifest: {args.eval2_manifest}")

    parsed_history_offsets = parse_history_offsets(getattr(args, "history_offsets", ""))
    eval2_dataset: Any = None
    if args.eval2_manifest is not None and Path(args.eval2_manifest).is_file():
        print(f"  Eval-2 manifest: {args.eval2_manifest}")
        eval2_dataset = cosmos3_datasets.get("eval2")
        if eval2_dataset is None:
            eval2_dataset = UnifiedFeatureCacheDataset(
                args.eval2_manifest, context_transform=args.context_transform
            )
        if not eval2_eps:
            from lerobot.policies.vam.base.split_guard import extract_episodes_from_manifest

            eval2_eps = tuple(
                sorted(extract_episodes_from_manifest(_read_json_object(Path(args.eval2_manifest))))
            )
        print(f"Eval-Set 2 Verification PASSED ({len(eval2_dataset)} samples).")
    elif is_online and effective_protocol == "scale100":
        eval2_dataset = OnlineVideoDataset(
            repo_id=args.dataset_repo_id,
            root=args.dataset_root,
            episodes=eval2_eps,
            stride=20,
            contract=dataset_contract,
            history_size=args.history_size,
            history_stride=args.history_stride,
            history_offsets=parsed_history_offsets,
            state_feature_groups=args.state_feature_groups,
        )
        print(f"Eval-Set 2 Online Dataset Initialized ({len(eval2_dataset)} samples).")

    # 2. Build Datasets
    val_dataset: Any = None
    if args.val_manifest is not None and Path(args.val_manifest).is_file():
        val_dataset = cosmos3_datasets.get("val")
        if val_dataset is None:
            val_dataset = UnifiedFeatureCacheDataset(
                args.val_manifest, context_transform=args.context_transform
            )
    elif is_online:
        val_dataset = OnlineVideoDataset(
            repo_id=args.dataset_repo_id,
            root=args.dataset_root,
            episodes=val_eps,
            stride=20,
            contract=dataset_contract,
            history_size=args.history_size,
            history_stride=args.history_stride,
            history_offsets=parsed_history_offsets,
            state_feature_groups=args.state_feature_groups,
        )

    train_dataset: Any = None
    if is_online:
        train_dataset = OnlineVideoDataset(
            repo_id=args.dataset_repo_id,
            root=args.dataset_root,
            episodes=train_eps,
            stride=args.train_stride,
            contract=dataset_contract,
            ram_headroom_gb=12 if args.augment else 26,
            history_size=args.history_size,
            history_stride=args.history_stride,
            history_min_stride=args.history_min_stride,
            history_max_stride=args.history_max_stride,
            history_jitter_frames=args.history_jitter_frames,
            static_history_prob=args.static_history_prob,
            history_offsets=parsed_history_offsets,
            history_dropout_prob=float(getattr(args, "history_dropout_prob", 0.0)),
            critical_weight=args.critical_weight,
            idle_weight=args.idle_weight,
            state_feature_groups=args.state_feature_groups,
            skip_video_preload=bool(getattr(args, "precache_vae_latents", False)),
        )
        print(
            f"Loaded online video training dataset with {len(train_dataset)} windows (stride {args.train_stride}, augment={args.augment})"
        )
    elif args.train_manifest is not None:
        train_dataset = UnifiedFeatureCacheDataset(
            args.train_manifest, context_transform=args.context_transform
        )
        print(f"Loaded {len(train_dataset)} train samples, {len(val_dataset)} val samples.")
    else:
        print(f"Loaded {len(val_dataset)} val samples.")

    # 4. Resolve Normalizer
    if is_online:
        if args.normalizer_path is not None and Path(args.normalizer_path).is_file():
            print(f"Loading normalizer from pre-existing checkpoint {args.normalizer_path}...")
            norm_sd = load_file(str(args.normalizer_path))
            normalizer = SmolVLANormalizer(
                state_mean=norm_sd["state_mean"],
                state_std=norm_sd["state_std"],
                action_mean=norm_sd["action_mean"],
                action_std=norm_sd["action_std"],
                eps=float(norm_sd.get("eps", 1e-8)),
                source_split=str(norm_sd.get("source_split", "train")),
            )
            save_file(
                normalizer.state_dict(),
                str(args.output_dir / "normalizer.safetensors"),
                metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
            )
            meta_payload = {
                "artifact": "smolvla_mean_std_normalizer",
                "source_split": "train",
                "train_episodes": list(train_eps),
                "padded_actions_excluded": True,
                "state_mean": normalizer.state_mean.tolist(),
                "state_std": normalizer.state_std.tolist(),
                "action_mean": normalizer.action_mean.tolist(),
                "action_std": normalizer.action_std.tolist(),
            }
            (args.output_dir / "normalizer.json").write_text(json.dumps(meta_payload, indent=2) + "\n")
        else:
            print("Computing SmolVLA normalizer from online train split...")
            normalizer = compute_online_training_normalizer(
                train_dataset,
                train_eps,
                args.output_dir,
                kinematics=kinematics,
                delta_actions=bool(args.delta_actions),
            )
            print(f"Normalizer computed and saved to {args.output_dir / 'normalizer.safetensors'}")
    elif args.eval_only:
        norm_candidates = []
        if args.model_checkpoint is not None:
            norm_candidates.append(args.model_checkpoint.parent / "normalizer.safetensors")
        norm_candidates.append(args.output_dir / "normalizer.safetensors")
        norm_candidates.append(Path(args.checkpoint_path) / "normalizer.safetensors")

        norm_path = None
        for cand in norm_candidates:
            if cand.is_file():
                norm_path = cand
                break

        if norm_path is None:
            raise FileNotFoundError(
                "Normalizer not found. In --eval-only mode, 'normalizer.safetensors' must exist in output_dir "
                "or alongside --model-checkpoint."
            )
        print(f"Loading normalizer from existing checkpoint {norm_path} (eval-only mode; no overwrite)...")
        norm_sd = load_file(str(norm_path))
        normalizer = SmolVLANormalizer(
            state_mean=norm_sd["state_mean"],
            state_std=norm_sd["state_std"],
            action_mean=norm_sd["action_mean"],
            action_std=norm_sd["action_std"],
            eps=float(norm_sd.get("eps", 1e-8)),
            source_split=str(norm_sd.get("source_split", "train")),
        )
    else:
        print("Computing SmolVLA normalizer from train split...")
        assert train_dataset is not None
        normalizer = compute_training_normalizer(train_dataset, train_eps, args.output_dir)
        print(f"Normalizer computed and saved to {args.output_dir / 'normalizer.safetensors'}")

    tap_layers = _resolve_backbone_tap_layers(args)
    use_vis_attn_res = bool(getattr(args, "use_visual_attn_res", False)) and len(tap_layers) > 1
    args.backbone_layer = int(tap_layers[-1])

    backbone_extractor: Any = None
    if val_dataset is not None and getattr(val_dataset[0], "context", None) is not None:
        sample_context = val_dataset[0].context
        input_channels = sample_context.shape[-1]
        num_tokens = sample_context.shape[0]
    elif is_online:
        b_key = args.online_backbone.replace("-", "_").lower()
        if b_key == "cosmos3_super":
            input_channels = 5120
            num_tokens = 600
        elif b_key == "cosmos3_nano":
            input_channels = 4096
            num_tokens = 600
        elif b_key in ("cosmos3_edge", "cosmos3"):
            input_channels = 2048
            num_tokens = 600
        elif any(k in b_key for k in ("cosmos2b", "cosmos_2b", "cosmos_t2", "cosmos")):
            input_channels = 2048
            num_tokens = 2400
        elif any(k in b_key for k in ("flux2", "flux")):
            input_channels = 6144
            num_tokens = 256
        else:
            raise ValueError(f"Unsupported online backbone: {args.online_backbone}")
    else:
        sample_context = val_dataset[0].context
        input_channels = sample_context.shape[-1]
        num_tokens = sample_context.shape[0]

    if is_online and not args.dry_run:
        b_key = args.online_backbone.replace("-", "_").lower()
        if b_key in ("cosmos3_edge", "cosmos3", "cosmos3_nano", "cosmos3_super"):
            from lerobot.policies.vam.cosmos3_features import (
                Cosmos3ExtractorConfig,
                Cosmos3FeatureExtractor,
            )

            default_ckpt = _default_cosmos3_checkpoint(b_key)
            ckpt_dir = args.backbone_checkpoint or default_ckpt
            train_bb_lora = bool(getattr(args, "train_backbone_lora", False))
            quant_mode = getattr(args, "backbone_quantize", "none")
            if quant_mode == "none":
                quant_mode = None
            if b_key == "cosmos3_super":
                canonical_name = "cosmos3-super"
            elif b_key == "cosmos3_nano":
                canonical_name = "cosmos3-nano"
            else:
                canonical_name = "cosmos3-edge"
            if getattr(args, "backbone_fps", None) is not None:
                resolved_cosmos3_fps = float(args.backbone_fps)
            elif args.val_manifest is not None or args.eval2_manifest is not None:
                resolved_cosmos3_fps = 10.0
            else:
                resolved_cosmos3_fps = float(dataset_contract.fps)
            b_cfg = Cosmos3ExtractorConfig(
                backbone_name=canonical_name,
                checkpoint_path=ckpt_dir,
                hidden_layers=tap_layers,
                device=str(device),
                dtype="bfloat16",
                fps=resolved_cosmos3_fps,
                base_fps=24.0,
                prompt=args.backbone_prompt,
                lora_checkpoint=args.backbone_lora_weights,
                lora_rank=args.backbone_lora_rank,
                lora_alpha=args.backbone_lora_alpha,
                trainable_lora=train_bb_lora,
                lora_use_dora=bool(getattr(args, "backbone_lora_dora", False)),
                lora_pathway=getattr(args, "backbone_lora_pathway", "gen_only"),
                quantization=quant_mode,
                gradient_checkpointing=bool(getattr(args, "backbone_grad_checkpointing", True))
                and train_bb_lora,
                compile_dit=(
                    bool(args.compile_dit)
                    if getattr(args, "compile_dit", None) is not None
                    else ((not train_bb_lora) and (quant_mode is None))
                ),
                compile_vae=True,
                vae_compile_mode="default",
            )
            adapter_mode_str = (
                f"trainable {'DoRA' if b_cfg.lora_use_dora else 'LoRA'} ({b_cfg.lora_pathway}, r={b_cfg.lora_rank}, alpha={b_cfg.lora_alpha})"
                if train_bb_lora
                else f"frozen (lora: {args.backbone_lora_weights})"
            )
            quant_str = f", quant={quant_mode}" if quant_mode else ""
            attnres_str = f", visual_attnres={list(tap_layers)}" if use_vis_attn_res else ""
            print(
                f"Loading online backbone {args.online_backbone} (layer {args.backbone_layer}, {adapter_mode_str}{quant_str}{attnres_str})..."
            )
            backbone_extractor = Cosmos3FeatureExtractor(b_cfg)
            backbone_extractor._smolexpert_eval_identity = cosmos3_identity
            backbone_extractor.eval()
            if not train_bb_lora:
                for p in backbone_extractor.parameters():
                    p.requires_grad_(False)
            if getattr(args, "init_backbone_lora", None) is not None:
                init_lora_info = load_init_backbone_lora(
                    backbone_extractor.transformer,
                    args.init_backbone_lora,
                    rank=args.backbone_lora_rank,
                    alpha=args.backbone_lora_alpha,
                    use_dora=bool(getattr(args, "backbone_lora_dora", False)),
                    require_nonzero=True,
                )
                print(
                    f"[init-backbone-lora] Loaded {init_lora_info['loaded_tensors']} LoRA tensors from "
                    f"{init_lora_info['path']} (l2_norm={init_lora_info['total_l2_norm']:.4f}, "
                    f"max_abs_B={init_lora_info['max_abs_lora_B']:.4e})",
                    flush=True,
                )
        elif any(k in b_key for k in ("cosmos2b", "cosmos_2b", "cosmos_t2", "cosmos")):
            from types import SimpleNamespace

            from lerobot.policies.vam.cosmos_predict2_extractor import (
                CosmosPredict2Extractor,
                CosmosPredict2ExtractorConfig,
            )
            from lerobot.policies.vam.cosmos_prompt_embedding import load_prompt_embedding

            ckpt_pt = args.backbone_checkpoint or Path(
                "/home/anton/.cache/video-vam/mimic-video-f2833903/video_backbone/v2w_pretrained_cosmos.pt"
            )
            tok_pth = args.backbone_tokenizer or Path(
                "/home/anton/.cache/video-vam/mimic-video-f2833903/video_backbone/tokenizer/tokenizer.pth"
            )
            p_embed_path = args.backbone_prompt_embedding or Path(
                "/home/anton/.cache/video-vam/prompt-embeddings/cube-out-of-box-t5-11b.safetensors"
            )
            prompt_art = load_prompt_embedding(p_embed_path)
            prompt_embed_tensor = prompt_art.embedding.to(device=device, dtype=torch.bfloat16)

            b_cfg = CosmosPredict2ExtractorConfig(
                checkpoint_path=ckpt_pt,
                tokenizer_path=tok_pth,
                device=str(device),
                dtype="bfloat16",
                high_noise_sigma=args.high_noise_sigma,
                seed=args.seed,
                state_t=2,
                hidden_layer=args.backbone_layer if args.backbone_layer is not None else 20,
                stop_after_step=0,
                vae_input_mode="observed_prefix",
                compile_friendly=True,
                torch_compile=False,
                compile_mode="default",
            )
            print(
                f"Loading online backbone Cosmos 2B (T=2 mode, checkpoint: {ckpt_pt}, lora: {args.backbone_lora_weights})..."
            )
            raw_c2b_ext = CosmosPredict2Extractor(b_cfg)
            if args.backbone_lora_weights is not None:
                from lerobot.policies.vam.cosmos_lora import inject_and_load_lora_file

                # Rank/alpha come from the adapter sidecar; explicit CLI values must agree with it.
                lora_info = inject_and_load_lora_file(
                    raw_c2b_ext.backbone,
                    args.backbone_lora_weights,
                    rank=args.backbone_lora_rank,
                    alpha=args.backbone_lora_alpha,
                )
                args.backbone_lora_rank = lora_info["rank"]
                args.backbone_lora_alpha = lora_info["alpha"]
                print(
                    f"Loaded Cosmos 2B LoRA {lora_info['path']} "
                    f"(rank={lora_info['rank']}, alpha={lora_info['alpha']})"
                )
            if device.type == "cuda":
                raw_c2b_ext.backbone = torch.compile(raw_c2b_ext.backbone, mode="default")
                if hasattr(raw_c2b_ext.tokenizer, "model") and hasattr(raw_c2b_ext.tokenizer.model, "model"):
                    inner_vae = raw_c2b_ext.tokenizer.model.model
                    if hasattr(inner_vae, "encoder") and not isinstance(
                        inner_vae.encoder, torch._dynamo.eval_frame.OptimizedModule
                    ):
                        inner_vae.encoder = torch.compile(inner_vae.encoder, mode="default")
                        print("Compiled Cosmos 2B VAE encoder with torch.compile (mode='default')")
            raw_c2b_ext.backbone.eval()

            class OnlineCosmos2BWrapper:
                def __init__(self, extractor: Any, prompt: Tensor) -> None:
                    self.extractor = extractor
                    self.prompt = prompt

                def extract(self, rgb_frames: Tensor) -> Any:
                    b = rgb_frames.shape[0]
                    feats = []
                    for i in range(b):
                        out = self.extractor.extract(
                            images=rgb_frames[i : i + 1], prompt_embedding=self.prompt
                        )
                        feats.append(out.tokens)
                    return SimpleNamespace(features=torch.cat(feats, dim=0))

                def parameters(self):
                    return self.extractor.parameters()

            backbone_extractor = OnlineCosmos2BWrapper(raw_c2b_ext, prompt_embed_tensor)
        elif any(k in b_key for k in ("flux2", "flux")):
            from types import SimpleNamespace

            from lerobot.policies.vam.base.native_video import load_and_validate_prompt_embedding
            from lerobot.policies.vam.flux2_klein_extractor import (
                Flux2KleinExtractor,
                Flux2KleinExtractorConfig,
                prepare_multi_reference_conditioning,
            )

            if args.backbone_vae is None or not Path(args.backbone_vae).exists():
                raise ValueError(
                    "Online FLUX.2 klein requires --backbone-vae (the native VAE). The previous "
                    "bilinear 32x32 pseudo-latent path was removed as invalid (see correctness audit)."
                )
            b_cfg = Flux2KleinExtractorConfig(
                checkpoint_path=args.backbone_checkpoint,
                vae_path=args.backbone_vae,
                device=str(device),
                dtype="bfloat16",
                num_layers=8,
                num_single_layers=0,
                tap_location="junction",
            )
            print(
                f"Loading online backbone FLUX.2 klein (tap_location: junction, lora: {args.backbone_lora_weights})..."
            )
            raw_flux_ext = Flux2KleinExtractor(config=b_cfg)
            flux_text_embedding = None
            if args.backbone_prompt_embedding is not None:
                flux_text_embedding, _ = load_and_validate_prompt_embedding(
                    args.backbone_prompt_embedding,
                    args.backbone_prompt,
                    b_cfg.joint_attention_dim,
                    device=device,
                    dtype=torch.bfloat16,
                )
            if args.backbone_lora_weights is not None:
                from lerobot.policies.vam.flux2_klein_lora import (
                    Flux2KleinLoRAConfig,
                    inject_flux2_klein_lora,
                    load_flux2_klein_lora,
                )

                lora_cfg = Flux2KleinLoRAConfig(
                    rank=args.backbone_lora_rank,
                    alpha=args.backbone_lora_alpha,
                    target_double_blocks=tuple(range(b_cfg.num_layers)),
                    target_single_blocks=(),
                )
                inject_flux2_klein_lora(raw_flux_ext.transformer, lora_cfg)
                load_flux2_klein_lora(
                    raw_flux_ext.transformer,
                    Path(args.backbone_lora_weights).expanduser().resolve(),
                    expected_rank=args.backbone_lora_rank,
                    expected_alpha=args.backbone_lora_alpha,
                )
                print(f"Loaded FLUX.2 klein LoRA weights from {args.backbone_lora_weights}")

            class OnlineFlux2KleinWrapper:
                """Same contract as build_vam_feature_cache.py: native VAE, history = frames t-4..t-2, target = t."""

                def __init__(self, extractor: Any, dev: torch.device, text: Tensor | None) -> None:
                    self.extractor = extractor
                    self.dev = dev
                    self.text = text

                def extract(self, rgb_frames: Tensor) -> Any:
                    # rgb_frames: [B, 3, T, H, W] in [0, 1]
                    lat = self.extractor.encode_latents(rgb_frames.to(device=self.dev, dtype=torch.bfloat16))
                    feats = []
                    for i in range(lat.shape[0]):
                        target = lat[i : i + 1, :, -1]
                        hist = [lat[i : i + 1, :, k] for k in range(min(3, lat.shape[2] - 1))]
                        cond = prepare_multi_reference_conditioning(
                            target_latent=target,
                            observation_history=hist,
                            joint_attention_dim=self.extractor.config.joint_attention_dim,
                            encoder_hidden_states=self.text,
                            device=self.dev,
                            dtype=torch.bfloat16,
                        )
                        feats.append(self.extractor.extract(cond_inputs=cond).features)
                    return SimpleNamespace(features=torch.cat(feats, dim=0))

                def parameters(self):
                    return self.extractor.parameters()

            backbone_extractor = OnlineFlux2KleinWrapper(raw_flux_ext, device, flux_text_embedding)
        else:
            raise ValueError(f"Unsupported online backbone: {args.online_backbone}")

    print(f"Context feature shape: [{num_tokens} tokens, {input_channels} channels]")

    # 5. Build or Load SmolExpert Action Decoder (Fail-Closed: no silent toy fallback)
    use_history_poses = bool(getattr(args, "use_history_poses", False))
    history_pose_dim = ACTION_DIM if use_history_poses else 0
    resolved_history_offsets = (
        parsed_history_offsets
        if parsed_history_offsets is not None
        else tuple(
            -(args.history_size - 1 - k) * max(1, int(args.history_stride)) for k in range(args.history_size)
        )
    )
    resolved_history_fps = (
        float(dataset_contract.fps)
        if is_online and hasattr(dataset_contract, "fps")
        else float(getattr(args, "backbone_fps", 30.0) or 30.0)
    )
    if args.dry_run:
        print("Using architecture-matched synthetic tiny SmolExpert decoder (explicit --dry-run)...")
        decoder = build_synthetic_tiny_decoder(
            input_channels=input_channels,
            normalizer=normalizer,
            device=device,
            num_visual_layers=len(tap_layers),
            use_visual_attn_res=use_vis_attn_res,
            history_pose_dim=history_pose_dim,
            history_offsets=resolved_history_offsets,
            history_fps=resolved_history_fps,
        )
    else:
        print(f"Loading pretrained SmolExpert from {args.checkpoint_path}...")
        decoder = SmolExpertActionDecoder.from_pretrained(
            args.checkpoint_path,
            normalizer=normalizer,
            device=device,
            num_steps=args.num_steps,
            input_channels=input_channels,
            num_visual_layers=len(tap_layers),
            use_visual_attn_res=use_vis_attn_res,
            history_pose_dim=history_pose_dim,
            history_offsets=resolved_history_offsets,
            history_fps=resolved_history_fps,
        )

    decoder._delta_actions = bool(args.delta_actions)
    if not args.eval_only and getattr(args, "init_decoder_weights", None) is not None:
        load_init_decoder_weights(decoder, args.init_decoder_weights)
    decoder_trainable_params = [p for p in decoder.parameters() if p.requires_grad]
    backbone_trainable_params = (
        [p for p in backbone_extractor.parameters() if p.requires_grad]
        if (backbone_extractor is not None and getattr(args, "train_backbone_lora", False))
        else []
    )
    trainable_params = decoder_trainable_params + backbone_trainable_params
    total_params = sum(p.numel() for p in trainable_params)
    if backbone_trainable_params:
        bb_params = sum(p.numel() for p in backbone_trainable_params)
        dec_params = sum(p.numel() for p in decoder_trainable_params)
        print(
            f"Trainable parameters: {total_params:,} (SmolExpert: {dec_params:,}, "
            f"Backbone {'DoRA' if getattr(args, 'backbone_lora_dora', False) else 'LoRA'}: {bb_params:,})"
        )
    else:
        print(f"Trainable parameters: {total_params:,}")

    if not args.eval_only and args.model_checkpoint and args.model_checkpoint.is_file():
        print(f"Warm-starting SmolExpert weights from {args.model_checkpoint}...")
        warm_sd = load_file(str(args.model_checkpoint))
        warm_sd = {k.replace("model.", ""): v for k, v in warm_sd.items()}
        decoder.load_state_dict(warm_sd)

    # Eval-only execution
    if args.eval_only:
        ckpt_to_load = None
        if args.model_checkpoint and args.model_checkpoint.is_file():
            ckpt_to_load = args.model_checkpoint
        elif (args.output_dir / "best.safetensors").is_file():
            ckpt_to_load = args.output_dir / "best.safetensors"
        elif Path(args.checkpoint_path).is_file():
            ckpt_to_load = Path(args.checkpoint_path)

        if ckpt_to_load:
            print(f"Loading weights from {ckpt_to_load}...")
            state_dict = load_file(str(ckpt_to_load))
            state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}
            decoder.load_state_dict(state_dict)

        print("Evaluating on Eval-Set 1 (Historical Benchmark)...")
        eval1_res = evaluate_validation(
            decoder,
            val_dataset,
            device=device,
            batch_size=args.batch_size,
            num_steps=args.num_steps,
            seed=args.seed,
            val_flow_num_t=args.val_flow_num_t,
        )
        eval2_res = None
        if eval2_dataset is not None:
            print("Evaluating on Eval-Set 2 (New Benchmark)...")
            eval2_res = evaluate_validation(
                decoder,
                eval2_dataset,
                device=device,
                batch_size=args.batch_size,
                num_steps=args.num_steps,
                seed=args.seed + 1000,
                val_flow_num_t=args.val_flow_num_t,
            )

        eval_out = {
            "backbone": args.backbone,
            "protocol": effective_protocol,
            "eval1_historical": eval1_res,
            "eval2_new_benchmark": eval2_res,
        }
        (args.output_dir / "eval_metrics.json").write_text(json.dumps(eval_out, indent=2) + "\n")

        print("\n" + "=" * 80)
        print(f"EVALUATION SUMMARY: {args.backbone.upper()} ({effective_protocol})")
        print("=" * 80)
        print(f"Eval-Set 1 (Historical Protocol 1.0, eps {val_eps[0]}..{val_eps[-1]}):")
        print(
            f"  Trajectory RMSE: {eval1_res['val_rmse']:.3f} | Arm RMSE: {eval1_res['arm_rmse_deg']:.3f}° | "
            f"Gripper RMSE: {eval1_res['gripper_rmse']:.3f} | H1: {eval1_res['val_h1']:.3f} | "
            f"First-5 (Mean): {eval1_res['val_first5']:.3f} | First-5 (Pooled): {eval1_res['val_first5_pooled_rmse']:.3f} | "
            f"DirCos: {eval1_res['val_dir_cos']:.3f}"
        )
        if eval2_res is not None:
            print(f"Eval-Set 2 (New Benchmark, eps {eval2_eps[0]}..{eval2_eps[-1]}):")
            print(
                f"  Trajectory RMSE: {eval2_res['val_rmse']:.3f} | Arm RMSE: {eval2_res['arm_rmse_deg']:.3f}° | "
                f"Gripper RMSE: {eval2_res['gripper_rmse']:.3f} | H1: {eval2_res['val_h1']:.3f} | "
                f"First-5 (Mean): {eval2_res['val_first5']:.3f} | First-5 (Pooled): {eval2_res['val_first5_pooled_rmse']:.3f} | "
                f"DirCos: {eval2_res['val_dir_cos']:.3f}"
            )
        print("=" * 80 + "\n")
        return 0

    assert train_dataset is not None

    run_manifest = build_run_manifest(args, train_dataset, val_dataset, eval2_dataset, effective_protocol)
    if cosmos3_identity is not None:
        run_manifest["online_feature_identity"] = cosmos3_identity
    atomic_write_json(args.output_dir / "run_manifest.json", run_manifest)

    # 6. Optimizer & Scheduler (fused CUDA AdamW or 5-step BF16 Newton-Schulz Muon)
    use_fused_adamw = device.type == "cuda"
    if getattr(args, "optimizer", "adamw") == "muon":
        extra_bb_groups: list[dict[str, Any]] | None = None
        if backbone_trainable_params:
            extra_bb_groups = [
                {
                    "params": backbone_trainable_params,
                    "lr": getattr(args, "backbone_lora_lr", args.lr),
                }
            ]
        optimizer: torch.optim.Optimizer = build_muon_adamw_optimizer(
            decoder.named_parameters(),
            lr=args.lr,
            muon_lr=getattr(args, "muon_lr", None),
            extra_adamw_groups=extra_bb_groups,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
    elif backbone_trainable_params:
        param_groups: list[dict[str, Any]] = [
            {"params": decoder_trainable_params, "lr": args.lr},
            {"params": backbone_trainable_params, "lr": getattr(args, "backbone_lora_lr", args.lr)},
        ]
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused_adamw,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused_adamw,
        )
    if getattr(args, "triton_kernels", True) and device.type == "cuda":
        from lerobot.policies.vam.triton_kernels import patch_model_with_triton_kernels

        triton_counts = patch_model_with_triton_kernels(decoder)
        print(f"Patched SmolExpert with fused Triton kernels: {triton_counts}", flush=True)
        if backbone_extractor is not None and hasattr(backbone_extractor, "transformer"):
            bb_counts = patch_model_with_triton_kernels(backbone_extractor.transformer, patch_mlp=False)
            print(f"Patched Cosmos3 DiT with fused CUDA RMSNorm: {bb_counts}", flush=True)
    scheduler = build_scheduler(
        optimizer,
        scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
    )
    ema = (
        PowerLawEMA(trainable_params, max_decay=float(getattr(args, "ema_max_decay", 0.999)))
        if getattr(args, "use_ema", False)
        else None
    )
    use_minimax = args.select_metric == "val_dir_cos_minimax"
    val_m_samples = max(2, int(getattr(args, "val_m_samples", 16))) if use_minimax else 1
    minimax_tracker = (
        QuantileMinimaxTracker(
            patience=args.patience,
            min_steps=args.min_steps,
            minimax_tol=float(getattr(args, "minimax_tol", 0.02)),
        )
        if use_minimax
        else None
    )
    early_stopping = EarlyStoppingTracker(
        patience=args.patience,
        min_steps=args.min_steps,
        min_delta=float(getattr(args, "min_delta", 0.0)),
        mode="max" if args.select_metric == "val_dir_cos" else "min",
    )

    # Initial Validation check at step 0 (skip when only dumping Stage-1 features)
    if getattr(args, "dump_features_dir", None) is None:
        print("Running initial validation check...")
        val_metrics = evaluate_validation(
            decoder,
            val_dataset,
            device=device,
            batch_size=args.batch_size,
            num_steps=min(args.num_steps, 5 if args.dry_run else args.num_steps),
            seed=args.seed,
            val_flow_num_t=args.val_flow_num_t,
            extractor=backbone_extractor,
            kinematics=kinematics,
        )
        print(
            f"Initial Val -> RMSE: {val_metrics['val_rmse']:.3f}, "
            f"Arm RMSE: {val_metrics['arm_rmse_deg']:.3f}°, "
            f"Gripper RMSE: {val_metrics['gripper_rmse']:.3f}, "
            f"H1: {val_metrics['val_h1']:.3f}, "
            f"DirCos: {val_metrics['val_dir_cos']:.3f}, "
            f"Flow Loss: {val_metrics['val_flow_loss']:.4f} "
            f"(select_metric={args.select_metric})"
        )
        if args.model_checkpoint and args.model_checkpoint.is_file():
            init_select_val = float(val_metrics.get(args.select_metric, val_metrics["val_dir_cos"]))
            early_stopping.update(init_select_val, 0)
            save_weights_artifact(
                args.output_dir, "best", decoder.state_dict(), 0, run_manifest, metric=init_select_val
            )
            if backbone_trainable_params and hasattr(backbone_extractor, "transformer"):
                from lerobot.policies.vam.cosmos3_lora import save_cosmos3_lora

                save_cosmos3_lora(
                    backbone_extractor.transformer,
                    args.output_dir / "best_backbone_lora.safetensors",
                    rank=args.backbone_lora_rank,
                    alpha=args.backbone_lora_alpha,
                    use_dora=bool(getattr(args, "backbone_lora_dora", False)),
                )
            init_best_meta = {
                "step": 0,
                "select_metric": args.select_metric,
                "val_rmse": float(val_metrics["val_rmse"]),
                "val_h1": float(val_metrics["val_h1"]),
                "val_first5": float(val_metrics["val_first5"]),
                "val_first5_pooled_rmse": float(val_metrics["val_first5_pooled_rmse"]),
                "arm_rmse_deg": float(val_metrics["arm_rmse_deg"]),
                "gripper_rmse": float(val_metrics["gripper_rmse"]),
                "val_dir_cos": float(val_metrics["val_dir_cos"]),
                "val_flow_loss": float(val_metrics["val_flow_loss"]),
                "eval1_rmse": float(val_metrics["val_rmse"]),
                "eval1_h1": float(val_metrics["val_h1"]),
                "eval1_first5": float(val_metrics["val_first5"]),
                "eval1_flow_loss": float(val_metrics["val_flow_loss"]),
                "backbone": args.backbone,
                "protocol": effective_protocol,
                "train_episodes": list(train_eps),
                "val_episodes": list(val_eps),
            }
            (args.output_dir / "best_metrics.json").write_text(json.dumps(init_best_meta, indent=2) + "\n")

    # 7. Training Loop with Exact Gradient Accumulation
    compile_mode = getattr(args, "compile_mode", "reduce-overhead")
    if (
        args.compile_loss
        and device.type == "cuda"
        and not args.dry_run
        and getattr(args, "dump_features_dir", None) is None
    ):
        print(f"Compiling flow_matching_loss with mode='{compile_mode}'...", flush=True)
        flow_matching_loss_fn = torch.compile(decoder.flow_matching_loss, mode=compile_mode)
    else:
        flow_matching_loss_fn = decoder.flow_matching_loss
    decoder.train()
    opt_step = 0
    indices = list(range(len(train_dataset)))
    random.shuffle(indices)
    data_idx = 0

    best_checkpoint_path = args.output_dir / "best.safetensors"

    # Optional streaming WanVAE latent precaching (supports h=1 & h>1 e.g. h=9; disk-persisted + GPU-resident <5.5GB)
    pre_latents: Tensor | None = None
    train_states_gpu: Tensor | None = None
    train_actions_gpu: Tensor | None = None
    train_paddings_gpu: Tensor | None = None
    train_weights_gpu: Tensor | None = None
    train_history_states_gpu: Tensor | None = None
    history_rel_times_gpu: Tensor | None = (
        torch.tensor(
            [float(o) / resolved_history_fps for o in resolved_history_offsets],
            device=device,
            dtype=torch.float32,
        )
        if use_history_poses
        else None
    )
    if (
        is_online
        and not args.dry_run
        and getattr(args, "precache_vae_latents", False)
        and backbone_extractor is not None
        and hasattr(backbone_extractor, "encode_latents")
        and hasattr(backbone_extractor, "forward_transformer_blocks")
        and getattr(train_dataset, "_tabular_preloaded", False)
    ):
        import bisect
        import gc

        import av

        t_pre = time.perf_counter()
        k_passes = max(1, int(getattr(args, "vae_aug_passes", 6))) if args.augment else 1
        n_train = len(train_dataset)
        hist_len = int(args.history_size)
        # Probe latent shape once
        probe_h, probe_w = _TARGET_IMAGE_HW if _TARGET_IMAGE_HW is not None else (480, 640)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            probe_rgb = torch.zeros((1, 3, hist_len, probe_h, probe_w), device=device, dtype=torch.float32)
            probe_lat = backbone_extractor.encode_latents(probe_rgb, max_vae_batch=1)
        lat_shape = tuple(int(d) for d in probe_lat.shape[1:])
        full_lat_shape = (k_passes, n_train, *lat_shape)
        expected_lat_bytes = int(np.prod(full_lat_shape)) * 2

        vae_cache_dir = str(getattr(args, "vae_cache_dir", "") or "")
        cache_bin_path: Path | None = None
        cache_meta_path: Path | None = None
        cache_hit = False
        if vae_cache_dir and vae_cache_dir.lower() != "none":
            cache_key_payload = {
                "v": 1,
                "dataset_repo_id": str(args.dataset_repo_id),
                "dataset_revision": str(args.dataset_revision),
                "train_eps": list(train_eps),
                "train_stride": int(args.train_stride),
                "history_size": hist_len,
                "history_stride": int(args.history_stride),
                "history_min_stride": int(args.history_min_stride),
                "history_max_stride": int(args.history_max_stride),
                "history_jitter_frames": int(args.history_jitter_frames),
                "static_history_prob": float(args.static_history_prob),
                "image_height": int(probe_h),
                "image_width": int(probe_w),
                "k_passes": int(k_passes),
                "augment": bool(args.augment),
                "aug_strategy": str(getattr(args, "aug_strategy", "physics")),
                "spatial_crop": bool(getattr(args, "spatial_crop", False)),
                "backbone": str(args.online_backbone),
                "shape": list(full_lat_shape),
                "seed": int(args.seed),
            }
            if parsed_history_offsets is not None:
                cache_key_payload["history_offsets"] = list(parsed_history_offsets)
            cache_digest = hashlib.sha256(
                json.dumps(cache_key_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            cdir = Path(vae_cache_dir).expanduser()
            cdir.mkdir(parents=True, exist_ok=True)
            cache_bin_path = cdir / f"wanvae_{cache_digest}.bf16.bin"
            cache_meta_path = cdir / f"wanvae_{cache_digest}.json"
            if cache_bin_path.is_file() and cache_bin_path.stat().st_size == expected_lat_bytes:
                t_hit = time.perf_counter()
                raw_u16 = np.fromfile(cache_bin_path, dtype=np.uint16).reshape(full_lat_shape)
                pre_latents = torch.from_numpy(raw_u16).view(torch.bfloat16)
                cache_hit = True
                print(
                    f"[fast-cosmos3] WanVAE disk cache HIT ({cache_bin_path.name}): shape={full_lat_shape} "
                    f"({expected_lat_bytes / (1024**3):.2f} GB) loaded in {time.perf_counter() - t_hit:.2f}s",
                    flush=True,
                )

        if not cache_hit:
            pre_latents = torch.empty(full_lat_shape, dtype=torch.bfloat16, device="cpu")
            # Group items by MP4 and episode so each MP4 is decoded once
            by_mp4_eps: dict[str, dict[int, list[tuple[int, int]]]] = {}
            for item_idx, (ep_i, frame_i, _local_i) in enumerate(train_dataset.index_map):
                vp, _from_ts, _q_ts = train_dataset._ep_video_info[ep_i]
                by_mp4_eps.setdefault(str(vp), {}).setdefault(ep_i, []).append((item_idx, frame_i))

            if hist_len == 1:
                encode_bs = 64 if probe_h <= 288 else 16
            else:
                # Scale batch size safely for multi-frame windows (e.g. h=5/9/13)
                base_bs = 64 if probe_h <= 288 else 16
                encode_bs = max(4, base_bs // max(1, (hist_len + 1) // 2))

            with torch.no_grad():
                for vp_idx, (vp_str, ep_map) in enumerate(by_mp4_eps.items(), start=1):
                    t_mp4 = time.perf_counter()
                    # Stream one episode at a time (~200 frames = ~180 MB RAM instead of 40+ GB for a full MP4).
                    sorted_eps: list[tuple[int, list[tuple[int, int]], float, np.ndarray, float, float]] = []
                    for ep_i, ep_items in ep_map.items():
                        _vp, from_ts, q_ts = train_dataset._ep_video_info[ep_i]
                        q_arr = np.asarray(q_ts, dtype=np.float64)
                        if len(q_arr) == 0:
                            continue
                        ep_min_ts = float(q_arr.min()) + float(from_ts)
                        ep_max_ts = float(q_arr.max()) + float(from_ts)
                        sorted_eps.append((ep_i, ep_items, float(from_ts), q_arr, ep_min_ts, ep_max_ts))
                    sorted_eps.sort(key=lambda item: item[4])
                    n_mp4_items = sum(len(item[1]) for item in sorted_eps)
                    encoded_so_far = 0

                    def _encode_episode_items(
                        ep_items_in: list[tuple[int, int]],
                        from_ts_in: float,
                        q_arr_in: np.ndarray,
                        buf_frames: list[np.ndarray],
                        buf_ts: list[float],
                    ) -> int:
                        n_v = len(buf_frames)
                        if n_v == 0 or not ep_items_in:
                            return 0
                        fmap: list[int] = []
                        for qt_rel in q_arr_in:
                            qt = float(qt_rel) + from_ts_in
                            pos = bisect.bisect_left(buf_ts, qt)
                            if pos <= 0:
                                fi = 0
                            elif pos >= n_v:
                                fi = n_v - 1
                            else:
                                fi = pos if abs(buf_ts[pos] - qt) < abs(qt - buf_ts[pos - 1]) else pos - 1
                            fmap.append(fi)
                        ep_len = len(fmap)
                        for s in range(0, len(ep_items_in), encode_bs):
                            chunk = ep_items_in[s : s + encode_bs]
                            dst_slice = [c[0] for c in chunk]
                            if hist_len == 1:
                                b_np = np.stack([buf_frames[fmap[frame_i]] for _d, frame_i in chunk], axis=0)
                                b_u8_base = (
                                    torch.from_numpy(b_np).permute(0, 3, 1, 2).unsqueeze(1).to(device=device)
                                )
                            else:
                                b_u8_base = None

                            for p_i in range(k_passes):
                                if hist_len == 1:
                                    assert b_u8_base is not None
                                    b_u8 = b_u8_base
                                else:
                                    win_np_list = []
                                    for _d, frame_i in chunk:
                                        if p_i == 0 or not args.augment:
                                            win = clamp_history_window_indices(
                                                frame_i, ep_len, train_dataset._cam_delta_indices
                                            )
                                        elif train_dataset.history_offsets is not None:
                                            win = clamp_history_window_indices(
                                                frame_i,
                                                ep_len,
                                                train_dataset.history_offsets,
                                                jitter_frames=args.history_jitter_frames,
                                                static_prob=args.static_history_prob,
                                            )
                                        else:
                                            win = sample_history_window_indices(
                                                frame=frame_i,
                                                ep_len=ep_len,
                                                history_size=hist_len,
                                                base_stride=args.history_stride,
                                                min_stride=args.history_min_stride,
                                                max_stride=args.history_max_stride,
                                                jitter_frames=args.history_jitter_frames,
                                                static_prob=args.static_history_prob,
                                            )
                                        win_np_list.append(
                                            np.stack([buf_frames[fmap[w]] for w in win], axis=0)
                                        )
                                    b_np_h = np.stack(win_np_list, axis=0)  # [B, H, img_h, img_w, 3]
                                    b_u8 = torch.from_numpy(b_np_h).permute(0, 1, 4, 2, 3).to(device=device)

                                if p_i == 0 or not args.augment:
                                    rgb_in = unaugmented_temporal_window_gpu(b_u8)
                                elif getattr(args, "aug_strategy", "physics") == "physics":
                                    rgb_in = physics_augment_temporal_window_gpu(b_u8)
                                else:
                                    rgb_in = augment_temporal_window_gpu(
                                        b_u8, spatial_crop=getattr(args, "spatial_crop", False)
                                    )
                                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                    lat_out = backbone_extractor.encode_latents(
                                        rgb_in, max_vae_batch=encode_bs
                                    )
                                pre_latents[p_i, dst_slice] = lat_out.to(dtype=torch.bfloat16).cpu()
                        return len(ep_items_in)

                    margin_s = 0.25
                    buf_frames: list[np.ndarray] = []
                    buf_ts: list[float] = []
                    ep_ptr = 0
                    frame_idx = 0
                    with av.open(vp_str) as container:
                        stream = container.streams.video[0]
                        stream.thread_type = "AUTO"
                        tb = float(stream.time_base) if stream.time_base is not None else 1.0 / 30.0
                        fps_v = float(stream.average_rate) if stream.average_rate is not None else 30.0
                        for fr in container.decode(stream):
                            cur_ts = float(fr.pts * tb) if fr.pts is not None else frame_idx / fps_v
                            frame_idx += 1
                            while ep_ptr < len(sorted_eps) and cur_ts > sorted_eps[ep_ptr][5] + margin_s:
                                _ei, e_items, f_ts, q_arr, _mn, _mx = sorted_eps[ep_ptr]
                                prev_bucket = encoded_so_far // 2048
                                encoded_so_far += _encode_episode_items(
                                    e_items, f_ts, q_arr, buf_frames, buf_ts
                                )
                                if encoded_so_far // 2048 > prev_bucket:
                                    print(
                                        f"[fast-cosmos3] MP4 {vp_idx}/{len(by_mp4_eps)}: {encoded_so_far}/{n_mp4_items} windows ({100.0 * encoded_so_far / max(1, n_mp4_items):.0f}%) in {time.perf_counter() - t_mp4:.1f}s",
                                        flush=True,
                                    )
                                ep_ptr += 1
                                if ep_ptr < len(sorted_eps):
                                    keep_from = sorted_eps[ep_ptr][4] - margin_s
                                    drop_n = bisect.bisect_left(buf_ts, keep_from)
                                    if drop_n > 0:
                                        del buf_frames[:drop_n]
                                        del buf_ts[:drop_n]
                                else:
                                    buf_frames.clear()
                                    buf_ts.clear()
                            if ep_ptr >= len(sorted_eps):
                                break
                            if cur_ts >= sorted_eps[ep_ptr][4] - margin_s:
                                buf_frames.append(fr.to_ndarray(format="rgb24"))
                                buf_ts.append(cur_ts)

                    while ep_ptr < len(sorted_eps):
                        _ei, e_items, f_ts, q_arr, _mn, _mx = sorted_eps[ep_ptr]
                        encoded_so_far += _encode_episode_items(e_items, f_ts, q_arr, buf_frames, buf_ts)
                        ep_ptr += 1
                    buf_frames.clear()
                    buf_ts.clear()
                    print(
                        f"[fast-cosmos3] Streamed MP4 {vp_idx}/{len(by_mp4_eps)}: {encoded_so_far} windows (h={hist_len}, bs={encode_bs}) x {k_passes} passes in {time.perf_counter() - t_mp4:.1f}s",
                        flush=True,
                    )

            if cache_bin_path is not None and cache_meta_path is not None:
                try:
                    t_save = time.perf_counter()
                    tmp_bin = cache_bin_path.with_suffix(".tmp")
                    pre_latents.contiguous().view(torch.uint16).numpy().tofile(tmp_bin)
                    tmp_bin.replace(cache_bin_path)
                    cache_meta_path.write_text(
                        json.dumps(cache_key_payload, indent=2) + "\n", encoding="utf-8"
                    )
                    print(
                        f"[fast-cosmos3] Saved WanVAE disk cache ({cache_bin_path.name}, "
                        f"{expected_lat_bytes / (1024**3):.2f} GB) in {time.perf_counter() - t_save:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[fast-cosmos3] Warning: failed to save WanVAE disk cache: {exc}", flush=True)

        # Offload frozen WanVAE from GPU (val latents are already cached from initial val!)
        if (
            getattr(backbone_extractor, "vae", None) is not None
            and getattr(args, "dump_features_dir", None) is None
        ):
            backbone_extractor.vae.to("cpu")
        if hasattr(train_dataset, "_ram_ep_frames"):
            train_dataset._ram_ep_frames.clear()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        lat_gb = pre_latents.numel() * 2 / (1024**3)
        lat_loc = "cpu"
        if (
            device.type == "cuda"
            and getattr(args, "gpu_resident_latents", True)
            and lat_gb < 5.5
            and getattr(args, "dump_features_dir", None) is None
        ):
            try:
                pre_latents = pre_latents.to(device=device)
                lat_loc = "cuda"
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                lat_loc = "cpu"
        if lat_loc == "cpu" and device.type == "cuda":
            try:
                pre_latents = pre_latents.pin_memory()
                lat_loc = "pinned-cpu"
            except RuntimeError:
                lat_loc = "cpu"

        train_states_gpu = torch.stack(train_dataset._ram_states, dim=0).to(
            device=device, dtype=torch.float32
        )
        train_actions_gpu = torch.stack(train_dataset._ram_actions, dim=0).to(
            device=device, dtype=torch.float32
        )
        train_paddings_gpu = torch.stack(train_dataset._ram_paddings, dim=0).to(
            device=device, dtype=torch.bool
        )
        if use_history_poses and getattr(train_dataset, "_ram_ep_states", None):
            hist_rows: list[Tensor] = []
            for ep_i, frame_i, _local_i in train_dataset.index_map:
                ep_st = train_dataset._ram_ep_states[ep_i]
                win = clamp_history_window_indices(
                    frame_i, int(ep_st.shape[0]), train_dataset._cam_delta_indices
                )
                hist_rows.append(ep_st[win])
            train_history_states_gpu = torch.stack(hist_rows, dim=0).to(device=device, dtype=torch.float32)
        if args.critical_weight != 1.0 or args.idle_weight != 1.0:
            train_weights_gpu = torch.tensor(
                train_dataset._ram_sample_weights, device=device, dtype=torch.float32
            )
        print(
            f"[fast-cosmos3] WanVAE latent cache ready: shape={tuple(pre_latents.shape)} ({lat_gb:.2f} GB on {lat_loc}) "
            f"in {time.perf_counter() - t_pre:.1f}s.",
            flush=True,
        )

    # Stage-1 Two-Stage Cosmos 3 feature dump mode (exits cleanly after writing disk features)
    if getattr(args, "dump_features_dir", None) is not None:
        if backbone_extractor is None:
            raise ValueError("--dump-features-dir requires --online-backbone (e.g. cosmos3_edge)")
        dump_cosmos3_adapted_features(
            args,
            backbone_extractor=backbone_extractor,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            normalizer=normalizer,
            device=device,
            pre_latents=pre_latents,
            train_eps=train_eps,
            val_eps=val_eps,
        )
        return 0

    print(
        f"Starting training loop (max_steps={args.max_steps} optimizer updates, "
        f"grad_accum_steps={args.grad_accum_steps}, val_every={args.val_every})..."
    )
    start_time = time.time()

    from concurrent.futures import Future, ThreadPoolExecutor

    def _fetch_batch(batch_indices: list[int]) -> list[Any]:
        return [train_dataset[i] for i in batch_indices]

    def _next_batch_indices() -> list[int]:
        nonlocal data_idx
        out_idxs: list[int] = []
        for _ in range(args.batch_size):
            out_idxs.append(indices[data_idx])
            data_idx += 1
            if data_idx >= len(indices):
                random.shuffle(indices)
                data_idx = 0
        return out_idxs

    prefetch_pool = (
        ThreadPoolExecutor(max_workers=1)
        if (is_online and not args.dry_run and pre_latents is None)
        else None
    )
    prefetch_queue: list[Future[list[Any]]] = []
    if prefetch_pool is not None:
        for _ in range(2):
            prefetch_queue.append(prefetch_pool.submit(_fetch_batch, _next_batch_indices()))

    if (
        is_online
        and not args.dry_run
        and backbone_extractor is not None
        and not hasattr(backbone_extractor, "_online_ram_cache")
    ):
        backbone_extractor._online_ram_cache = {}
        backbone_extractor._ram_cache_full = False

    num_flow_t = max(1, int(getattr(args, "num_flow_timesteps", 1)))
    use_cudagraph_mark = bool(
        args.compile_loss and device.type == "cuda" and not args.dry_run and compile_mode == "reduce-overhead"
    )
    log_loss_accum = torch.zeros((), device=device, dtype=torch.float32)
    log_steps = 0

    save_samples_milestones = _parse_sorted_int_list(getattr(args, "save_samples", ""))
    save_minutes_milestones = _parse_sorted_float_list(getattr(args, "save_minutes", ""))
    saved_sample_milestones: set[int] = set()
    saved_minute_milestones: set[float] = set()

    backend_val = args.backbone
    if is_online:
        b_k = args.online_backbone.replace("-", "_").lower()
        if b_k == "cosmos3_super":
            backend_val = "cosmos3_super"
        elif b_k == "cosmos3_nano":
            backend_val = "cosmos3_nano"
        elif "cosmos3" in b_k:
            backend_val = "cosmos3_edge"
        elif any(k in b_k for k in ("cosmos2b", "cosmos_2b", "cosmos_t2", "cosmos")):
            backend_val = "cosmos"
        elif any(k in b_k for k in ("flux2", "flux")):
            backend_val = "flux2_klein"

    def _build_deployment_config(target_dir: Path, lora_weights_path: Path | None) -> dict[str, Any]:
        state_dim_out = int(normalizer.state_mean.shape[0])
        action_dim_out = int(normalizer.action_mean.shape[0])
        cfg_out: dict[str, Any] = {
            "type": "video_vam",
            "backend": backend_val,
            "device": "cuda",
            "input_features": {
                "observation.images.front": {"type": "VISUAL", "shape": [3, 480, 640]},
                "observation.state": {"type": "STATE", "shape": [state_dim_out]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [action_dim_out]}},
            "camera_key": "observation.images.front",
            "action_seed": 0,
            "online_trained": is_online,
            "online_backbone": args.online_backbone if is_online else None,
            "augmented": args.augment,
            "train_stride": args.train_stride if is_online else None,
        }
        if "cosmos3" in backend_val:
            resolved_lora_weights = (
                str(lora_weights_path)
                if (lora_weights_path is not None and lora_weights_path.is_file())
                else (str(args.backbone_lora_weights) if args.backbone_lora_weights else None)
            )
            resolved_cfg_fps = (
                float(backbone_extractor.config.fps)
                if (backbone_extractor is not None and hasattr(backbone_extractor, "config"))
                else (
                    float(args.backbone_fps)
                    if getattr(args, "backbone_fps", None) is not None
                    else (float(dataset_contract.fps) if is_online else 10.0)
                )
            )
            default_c3_ckpt = str(_default_cosmos3_checkpoint(backend_val))
            cfg_quant = getattr(args, "backbone_quantize", "none")
            cfg_out.update(
                {
                    "cosmos3_checkpoint": str(args.backbone_checkpoint or default_c3_ckpt),
                    "cosmos3_layer": int(args.backbone_layer),
                    "cosmos3_lora_weights": resolved_lora_weights,
                    "cosmos3_lora_rank": args.backbone_lora_rank,
                    "cosmos3_lora_alpha": args.backbone_lora_alpha,
                    "cosmos3_lora_use_dora": bool(getattr(args, "backbone_lora_dora", False)),
                    "cosmos3_quantization": None if cfg_quant in (None, "none") else cfg_quant,
                    "cosmos3_prompt": args.backbone_prompt,
                    "cosmos3_fps": resolved_cfg_fps,
                    "cosmos3_image_height": int(getattr(args, "image_height", 480)),
                    "cosmos3_image_width": int(getattr(args, "image_width", 640)),
                    "history_size": int(args.history_size),
                    "history_stride": int(args.history_stride),
                    "history_offsets": list(parsed_history_offsets)
                    if parsed_history_offsets is not None
                    else None,
                    "use_history_poses": use_history_poses,
                    "history_pose_dim": history_pose_dim,
                    "history_dropout_prob": float(getattr(args, "history_dropout_prob", 0.0)),
                    "delta_actions": bool(args.delta_actions),
                    "state_dim": state_dim_out,
                    "state_feature_groups": str(args.state_feature_groups),
                }
            )
        elif backend_val == "cosmos":
            cfg_out.update(
                {
                    "cosmos_state_t": 2,
                    "cosmos_context_transform": "none",
                    "cosmos_checkpoint": str(
                        args.backbone_checkpoint
                        or (
                            _default_vam_cache_dir()
                            / "mimic-video-f2833903/video_backbone/v2w_pretrained_cosmos.pt"
                        )
                    ),
                    "cosmos_lora_weights": str(args.backbone_lora_weights)
                    if args.backbone_lora_weights
                    else None,
                    "cosmos_lora_rank": args.backbone_lora_rank,
                    "cosmos_lora_alpha": args.backbone_lora_alpha,
                }
            )
        elif backend_val == "flux2_klein":
            cfg_out.update(
                {
                    "flux2_tap_location": "junction",
                    "flux2_lora_weights": str(args.backbone_lora_weights)
                    if args.backbone_lora_weights
                    else None,
                    "flux2_lora_rank": args.backbone_lora_rank,
                    "flux2_lora_alpha": args.backbone_lora_alpha,
                }
            )
        return cfg_out

    def _save_milestone_deployment_dir(milestone_dir: Path, step_num: int, *, apply_ema: bool = True) -> None:
        milestone_dir.mkdir(parents=True, exist_ok=True)
        ema_ctx_ms = ema.average_parameters() if (apply_ema and ema is not None) else contextlib.nullcontext()
        lora_dst: Path | None = None
        with ema_ctx_ms:
            save_weights_artifact(milestone_dir, "best", decoder.state_dict(), step_num, run_manifest)
            if backbone_trainable_params and hasattr(backbone_extractor, "transformer"):
                from lerobot.policies.vam.cosmos3_lora import save_cosmos3_lora

                lora_dst = milestone_dir / "best_backbone_lora.safetensors"
                save_cosmos3_lora(
                    backbone_extractor.transformer,
                    lora_dst,
                    rank=args.backbone_lora_rank,
                    alpha=args.backbone_lora_alpha,
                    use_dora=bool(getattr(args, "backbone_lora_dora", False)),
                )
            elif args.backbone_lora_weights:
                src_lora = Path(args.backbone_lora_weights).expanduser().resolve()
                if src_lora.is_file():
                    lora_dst = milestone_dir / "best_backbone_lora.safetensors"
                    shutil.copy2(src_lora, lora_dst)
        norm_src = args.output_dir / "normalizer.safetensors"
        if norm_src.is_file():
            shutil.copy2(norm_src, milestone_dir / "normalizer.safetensors")
        else:
            save_file(
                normalizer.state_dict(),
                str(milestone_dir / "normalizer.safetensors"),
                metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
            )
        norm_json_src = args.output_dir / "normalizer.json"
        if norm_json_src.is_file():
            shutil.copy2(norm_json_src, milestone_dir / "normalizer.json")
        ms_cfg = _build_deployment_config(milestone_dir, lora_dst)
        (milestone_dir / "config.json").write_text(json.dumps(ms_cfg, indent=2) + "\n")
        if use_vis_attn_res:
            (milestone_dir / "visual_attnres_meta.json").write_text(
                json.dumps(
                    {
                        "use_visual_attn_res": True,
                        "backbone_tap_layers": list(tap_layers),
                    },
                    indent=2,
                )
                + "\n"
            )

    def _promote_eval_snapshot(src_dir: Path, dst_dir: Path, *, promote_to_root: bool = False) -> None:
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
        dst_lora = dst_dir / "best_backbone_lora.safetensors"
        dst_cfg = _build_deployment_config(dst_dir, dst_lora if dst_lora.is_file() else None)
        (dst_dir / "config.json").write_text(json.dumps(dst_cfg, indent=2) + "\n")
        if promote_to_root:
            src_best = src_dir / "best.safetensors"
            if src_best.is_file():
                shutil.copy2(src_best, args.output_dir / "best.safetensors")
            src_best_json = src_dir / "best.json"
            if src_best_json.is_file():
                shutil.copy2(src_best_json, args.output_dir / "best.json")
            src_lora = src_dir / "best_backbone_lora.safetensors"
            if src_lora.is_file():
                shutil.copy2(src_lora, args.output_dir / "best_backbone_lora.safetensors")

    saved_eval_dirs: dict[int, Path] = {}
    eval_meta_by_step: dict[int, dict[str, Any]] = {}
    best_minimax_step = 0
    best_dircos_val = float("-inf")
    best_dircos_step = 0

    while opt_step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)

        for _micro_step in range(args.grad_accum_steps):
            if pre_latents is not None:
                assert (
                    backbone_extractor is not None
                    and train_states_gpu is not None
                    and train_actions_gpu is not None
                    and train_paddings_gpu is not None
                )
                b_idxs = _next_batch_indices()
                b_idx_t = torch.tensor(b_idxs, device=device, dtype=torch.long)
                states = train_states_gpu[b_idx_t]
                actions = train_actions_gpu[b_idx_t]
                action_is_pad = train_paddings_gpu[b_idx_t]
                sample_w = train_weights_gpu[b_idx_t] if train_weights_gpu is not None else None
                batch_history_states = (
                    train_history_states_gpu[b_idx_t] if train_history_states_gpu is not None else None
                )
                p_idx = random.randrange(pre_latents.shape[0])
                if pre_latents.is_cuda:
                    latents_batch = pre_latents[p_idx, b_idx_t]
                else:
                    latents_batch = pre_latents[p_idx, b_idxs].to(device=device, non_blocking=True)
                train_bb = bool(backbone_trainable_params)
                if train_bb:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        tapped = backbone_extractor.forward_transformer_blocks(latents_batch)
                        contexts = _extract_tapped_context(
                            tapped, tap_layers, use_visual_attn_res=use_vis_attn_res, device=device
                        )
                else:
                    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        tapped = backbone_extractor.forward_transformer_blocks(latents_batch)
                        contexts = _extract_tapped_context(
                            tapped, tap_layers, use_visual_attn_res=use_vis_attn_res, device=device
                        )
                if kinematics is not None:
                    states = joints_to_cartesian(states, kinematics)
                    actions = joints_to_cartesian(actions, kinematics)
                else:
                    states, actions_out, batch_history_states = apply_history_calibration_and_dropout(
                        states,
                        actions,
                        batch_history_states,
                        delta_actions=bool(args.delta_actions),
                        offset_aug_deg=float(args.state_offset_aug_deg),
                        state_dropout_prob=float(args.state_dropout_prob),
                        history_dropout_prob=float(getattr(args, "history_dropout_prob", 0.0)),
                    )
                    assert actions_out is not None
                    actions = actions_out
                if use_cudagraph_mark:
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    loss_kwargs: dict[str, Any] = {
                        "state": states,
                        "action": actions,
                        "context": contexts,
                        "action_is_pad": action_is_pad,
                        "sample_weight": sample_w,
                    }
                    if batch_history_states is not None:
                        loss_kwargs["history_poses"] = batch_history_states
                        loss_kwargs["history_rel_times"] = history_rel_times_gpu
                    if num_flow_t > 1:
                        loss_kwargs["num_flow_timesteps"] = num_flow_t
                    loss = flow_matching_loss_fn(**loss_kwargs)
                loss_scaled = loss / args.grad_accum_steps
                loss_scaled.backward()
                log_loss_accum = log_loss_accum + loss.detach().float() / args.grad_accum_steps
                continue

            if prefetch_pool is not None:
                batch_items = prefetch_queue.pop(0).result()
                prefetch_queue.append(prefetch_pool.submit(_fetch_batch, _next_batch_indices()))
            else:
                batch_items = _fetch_batch(_next_batch_indices())

            states = torch.stack([item.state for item in batch_items]).to(device=device, dtype=torch.float32)
            actions = torch.stack([item.action for item in batch_items]).to(
                device=device, dtype=torch.float32
            )
            if is_online:
                if args.dry_run:
                    if use_vis_attn_res:
                        contexts = torch.randn(
                            len(batch_items), len(tap_layers), num_tokens, input_channels, device=device
                        )
                    else:
                        contexts = torch.randn(len(batch_items), num_tokens, input_channels, device=device)
                else:
                    assert backbone_extractor is not None
                    train_bb = bool(backbone_trainable_params)
                    ram_cache: dict[str, Tensor] = getattr(backbone_extractor, "_online_ram_cache", {})
                    if (
                        not train_bb
                        and not args.augment
                        and all(item.sample_id in ram_cache for item in batch_items)
                    ):
                        contexts = torch.stack([ram_cache[item.sample_id] for item in batch_items]).to(
                            device=device
                        )
                    else:
                        raw_rgb = torch.stack(
                            [item.rgb.to(device=device, non_blocking=True) for item in batch_items]
                        )
                        if args.augment:
                            if getattr(args, "aug_strategy", "physics") == "physics":
                                rgb_in = physics_augment_temporal_window_gpu(raw_rgb)
                            else:
                                rgb_in = augment_temporal_window_gpu(
                                    raw_rgb, spatial_crop=getattr(args, "spatial_crop", False)
                                )
                        else:
                            rgb_in = unaugmented_temporal_window_gpu(raw_rgb)

                        if (
                            train_bb
                            and hasattr(backbone_extractor, "encode_latents")
                            and hasattr(backbone_extractor, "forward_transformer_blocks")
                        ):
                            if not hasattr(backbone_extractor, "_online_latent_cache"):
                                backbone_extractor._online_latent_cache = {}
                            lat_cache: dict[str, Tensor] = backbone_extractor._online_latent_cache
                            if not args.augment and all(item.sample_id in lat_cache for item in batch_items):
                                latents_batch = torch.stack(
                                    [lat_cache[item.sample_id] for item in batch_items]
                                ).to(device=device, non_blocking=True)
                            else:
                                with (
                                    torch.no_grad(),
                                    torch.autocast(device_type=device.type, dtype=torch.bfloat16),
                                ):
                                    latents_batch = backbone_extractor.encode_latents(rgb_in)
                                    if (
                                        not args.augment
                                        and not getattr(backbone_extractor, "_ram_cache_full", False)
                                        and len(lat_cache) < 16384
                                    ):
                                        if (
                                            len(lat_cache) % 128 == 0
                                            and OnlineVideoDataset._get_available_ram_bytes() < 12 * (1024**3)
                                        ):
                                            backbone_extractor._ram_cache_full = True
                                        else:
                                            for b_item, lat_t in zip(
                                                batch_items, latents_batch, strict=False
                                            ):
                                                lat_cache[b_item.sample_id] = lat_t.detach().cpu()
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                                tapped = backbone_extractor.forward_transformer_blocks(latents_batch)
                                contexts = _extract_tapped_context(
                                    tapped, tap_layers, use_visual_attn_res=use_vis_attn_res, device=device
                                )
                        else:
                            with (
                                torch.no_grad(),
                                torch.autocast(device_type=device.type, dtype=torch.bfloat16),
                            ):
                                if hasattr(backbone_extractor, "encode_latents") and hasattr(
                                    backbone_extractor, "forward_transformer_blocks"
                                ):
                                    latents_batch = backbone_extractor.encode_latents(rgb_in)
                                    tapped = backbone_extractor.forward_transformer_blocks(latents_batch)
                                    contexts = _extract_tapped_context(
                                        tapped,
                                        tap_layers,
                                        use_visual_attn_res=use_vis_attn_res,
                                        device=device,
                                    )
                                else:
                                    extracted_list = []
                                    for b_i in range(rgb_in.shape[0]):
                                        out_f = backbone_extractor.extract(rgb_frames=rgb_in[b_i : b_i + 1])
                                        extracted_list.append(out_f.features)
                                    contexts = torch.cat(extracted_list, dim=0).to(device=device)
                                if (
                                    not args.augment
                                    and not getattr(backbone_extractor, "_ram_cache_full", False)
                                    and len(ram_cache) < 4096
                                ):
                                    if len(
                                        ram_cache
                                    ) % 128 == 0 and OnlineVideoDataset._get_available_ram_bytes() < 14 * (
                                        1024**3
                                    ):
                                        backbone_extractor._ram_cache_full = True
                                    else:
                                        for b_item, ctx_t in zip(batch_items, contexts, strict=False):
                                            ram_cache[b_item.sample_id] = ctx_t.detach().cpu()
            else:
                contexts = torch.stack([item.context for item in batch_items]).to(device=device)
            action_is_pad = torch.stack([item.action_is_pad for item in batch_items]).to(
                device=device, dtype=torch.bool
            )
            batch_history_states = (
                torch.stack([item.history_states for item in batch_items]).to(
                    device=device, dtype=torch.float32
                )
                if (use_history_poses and getattr(batch_items[0], "history_states", None) is not None)
                else None
            )

            if kinematics is not None:
                states = joints_to_cartesian(states, kinematics)
                actions = joints_to_cartesian(actions, kinematics)
            else:
                states, actions_out, batch_history_states = apply_history_calibration_and_dropout(
                    states,
                    actions,
                    batch_history_states,
                    delta_actions=bool(args.delta_actions),
                    offset_aug_deg=float(args.state_offset_aug_deg),
                    state_dropout_prob=float(args.state_dropout_prob),
                    history_dropout_prob=float(getattr(args, "history_dropout_prob", 0.0)),
                )
                assert actions_out is not None
                actions = actions_out

            sample_w: Tensor | None = None
            if args.critical_weight != 1.0 or args.idle_weight != 1.0:
                sample_w = torch.tensor(
                    [float(getattr(item, "sample_weight", 1.0)) for item in batch_items],
                    device=device,
                    dtype=torch.float32,
                )

            # Flow matching loss under BF16 autocast with strict padding masking & optional sample weights
            if use_cudagraph_mark:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                loss_kwargs = {
                    "state": states,
                    "action": actions,
                    "context": contexts,
                    "action_is_pad": action_is_pad,
                    "sample_weight": sample_w,
                }
                if batch_history_states is not None:
                    loss_kwargs["history_poses"] = batch_history_states
                    loss_kwargs["history_rel_times"] = history_rel_times_gpu
                if num_flow_t > 1:
                    loss_kwargs["num_flow_timesteps"] = num_flow_t
                loss = flow_matching_loss_fn(**loss_kwargs)

            loss_scaled = loss / args.grad_accum_steps
            loss_scaled.backward()
            log_loss_accum = log_loss_accum + loss.detach().float() / args.grad_accum_steps

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)

        optimizer.step()
        scheduler.step()
        opt_step += 1
        if ema is not None:
            ema.update(opt_step)
        log_steps += 1

        samples_seen = opt_step * args.batch_size * max(1, args.grad_accum_steps)
        elapsed_min = (time.time() - start_time) / 60.0
        for m_samples in save_samples_milestones:
            if m_samples not in saved_sample_milestones and samples_seen >= m_samples:
                ms_dir = args.output_dir / f"samples_{m_samples:07d}"
                _save_milestone_deployment_dir(ms_dir, opt_step)
                saved_sample_milestones.add(m_samples)
                print(
                    f"[smolexpert] Saved matched-sample deployment dir ({samples_seen:,} >= {m_samples:,} samples) -> {ms_dir}",
                    flush=True,
                )
        for t_min in save_minutes_milestones:
            if t_min not in saved_minute_milestones and elapsed_min >= t_min:
                ms_dir = args.output_dir / f"minutes_{int(round(t_min)):02d}"
                _save_milestone_deployment_dir(ms_dir, opt_step)
                saved_minute_milestones.add(t_min)
                print(
                    f"[smolexpert] Saved matched-time deployment dir ({elapsed_min:.2f} >= {t_min:g} min) -> {ms_dir}",
                    flush=True,
                )
        if args.save_last_every > 0 and opt_step % args.save_last_every == 0:
            ema_ctx_last = ema.average_parameters() if ema is not None else contextlib.nullcontext()
            with ema_ctx_last:
                save_weights_artifact(args.output_dir, "last", decoder.state_dict(), opt_step, run_manifest)
                if backbone_trainable_params and hasattr(backbone_extractor, "transformer"):
                    from lerobot.policies.vam.cosmos3_lora import save_cosmos3_lora

                    save_cosmos3_lora(
                        backbone_extractor.transformer,
                        args.output_dir / "last_backbone_lora.safetensors",
                        rank=args.backbone_lora_rank,
                        alpha=args.backbone_lora_alpha,
                        use_dora=bool(getattr(args, "backbone_lora_dora", False)),
                    )

        log_interval = 20 if is_online else max(1, args.val_every // 5)
        if opt_step % log_interval == 0 or opt_step == args.max_steps:
            avg_loss = float((log_loss_accum / max(1, log_steps)).item())
            log_loss_accum.zero_()
            log_steps = 0
            current_lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - start_time
            print(
                f"Step {opt_step}/{args.max_steps} | Loss: {avg_loss:.4f} | "
                f"LR: {current_lr:.2e} | Elapsed: {elapsed:.1f}s",
                flush=True,
            )

        # Periodic Validation & Early Stopping Check on exact optimizer step boundaries
        max_sec = getattr(args, "max_train_seconds", None)
        time_limit_reached = max_sec is not None and (time.time() - start_time) >= float(max_sec)
        if opt_step % args.val_every == 0 or opt_step == args.max_steps or time_limit_reached:
            ema_ctx_val = ema.average_parameters() if ema is not None else contextlib.nullcontext()
            with ema_ctx_val:
                val_metrics = evaluate_validation(
                    decoder,
                    val_dataset,
                    device=device,
                    batch_size=args.batch_size,
                    num_steps=args.num_steps,
                    seed=args.seed,
                    val_flow_num_t=args.val_flow_num_t,
                    val_m_samples=val_m_samples,
                    extractor=backbone_extractor,
                    kinematics=kinematics,
                )
                rmse = float(val_metrics["val_rmse"])
                arm_rmse = float(val_metrics["arm_rmse_deg"])
                gripper_rmse = float(val_metrics["gripper_rmse"])
                h1 = float(val_metrics["val_h1"])
                first5 = float(val_metrics["val_first5"])
                first5_pooled = float(val_metrics["val_first5_pooled_rmse"])
                dir_cos = float(val_metrics["val_dir_cos"])
                flow = float(val_metrics["val_flow_loss"])

                eval2_metrics = None
                eval2_rmse, eval2_arm, eval2_grip, eval2_h1, eval2_first5, eval2_dir_cos, eval2_flow = (
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                if eval2_dataset is not None:
                    eval2_metrics = evaluate_validation(
                        decoder,
                        eval2_dataset,
                        device=device,
                        batch_size=args.batch_size,
                        num_steps=args.num_steps,
                        seed=args.seed + 1000,
                        val_flow_num_t=args.val_flow_num_t,
                        extractor=backbone_extractor,
                    )
                    eval2_rmse = float(eval2_metrics["val_rmse"])
                    eval2_arm = float(eval2_metrics["arm_rmse_deg"])
                    eval2_grip = float(eval2_metrics["gripper_rmse"])
                    eval2_h1 = float(eval2_metrics["val_h1"])
                    eval2_first5 = float(eval2_metrics["val_first5"])
                    eval2_dir_cos = float(eval2_metrics["val_dir_cos"])
                    eval2_flow = float(eval2_metrics["val_flow_loss"])

                mm_info: dict[str, Any] | None = None
                if use_minimax and minimax_tracker is not None:
                    eval_dir = args.output_dir / f"eval_{opt_step:06d}"
                    _save_milestone_deployment_dir(eval_dir, opt_step, apply_ema=False)
                    saved_eval_dirs[opt_step] = eval_dir
                    if dir_cos > best_dircos_val:
                        best_dircos_val = dir_cos
                        best_dircos_step = opt_step
                        _promote_eval_snapshot(
                            eval_dir, args.output_dir / "best_dircos", promote_to_root=False
                        )
                    mm_info = minimax_tracker.record(
                        step=opt_step,
                        q_profile=val_metrics["q_1m_dc_step"],
                        speed_ratio=float(val_metrics["val_speed_ratio"]),
                        val_dir_cos=dir_cos,
                        extra={
                            "val_h1": h1,
                            "val_first5": first5,
                            "val_rmse": rmse,
                            "val_flow_loss": flow,
                            "val_dir_cos_mean_m": float(val_metrics["val_dir_cos_mean_m"]),
                        },
                    )
                    (args.output_dir / "minimax_ranking.json").write_text(
                        json.dumps(minimax_tracker.ranking_summary(), indent=2) + "\n"
                    )
                    is_best = bool(mm_info["is_new_best"])
                    select_val = float(mm_info["best_score"])
                    early_stopping.best_step = int(mm_info["best_step"])
                    early_stopping.best_metric = float(mm_info["best_score"])
                    early_stopping.bad_evaluations = int(mm_info["bad_evals"])
                    early_stopping.should_stop = bool(mm_info["should_stop"])
                else:
                    select_val = float(val_metrics[args.select_metric])
                    is_best = early_stopping.update(select_val, opt_step)

                marker = f" *** BEST ({args.select_metric}) ***" if is_best else ""
                mm_str = (
                    f" | DirCos-M{val_m_samples}: {float(val_metrics['val_dir_cos_mean_m']):.3f}"
                    f" | Spd: {float(val_metrics['val_speed_ratio']):.2f}"
                    f" | MinimaxBest: @{mm_info['best_step']}({mm_info['best_score']:.4f})"
                    if (use_minimax and mm_info is not None)
                    else ""
                )
                if eval2_dataset is not None:
                    print(
                        f"[Eval @ {opt_step}] Eval-1 Val Loss: {flow:.4f} | RMSE: {rmse:.3f} (Arm: {arm_rmse:.3f}°, Grip: {gripper_rmse:.3f}) | H1: {h1:.3f} | First-5: {first5:.3f} | DirCos: {dir_cos:.3f}{mm_str} "
                        f"|| Eval-2 Val Loss: {eval2_flow:.4f} | RMSE: {eval2_rmse:.3f} (Arm: {eval2_arm:.3f}°, Grip: {eval2_grip:.3f}) | H1: {eval2_h1:.3f} | First-5: {eval2_first5:.3f} | DirCos: {eval2_dir_cos:.3f} "
                        f"(Patience: {early_stopping.bad_evaluations}/{early_stopping.patience}){marker}",
                        flush=True,
                    )
                else:
                    cart_info = (
                        f" | Cart: {val_metrics['cart_pos_mm']:.2f}mm" if "cart_pos_mm" in val_metrics else ""
                    )
                    print(
                        f"[Eval @ {opt_step}] Val Loss: {flow:.4f} | RMSE: {rmse:.3f} (Arm: {arm_rmse:.3f}°, Grip: {gripper_rmse:.3f}){cart_info} | "
                        f"H1: {h1:.3f} | First-5: {first5:.3f} | DirCos: {dir_cos:.3f}{mm_str} "
                        f"(Patience: {early_stopping.bad_evaluations}/{early_stopping.patience}){marker}",
                        flush=True,
                    )

                eval_record: dict[str, Any] = {
                    "step": opt_step,
                    "val_rmse": rmse,
                    "val_h1": h1,
                    "val_first5": first5,
                    "val_first5_pooled_rmse": first5_pooled,
                    "arm_rmse_deg": arm_rmse,
                    "gripper_rmse": gripper_rmse,
                    "val_dir_cos": dir_cos,
                    "val_flow_loss": flow,
                    "eval1_rmse": rmse,
                    "eval1_h1": h1,
                    "eval1_first5": first5,
                    "eval1_dir_cos": dir_cos,
                    "eval1_flow_loss": flow,
                    "select_metric": args.select_metric,
                    "is_best": is_best,
                    "bad_evaluations": early_stopping.bad_evaluations,
                    "protocol": effective_protocol,
                }
                if use_minimax and mm_info is not None:
                    eval_record.update(
                        {
                            "val_m_samples": int(val_m_samples),
                            "val_dir_cos_mean_m": float(val_metrics["val_dir_cos_mean_m"]),
                            "val_speed_ratio": float(val_metrics["val_speed_ratio"]),
                            "q_1m_dc_step": val_metrics["q_1m_dc_step"],
                            "q_mse_exec": val_metrics["q_mse_exec"],
                            "minimax_best_step": int(mm_info["best_step"]),
                            "minimax_best_score": float(mm_info["best_score"]),
                        }
                    )
                if eval2_dataset is not None:
                    eval_record.update(
                        {
                            "eval2_rmse": eval2_rmse,
                            "eval2_arm_rmse_deg": eval2_arm,
                            "eval2_gripper_rmse": eval2_grip,
                            "eval2_h1": eval2_h1,
                            "eval2_first5": eval2_first5,
                            "eval2_dir_cos": eval2_dir_cos,
                            "eval2_flow_loss": eval2_flow,
                        }
                    )
                with open(args.output_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(eval_record) + "\n")

                step_best_meta: dict[str, Any] = {
                    "step": opt_step,
                    "select_metric": args.select_metric,
                    "val_rmse": rmse,
                    "val_h1": h1,
                    "val_first5": first5,
                    "val_first5_pooled_rmse": first5_pooled,
                    "arm_rmse_deg": arm_rmse,
                    "gripper_rmse": gripper_rmse,
                    "val_dir_cos": dir_cos,
                    "val_flow_loss": flow,
                    "eval1_rmse": rmse,
                    "eval1_h1": h1,
                    "eval1_first5": first5,
                    "eval1_dir_cos": dir_cos,
                    "eval1_flow_loss": flow,
                    "backbone": args.backbone,
                    "protocol": effective_protocol,
                    "train_episodes": list(train_eps),
                    "val_episodes": list(val_eps),
                }
                if use_minimax and mm_info is not None:
                    step_best_meta.update(
                        {
                            "val_m_samples": int(val_m_samples),
                            "val_dir_cos_mean_m": float(val_metrics["val_dir_cos_mean_m"]),
                            "val_speed_ratio": float(val_metrics["val_speed_ratio"]),
                            "minimax_best_score": float(mm_info["best_score"]),
                        }
                    )
                if eval2_dataset is not None:
                    step_best_meta.update(
                        {
                            "eval2_rmse": eval2_rmse,
                            "eval2_arm_rmse_deg": eval2_arm,
                            "eval2_gripper_rmse": eval2_grip,
                            "eval2_h1": eval2_h1,
                            "eval2_first5": eval2_first5,
                            "eval2_dir_cos": eval2_dir_cos,
                            "eval2_flow_loss": eval2_flow,
                            "eval2_episodes": list(eval2_eps),
                        }
                    )
                eval_meta_by_step[opt_step] = step_best_meta

                if use_minimax and mm_info is not None:
                    win_step = int(mm_info["best_step"])
                    if win_step != best_minimax_step and win_step in saved_eval_dirs:
                        best_minimax_step = win_step
                        _promote_eval_snapshot(
                            saved_eval_dirs[win_step],
                            args.output_dir / "best_minimax",
                            promote_to_root=True,
                        )
                        win_meta = dict(eval_meta_by_step.get(win_step, step_best_meta))
                        win_meta["minimax_best_score"] = float(mm_info["best_score"])
                        (args.output_dir / "best_metrics.json").write_text(
                            json.dumps(win_meta, indent=2) + "\n"
                        )
                elif is_best:
                    save_weights_artifact(
                        args.output_dir,
                        "best",
                        decoder.state_dict(),
                        opt_step,
                        run_manifest,
                        metric=select_val,
                    )
                    if backbone_trainable_params and hasattr(backbone_extractor, "transformer"):
                        from lerobot.policies.vam.cosmos3_lora import save_cosmos3_lora

                        save_cosmos3_lora(
                            backbone_extractor.transformer,
                            args.output_dir / "best_backbone_lora.safetensors",
                            rank=args.backbone_lora_rank,
                            alpha=args.backbone_lora_alpha,
                            use_dora=bool(getattr(args, "backbone_lora_dora", False)),
                        )
                    (args.output_dir / "best_metrics.json").write_text(
                        json.dumps(step_best_meta, indent=2) + "\n"
                    )

            decoder.train()

            if early_stopping.should_stop:
                best_fmt = (
                    f"Best Val Flow Loss: {early_stopping.best_metric:.4f}"
                    if args.select_metric == "val_flow_loss"
                    else f"Best {args.select_metric}: {early_stopping.best_metric:.3f}"
                )
                print(
                    f"Early stopping triggered at step {opt_step}: no {args.select_metric} improvement "
                    f"for {early_stopping.patience} evaluations. {best_fmt} "
                    f"at step {early_stopping.best_step}."
                )
                break
            if time_limit_reached:
                print(
                    f"Wall-clock time limit ({max_sec}s) reached at step {opt_step} "
                    f"(elapsed {time.time() - start_time:.1f}s). Finishing cleanly...",
                    flush=True,
                )
                break

    total_time = time.time() - start_time
    if prefetch_pool is not None:
        prefetch_pool.shutdown(wait=False, cancel_futures=True)

    # Promote final winning minimax snapshot & prune temporary eval_XXXXXX directories.
    if use_minimax and minimax_tracker is not None:
        win_step = int(minimax_tracker.best_step)
        if win_step in saved_eval_dirs:
            _promote_eval_snapshot(
                saved_eval_dirs[win_step],
                args.output_dir / "best_minimax",
                promote_to_root=True,
            )
            if win_step in eval_meta_by_step:
                (args.output_dir / "best_metrics.json").write_text(
                    json.dumps(eval_meta_by_step[win_step], indent=2) + "\n"
                )
        for _ev_step, ev_dir in saved_eval_dirs.items():
            if ev_dir.exists() and ev_dir.name.startswith("eval_"):
                shutil.rmtree(ev_dir, ignore_errors=True)

    # Save final weights (EMA when enabled) before loading best for final evaluation.
    ema_ctx_final = ema.average_parameters() if ema is not None else contextlib.nullcontext()
    with ema_ctx_final:
        save_weights_artifact(args.output_dir, "last", decoder.state_dict(), opt_step, run_manifest)
        if backbone_trainable_params and hasattr(backbone_extractor, "transformer"):
            from lerobot.policies.vam.cosmos3_lora import save_cosmos3_lora

            save_cosmos3_lora(
                backbone_extractor.transformer,
                args.output_dir / "last_backbone_lora.safetensors",
                rank=args.backbone_lora_rank,
                alpha=args.backbone_lora_alpha,
                use_dora=bool(getattr(args, "backbone_lora_dora", False)),
            )

    # Final evaluation of best checkpoint on both Eval-1 and Eval-2
    if best_checkpoint_path.is_file():
        print("Loading best checkpoint for final dual evaluation...")
        best_state = load_file(str(best_checkpoint_path))
        decoder.load_state_dict(best_state)
        best_bb_lora_path = args.output_dir / "best_backbone_lora.safetensors"
        if (
            backbone_trainable_params
            and best_bb_lora_path.is_file()
            and hasattr(backbone_extractor, "transformer")
        ):
            from lerobot.policies.vam.cosmos3_lora import load_cosmos3_lora

            load_cosmos3_lora(
                backbone_extractor.transformer,
                best_bb_lora_path,
                rank=args.backbone_lora_rank,
                alpha=args.backbone_lora_alpha,
                use_dora=bool(getattr(args, "backbone_lora_dora", False)),
            )

    final_eval1 = evaluate_validation(
        decoder,
        val_dataset,
        device=device,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        seed=args.seed,
        val_flow_num_t=args.val_flow_num_t,
        extractor=backbone_extractor,
        kinematics=kinematics,
    )
    final_eval2 = None
    if eval2_dataset is not None:
        final_eval2 = evaluate_validation(
            decoder,
            eval2_dataset,
            device=device,
            batch_size=args.batch_size,
            num_steps=args.num_steps,
            seed=args.seed + 1000,
            val_flow_num_t=args.val_flow_num_t,
            extractor=backbone_extractor,
        )

    dual_summary = {
        "backbone": args.backbone,
        "protocol": effective_protocol,
        "best_step": early_stopping.best_step,
        "total_steps": opt_step,
        "total_time_seconds": total_time,
        "eval1_historical": {
            "val_rmse": float(final_eval1["val_rmse"]),
            "val_h1": float(final_eval1["val_h1"]),
            "val_first5": float(final_eval1["val_first5"]),
            "val_first5_pooled_rmse": float(final_eval1["val_first5_pooled_rmse"]),
            "arm_rmse_deg": float(final_eval1["arm_rmse_deg"]),
            "gripper_rmse": float(final_eval1["gripper_rmse"]),
            "val_dir_cos": float(final_eval1["val_dir_cos"]),
            "val_flow_loss": float(final_eval1["val_flow_loss"]),
            "per_joint_rmse_deg": final_eval1["per_joint_rmse_deg"],
            "episodes": list(val_eps),
            "samples": len(val_dataset),
        },
    }
    if final_eval2 is not None:
        dual_summary["eval2_new_benchmark"] = {
            "val_rmse": float(final_eval2["val_rmse"]),
            "val_h1": float(final_eval2["val_h1"]),
            "val_first5": float(final_eval2["val_first5"]),
            "val_first5_pooled_rmse": float(final_eval2["val_first5_pooled_rmse"]),
            "arm_rmse_deg": float(final_eval2["arm_rmse_deg"]),
            "gripper_rmse": float(final_eval2["gripper_rmse"]),
            "val_dir_cos": float(final_eval2["val_dir_cos"]),
            "val_flow_loss": float(final_eval2["val_flow_loss"]),
            "per_joint_rmse_deg": final_eval2["per_joint_rmse_deg"],
            "episodes": list(eval2_eps),
            "samples": len(eval2_dataset),
        }

    (args.output_dir / "final_dual_eval_metrics.json").write_text(json.dumps(dual_summary, indent=2) + "\n")

    summary = {
        "status": "completed",
        "total_steps": opt_step,
        "best_step": early_stopping.best_step,
        "select_metric": args.select_metric,
        "val_m_samples": val_m_samples,
        "best_select_metric": early_stopping.best_metric,
        "best_dircos_step": best_dircos_step if use_minimax else early_stopping.best_step,
        "best_dircos_val": round(best_dircos_val, 4)
        if use_minimax and best_dircos_step > 0
        else float(final_eval1["val_dir_cos"]),
        "best_val_rmse": float(final_eval1["val_rmse"]),
        "best_val_dir_cos": float(final_eval1["val_dir_cos"]),
        "best_val_flow_loss": float(final_eval1["val_flow_loss"]),
        "total_time_seconds": total_time,
        "backbone": args.backbone,
        "protocol": effective_protocol,
        "final_dual_eval": dual_summary,
    }
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n" + "=" * 80)
    print(
        f"FINAL DUAL-EVALUATION BENCHMARK SUMMARY: {args.backbone.upper()} ({effective_protocol}, Best Step: {early_stopping.best_step})"
    )
    print("=" * 80)
    print(f"Eval-Set 1 (Historical Protocol 1.0, eps {val_eps[0]}..{val_eps[-1]}):")
    print(
        f"  Trajectory RMSE: {float(final_eval1['val_rmse']):.3f} | Arm RMSE: {float(final_eval1['arm_rmse_deg']):.3f}° | "
        f"Gripper RMSE: {float(final_eval1['gripper_rmse']):.3f} | H1: {float(final_eval1['val_h1']):.3f} | "
        f"First-5 (Mean): {float(final_eval1['val_first5']):.3f} | First-5 (Pooled): {float(final_eval1['val_first5_pooled_rmse']):.3f} | "
        f"DirCos: {float(final_eval1['val_dir_cos']):.3f}"
    )
    if final_eval2 is not None:
        print(f"Eval-Set 2 (New Benchmark, eps {eval2_eps[0]}..{eval2_eps[-1]}):")
        print(
            f"  Trajectory RMSE: {float(final_eval2['val_rmse']):.3f} | Arm RMSE: {float(final_eval2['arm_rmse_deg']):.3f}° | "
            f"Gripper RMSE: {float(final_eval2['gripper_rmse']):.3f} | H1: {float(final_eval2['val_h1']):.3f} | "
            f"First-5 (Mean): {float(final_eval2['val_first5']):.3f} | First-5 (Pooled): {float(final_eval2['val_first5_pooled_rmse']):.3f} | "
            f"DirCos: {float(final_eval2['val_dir_cos']):.3f}"
        )
    print("=" * 80 + "\n")
    run_manifest["status"] = "completed"
    atomic_write_json(args.output_dir / "run_manifest.json", run_manifest)

    final_lora_path: Path | None = None
    if "cosmos3" in backend_val:
        trained_bb_lora = args.output_dir / "best_backbone_lora.safetensors"
        if not trained_bb_lora.is_file():
            trained_bb_lora = args.output_dir / "last_backbone_lora.safetensors"
        if not backbone_trainable_params and args.backbone_lora_weights:
            src_lora = Path(args.backbone_lora_weights).expanduser().resolve()
            if src_lora.is_file() and not trained_bb_lora.is_file():
                dst_lora = args.output_dir / "best_backbone_lora.safetensors"
                shutil.copy2(src_lora, dst_lora)
                trained_bb_lora = dst_lora
        if trained_bb_lora.is_file():
            final_lora_path = trained_bb_lora

    deployment_cfg = _build_deployment_config(args.output_dir, final_lora_path)
    (args.output_dir / "config.json").write_text(json.dumps(deployment_cfg, indent=2) + "\n")
    if use_vis_attn_res:
        (args.output_dir / "visual_attnres_meta.json").write_text(
            json.dumps(
                {
                    "use_visual_attn_res": True,
                    "backbone_tap_layers": list(tap_layers),
                },
                indent=2,
            )
            + "\n"
        )

    print(f"Training finished in {total_time:.1f}s. Summary written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
