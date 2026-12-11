"""VLM-free SmolVLA action expert for frozen Cosmos contexts.

SmolVLA normally feeds its action expert key/value caches produced by the VLM
prefix.  This module injects Cosmos features at that cache boundary instead:
Cosmos features are LayerNorm/Linear projected to the VLM hidden width, then a
small learned K/V projection produces the 320-wide prefix K/V consumed by the
expert.  The VLM tower is never instantiated or loaded.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import Tensor, nn

from ..common.flow_matching import euler_integrate, sample_time_beta
from ..common.vla_utils import create_sinusoidal_pos_embedding
from ..smolvla.smolvlm_with_expert import apply_rope, get_intermediate_size
from .triton_kernels import (
    triton_fused_add_rms_norm,
    triton_prefix_causal_flash_attn,
    triton_weighted_flow_mse,
)

SMOLVLA_CHECKPOINT = "lerobot/smolvla_base"
SMOLVLM_CONFIG = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
ACTION_HORIZON = 30
ACTION_DIM = 6
MAX_ACTION_DIM = 32
MAX_STATE_DIM = 32
EXPERT_WIDTH_MULTIPLIER = 0.75
NUM_EXPERT_LAYERS = 16
SELF_ATTN_EVERY_N_LAYERS = 2
CUDA_GRAPH_CONTEXT_SHAPE = (1, 4_800, 2_048)


def cuda_graph_shape_eligible(
    state_shape: tuple[int, ...],
    context_shape: tuple[int, ...],
    noise_shape: tuple[int, ...],
    *,
    max_action_dim: int,
    prefix_is_cached: bool,
    action_dim: int = ACTION_DIM,
    state_dim: int | None = None,
) -> bool:
    expected_state_dim = action_dim if state_dim is None else state_dim
    return (
        prefix_is_cached
        and len(state_shape) in (2, 3)
        and state_shape[0] == 1
        and state_shape[-1] == expected_state_dim
        and len(context_shape) == 3
        and context_shape[0] == 1
        and context_shape[1] > 0
        and noise_shape == (1, ACTION_HORIZON, max_action_dim)
    )


@dataclass(frozen=True, slots=True)
class SmolVLANormalizer:
    """SmolVLA's train-split mean/std normalization for state and actions."""

    state_mean: Tensor
    state_std: Tensor
    action_mean: Tensor
    action_std: Tensor
    eps: float = 1e-8
    source_split: str = "train"

    def __post_init__(self) -> None:
        if self.source_split != "train":
            raise ValueError("SmolVLA normalization statistics must come from source_split='train'")
        expected_state_dim = (
            self.state_mean.shape[0]
            if isinstance(self.state_mean, Tensor)
            and self.state_mean.ndim == 1
            and self.state_mean.shape[0] > 0
            else ACTION_DIM
        )
        expected_action_dim = (
            self.action_mean.shape[0]
            if isinstance(self.action_mean, Tensor)
            and self.action_mean.ndim == 1
            and self.action_mean.shape[0] > 0
            else ACTION_DIM
        )
        for name, expected_dim in (
            ("state_mean", expected_state_dim),
            ("state_std", expected_state_dim),
            ("action_mean", expected_action_dim),
            ("action_std", expected_action_dim),
        ):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.ndim != 1 or value.shape[0] != expected_dim:
                raise ValueError(f"{name} must have shape [{expected_dim}]")
            if not torch.is_floating_point(value) or not torch.isfinite(value).all().item():
                raise ValueError(f"{name} must be finite floating-point data")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("normalization eps must be finite and positive")
        if not torch.all(self.state_std >= 0).item() or not torch.all(self.action_std >= 0).item():
            raise ValueError("normalization standard deviations must be non-negative")

    @classmethod
    def from_training_tensors(
        cls,
        state: Tensor,
        action: Tensor,
        *,
        action_is_pad: Tensor | None = None,
        eps: float = 1e-8,
    ) -> SmolVLANormalizer:
        """Compute population mean/std using train episodes only."""
        state_dim = state.shape[-1]
        action_dim = action.shape[-1]
        if state_dim <= 0 or action_dim <= 0:
            raise ValueError(f"state_dim ({state_dim}) and action_dim ({action_dim}) must be positive")
        state_flat = state.detach().to(dtype=torch.float32).reshape(-1, state_dim)
        action_flat = action.detach().to(dtype=torch.float32).reshape(-1, action_dim)
        if action_is_pad is None:
            valid_actions = action_flat
        else:
            if action_is_pad.shape != action.shape[:2] or action_is_pad.dtype is not torch.bool:
                raise ValueError("action_is_pad must have shape [B, 30] and boolean dtype")
            valid_actions = action_flat[~action_is_pad.reshape(-1)]
        if state_flat.numel() == 0 or valid_actions.numel() == 0:
            raise ValueError("cannot normalize an empty train split")
        return cls(
            state_mean=state_flat.mean(dim=0),
            state_std=state_flat.std(dim=0, unbiased=False),
            action_mean=valid_actions.mean(dim=0),
            action_std=valid_actions.std(dim=0, unbiased=False),
            eps=eps,
        )

    def normalize_state(self, state: Tensor) -> Tensor:
        return (state - self.state_mean.to(state)) / (self.state_std.to(state) + self.eps)

    def normalize_action(self, action: Tensor) -> Tensor:
        return (action - self.action_mean.to(action)) / (self.action_std.to(action) + self.eps)

    def denormalize_action(self, action: Tensor) -> Tensor:
        return action * self.action_std.to(action) + self.action_mean.to(action)

    def state_dict(self) -> dict[str, Tensor]:
        return {
            "state_mean": self.state_mean.detach().cpu(),
            "state_std": self.state_std.detach().cpu(),
            "action_mean": self.action_mean.detach().cpu(),
            "action_std": self.action_std.detach().cpu(),
        }


def _tensor_digest(value: Tensor) -> str:
    digest = hashlib.sha256()
    value = value.detach().cpu().contiguous()
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(repr(tuple(value.shape)).encode("utf-8"))
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def checkpoint_tensor_sha256(checkpoint: str | Path, key: str) -> str:
    """Hash one safetensors tensor, including dtype and shape provenance."""
    path = resolve_checkpoint(checkpoint)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if key not in keys:
            raise KeyError(f"checkpoint has no tensor {key!r}")
        return _tensor_digest(handle.get_tensor(key))


def resolve_checkpoint(checkpoint: str | Path) -> Path:
    """Resolve a local directory/file or a Hub model id to model.safetensors."""
    path = Path(checkpoint).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        model_file = path / "model.safetensors"
        if not model_file.is_file():
            raise FileNotFoundError(f"checkpoint directory has no model.safetensors: {path}")
        return model_file
    return Path(hf_hub_download(repo_id=str(checkpoint), filename="model.safetensors"))


def _load_module_from_checkpoint(module: nn.Module, handle: Any, prefix: str) -> dict[str, str]:
    expected = module.state_dict()
    checkpoint_keys = set(handle.keys())
    missing = [prefix + name for name in expected if prefix + name not in checkpoint_keys]
    if missing:
        raise ValueError(f"pretrained SmolVLA checkpoint is missing {missing[:8]}")
    loaded: dict[str, Tensor] = {}
    digests: dict[str, str] = {}
    for name, expected_tensor in expected.items():
        key = prefix + name
        tensor = handle.get_tensor(key)
        if tuple(tensor.shape) != tuple(expected_tensor.shape):
            raise ValueError(
                f"checkpoint tensor {key} has shape {tuple(tensor.shape)}, "
                f"expected {tuple(expected_tensor.shape)}"
            )
        loaded[name] = tensor
        digests[key] = _tensor_digest(tensor)
    module.load_state_dict(loaded, strict=True, assign=True)
    return digests


@dataclass(frozen=True, slots=True)
class SmolExpertPrefixKVCache:
    """Per-layer prefix K/V tensors reusable across action-flow evaluations."""

    keys: tuple[Tensor, ...]
    values: tuple[Tensor, ...]
    pose_keys: tuple[Tensor, ...] | None = None
    pose_values: tuple[Tensor, ...] | None = None

    def __post_init__(self) -> None:
        if not self.keys or len(self.keys) != len(self.values):
            raise ValueError("prefix K/V cache must contain one key and value tensor per expert layer")
        if (self.pose_keys is None) != (self.pose_values is None):
            raise ValueError("pose_keys and pose_values must either both be set or both be None")
        if (
            self.pose_keys is not None
            and self.pose_values is not None
            and (len(self.pose_keys) != len(self.keys) or len(self.pose_values) != len(self.values))
        ):
            raise ValueError("pose K/V cache must contain one key and value tensor per expert layer")


class _ExpertDenoiseLoop(nn.Module):
    """Fixed-shape denoise loop used by the production CUDA-graph runner."""

    def __init__(
        self, decoder: SmolExpertActionDecoder, prefix: SmolExpertPrefixKVCache, num_steps: int
    ) -> None:
        super().__init__()
        if num_steps <= 0:
            raise ValueError("expert CUDA graph requires a positive denoising step count")
        self.decoder = decoder
        self.prefix = prefix
        self.num_steps = num_steps
        parameter = next(decoder.parameters())
        dt = -1.0 / num_steps
        self.register_buffer(
            "time_values",
            torch.tensor(
                [1.0 + step * dt for step in range(num_steps)],
                dtype=torch.float32,
                device=parameter.device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "action_mean",
            decoder.normalizer.action_mean.detach().to(device=parameter.device),
            persistent=False,
        )
        self.register_buffer(
            "action_std",
            decoder.normalizer.action_std.detach().to(device=parameter.device),
            persistent=False,
        )

    def forward(self, noise: Tensor) -> Tensor:
        x_t = noise
        batch_size = noise.shape[0]
        dt = -1.0 / self.num_steps
        for step in range(self.num_steps):
            current_time = self.time_values[step].expand(batch_size)
            velocity = self.decoder._vector_field(self.prefix, x_t, current_time)
            x_t = x_t + dt * velocity
        action = x_t[..., : self.decoder.action_dim]
        return (action * self.action_std.to(dtype=action.dtype) + self.action_mean.to(dtype=action.dtype)).to(
            dtype=torch.float32
        )


class _ExpertCudaGraphRunner:
    """Serialized fixed-shape CUDA graph with mutable noise and prefix buffers."""

    def __init__(self, decoder: SmolExpertActionDecoder) -> None:
        self.decoder = decoder
        self._lock = threading.Lock()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._loop: _ExpertDenoiseLoop | None = None
        self._static_noise: Tensor | None = None
        self._static_prefix: SmolExpertPrefixKVCache | None = None
        self._static_output: Tensor | None = None
        self._decoder_device: torch.device | None = None
        self._decoder_dtype: torch.dtype | None = None
        self.capture_seconds: float | None = None
        self.capture_count = 0

    @staticmethod
    def _clone_prefix(prefix: SmolExpertPrefixKVCache) -> SmolExpertPrefixKVCache:
        return SmolExpertPrefixKVCache(
            tuple(key.detach().clone() for key in prefix.keys),
            tuple(value.detach().clone() for value in prefix.values),
        )

    @staticmethod
    def _same_tensor_layout(left: Tensor, right: Tensor) -> bool:
        return left.shape == right.shape and left.device == right.device and left.dtype == right.dtype

    def _matches(self, noise: Tensor, prefix: SmolExpertPrefixKVCache, num_steps: int) -> bool:
        if self._static_noise is None or self._static_prefix is None or self._loop is None:
            return False
        decoder_parameter = next(self.decoder.parameters())
        if decoder_parameter.device != self._decoder_device or decoder_parameter.dtype != self._decoder_dtype:
            return False
        if not self._same_tensor_layout(noise, self._static_noise):
            return False
        if len(prefix.keys) != len(self._static_prefix.keys):
            return False
        return (
            all(
                self._same_tensor_layout(source, target)
                and self._same_tensor_layout(source_value, target_value)
                for source, target, source_value, target_value in zip(
                    prefix.keys,
                    self._static_prefix.keys,
                    prefix.values,
                    self._static_prefix.values,
                    strict=True,
                )
            )
            and self._loop.num_steps == num_steps
        )

    def _capture(self, noise: Tensor, prefix: SmolExpertPrefixKVCache, num_steps: int) -> None:
        static_noise = noise.detach().clone()
        static_prefix = self._clone_prefix(prefix)
        loop = _ExpertDenoiseLoop(self.decoder, static_prefix, num_steps)
        stream = torch.cuda.Stream(device=noise.device)
        started = time.perf_counter()
        with torch.cuda.device(noise.device):
            current_stream = torch.cuda.current_stream()
            stream.wait_stream(current_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    loop(static_noise)
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    static_output = loop(static_noise)
            stream.synchronize()
        torch.cuda.synchronize(noise.device)
        if static_output is None:
            raise RuntimeError("CUDA graph capture produced no expert output")
        self._graph = graph
        self._loop = loop
        self._static_noise = static_noise
        self._static_prefix = static_prefix
        self._static_output = static_output
        decoder_parameter = next(self.decoder.parameters())
        self._decoder_device = decoder_parameter.device
        self._decoder_dtype = decoder_parameter.dtype
        self.capture_seconds = time.perf_counter() - started
        self.capture_count += 1

    def run(self, noise: Tensor, prefix: SmolExpertPrefixKVCache, num_steps: int) -> Tensor:
        """Replay after copying fresh noise and per-layer prefix K/V buffers."""
        with self._lock:
            if not self._matches(noise, prefix, num_steps):
                self._capture(noise, prefix, num_steps)
            if self._graph is None or self._static_noise is None or self._static_prefix is None:
                raise RuntimeError("CUDA graph runner did not initialize")
            self._static_noise.copy_(noise)
            for source_key, target_key, source_value, target_value in zip(
                prefix.keys, self._static_prefix.keys, prefix.values, self._static_prefix.values, strict=True
            ):
                target_key.copy_(source_key)
                target_value.copy_(source_value)
            self._graph.replay()
            if self._static_output is None:
                raise RuntimeError("CUDA graph replay produced no expert output")
            # The graph owns this storage and mutates it on the next replay.
            return self._static_output.clone()


class CosmosPrefixAdapter(nn.Module):
    """Map arbitrary cached backbone channels to SmolVLA's VLM prefix width."""

    def __init__(self, input_channels: int = 2048, prefix_hidden_size: int = 960) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.prefix_hidden_size = prefix_hidden_size
        self.norm = nn.LayerNorm(input_channels)
        self.projection = nn.Linear(input_channels, prefix_hidden_size)

    def forward(self, context: Tensor) -> Tensor:
        if context.ndim != 3 or context.shape[-1] != self.input_channels:
            raise ValueError(
                f"cached context must have shape [B, tokens, {self.input_channels}], "
                f"got {tuple(context.shape)}"
            )
        # Validation runs outside autocast, so normalize the cached feature dtype at
        # this module boundary before LayerNorm/Linear consume it. Under autocast,
        # keep the autocast dtype (e.g. bf16) instead of upcasting activations to fp32.
        if not torch.is_autocast_enabled(context.device.type):
            context = context.to(dtype=self.norm.weight.dtype)
        return self.projection(self.norm(context))


def _build_pretrained_expert(
    *,
    vlm_config_name: str,
    device: torch.device | str,
) -> tuple[nn.Module, dict[str, int]]:
    """Build only the expert architecture from the VLM config, without VLM weights."""
    from transformers import AutoConfig, AutoModel

    vlm_config = AutoConfig.from_pretrained(vlm_config_name)
    text_config = copy.deepcopy(vlm_config.text_config)
    prefix_hidden_size = int(text_config.hidden_size)
    expert_hidden_size = int(prefix_hidden_size * EXPERT_WIDTH_MULTIPLIER)
    text_config.hidden_size = expert_hidden_size
    text_config.intermediate_size = get_intermediate_size(expert_hidden_size)
    text_config.num_hidden_layers = NUM_EXPERT_LAYERS
    text_config.dtype = getattr(text_config, "dtype", None) or torch.bfloat16
    expert = AutoModel.from_config(text_config).to(device=device)
    expert.embed_tokens = None
    kv_dim = int(text_config.num_key_value_heads * text_config.head_dim)
    for layer_index, layer in enumerate(expert.layers):
        if layer_index % SELF_ATTN_EVERY_N_LAYERS == 0:
            continue
        layer.self_attn.k_proj = nn.Linear(kv_dim, kv_dim, bias=bool(text_config.attention_bias)).to(
            device=device
        )
        layer.self_attn.v_proj = nn.Linear(kv_dim, kv_dim, bias=bool(text_config.attention_bias)).to(
            device=device
        )
    return expert, {
        "prefix_hidden_size": prefix_hidden_size,
        "expert_hidden_size": expert_hidden_size,
        "kv_dim": kv_dim,
        "num_attention_heads": int(text_config.num_attention_heads),
        "num_key_value_heads": int(text_config.num_key_value_heads),
        "head_dim": int(text_config.head_dim),
    }


class SmolExpertActionDecoder(nn.Module):
    """SmolVLA's pretrained action expert conditioned on Cosmos prefix K/V."""

    def __init__(
        self,
        normalizer: SmolVLANormalizer,
        *,
        expert: nn.Module,
        prefix_hidden_size: int,
        expert_hidden_size: int,
        kv_dim: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        self_attn_every_n_layers: int = SELF_ATTN_EVERY_N_LAYERS,
        num_steps: int = 10,
        input_channels: int = 2048,
        max_action_dim: int = MAX_ACTION_DIM,
        max_state_dim: int = MAX_STATE_DIM,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        rope_theta: float = 100_000.0,
        num_visual_layers: int = 1,
        use_visual_attn_res: bool = False,
        history_pose_dim: int = 0,
        history_offsets: tuple[int, ...] | list[int] | None = None,
        history_fps: float = 30.0,
        enable_state_pred_head: bool = False,
    ) -> None:
        super().__init__()
        if num_steps <= 0 or max_action_dim < ACTION_DIM or max_state_dim < ACTION_DIM:
            raise ValueError("SmolVLA action dimensions and num_steps are invalid")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("attention head count must be divisible by key/value head count")
        if kv_dim != num_key_value_heads * head_dim:
            raise ValueError("kv_dim must equal num_key_value_heads * head_dim")
        if int(num_visual_layers) < 1:
            raise ValueError(f"num_visual_layers must be >= 1, got {num_visual_layers}")
        if int(history_pose_dim) < 0:
            raise ValueError(f"history_pose_dim must be >= 0, got {history_pose_dim}")
        self.normalizer = normalizer
        self.state_dim = int(normalizer.state_mean.shape[0]) if normalizer is not None else ACTION_DIM
        self.action_dim = int(normalizer.action_mean.shape[0]) if normalizer is not None else ACTION_DIM
        if self.state_dim > max_state_dim or self.action_dim > max_action_dim:
            raise ValueError(
                f"state_dim ({self.state_dim}) / action_dim ({self.action_dim}) exceed "
                f"max_state_dim ({max_state_dim}) / max_action_dim ({max_action_dim})"
            )
        self.expert = expert
        self.context_adapter = CosmosPrefixAdapter(input_channels, prefix_hidden_size)
        self.prefix_key_projection = nn.Linear(prefix_hidden_size, kv_dim)
        self.prefix_value_projection = nn.Linear(prefix_hidden_size, kv_dim)
        self.state_proj = nn.Linear(max_state_dim, prefix_hidden_size)
        self.action_in_proj = nn.Linear(max_action_dim, expert_hidden_size)
        self.action_out_proj = nn.Linear(expert_hidden_size, max_action_dim)
        self.action_time_mlp_in = nn.Linear(expert_hidden_size * 2, expert_hidden_size)
        self.action_time_mlp_out = nn.Linear(expert_hidden_size, expert_hidden_size)
        self.prefix_hidden_size = prefix_hidden_size
        self.expert_hidden_size = expert_hidden_size
        self.kv_dim = kv_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.self_attn_every_n_layers = self_attn_every_n_layers
        self.num_steps = num_steps
        self.max_action_dim = max_action_dim
        self.max_state_dim = max_state_dim
        self.min_period = min_period
        self.max_period = max_period
        self.rope_theta = rope_theta
        self.num_visual_layers = int(num_visual_layers)
        self.use_visual_attn_res = bool(use_visual_attn_res) and self.num_visual_layers > 1
        self._cross_attn_layer_map: dict[int, int] = {}
        if self.use_visual_attn_res:
            cross_idx = 0
            for layer_index in range(len(self.expert.layers)):
                is_self_attention = (
                    self.self_attn_every_n_layers > 0 and layer_index % self.self_attn_every_n_layers == 0
                )
                if not is_self_attention:
                    self._cross_attn_layer_map[layer_index] = cross_idx
                    cross_idx += 1
            num_cross_layers = max(1, cross_idx)
            # Zero-init alpha guarantees exact step-0 identity (< 1e-5) with single-layer primary tap (-1).
            self.visual_attnres_alpha: nn.Parameter | None = nn.Parameter(
                torch.zeros(num_cross_layers, dtype=torch.float32)
            )
            self.visual_attnres_logits: nn.Parameter | None = nn.Parameter(
                torch.zeros(num_cross_layers, self.num_visual_layers, dtype=torch.float32)
            )
        else:
            self.visual_attnres_alpha = None
            self.visual_attnres_logits = None
        self.history_pose_dim = int(history_pose_dim)
        self.history_offsets: tuple[int, ...] = (
            tuple(int(o) for o in history_offsets) if history_offsets is not None else ()
        )
        self.history_fps = float(history_fps) if float(history_fps) > 0 else 30.0
        self.enable_state_pred_head = bool(enable_state_pred_head)
        if self.history_pose_dim > 0:
            pose_in_dim = 3 * self.history_pose_dim + 1
            self.history_pose_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(pose_in_dim, prefix_hidden_size),
                nn.SiLU(),
                nn.Linear(prefix_hidden_size, prefix_hidden_size),
            )
            # Zero-init final layer guarantees exact step-0 identity vs history_pose_dim=0.
            nn.init.zeros_(self.history_pose_proj[-1].weight)
            nn.init.zeros_(self.history_pose_proj[-1].bias)
        else:
            self.history_pose_proj = None
        if self.enable_state_pred_head:
            hidden_mid = max(16, prefix_hidden_size // 2)
            self.state_pred_pool: nn.Linear | None = nn.Linear(prefix_hidden_size, 1)
            self.state_pred_head: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(prefix_hidden_size),
                nn.Linear(prefix_hidden_size, hidden_mid),
                nn.SiLU(),
                nn.Linear(hidden_mid, self.state_dim),
            )
        else:
            self.state_pred_pool = None
            self.state_pred_head = None
        self.loaded_checkpoint_digests: dict[str, str] = {}
        self._cuda_graph_runner: _ExpertCudaGraphRunner | None = None
        self._cuda_graph_disabled = False
        self._cuda_graph_warning_emitted = False
        self.last_cuda_graph_capture_seconds: float | None = None
        self.cuda_graph_capture_count = 0
        self._freeze_pretrained_projections()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path = SMOLVLA_CHECKPOINT,
        *,
        normalizer: SmolVLANormalizer,
        vlm_config_name: str = SMOLVLM_CONFIG,
        device: torch.device | str = "cpu",
        **kwargs: Any,
    ) -> SmolExpertActionDecoder:
        """Load only expert/action-head tensors from a SmolVLA checkpoint."""
        # Load safetensors into CPU modules first; assign=True preserves checkpoint dtypes, then
        # move the complete decoder to the requested accelerator.
        expert, dimensions = _build_pretrained_expert(vlm_config_name=vlm_config_name, device="cpu")
        decoder = cls(normalizer, expert=expert, **dimensions, **kwargs)
        decoder.load_pretrained_checkpoint(checkpoint)
        return decoder.to(device=device)

    @classmethod
    def from_training_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        normalizer: SmolVLANormalizer,
        expert_checkpoint: str | Path = SMOLVLA_CHECKPOINT,
        vlm_config_name: str = SMOLVLM_CONFIG,
        device: torch.device | str = "cpu",
        **kwargs: Any,
    ) -> SmolExpertActionDecoder:
        """Construct the trainer's decoder and load its custom training artifact."""
        # Auto-detect optional architecture extensions from checkpoint header if not explicitly set.
        need_probe = any(
            k not in kwargs for k in ("use_visual_attn_res", "history_pose_dim", "enable_state_pred_head")
        )
        if need_probe:
            ckpt_path = resolve_checkpoint(checkpoint)
            with safe_open(str(ckpt_path), framework="pt", device="cpu") as handle:
                ckpt_keys = set(handle.keys())
                if "use_visual_attn_res" not in kwargs:
                    for cand_k in ("visual_attnres_logits", "model.visual_attnres_logits"):
                        if cand_k in ckpt_keys:
                            t_shape = handle.get_slice(cand_k).get_shape()
                            kwargs["use_visual_attn_res"] = True
                            kwargs["num_visual_layers"] = int(t_shape[-1])
                            break
                if "history_pose_dim" not in kwargs:
                    for cand_k in ("history_pose_proj.0.weight", "model.history_pose_proj.0.weight"):
                        if cand_k in ckpt_keys:
                            in_dim = int(handle.get_slice(cand_k).get_shape()[-1])
                            if in_dim > 1 and (in_dim - 1) % 3 == 0:
                                kwargs["history_pose_dim"] = (in_dim - 1) // 3
                            break
                if "enable_state_pred_head" not in kwargs:
                    for cand_k in ("state_pred_head.0.weight", "model.state_pred_head.0.weight"):
                        if cand_k in ckpt_keys:
                            kwargs["enable_state_pred_head"] = True
                            break
        # The custom artifact is read on CPU before the complete decoder is moved to its
        # requested device; assign=True preserves the trainer's mixed parameter dtypes.
        decoder = cls.from_pretrained(
            expert_checkpoint,
            normalizer=normalizer,
            vlm_config_name=vlm_config_name,
            device="cpu",
            **kwargs,
        )
        decoder.load_training_checkpoint(checkpoint)
        return decoder.to(device=device)

    def _freeze_pretrained_projections(self) -> None:
        # SmolVLA's state/action projection conventions are reused verbatim. The experiment trains
        # only the pretrained expert and the Cosmos prefix adapter/KV projections.
        for module in (
            self.state_proj,
            self.action_in_proj,
            self.action_out_proj,
            self.action_time_mlp_in,
            self.action_time_mlp_out,
        ):
            module.requires_grad_(False)
        self.expert.requires_grad_(True)
        self.context_adapter.requires_grad_(True)
        self.prefix_key_projection.requires_grad_(True)
        self.prefix_value_projection.requires_grad_(True)
        if self.visual_attnres_alpha is not None:
            self.visual_attnres_alpha.requires_grad_(True)
        if self.visual_attnres_logits is not None:
            self.visual_attnres_logits.requires_grad_(True)
        if self.history_pose_proj is not None:
            self.history_pose_proj.requires_grad_(True)
        if self.state_pred_pool is not None:
            self.state_pred_pool.requires_grad_(True)
        if self.state_pred_head is not None:
            self.state_pred_head.requires_grad_(True)

    def get_config_metadata(self) -> dict[str, Any]:
        """Return serializable architecture metadata for checkpoint configs & manifests."""
        return {
            "history_pose_dim": self.history_pose_dim,
            "history_offsets": list(self.history_offsets),
            "history_fps": self.history_fps,
            "enable_state_pred_head": self.enable_state_pred_head,
            "num_visual_layers": self.num_visual_layers,
            "use_visual_attn_res": self.use_visual_attn_res,
        }

    def load_pretrained_checkpoint(self, checkpoint: str | Path) -> dict[str, str]:
        """Strictly load the expert and SmolVLA action/state projections."""
        path = resolve_checkpoint(checkpoint)
        prefixes = (
            (self.expert, "model.vlm_with_expert.lm_expert."),
            (self.state_proj, "model.state_proj."),
            (self.action_in_proj, "model.action_in_proj."),
            (self.action_out_proj, "model.action_out_proj."),
            (self.action_time_mlp_in, "model.action_time_mlp_in."),
            (self.action_time_mlp_out, "model.action_time_mlp_out."),
        )
        digests: dict[str, str] = {}
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for module, prefix in prefixes:
                digests.update(_load_module_from_checkpoint(module, handle, prefix))
        self.loaded_checkpoint_digests = digests
        self._freeze_pretrained_projections()
        return dict(digests)

    def load_training_checkpoint(self, checkpoint: str | Path) -> dict[str, str]:
        """Strictly load a checkpoint emitted by ``train_smolexpert_on_cosmos.py``."""
        path = resolve_checkpoint(checkpoint)
        expected = self.state_dict()
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            actual_keys = set(handle.keys())
            has_model_prefix = any(k.startswith("model.") for k in actual_keys)
            prefix = "model." if has_model_prefix else ""
            expected_keys = {prefix + name for name in expected}
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            if missing or unexpected:
                raise ValueError(
                    "custom SmolExpert training checkpoint tensor keys mismatch: "
                    f"missing={missing[:8]}, unexpected={unexpected[:8]}"
                )
            loaded: dict[str, Tensor] = {}
            digests: dict[str, str] = {}
            for name, expected_tensor in expected.items():
                key = prefix + name
                tensor = handle.get_tensor(key)
                if tuple(tensor.shape) != tuple(expected_tensor.shape):
                    raise ValueError(
                        f"checkpoint tensor {key} has shape {tuple(tensor.shape)}, "
                        f"expected {tuple(expected_tensor.shape)}"
                    )
                if tensor.dtype != expected_tensor.dtype:
                    raise ValueError(
                        f"checkpoint tensor {key} has dtype {tensor.dtype}, expected {expected_tensor.dtype}"
                    )
                loaded[name] = tensor
                digests[key] = _tensor_digest(tensor)
            self.load_state_dict(loaded, strict=True, assign=True)
        self.loaded_checkpoint_digests = {**self.loaded_checkpoint_digests, **digests}
        self._freeze_pretrained_projections()
        return dict(digests)

    def _pad_action_or_state(self, value: Tensor, width: int) -> Tensor:
        if value.shape[-1] > width:
            raise ValueError(f"last dimension {value.shape[-1]} exceeds configured width {width}")
        if value.shape[-1] == width:
            return value
        return torch.nn.functional.pad(value, (0, width - value.shape[-1]))

    @staticmethod
    def _match_linear_dtype(x: Tensor, weight: Tensor) -> Tensor:
        """Match linear input dtype to weight outside autocast; keep autocast dtype under autocast."""
        if torch.is_autocast_enabled(x.device.type):
            return x
        return x if x.dtype == weight.dtype else x.to(dtype=weight.dtype)

    def encode_history_poses(
        self,
        history_poses: Tensor,
        history_rel_times: Tensor | None = None,
    ) -> Tensor:
        """Encode ``T`` historical physical poses ``[B, T, D]`` into ``[B, T, prefix_hidden_size]``.

        Encodes per-frame features ``[sin(q_rad), cos(q_rad), q_rad / pi, rel_t / 5.0]``.
        The final linear layer is zero-initialized so step-0 output is identically zero.
        """
        if self.history_pose_proj is None:
            raise RuntimeError("history_pose_proj is disabled (history_pose_dim == 0)")
        if history_poses.ndim != 3 or history_poses.shape[-1] < self.history_pose_dim:
            raise ValueError(
                f"history_poses must have shape [B, T, >={self.history_pose_dim}], got {tuple(history_poses.shape)}"
            )
        bsz, t_len, _ = history_poses.shape
        q_deg = history_poses[..., : self.history_pose_dim].float()
        q_rad = q_deg * (math.pi / 180.0)
        if history_rel_times is None:
            if self.history_offsets and len(self.history_offsets) >= t_len:
                offs = self.history_offsets[:t_len]
                rel_t = torch.tensor(
                    [float(o) / self.history_fps for o in offs],
                    device=history_poses.device,
                    dtype=torch.float32,
                ).view(1, t_len)
            else:
                rel_t = torch.linspace(
                    -1.0, 0.0, steps=t_len, device=history_poses.device, dtype=torch.float32
                ).view(1, t_len)
            rel_t = rel_t.expand(bsz, t_len)
        else:
            rel_t = history_rel_times.to(device=history_poses.device, dtype=torch.float32)
            if rel_t.ndim == 1:
                if rel_t.shape[0] != t_len:
                    raise ValueError(f"history_rel_times length {rel_t.shape[0]} != history_poses T {t_len}")
                rel_t = rel_t.view(1, t_len).expand(bsz, t_len)
            elif rel_t.ndim == 2:
                if rel_t.shape != (bsz, t_len):
                    raise ValueError(f"history_rel_times shape {tuple(rel_t.shape)} != ({bsz}, {t_len})")
            else:
                raise ValueError(f"history_rel_times must be 1D or 2D, got shape {tuple(rel_t.shape)}")
        feats = torch.cat(
            [torch.sin(q_rad), torch.cos(q_rad), q_rad / math.pi, (rel_t / 5.0).unsqueeze(-1)],
            dim=-1,
        )
        first_linear = self.history_pose_proj[0]
        assert isinstance(first_linear, nn.Linear)
        return self.history_pose_proj(self._match_linear_dtype(feats, first_linear.weight))

    def build_visual_pose_context(
        self,
        context: Tensor,
        *,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> Tensor:
        """Project visual context tokens and concatenate optional pose-history conditioning tokens."""
        ctx = context[:, -1, :, :] if context.ndim == 4 else context
        context_hidden = self.context_adapter(ctx)
        if self.history_pose_proj is not None and history_poses is not None:
            pose_tokens = self.encode_history_poses(history_poses, history_rel_times=history_rel_times)
            return torch.cat([context_hidden, pose_tokens.to(dtype=context_hidden.dtype)], dim=1)
        return context_hidden

    def predict_state(
        self,
        context: Tensor,
        *,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> Tensor:
        """Predict current physical 6-D arm+gripper state ``q_t`` from visual + past-pose context ONLY.

        Used during Stage-2 temporal pretraining (current state ``q_t`` is strictly withheld).
        Ignored during Stage-3 action flow-matching inference.
        """
        if self.state_pred_head is None or self.state_pred_pool is None:
            raise RuntimeError("state_pred_head is disabled (enable_state_pred_head=False)")
        ctx_tokens = self.build_visual_pose_context(
            context,
            history_poses=history_poses,
            history_rel_times=history_rel_times,
        )
        attn_logits = self.state_pred_pool(self._match_linear_dtype(ctx_tokens, self.state_pred_pool.weight))
        attn_weights = torch.softmax(attn_logits.float(), dim=1).to(dtype=ctx_tokens.dtype)
        pooled = (ctx_tokens * attn_weights).sum(dim=1)
        first_layer = self.state_pred_head[0]
        assert hasattr(first_layer, "weight")
        pred_norm = self.state_pred_head(self._match_linear_dtype(pooled, first_layer.weight)).float()
        if self.normalizer is not None:
            mean = self.normalizer.state_mean.to(device=pred_norm.device, dtype=torch.float32)
            std = self.normalizer.state_std.to(device=pred_norm.device, dtype=torch.float32)
            return pred_norm * std + mean
        return pred_norm

    def _build_pose_kv_per_layer(
        self,
        history_poses: Tensor,
        history_rel_times: Tensor | None = None,
    ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Project ``T`` pose-history tokens into per-layer bias-free K/V tensors (exact 0 at step 0)."""
        pose_tokens = self.encode_history_poses(history_poses, history_rel_times=history_rel_times)
        bsz, t_len = pose_tokens.shape[:2]
        pose_key = F.linear(
            self._match_linear_dtype(pose_tokens, self.prefix_key_projection.weight),
            self.prefix_key_projection.weight,
        )
        pose_val = F.linear(
            self._match_linear_dtype(pose_tokens, self.prefix_value_projection.weight),
            self.prefix_value_projection.weight,
        )
        positions = torch.arange(t_len, device=pose_key.device, dtype=torch.long)[None].expand(bsz, -1)
        pose_key = apply_rope(
            pose_key.reshape(bsz, t_len, self.num_key_value_heads, self.head_dim),
            positions,
            max_wavelength=self.rope_theta,
        )
        pose_val = pose_val.reshape(bsz, t_len, self.num_key_value_heads, self.head_dim)
        pose_keys: list[Tensor] = []
        pose_vals: list[Tensor] = []
        k_flat: Tensor | None = None
        v_flat: Tensor | None = None
        for layer_index, layer in enumerate(self.expert.layers):
            is_self_attention = (
                self.self_attn_every_n_layers > 0 and layer_index % self.self_attn_every_n_layers == 0
            )
            if is_self_attention:
                pk, pv = pose_key, pose_val
            else:
                if k_flat is None:
                    k_flat = pose_key.reshape(bsz, t_len, self.kv_dim)
                    v_flat = pose_val.reshape(bsz, t_len, self.kv_dim)
                assert v_flat is not None
                pk = F.linear(
                    self._match_linear_dtype(k_flat, layer.self_attn.k_proj.weight),
                    layer.self_attn.k_proj.weight,
                ).reshape(bsz, t_len, self.num_key_value_heads, self.head_dim)
                pv = F.linear(
                    self._match_linear_dtype(v_flat, layer.self_attn.v_proj.weight),
                    layer.self_attn.v_proj.weight,
                ).reshape(bsz, t_len, self.num_key_value_heads, self.head_dim)
            pose_keys.append(pk)
            pose_vals.append(pv)
        return tuple(pose_keys), tuple(pose_vals)

    def _prepare_prefix(self, state: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        if state.ndim == 3:
            state = state[:, -1, :]
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"state must have shape [B, {self.state_dim}] or [B, 1, {self.state_dim}], got {tuple(state.shape)}"
            )
        if context.ndim == 4:
            # Primary tap is the last layer index (-1), e.g. L20 for taps [10, 15, 20].
            context = context[:, -1, :, :]
        context_hidden = self.context_adapter(context)
        state_input = self._pad_action_or_state(self.normalizer.normalize_state(state), self.max_state_dim)
        state_hidden = self.state_proj(self._match_linear_dtype(state_input, self.state_proj.weight))[
            :, None, :
        ]
        prefix_hidden = torch.cat([context_hidden, state_hidden], dim=1)
        prefix_key = self.prefix_key_projection(
            self._match_linear_dtype(prefix_hidden, self.prefix_key_projection.weight)
        )
        prefix_value = self.prefix_value_projection(
            self._match_linear_dtype(prefix_hidden, self.prefix_value_projection.weight)
        )
        batch_size, prefix_length = prefix_key.shape[:2]
        positions = torch.arange(prefix_length, device=prefix_key.device, dtype=torch.long)[None].expand(
            batch_size, -1
        )
        prefix_key = apply_rope(
            prefix_key.reshape(batch_size, prefix_length, self.num_key_value_heads, self.head_dim),
            positions,
            max_wavelength=self.rope_theta,
        )
        return prefix_key, prefix_value.reshape(
            batch_size, prefix_length, self.num_key_value_heads, self.head_dim
        )

    def _build_prefix_kv_visual_attnres(
        self,
        state: Tensor,
        context: Tensor,
        *,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> SmolExpertPrefixKVCache:
        """Build per-layer prefix K/V with zero-init Cross-Layer Visual AttnRes routing.

        Accepts stacked multi-layer visual context ``[B, K_layers, S_vis, D]`` where index ``-1``
        is the primary tap (e.g. L20). Each cross-attention layer ``l`` blends the ``K`` projected
        visual contexts via ``ctx_eff = ctx_primary + alpha_l * (sum_k w_{l,k} * ctx_k - ctx_primary)``
        where ``alpha_l`` starts at ``0.0`` and ``w_l = softmax(visual_attnres_logits[l])``.
        """
        if state.ndim == 3:
            state = state[:, -1, :]
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise ValueError(
                f"state must have shape [B, {self.state_dim}] or [B, 1, {self.state_dim}], got {tuple(state.shape)}"
            )
        if context.ndim != 4 or context.shape[1] != self.num_visual_layers:
            raise ValueError(
                f"Cross-Layer Visual AttnRes expects context shape [B, {self.num_visual_layers}, S_vis, "
                f"{self.context_adapter.input_channels}], got {tuple(context.shape)}"
            )
        assert self.visual_attnres_alpha is not None and self.visual_attnres_logits is not None
        batch_size, num_layers_k, seq_vis, channels = context.shape
        prefix_length = seq_vis + 1

        # Project all K visual layers once through the shared context adapter & K/V projections.
        ctx_flat = context.reshape(batch_size * num_layers_k, seq_vis, channels)
        ctx_hidden_flat = self.context_adapter(ctx_flat)
        vis_key_flat = self.prefix_key_projection(
            self._match_linear_dtype(ctx_hidden_flat, self.prefix_key_projection.weight)
        )
        vis_val_flat = self.prefix_value_projection(
            self._match_linear_dtype(ctx_hidden_flat, self.prefix_value_projection.weight)
        )
        vis_pos = torch.arange(seq_vis, device=vis_key_flat.device, dtype=torch.long)[None].expand(
            batch_size * num_layers_k, -1
        )
        vis_key_rope = apply_rope(
            vis_key_flat.reshape(batch_size * num_layers_k, seq_vis, self.num_key_value_heads, self.head_dim),
            vis_pos,
            max_wavelength=self.rope_theta,
        ).reshape(batch_size, num_layers_k, seq_vis, self.num_key_value_heads, self.head_dim)
        vis_val = vis_val_flat.reshape(
            batch_size, num_layers_k, seq_vis, self.num_key_value_heads, self.head_dim
        )

        # Project state token at position seq_vis.
        state_input = self._pad_action_or_state(self.normalizer.normalize_state(state), self.max_state_dim)
        state_hidden = self.state_proj(self._match_linear_dtype(state_input, self.state_proj.weight))[
            :, None, :
        ]
        state_key_raw = self.prefix_key_projection(
            self._match_linear_dtype(state_hidden, self.prefix_key_projection.weight)
        )
        state_val_raw = self.prefix_value_projection(
            self._match_linear_dtype(state_hidden, self.prefix_value_projection.weight)
        )
        state_pos = torch.full((batch_size, 1), seq_vis, device=state_key_raw.device, dtype=torch.long)
        state_key = apply_rope(
            state_key_raw.reshape(batch_size, 1, self.num_key_value_heads, self.head_dim),
            state_pos,
            max_wavelength=self.rope_theta,
        )
        state_val = state_val_raw.reshape(batch_size, 1, self.num_key_value_heads, self.head_dim)

        vis_key_primary = vis_key_rope[:, -1]
        vis_val_primary = vis_val[:, -1]
        primary_prefix_key = torch.cat([vis_key_primary, state_key], dim=1)
        primary_prefix_val = torch.cat([vis_val_primary, state_val], dim=1)

        keys: list[Tensor] = []
        values: list[Tensor] = []
        for layer_index, layer in enumerate(self.expert.layers):
            is_self_attention = (
                self.self_attn_every_n_layers > 0 and layer_index % self.self_attn_every_n_layers == 0
            )
            if is_self_attention:
                key, value = primary_prefix_key, primary_prefix_val
            else:
                c_idx = self._cross_attn_layer_map[layer_index]
                w_k = torch.softmax(self.visual_attnres_logits[c_idx].float(), dim=0).to(
                    dtype=vis_key_rope.dtype
                )
                alpha_l = self.visual_attnres_alpha[c_idx].to(dtype=vis_key_rope.dtype)
                # Affine combination across K layers commutes exactly with prefix K/V linear + RoPE.
                w_view = w_k.view(1, num_layers_k, 1, 1, 1)
                vis_key_mix = (vis_key_rope * w_view).sum(dim=1)
                vis_val_mix = (vis_val * w_view).sum(dim=1)
                vis_key_eff = vis_key_primary + alpha_l * (vis_key_mix - vis_key_primary)
                vis_val_eff = vis_val_primary + alpha_l * (vis_val_mix - vis_val_primary)
                key_input = torch.cat([vis_key_eff, state_key], dim=1).reshape(
                    batch_size, prefix_length, self.kv_dim
                )
                value_input = torch.cat([vis_val_eff, state_val], dim=1).reshape(
                    batch_size, prefix_length, self.kv_dim
                )
                key = layer.self_attn.k_proj(
                    self._match_linear_dtype(key_input, layer.self_attn.k_proj.weight)
                )
                value = layer.self_attn.v_proj(
                    self._match_linear_dtype(value_input, layer.self_attn.v_proj.weight)
                )
                key = key.reshape(batch_size, prefix_length, self.num_key_value_heads, self.head_dim)
                value = value.reshape(batch_size, prefix_length, self.num_key_value_heads, self.head_dim)
            keys.append(key)
            values.append(value)
        pose_keys: tuple[Tensor, ...] | None = None
        pose_vals: tuple[Tensor, ...] | None = None
        if self.history_pose_proj is not None and history_poses is not None:
            pose_keys, pose_vals = self._build_pose_kv_per_layer(
                history_poses, history_rel_times=history_rel_times
            )
        return SmolExpertPrefixKVCache(tuple(keys), tuple(values), pose_keys=pose_keys, pose_values=pose_vals)

    def _build_prefix_kv(
        self,
        state: Tensor,
        context: Tensor,
        *,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> SmolExpertPrefixKVCache:
        """Build per-layer prefix K/V tensors (preserving autograd when grad is enabled)."""
        if self.use_visual_attn_res and context.ndim == 4:
            return self._build_prefix_kv_visual_attnres(
                state,
                context,
                history_poses=history_poses,
                history_rel_times=history_rel_times,
            )
        prefix_key, prefix_value = self._prepare_prefix(state, context)
        keys: list[Tensor] = []
        values: list[Tensor] = []
        batch_size, prefix_length = prefix_key.shape[:2]
        key_input: Tensor | None = None
        value_input: Tensor | None = None
        for layer_index, layer in enumerate(self.expert.layers):
            is_self_attention = (
                self.self_attn_every_n_layers > 0 and layer_index % self.self_attn_every_n_layers == 0
            )
            if is_self_attention:
                key, value = prefix_key, prefix_value
            else:
                if key_input is None:
                    key_input = prefix_key.reshape(batch_size, prefix_length, self.kv_dim)
                    value_input = prefix_value.reshape(batch_size, prefix_length, self.kv_dim)
                assert value_input is not None
                key = layer.self_attn.k_proj(
                    self._match_linear_dtype(key_input, layer.self_attn.k_proj.weight)
                )
                value = layer.self_attn.v_proj(
                    self._match_linear_dtype(value_input, layer.self_attn.v_proj.weight)
                )
                key = key.reshape(batch_size, prefix_length, self.num_key_value_heads, self.head_dim)
                value = value.reshape(batch_size, prefix_length, self.num_key_value_heads, self.head_dim)
            keys.append(key)
            values.append(value)
        pose_keys: tuple[Tensor, ...] | None = None
        pose_vals: tuple[Tensor, ...] | None = None
        if self.history_pose_proj is not None and history_poses is not None:
            pose_keys, pose_vals = self._build_pose_kv_per_layer(
                history_poses, history_rel_times=history_rel_times
            )
        return SmolExpertPrefixKVCache(tuple(keys), tuple(values), pose_keys=pose_keys, pose_values=pose_vals)

    @torch.no_grad()
    def prepare_prefix_kv(
        self,
        state: Tensor,
        context: Tensor,
        *,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> SmolExpertPrefixKVCache:
        """Prepare exact per-layer prefix K/V tensors for reuse across denoising steps.

        The uncached path projects the prefix once for the self-attention layers and
        reprojects it through each cross-attention layer's K/V projections on every
        vector-field evaluation.  This method performs those same operations once,
        without changing dtypes, RoPE positions, or tensor values used by the
        decoder.  The returned cache is valid only for this state/context pair.
        """
        return self._build_prefix_kv(
            state,
            context,
            history_poses=history_poses,
            history_rel_times=history_rel_times,
        )

    def _attention(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor:
        groups = self.num_attention_heads // self.num_key_value_heads
        if query.is_cuda and os.environ.get("LEROBOT_FAST_SDPA", "1") != "0":
            q = query.transpose(1, 2)
            k = key.transpose(1, 2)
            v = value.transpose(1, 2)
            attn_dtype = v.dtype
            if q.dtype != attn_dtype:
                q = q.to(attn_dtype)
            if k.dtype != attn_dtype:
                k = k.to(attn_dtype)
            sdpa_mask = mask[:, None, :, :] if mask is not None else None
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                enable_gqa=(groups > 1),
            )
            return out.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
        key = key.repeat_interleave(groups, dim=2)
        value = value.repeat_interleave(groups, dim=2)
        scores = torch.matmul(query.float().transpose(1, 2), key.float().transpose(1, 2).transpose(2, 3))
        scores = scores * (self.head_dim**-0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None], torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1).to(dtype=value.dtype)
        output = torch.matmul(probabilities, value.transpose(1, 2))
        return output.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)

    def _get_cached_causal_and_positions(
        self, prefix_length: int, action_length: int, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor]:
        cache = getattr(self, "_cached_step_tensors", None)
        if cache is None:
            cache = {}
            self._cached_step_tensors = cache
        key = (prefix_length, action_length, device)
        entry = cache.get(key)
        if entry is None:
            causal = torch.cat(
                [
                    torch.ones(action_length, prefix_length, dtype=torch.bool, device=device),
                    torch.tril(torch.ones(action_length, action_length, dtype=torch.bool, device=device)),
                ],
                dim=1,
            )[None]
            self_pos = torch.arange(
                prefix_length, prefix_length + action_length, device=device, dtype=torch.long
            )[None]
            cross_pos = torch.arange(action_length, device=device, dtype=torch.long)[None]
            entry = (causal, self_pos, cross_pos)
            cache[key] = entry
        return entry

    def _vector_field(
        self,
        prefix: tuple[Tensor, Tensor] | SmolExpertPrefixKVCache,
        noisy_action: Tensor,
        time: Tensor,
    ) -> Tensor:
        cached_prefix = isinstance(prefix, SmolExpertPrefixKVCache)
        if not cached_prefix:
            prefix_key, prefix_value = prefix
        action_emb = self.action_in_proj(self._match_linear_dtype(noisy_action, self.action_in_proj.weight))
        time_emb = create_sinusoidal_pos_embedding(
            time,
            self.expert_hidden_size,
            self.min_period,
            self.max_period,
            device=noisy_action.device,
        ).to(dtype=action_emb.dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time = self.action_time_mlp_in(torch.cat([action_emb, time_emb], dim=-1))
        action_time = torch.nn.functional.silu(action_time)
        hidden = self.action_time_mlp_out(action_time)
        action_length = hidden.shape[1]
        batch_size = hidden.shape[0]
        use_triton_flash = hidden.is_cuda and os.environ.get("LEROBOT_TRITON_FLASH_ATTN", "1") != "0"
        use_triton_norm = hidden.is_cuda and os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
        pending_mlp: Tensor | None = None
        for layer_index, layer in enumerate(self.expert.layers):
            if cached_prefix:
                prefix_key = prefix.keys[layer_index]
                prefix_value = prefix.values[layer_index]
            # Fuse previous layer's MLP residual add with this layer's input_layernorm
            in_ln = layer.input_layernorm
            if (
                pending_mlp is not None
                and use_triton_norm
                and hasattr(in_ln, "weight")
                and hasattr(in_ln, "variance_epsilon")
            ):
                normalized, hidden = triton_fused_add_rms_norm(
                    pending_mlp, hidden, in_ln.weight, float(in_ln.variance_epsilon)
                )
                pending_mlp = None
            else:
                if pending_mlp is not None:
                    hidden = hidden + pending_mlp
                    pending_mlp = None
                normalized = in_ln(hidden.to(dtype=in_ln.weight.dtype))
            query = layer.self_attn.q_proj(
                self._match_linear_dtype(normalized, layer.self_attn.q_proj.weight)
            )
            query = query.reshape(batch_size, action_length, self.num_attention_heads, self.head_dim)
            is_self_attn = (
                self.self_attn_every_n_layers > 0 and layer_index % self.self_attn_every_n_layers == 0
            )
            if is_self_attn:
                action_key = layer.self_attn.k_proj(
                    self._match_linear_dtype(normalized, layer.self_attn.k_proj.weight)
                )
                action_value = layer.self_attn.v_proj(
                    self._match_linear_dtype(normalized, layer.self_attn.v_proj.weight)
                )
                action_key = action_key.reshape(
                    batch_size, action_length, self.num_key_value_heads, self.head_dim
                )
                action_value = action_value.reshape(
                    batch_size, action_length, self.num_key_value_heads, self.head_dim
                )
                prefix_length = prefix_key.shape[1]
                key = torch.cat([prefix_key, action_key], dim=1)
                value = torch.cat([prefix_value, action_value], dim=1)
                causal_base, self_pos_base, _ = self._get_cached_causal_and_positions(
                    prefix_length, action_length, hidden.device
                )
                action_causal_mask = None if use_triton_flash else causal_base.expand(batch_size, -1, -1)
                query_positions = self_pos_base.expand(batch_size, -1)
            else:
                if cached_prefix:
                    key, value = prefix_key, prefix_value
                else:
                    key_input = prefix_key.reshape(batch_size, prefix_key.shape[1], self.kv_dim)
                    value_input = prefix_value.reshape(batch_size, prefix_value.shape[1], self.kv_dim)
                    key = layer.self_attn.k_proj(
                        self._match_linear_dtype(key_input, layer.self_attn.k_proj.weight)
                    )
                    value = layer.self_attn.v_proj(
                        self._match_linear_dtype(value_input, layer.self_attn.v_proj.weight)
                    )
                    key = key.reshape(
                        batch_size, prefix_key.shape[1], self.num_key_value_heads, self.head_dim
                    )
                    value = value.reshape(
                        batch_size, prefix_key.shape[1], self.num_key_value_heads, self.head_dim
                    )
                _, _, cross_pos_base = self._get_cached_causal_and_positions(
                    prefix_key.shape[1], action_length, hidden.device
                )
                query_positions = cross_pos_base.expand(batch_size, -1)
                action_causal_mask = None
            query = apply_rope(query, query_positions, max_wavelength=self.rope_theta)
            if use_triton_flash:
                attention_output = triton_prefix_causal_flash_attn(
                    query, key, value, prefix_len=(prefix_length if is_self_attn else -1)
                ).reshape(batch_size, action_length, -1)
            else:
                attention_output = self._attention(query, key, value, action_causal_mask)
            if cached_prefix and prefix.pose_keys is not None and prefix.pose_values is not None:
                pose_attn_out = self._attention(
                    query,
                    prefix.pose_keys[layer_index],
                    prefix.pose_values[layer_index],
                    mask=None,
                )
                attention_output = attention_output + pose_attn_out
            attn_proj = layer.self_attn.o_proj(
                self._match_linear_dtype(attention_output, layer.self_attn.o_proj.weight)
            )
            post_ln = layer.post_attention_layernorm
            if use_triton_norm and hasattr(post_ln, "weight") and hasattr(post_ln, "variance_epsilon"):
                mlp_in, hidden = triton_fused_add_rms_norm(
                    attn_proj, hidden, post_ln.weight, float(post_ln.variance_epsilon)
                )
            else:
                hidden = hidden + attn_proj
                mlp_in = post_ln(hidden.to(dtype=post_ln.weight.dtype))
            if torch.is_autocast_enabled(mlp_in.device.type):
                pending_mlp = layer.mlp(mlp_in)
            else:
                mlp_dtype = next(layer.mlp.parameters()).dtype
                pending_mlp = layer.mlp(mlp_in.to(dtype=mlp_dtype))

        final_ln = self.expert.norm
        if (
            pending_mlp is not None
            and use_triton_norm
            and hasattr(final_ln, "weight")
            and hasattr(final_ln, "variance_epsilon")
        ):
            hidden, _ = triton_fused_add_rms_norm(
                pending_mlp, hidden, final_ln.weight, float(final_ln.variance_epsilon)
            )
        else:
            if pending_mlp is not None:
                hidden = hidden + pending_mlp
            hidden = final_ln(hidden)
        return self.action_out_proj(self._match_linear_dtype(hidden, self.action_out_proj.weight))

    def flow_matching_loss(
        self,
        state: Tensor,
        action: Tensor,
        context: Tensor,
        *,
        t: Tensor | None = None,
        epsilon: Tensor | None = None,
        generator: torch.Generator | None = None,
        action_is_pad: Tensor | None = None,
        obs_dropout: float = 0.0,
        sample_weight: Tensor | None = None,
        num_flow_timesteps: int = 1,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> Tensor:
        """Compute SmolVLA's mean/std-normalized flow-matching loss.

        When ``num_flow_timesteps > 1`` (e.g. ``K=4`` or ``8``), pre-projects the prefix
        and all cross-attention K/V projections once with autograd enabled, broadcasts
        them across ``K`` stratified ``Beta(1.5, 1.0)`` timesteps per sample, and evaluates
        ``_vector_field`` on ``[B*K, H, A]`` in a single batched pass.
        """
        if action.shape[-2:] != (ACTION_HORIZON, self.action_dim):
            raise ValueError(
                f"action must have shape [B, {ACTION_HORIZON}, {self.action_dim}], got {tuple(action.shape)}"
            )
        if action_is_pad is not None and (
            action_is_pad.shape != action.shape[:2] or action_is_pad.dtype is not torch.bool
        ):
            raise ValueError("action_is_pad must have shape [B, 30] and boolean dtype")
        if not 0.0 <= float(obs_dropout) <= 1.0 or float(obs_dropout) != 0.0:
            raise ValueError("SmolExpertActionDecoder does not support nonzero observation dropout")
        k_steps = int(num_flow_timesteps)
        if k_steps < 1:
            raise ValueError(f"num_flow_timesteps must be >= 1, got {num_flow_timesteps}")

        batch_size = action.shape[0]
        action_normalized = self.normalizer.normalize_action(action)
        action_normalized = self._pad_action_or_state(action_normalized, self.max_action_dim)

        use_pose_history = self.history_pose_proj is not None and history_poses is not None
        if k_steps == 1:
            eff_batch = batch_size
            action_eff = action_normalized
            action_is_pad_eff = action_is_pad
            sample_weight_eff = sample_weight
            if (self.use_visual_attn_res and context.ndim == 4) or use_pose_history:
                prefix_for_vf: tuple[Tensor, Tensor] | SmolExpertPrefixKVCache = self._build_prefix_kv(
                    state,
                    context,
                    history_poses=history_poses,
                    history_rel_times=history_rel_times,
                )
            else:
                prefix_for_vf = self._prepare_prefix(state, context)
            if t is None:
                t = sample_time_beta(
                    batch_size,
                    action.device,
                    alpha=1.5,
                    beta=1.0,
                    scale=0.999,
                    offset=0.001,
                    generator=generator,
                )
            if t.shape != (batch_size,):
                raise ValueError("t must have shape [B]")
        else:
            eff_batch = batch_size * k_steps
            action_eff = action_normalized.repeat_interleave(k_steps, dim=0)
            action_is_pad_eff = (
                action_is_pad.repeat_interleave(k_steps, dim=0) if action_is_pad is not None else None
            )
            sample_weight_eff = (
                sample_weight.repeat_interleave(k_steps, dim=0) if sample_weight is not None else None
            )
            prefix_kv = self._build_prefix_kv(
                state,
                context,
                history_poses=history_poses,
                history_rel_times=history_rel_times,
            )
            memo_k: dict[int, Tensor] = {}
            memo_v: dict[int, Tensor] = {}
            rep_keys: list[Tensor] = []
            rep_vals: list[Tensor] = []
            for k_t, v_t in zip(prefix_kv.keys, prefix_kv.values, strict=True):
                kid = id(k_t)
                if kid not in memo_k:
                    memo_k[kid] = k_t.repeat_interleave(k_steps, dim=0)
                vid = id(v_t)
                if vid not in memo_v:
                    memo_v[vid] = v_t.repeat_interleave(k_steps, dim=0)
                rep_keys.append(memo_k[kid])
                rep_vals.append(memo_v[vid])
            rep_pose_keys: tuple[Tensor, ...] | None = None
            rep_pose_vals: tuple[Tensor, ...] | None = None
            if prefix_kv.pose_keys is not None and prefix_kv.pose_values is not None:
                memo_pk: dict[int, Tensor] = {}
                memo_pv: dict[int, Tensor] = {}
                pk_list: list[Tensor] = []
                pv_list: list[Tensor] = []
                for pk_t, pv_t in zip(prefix_kv.pose_keys, prefix_kv.pose_values, strict=True):
                    pkid = id(pk_t)
                    if pkid not in memo_pk:
                        memo_pk[pkid] = pk_t.repeat_interleave(k_steps, dim=0)
                    pvid = id(pv_t)
                    if pvid not in memo_pv:
                        memo_pv[pvid] = pv_t.repeat_interleave(k_steps, dim=0)
                    pk_list.append(memo_pk[pkid])
                    pv_list.append(memo_pv[pvid])
                rep_pose_keys = tuple(pk_list)
                rep_pose_vals = tuple(pv_list)
            prefix_for_vf = SmolExpertPrefixKVCache(
                tuple(rep_keys),
                tuple(rep_vals),
                pose_keys=rep_pose_keys,
                pose_values=rep_pose_vals,
            )
            if t is None:
                strata = torch.arange(k_steps, device=action.device, dtype=torch.float32)[None, :]
                u = (
                    strata
                    + torch.rand(
                        (batch_size, k_steps),
                        device=action.device,
                        dtype=torch.float32,
                        generator=generator,
                    )
                ) / float(k_steps)
                t = u.pow(2.0 / 3.0).mul_(0.999).add_(0.001).reshape(eff_batch)
            else:
                if t.shape == (batch_size, k_steps):
                    t = t.reshape(eff_batch)
                if t.shape != (eff_batch,):
                    raise ValueError(f"t must have shape [{eff_batch}] or [{batch_size}, {k_steps}]")

        if epsilon is None:
            epsilon = torch.randn(
                action_eff.shape,
                device=action.device,
                dtype=action_eff.dtype,
                generator=generator,
            )
        elif epsilon.shape[-2:] == (ACTION_HORIZON, self.action_dim) and epsilon.shape[0] == eff_batch:
            epsilon = self._pad_action_or_state(epsilon, self.max_action_dim)
        elif epsilon.shape != action_eff.shape:
            raise ValueError(
                f"epsilon must have shape [{eff_batch}, {ACTION_HORIZON}, {self.action_dim}] or "
                f"[{eff_batch}, {ACTION_HORIZON}, {self.max_action_dim}]"
            )

        t = t.to(device=action.device, dtype=torch.float32)
        x_t = (1.0 - t[:, None, None]) * action_eff + t[:, None, None] * epsilon
        target = epsilon - action_eff
        prediction = self._vector_field(prefix_for_vf, x_t, t)
        if (
            sample_weight_eff is not None
            and action_is_pad_eff is None
            and prediction.is_cuda
            and os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
        ):
            return triton_weighted_flow_mse(prediction, target, sample_weight_eff)
        squared_error = (prediction.float() - target.float()).square()
        if sample_weight_eff is not None:
            w = sample_weight_eff.to(device=squared_error.device, dtype=squared_error.dtype).view(-1, 1, 1)
            if action_is_pad_eff is None:
                return (squared_error * w).sum() / torch.clamp(
                    w.sum() * ACTION_HORIZON * self.max_action_dim, min=1.0
                )
            valid = (~action_is_pad_eff).to(dtype=squared_error.dtype).unsqueeze(-1)
            weighted_valid = valid * w
            valid_count = torch.clamp(weighted_valid.sum() * self.max_action_dim, min=1.0)
            return (squared_error * weighted_valid).sum() / valid_count
        if action_is_pad_eff is None:
            return squared_error.mean()
        valid = (~action_is_pad_eff).to(dtype=squared_error.dtype).unsqueeze(-1)
        valid_count = torch.clamp(valid.sum() * self.max_action_dim, min=1.0)
        return (squared_error * valid).sum() / valid_count

    def _noise_for_seed(self, batch_size: int, device: torch.device, seed: int) -> Tensor:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return torch.randn(
            (batch_size, ACTION_HORIZON, self.max_action_dim),
            device=device,
            dtype=self.action_in_proj.weight.dtype,
            generator=generator,
        )

    def _cuda_graph_shapes_supported(
        self,
        state: Tensor,
        context: Tensor,
        noise: Tensor,
        prefix: tuple[Tensor, Tensor] | SmolExpertPrefixKVCache,
        num_steps: int,
    ) -> bool:
        if self._cuda_graph_disabled or not torch.cuda.is_available():
            return False
        if isinstance(prefix, SmolExpertPrefixKVCache) and prefix.pose_keys is not None:
            return False
        if (
            not cuda_graph_shape_eligible(
                tuple(state.shape),
                tuple(context.shape),
                tuple(noise.shape),
                max_action_dim=self.max_action_dim,
                prefix_is_cached=isinstance(prefix, SmolExpertPrefixKVCache),
                action_dim=self.action_dim,
                state_dim=self.state_dim,
            )
            or state.device.type != "cuda"
            or context.device != state.device
            or noise.device != state.device
        ):
            return False
        return all(
            key.device == state.device and value.device == state.device
            for key, value in zip(prefix.keys, prefix.values, strict=True)
        )

    def _try_cuda_graph(
        self, prefix: SmolExpertPrefixKVCache, noise: Tensor, num_steps: int
    ) -> Tensor | None:
        if self._cuda_graph_runner is None:
            self._cuda_graph_runner = _ExpertCudaGraphRunner(self)
        try:
            output = self._cuda_graph_runner.run(noise, prefix, num_steps)
        except Exception as exc:  # noqa: BLE001 - inference must fall back safely
            self._cuda_graph_disabled = True
            if not self._cuda_graph_warning_emitted:
                warnings.warn(
                    "SmolExpert CUDA graph capture/replay failed; falling back to eager KV-cache "
                    f"inference: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._cuda_graph_warning_emitted = True
            return None
        self.last_cuda_graph_capture_seconds = self._cuda_graph_runner.capture_seconds
        self.cuda_graph_capture_count = self._cuda_graph_runner.capture_count
        return output

    @torch.no_grad()
    def sample_actions(
        self,
        state: Tensor,
        context: Tensor,
        *,
        seed: int | None = None,
        noise: Tensor | None = None,
        prefix_kv_cache: SmolExpertPrefixKVCache | None = None,
        use_prefix_kv_cache: bool = True,
        num_steps: int | None = None,
        use_cuda_graph: bool | None = None,
        rtc_processor: Any | None = None,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        execution_horizon: int | None = None,
        history_poses: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> Tensor:
        """Sample a 30x6 raw action chunk.

        Inference prepares exact per-layer prefix K/V tensors once per call and
        reuses them across all denoising steps by default. Set
        ``use_prefix_kv_cache=False`` to run the uncached path for debugging or
        comparison. An explicitly supplied ``prefix_kv_cache`` is reused as-is
        and must have been prepared for the same state and context.
        ``num_steps`` overrides the configured default for a measurement without
        mutating the decoder. ``use_cuda_graph=None`` enables the serialized fixed-shape
        CUDA graph automatically for batch-one production inputs; pass ``False`` to opt
        out explicitly. Graph outputs are cloned before return, and fresh noise plus all
        per-layer prefix K/V tensors are copied before every replay.
        """
        device = state.device
        batch_size = state.shape[0]
        if num_steps is not None and num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if noise is None:
            noise = self._noise_for_seed(batch_size, device, 0 if seed is None else seed)
        if noise.shape != (batch_size, ACTION_HORIZON, self.max_action_dim):
            raise ValueError(f"noise must have shape [B, 30, {self.max_action_dim}]")
        if prefix_kv_cache is not None and not use_prefix_kv_cache:
            raise ValueError("prefix_kv_cache cannot be supplied when use_prefix_kv_cache=False")
        state_raw = state[:, -1, :] if state.ndim == 3 else state
        use_pose_history = self.history_pose_proj is not None and history_poses is not None
        if prefix_kv_cache is not None:
            prefix = prefix_kv_cache
        elif use_prefix_kv_cache or (self.use_visual_attn_res and context.ndim == 4) or use_pose_history:
            # Keep the cache local to this inference call so a subsequent
            # observation/context batch always prepares a fresh prefix.
            prefix = self.prepare_prefix_kv(
                state_raw,
                context,
                history_poses=history_poses,
                history_rel_times=history_rel_times,
            )
        else:
            prefix = self._prepare_prefix(state_raw, context)

        resolved_steps = self.num_steps if num_steps is None else num_steps
        rtc_enabled = rtc_processor is not None and rtc_processor.rtc_config.enabled
        if prev_chunk_left_over is not None:
            previous = prev_chunk_left_over
            if previous.ndim == 2:
                previous = previous.unsqueeze(0)
            if previous.ndim != 3 or previous.shape[0] != batch_size or previous.shape[-1] != self.action_dim:
                raise ValueError(
                    f"prev_chunk_left_over must have shape [T, {self.action_dim}] or [B, T, {self.action_dim}]"
                )
            previous = self.normalizer.normalize_action(previous.to(device=device, dtype=torch.float32))
            prev_chunk_left_over = self._pad_action_or_state(previous, self.max_action_dim).to(
                dtype=noise.dtype
            )
        graph_enabled = (
            not rtc_enabled
            and (
                use_cuda_graph is True
                or (use_cuda_graph is None and isinstance(prefix, SmolExpertPrefixKVCache))
            )
            and self._cuda_graph_shapes_supported(state, context, noise, prefix, resolved_steps)
        )
        if graph_enabled:
            graph_output = self._try_cuda_graph(prefix, noise, resolved_steps)
            if graph_output is not None:
                return graph_output

        def denoise(input_x_t: Tensor, current_time: Tensor) -> Tensor:
            return self._vector_field(prefix, input_x_t, current_time)

        coarse_max_guidance_weight = (
            min(float(rtc_processor.rtc_config.max_guidance_weight), 0.90)
            if rtc_enabled and resolved_steps < 10
            else None
        )
        sampled = euler_integrate(
            denoise,
            noise,
            resolved_steps,
            rtc_processor=rtc_processor,
            rtc_enabled=rtc_enabled,
            inference_delay=inference_delay,
            prev_chunk_left_over=prev_chunk_left_over,
            execution_horizon=execution_horizon,
            max_guidance_weight=coarse_max_guidance_weight,
        )
        return self.normalizer.denormalize_action(sampled[..., : self.action_dim]).to(dtype=torch.float32)
