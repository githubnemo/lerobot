# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Direct Flow-Policy Live RL (``LoRA-Flow-KTO``) with zero separate residual network.

Wraps the action-expert attention projections (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``)
and optional ``action_out_proj`` of flow-matching policies (``SmolVLAPolicy`` / ``VLAFlowMatching``
and ``VideoVAMPolicy`` / ``SmolExpertActionDecoder``) in lightweight, zero-initialized LoRA
adapters that:

1. Produce bit-identical outputs to the base checkpoint at step 0 (``lora_B == 0``).
2. Compute exact reference velocities ``v_ref`` on the exact same ``(x_t, t, eps)`` with
   0 MB extra model VRAM via :func:`disable_flow_lora`.
3. Preserve parameter storage addresses across in-place ``AdamW.step()`` updates so captured
   inference CUDA graphs stay valid across live episodic RL updates without re-capture.
4. Merge cleanly back into base ``nn.Linear`` weights via :func:`merge_and_unload` for
   0.0 ms inference overhead on exported checkpoints.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F  # noqa: N812
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
from torch import Tensor, nn

from .flow_matching import FlowConvention, make_flow_matching_inputs, sample_noise, sample_time_beta

EXPERT_ATTN_PROJECTIONS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

VelocityFn = Callable[[nn.Module, Tensor, Tensor, Tensor, Tensor], Tensor]


# ---------------------------------------------------------------------------
# LoRA & Reference-Tracked Linear Wrappers
# ---------------------------------------------------------------------------


class FlowLoRALinear(nn.Module):
    """Rank-``r`` LoRA wrapper around a frozen ``nn.Linear``.

    - ``lora_A`` is Kaiming-uniform initialized; ``lora_B`` is strictly zero-initialized so
      step-0 outputs are bit-identical to ``base_layer``.
    - Exposes ``.disabled`` so :func:`disable_flow_lora` computes exact ``v_ref`` with zero
      extra VRAM.
    - Exposes ``.weight``, ``.bias``, ``.in_features``, ``.out_features`` delegating to
      ``base_layer`` so policy code inspecting ``proj.weight.dtype`` works unmodified.
    - Parameter tensors are never reallocated across in-place ``AdamW.step()`` updates,
      preserving captured inference CUDA graphs.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        r: int = 8,
        alpha: float = 16.0,
        lora_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"FlowLoRALinear requires an nn.Linear, got {type(base_layer).__name__}")
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if alpha < 0.0:
            raise ValueError(f"LoRA alpha must be non-negative, got {alpha}")

        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.disabled = False

        device = base_layer.weight.device
        # Keep float32 master adapters by default so small AdamW updates do not underflow in BF16.
        resolved_dtype = (
            lora_dtype
            if lora_dtype is not None
            else (
                torch.float32
                if base_layer.weight.dtype in (torch.float16, torch.bfloat16)
                else base_layer.weight.dtype
            )
        )
        self.lora_A = nn.Parameter(
            torch.empty((self.r, base_layer.in_features), device=device, dtype=resolved_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base_layer.out_features, self.r), device=device, dtype=resolved_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> nn.Parameter:
        return self.base_layer.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.base_layer.bias

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_layer(x)
        if self.disabled:
            return base_out
        x_in = x if x.dtype == self.lora_A.dtype else x.to(dtype=self.lora_A.dtype)
        delta = F.linear(F.linear(x_in, self.lora_A), self.lora_B) * self.scaling
        if delta.dtype != base_out.dtype:
            delta = delta.to(dtype=base_out.dtype)
        return base_out + delta

    @torch.no_grad()
    def merged_base_layer(self) -> nn.Linear:
        """Fold ``(alpha / r) * (lora_B @ lora_A)`` into ``base_layer.weight`` in place and return it."""
        delta_w = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        self.base_layer.weight.data.add_(
            delta_w.to(device=self.base_layer.weight.device, dtype=self.base_layer.weight.dtype)
        )
        return self.base_layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, disabled={self.disabled}"
        )


class FlowRefTrackedLinear(nn.Module):
    """Trainable ``nn.Linear`` wrapper that keeps frozen reference weights for exact ``v_ref``.

    Used for ``action_out_proj`` when ``train_action_out=True``. Inside :func:`disable_flow_lora`,
    forward evaluates ``F.linear(x, ref_weight, ref_bias)`` without mutating ``linear.weight``,
    preserving autograd version counters and captured CUDA graph storage addresses.
    """

    ref_weight: Tensor
    ref_bias: Tensor | None

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"FlowRefTrackedLinear requires an nn.Linear, got {type(linear).__name__}")
        self.linear = linear
        self.linear.weight.requires_grad_(True)
        if self.linear.bias is not None:
            self.linear.bias.requires_grad_(True)
        self.disabled = False
        self.register_buffer("ref_weight", linear.weight.detach().clone(), persistent=False)
        if linear.bias is not None:
            self.register_buffer("ref_bias", linear.bias.detach().clone(), persistent=False)
        else:
            self.register_buffer("ref_bias", None, persistent=False)

    @property
    def weight(self) -> nn.Parameter:
        return self.linear.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.linear.bias

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def forward(self, x: Tensor) -> Tensor:
        if self.disabled:
            x_in = x if x.dtype == self.ref_weight.dtype else x.to(dtype=self.ref_weight.dtype)
            return F.linear(x_in, self.ref_weight, self.ref_bias)
        return self.linear(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, disabled={self.disabled}"
        )


@dataclass
class FlowLoRAHandle:
    """Metadata and parameter accessors returned by :func:`attach_flow_expert_lora`."""

    policy: nn.Module
    policy_kind: Literal["smolvla", "video_vam", "custom"]
    lora_modules: dict[str, FlowLoRALinear]
    action_out_module: tuple[str, FlowRefTrackedLinear] | None
    r: int
    alpha: float
    train_action_out: bool

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.lora_modules.values():
            params.append(mod.lora_A)
            params.append(mod.lora_B)
        if self.action_out_module is not None:
            _, out_mod = self.action_out_module
            params.append(out_mod.linear.weight)
            if out_mod.linear.bias is not None:
                params.append(out_mod.linear.bias)
        return params

    @property
    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    @property
    def num_total_params(self) -> int:
        return sum(p.numel() for p in self.policy.parameters())

    def param_data_ptrs(self) -> dict[str, int]:
        ptrs: dict[str, int] = {}
        for name, mod in self.lora_modules.items():
            ptrs[f"{name}.lora_A"] = int(mod.lora_A.data_ptr())
            ptrs[f"{name}.lora_B"] = int(mod.lora_B.data_ptr())
        if self.action_out_module is not None:
            name, out_mod = self.action_out_module
            ptrs[f"{name}.weight"] = int(out_mod.linear.weight.data_ptr())
            if out_mod.linear.bias is not None:
                ptrs[f"{name}.bias"] = int(out_mod.linear.bias.data_ptr())
        return ptrs


# ---------------------------------------------------------------------------
# Module Traversal & Attachment Helpers
# ---------------------------------------------------------------------------


def _get_parent_and_attr(root: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _resolve_expert_targets(
    policy: nn.Module,
) -> tuple[Literal["smolvla", "video_vam"], list[str], str | None]:
    """Auto-detect SmolVLA / VLAFlowMatching or VideoVAM / SmolExpertActionDecoder hierarchies."""
    # 1. SmolVLAPolicy (policy.model.vlm_with_expert.lm_expert.layers)
    model_attr = getattr(policy, "model", None)
    if isinstance(model_attr, nn.Module):
        vwe = getattr(model_attr, "vlm_with_expert", None)
        lm_expert = getattr(vwe, "lm_expert", None) if vwe is not None else None
        layers = getattr(lm_expert, "layers", None) if lm_expert is not None else None
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            targets = _collect_attn_targets(layers, prefix="model.vlm_with_expert.lm_expert.layers")
            out_name = (
                "model.action_out_proj"
                if isinstance(getattr(model_attr, "action_out_proj", None), nn.Linear)
                else None
            )
            return "smolvla", targets, out_name

    # 2. VLAFlowMatching directly (policy.vlm_with_expert.lm_expert.layers)
    vwe = getattr(policy, "vlm_with_expert", None)
    lm_expert = getattr(vwe, "lm_expert", None) if vwe is not None else None
    layers = getattr(lm_expert, "layers", None) if lm_expert is not None else None
    if isinstance(layers, nn.ModuleList) and len(layers) > 0:
        targets = _collect_attn_targets(layers, prefix="vlm_with_expert.lm_expert.layers")
        out_name = (
            "action_out_proj" if isinstance(getattr(policy, "action_out_proj", None), nn.Linear) else None
        )
        return "smolvla", targets, out_name

    # 3. VideoVAMPolicy (policy.decoder.expert.layers)
    decoder_attr = getattr(policy, "decoder", None)
    if isinstance(decoder_attr, nn.Module):
        expert = getattr(decoder_attr, "expert", None)
        layers = getattr(expert, "layers", None) if expert is not None else None
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            targets = _collect_attn_targets(layers, prefix="decoder.expert.layers")
            out_name = (
                "decoder.action_out_proj"
                if isinstance(getattr(decoder_attr, "action_out_proj", None), nn.Linear)
                else None
            )
            return "video_vam", targets, out_name

    # 4. SmolExpertActionDecoder directly (policy.expert.layers)
    expert = getattr(policy, "expert", None)
    layers = getattr(expert, "layers", None) if expert is not None else None
    if isinstance(layers, nn.ModuleList) and len(layers) > 0:
        targets = _collect_attn_targets(layers, prefix="expert.layers")
        out_name = (
            "action_out_proj" if isinstance(getattr(policy, "action_out_proj", None), nn.Linear) else None
        )
        return "video_vam", targets, out_name

    raise ValueError(
        f"Could not auto-detect SmolVLA or VideoVAM/SmolExpert action-expert layers on {type(policy).__name__}. "
        "Pass explicit `target_modules` for custom architectures."
    )


def _collect_attn_targets(layers: nn.ModuleList, *, prefix: str) -> list[str]:
    targets: list[str] = []
    for idx, layer in enumerate(layers):
        self_attn = getattr(layer, "self_attn", None)
        if self_attn is None:
            continue
        for proj_name in EXPERT_ATTN_PROJECTIONS:
            proj = getattr(self_attn, proj_name, None)
            if isinstance(proj, nn.Linear):
                targets.append(f"{prefix}.{idx}.self_attn.{proj_name}")
    if not targets:
        raise ValueError(f"No nn.Linear {EXPERT_ATTN_PROJECTIONS} modules found under {prefix}")
    return targets


def attach_flow_expert_lora(
    policy: nn.Module,
    *,
    r: int = 8,
    alpha: float = 16.0,
    train_action_out: bool = True,
    target_modules: Sequence[str] | None = None,
    action_out_name: str | None = None,
    lora_dtype: torch.dtype | None = None,
) -> FlowLoRAHandle:
    """Freeze ``policy`` and attach zero-initialized :class:`FlowLoRALinear` adapters to the flow expert.

    Auto-detects ``SmolVLAPolicy`` / ``VLAFlowMatching`` and ``VideoVAMPolicy`` /
    ``SmolExpertActionDecoder``. For custom architectures (e.g., lightweight tests), pass
    ``target_modules`` as dotted names or leaf suffixes matching ``nn.Linear`` submodules.
    """
    for mod in policy.modules():
        if isinstance(mod, (FlowLoRALinear, FlowRefTrackedLinear)):
            raise ValueError(
                "Flow LoRA adapters are already attached to this policy. "
                "Call merge_and_unload(policy) before attaching again."
            )

    policy_kind: Literal["smolvla", "video_vam", "custom"]
    if target_modules is None:
        policy_kind, resolved_targets, detected_action_out = _resolve_expert_targets(policy)
        resolved_action_out = action_out_name if action_out_name is not None else detected_action_out
    else:
        policy_kind = "custom"
        target_set = set(target_modules)
        resolved_targets = []
        for name, mod in policy.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if name in target_set or leaf in target_set:
                resolved_targets.append(name)
        if not resolved_targets:
            raise ValueError(f"target_modules={list(target_modules)} matched no nn.Linear layers")
        resolved_action_out = action_out_name
        if resolved_action_out is None and isinstance(getattr(policy, "action_out_proj", None), nn.Linear):
            resolved_action_out = "action_out_proj"

    # Freeze every parameter first; only newly attached LoRA + optional action_out_proj train.
    for param in policy.parameters():
        param.requires_grad_(False)

    lora_modules: dict[str, FlowLoRALinear] = {}
    for dotted_name in resolved_targets:
        parent, attr = _get_parent_and_attr(policy, dotted_name)
        orig = getattr(parent, attr)
        if not isinstance(orig, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {dotted_name}, got {type(orig).__name__}")
        wrapped = FlowLoRALinear(orig, r=r, alpha=alpha, lora_dtype=lora_dtype)
        setattr(parent, attr, wrapped)
        lora_modules[dotted_name] = wrapped

    action_out_entry: tuple[str, FlowRefTrackedLinear] | None = None
    if train_action_out and resolved_action_out is not None and resolved_action_out not in lora_modules:
        parent, attr = _get_parent_and_attr(policy, resolved_action_out)
        orig_out = getattr(parent, attr)
        if not isinstance(orig_out, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {resolved_action_out}, got {type(orig_out).__name__}")
        tracked = FlowRefTrackedLinear(orig_out)
        setattr(parent, attr, tracked)
        action_out_entry = (resolved_action_out, tracked)

    handle = FlowLoRAHandle(
        policy=policy,
        policy_kind=policy_kind,
        lora_modules=lora_modules,
        action_out_module=action_out_entry,
        r=int(r),
        alpha=float(alpha),
        train_action_out=bool(action_out_entry is not None),
    )
    policy._flow_lora_handle = handle
    return handle


@contextlib.contextmanager
def disable_flow_lora(policy: nn.Module) -> Iterator[None]:
    """Temporarily disable all Flow LoRA adapters & revert tracked ``action_out_proj`` to ``v_ref``."""
    tracked_modules: list[FlowLoRALinear | FlowRefTrackedLinear] = [
        mod for mod in policy.modules() if isinstance(mod, (FlowLoRALinear, FlowRefTrackedLinear))
    ]
    prev_states = [mod.disabled for mod in tracked_modules]
    try:
        for mod in tracked_modules:
            mod.disabled = True
        yield
    finally:
        for mod, prev in zip(tracked_modules, prev_states, strict=True):
            mod.disabled = prev


@torch.no_grad()
def merge_and_unload(policy: nn.Module) -> nn.Module:
    """Fold LoRA weights into base ``nn.Linear`` layers and unwrap all wrappers for 0.0 ms overhead."""
    lora_entries: list[tuple[str, FlowLoRALinear]] = []
    ref_entries: list[tuple[str, FlowRefTrackedLinear]] = []
    for name, mod in list(policy.named_modules()):
        if isinstance(mod, FlowLoRALinear):
            lora_entries.append((name, mod))
        elif isinstance(mod, FlowRefTrackedLinear):
            ref_entries.append((name, mod))

    for name, mod in lora_entries:
        merged_linear = mod.merged_base_layer()
        parent, attr = _get_parent_and_attr(policy, name)
        setattr(parent, attr, merged_linear)

    for name, mod in ref_entries:
        parent, attr = _get_parent_and_attr(policy, name)
        setattr(parent, attr, mod.linear)

    if hasattr(policy, "_flow_lora_handle"):
        delattr(policy, "_flow_lora_handle")
    return policy


def _resolve_adapter_paths(path: str | Path) -> tuple[Path, Path]:
    p = Path(path)
    if p.suffix in (".safetensors", ".pt", ".pth"):
        weights_path = p
        meta_path = p.with_suffix(".json")
    else:
        weights_path = p / "flow_lora_adapter.safetensors"
        meta_path = p / "flow_lora_config.json"
    return weights_path, meta_path


def save_flow_lora_adapter(
    policy: nn.Module,
    path: str | Path,
    *,
    save_dtype: torch.dtype | None = None,
) -> Path:
    """Save only Flow LoRA adapter weights (plus optional ``action_out_proj``) and metadata.

    Pass ``save_dtype=torch.bfloat16`` for compact ~1.3 MB BF16 adapter files, or ``None``
    (default) to preserve native parameter dtype for bit-exact reload.
    """
    weights_path, meta_path = _resolve_adapter_paths(path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, Tensor] = {}
    lora_names: list[str] = []
    action_out_name: str | None = None
    r_val: int | None = None
    alpha_val: float | None = None

    for name, mod in policy.named_modules():
        if isinstance(mod, FlowLoRALinear):
            lora_names.append(name)
            r_val = mod.r
            alpha_val = mod.alpha
            a_t = mod.lora_A.detach().cpu()
            b_t = mod.lora_B.detach().cpu()
            if save_dtype is not None:
                a_t = a_t.to(dtype=save_dtype)
                b_t = b_t.to(dtype=save_dtype)
            tensors[f"{name}.lora_A"] = a_t.contiguous()
            tensors[f"{name}.lora_B"] = b_t.contiguous()
        elif isinstance(mod, FlowRefTrackedLinear):
            action_out_name = name
            w_t = mod.linear.weight.detach().cpu()
            if save_dtype is not None:
                w_t = w_t.to(dtype=save_dtype)
            tensors[f"{name}.weight"] = w_t.contiguous()
            if mod.linear.bias is not None:
                bias_t = mod.linear.bias.detach().cpu()
                if save_dtype is not None:
                    bias_t = bias_t.to(dtype=save_dtype)
                tensors[f"{name}.bias"] = bias_t.contiguous()

    if not tensors:
        raise ValueError("No FlowLoRALinear or FlowRefTrackedLinear modules found on policy")

    if weights_path.suffix == ".safetensors":
        save_safetensors(tensors, str(weights_path))
    else:
        torch.save(tensors, str(weights_path))

    handle: FlowLoRAHandle | None = getattr(policy, "_flow_lora_handle", None)
    metadata = {
        "format": "lerobot_flow_lora_v1",
        "policy_kind": handle.policy_kind if handle is not None else "custom",
        "r": r_val,
        "alpha": alpha_val,
        "train_action_out": action_out_name is not None,
        "action_out_name": action_out_name,
        "target_modules": lora_names,
    }
    meta_path.write_text(json.dumps(metadata, indent=2))
    return weights_path


@torch.no_grad()
def load_flow_lora_adapter(policy: nn.Module, path: str | Path) -> FlowLoRAHandle | None:
    """Load saved Flow LoRA weights in place (preserving CUDA graph parameter addresses).

    If Flow LoRA is not yet attached and the companion JSON config exists, attaches it
    automatically with the saved ``r``, ``alpha``, and ``target_modules`` before loading.
    """
    weights_path, meta_path = _resolve_adapter_paths(path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Flow LoRA adapter file not found: {weights_path}")

    has_attached = any(isinstance(m, (FlowLoRALinear, FlowRefTrackedLinear)) for m in policy.modules())
    if not has_attached:
        if not meta_path.is_file():
            raise ValueError(
                f"Policy does not have Flow LoRA attached and metadata file is missing: {meta_path}"
            )
        meta = json.loads(meta_path.read_text())
        attach_flow_expert_lora(
            policy,
            r=int(meta["r"]),
            alpha=float(meta["alpha"]),
            train_action_out=bool(meta.get("train_action_out", False)),
            target_modules=meta.get("target_modules") if meta.get("policy_kind") == "custom" else None,
            action_out_name=meta.get("action_out_name"),
        )

    if weights_path.suffix == ".safetensors":
        tensors = load_safetensors(str(weights_path), device="cpu")
    else:
        tensors = torch.load(str(weights_path), map_location="cpu", weights_only=True)

    loaded_keys: set[str] = set()
    for name, mod in policy.named_modules():
        if isinstance(mod, FlowLoRALinear):
            k_a = f"{name}.lora_A"
            k_b = f"{name}.lora_B"
            if k_a not in tensors or k_b not in tensors:
                raise KeyError(f"Adapter missing keys for {name}: expected {k_a}, {k_b}")
            mod.lora_A.data.copy_(tensors[k_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(tensors[k_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            loaded_keys.add(k_a)
            loaded_keys.add(k_b)
        elif isinstance(mod, FlowRefTrackedLinear):
            k_w = f"{name}.weight"
            if k_w in tensors:
                mod.linear.weight.data.copy_(
                    tensors[k_w].to(device=mod.linear.weight.device, dtype=mod.linear.weight.dtype)
                )
                loaded_keys.add(k_w)
            k_b = f"{name}.bias"
            if mod.linear.bias is not None and k_b in tensors:
                mod.linear.bias.data.copy_(
                    tensors[k_b].to(device=mod.linear.bias.device, dtype=mod.linear.bias.dtype)
                )
                loaded_keys.add(k_b)

    unexpected = sorted(set(tensors.keys()) - loaded_keys)
    if unexpected:
        raise ValueError(f"Unexpected keys in Flow LoRA adapter: {unexpected[:8]}")

    return getattr(policy, "_flow_lora_handle", None)


# ---------------------------------------------------------------------------
# LoRA-Flow-KTO Objective
# ---------------------------------------------------------------------------


@dataclass
class FlowKTOConfig:
    """Hyperparameters for direct ``LoRA-Flow-KTO`` flow-policy RL."""

    real_action_dim: int = 6
    exec_prefix_len: int = 12
    tail_weight: float = 0.25
    beta: float = 1.5
    min_pos_weight: float = 0.25
    lambda_neg: float = 0.20
    lambda_demo: float = 0.50
    lambda_kl: float = 0.15
    intervention_weight: float = 1.0
    action_std_rms: float = 1.0

    def __post_init__(self) -> None:
        if self.real_action_dim <= 0:
            raise ValueError(f"real_action_dim must be positive, got {self.real_action_dim}")
        if self.exec_prefix_len < 0:
            raise ValueError(f"exec_prefix_len must be non-negative, got {self.exec_prefix_len}")
        if self.tail_weight < 0.0:
            raise ValueError(f"tail_weight must be non-negative, got {self.tail_weight}")
        if self.beta <= 0.0:
            raise ValueError(f"beta must be positive, got {self.beta}")


def compute_executed_prefix_flow_error(
    v_pred: Tensor,
    u_target: Tensor,
    *,
    real_action_dim: int = 6,
    exec_prefix_len: int = 12,
    tail_weight: float = 0.25,
    action_is_pad: Tensor | None = None,
) -> Tensor:
    """Compute executed-prefix weighted per-sample flow MSE strictly on ``[:real_action_dim]``.

    ``ell(o, a; t, eps) = sum_h (m_h * ||v[h, :D] - u_t[h, :D]||^2) / (D * sum_h m_h)``
    where ``m_h = 1.0`` for ``h < exec_prefix_len`` and ``tail_weight`` for ``h >= exec_prefix_len``,
    zeroed out wherever ``action_is_pad`` is True.
    """
    if v_pred.ndim != 3 or u_target.ndim != 3:
        raise ValueError(
            f"Expected 3D tensors [B, H, A], got {tuple(v_pred.shape)} and {tuple(u_target.shape)}"
        )
    if v_pred.shape[:2] != u_target.shape[:2]:
        raise ValueError(f"Batch/horizon mismatch: {tuple(v_pred.shape)} vs {tuple(u_target.shape)}")
    if v_pred.shape[-1] < real_action_dim or u_target.shape[-1] < real_action_dim:
        raise ValueError(
            f"Action dim must be >= real_action_dim ({real_action_dim}), "
            f"got {v_pred.shape[-1]} and {u_target.shape[-1]}"
        )

    batch_size, horizon = v_pred.shape[0], v_pred.shape[1]
    device = v_pred.device

    h_idx = torch.arange(horizon, device=device)
    m_h = (
        torch.where(
            h_idx < exec_prefix_len,
            torch.ones(horizon, device=device, dtype=torch.float32),
            torch.full((horizon,), float(tail_weight), device=device, dtype=torch.float32),
        )
        .unsqueeze(0)
        .expand(batch_size, horizon)
    )

    if action_is_pad is not None:
        if action_is_pad.shape != (batch_size, horizon):
            raise ValueError(
                f"action_is_pad must have shape {(batch_size, horizon)}, got {tuple(action_is_pad.shape)}"
            )
        m_h = m_h * (~action_is_pad.to(device=device, dtype=torch.bool)).to(dtype=torch.float32)

    diff = v_pred[..., :real_action_dim].float() - u_target[..., :real_action_dim].float()
    sq_norm = diff.square().sum(dim=-1)  # [B, H]
    denom = (float(real_action_dim) * m_h.sum(dim=-1)).clamp_min(1e-8)
    return (m_h * sq_norm).sum(dim=-1) / denom


def compute_flow_kto_advantages(
    rewards: Tensor,
    *,
    group_ids: Sequence[str] | Sequence[int] | Tensor | None = None,
    group_baselines: Mapping[Any, float] | Tensor | None = None,
    is_intervention: Tensor | None = None,
    config: FlowKTOConfig | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute Dr. GRPO mean-centered advantages (no ``div sigma``) and Flow-KTO weights.

    Returns ``(advantages, w_pos, w_neg)`` of shape ``[B]``.
    - ``A_i = R_i - R_bar_g``
    - ``w_pos_i = 1[R_i > 0.5] * max(A_i, min_pos_weight)`` (human DAgger interventions get
      ``intervention_weight`` directly and ``w_neg = 0``).
    - ``w_neg_i = 1[R_i <= 0.5] * lambda_neg * max(-A_i, 0.0)``.
    - When 0 successes exist in a group (``R_bar_g = 0``), ``A_i = 0 => w_pos = w_neg = 0``.
    """
    cfg = config if config is not None else FlowKTOConfig()
    r = rewards.detach().float().reshape(-1)
    bsize = r.shape[0]
    device = r.device

    if bsize == 0:
        empty = torch.empty(0, device=device, dtype=torch.float32)
        return empty, empty, empty

    if isinstance(group_baselines, Tensor):
        baselines = group_baselines.detach().to(device=device, dtype=torch.float32).reshape(-1)
        if baselines.shape != (bsize,):
            raise ValueError(
                f"group_baselines tensor must have shape ({bsize},), got {tuple(baselines.shape)}"
            )
    elif isinstance(group_baselines, Mapping):
        if group_ids is None:
            default_b = float(group_baselines.get("default", r.mean().item()))
            baselines = torch.full((bsize,), default_b, device=device, dtype=torch.float32)
        else:
            g_list = group_ids.tolist() if isinstance(group_ids, Tensor) else list(group_ids)
            if len(g_list) != bsize:
                raise ValueError(f"group_ids length {len(g_list)} != batch size {bsize}")
            baselines = torch.tensor(
                [float(group_baselines[g]) for g in g_list],
                device=device,
                dtype=torch.float32,
            )
    elif group_ids is None:
        baselines = r.mean().expand(bsize)
    else:
        g_list = group_ids.tolist() if isinstance(group_ids, Tensor) else list(group_ids)
        if len(g_list) != bsize:
            raise ValueError(f"group_ids length {len(g_list)} != batch size {bsize}")
        group_sums: dict[Any, float] = {}
        group_counts: dict[Any, int] = {}
        r_cpu = r.cpu().tolist()
        for g_val, r_val in zip(g_list, r_cpu, strict=True):
            group_sums[g_val] = group_sums.get(g_val, 0.0) + float(r_val)
            group_counts[g_val] = group_counts.get(g_val, 0) + 1
        baselines = torch.tensor(
            [group_sums[g_val] / group_counts[g_val] for g_val in g_list],
            device=device,
            dtype=torch.float32,
        )

    advantages = r - baselines
    pos_mask = r > 0.5
    neg_mask = ~pos_mask

    w_pos = torch.where(
        pos_mask,
        torch.clamp(advantages, min=float(cfg.min_pos_weight)),
        torch.zeros_like(advantages),
    )
    w_neg = torch.where(
        neg_mask,
        float(cfg.lambda_neg) * torch.clamp(-advantages, min=0.0),
        torch.zeros_like(advantages),
    )

    if is_intervention is not None:
        inter = is_intervention.detach().to(device=device, dtype=torch.bool).reshape(-1)
        if inter.shape != (bsize,):
            raise ValueError(f"is_intervention must have shape ({bsize},), got {tuple(inter.shape)}")
        w_pos = torch.where(inter, torch.full_like(w_pos, float(cfg.intervention_weight)), w_pos)
        w_neg = torch.where(inter, torch.zeros_like(w_neg), w_neg)

    return advantages, w_pos, w_neg


def _masked_kl_mse(
    v_theta: Tensor,
    v_ref: Tensor,
    *,
    real_action_dim: int,
    action_is_pad: Tensor | None = None,
) -> Tensor:
    diff_sq = (
        v_theta[..., :real_action_dim].float() - v_ref.detach()[..., :real_action_dim].float()
    ).square()
    if action_is_pad is None:
        return diff_sq.mean()
    valid = (~action_is_pad.to(device=diff_sq.device, dtype=torch.bool)).to(dtype=torch.float32).unsqueeze(-1)
    denom = (valid.sum() * float(real_action_dim)).clamp_min(1.0)
    return (diff_sq * valid).sum() / denom


def compute_flow_kto_loss(
    v_theta: Tensor | None,
    v_ref: Tensor | None,
    u_t: Tensor | None,
    rewards: Tensor | None,
    *,
    action_is_pad: Tensor | None = None,
    group_ids: Sequence[str] | Sequence[int] | Tensor | None = None,
    group_baselines: Mapping[Any, float] | Tensor | None = None,
    is_intervention: Tensor | None = None,
    v_theta_demo: Tensor | None = None,
    v_ref_demo: Tensor | None = None,
    u_t_demo: Tensor | None = None,
    action_is_pad_demo: Tensor | None = None,
    config: FlowKTOConfig | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Compute the 4-term ``LoRA-Flow-KTO`` objective and detached telemetry metrics.

    1. Positive Score-Centered Flow Matching: ``mean(w_pos * ell_theta)``
    2. Bounded Self-Saturating Flow-KTO Negative Repulsion: ``mean(w_neg * softplus(Delta_theta))``
       where ``Delta_theta = -beta * (ell_theta - ell_ref)``
    3. SFT Demo Replay Anchor: ``lambda_demo * mean(ell_theta_demo)``
    4. Exact Velocity-Space W2/KL Trust Region: ``lambda_kl * mean(||v_theta[:, :, :D] - v_ref[:, :, :D]||^2)``
    """
    cfg = config if config is not None else FlowKTOConfig()
    d_real = cfg.real_action_dim

    has_online = v_theta is not None and v_theta.shape[0] > 0
    has_demo = v_theta_demo is not None and v_theta_demo.shape[0] > 0
    if not has_online and not has_demo:
        raise ValueError("compute_flow_kto_loss requires at least one online or demo sample")

    ref_tensor = v_theta if has_online else v_theta_demo
    assert ref_tensor is not None
    device = ref_tensor.device
    zero = torch.zeros((), device=device, dtype=torch.float32)

    loss_pos = zero
    loss_neg = zero
    mean_ell_theta = 0.0
    mean_ell_ref = 0.0
    n_pos = 0
    n_neg = 0
    kl_terms: list[Tensor] = []

    if has_online:
        assert v_theta is not None and v_ref is not None and u_t is not None and rewards is not None
        ell_theta = compute_executed_prefix_flow_error(
            v_theta,
            u_t,
            real_action_dim=d_real,
            exec_prefix_len=cfg.exec_prefix_len,
            tail_weight=cfg.tail_weight,
            action_is_pad=action_is_pad,
        )
        ell_ref = compute_executed_prefix_flow_error(
            v_ref.detach(),
            u_t,
            real_action_dim=d_real,
            exec_prefix_len=cfg.exec_prefix_len,
            tail_weight=cfg.tail_weight,
            action_is_pad=action_is_pad,
        )
        _, w_pos, w_neg = compute_flow_kto_advantages(
            rewards,
            group_ids=group_ids,
            group_baselines=group_baselines,
            is_intervention=is_intervention,
            config=cfg,
        )
        delta_theta = -float(cfg.beta) * (ell_theta - ell_ref)
        loss_pos = (w_pos * ell_theta).mean()
        loss_neg = (w_neg * F.softplus(delta_theta)).mean()

        mean_ell_theta = float(ell_theta.detach().mean().item())
        mean_ell_ref = float(ell_ref.detach().mean().item())
        n_pos = int((w_pos > 0.0).sum().item())
        n_neg = int((w_neg > 0.0).sum().item())

        kl_terms.append(_masked_kl_mse(v_theta, v_ref, real_action_dim=d_real, action_is_pad=action_is_pad))

    loss_demo = zero
    mean_ell_demo = 0.0
    if has_demo:
        assert v_theta_demo is not None and u_t_demo is not None
        ell_demo = compute_executed_prefix_flow_error(
            v_theta_demo,
            u_t_demo,
            real_action_dim=d_real,
            exec_prefix_len=cfg.exec_prefix_len,
            tail_weight=cfg.tail_weight,
            action_is_pad=action_is_pad_demo,
        )
        loss_demo = float(cfg.lambda_demo) * ell_demo.mean()
        mean_ell_demo = float(ell_demo.detach().mean().item())
        if v_ref_demo is not None:
            kl_terms.append(
                _masked_kl_mse(
                    v_theta_demo, v_ref_demo, real_action_dim=d_real, action_is_pad=action_is_pad_demo
                )
            )

    if kl_terms:
        raw_kl = torch.stack(kl_terms).mean()
        loss_kl = float(cfg.lambda_kl) * raw_kl
        kl_rms_deg_proxy = math.sqrt(max(float(raw_kl.detach().item()), 0.0)) * float(cfg.action_std_rms)
    else:
        loss_kl = zero
        kl_rms_deg_proxy = 0.0

    total_loss = loss_pos + loss_neg + loss_demo + loss_kl
    metrics: dict[str, float] = {
        "loss_total": float(total_loss.detach().item()),
        "loss_pos": float(loss_pos.detach().item()),
        "loss_neg": float(loss_neg.detach().item()),
        "loss_demo": float(loss_demo.detach().item()),
        "loss_kl": float(loss_kl.detach().item()),
        "mean_ell_theta": mean_ell_theta,
        "mean_ell_ref": mean_ell_ref,
        "mean_ell_demo": mean_ell_demo,
        "kl_rms_deg_proxy": kl_rms_deg_proxy,
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Exploration Helper
# ---------------------------------------------------------------------------


def sample_exploration_noise(
    shape: Sequence[int],
    device: torch.device | str,
    *,
    tau: float = 1.10,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample smooth manifold-projected initial flow noise ``tau * N(0, I)``.

    Use ``tau=1.10`` during online RL exploration rollouts and ``tau=1.0`` during eval.
    """
    if tau <= 0.0:
        raise ValueError(f"Exploration temperature tau must be positive, got {tau}")
    return float(tau) * torch.randn(tuple(shape), device=device, dtype=dtype, generator=generator)


# ---------------------------------------------------------------------------
# Executed-Tape Replay Buffer & Trainer
# ---------------------------------------------------------------------------


def reconstruct_executed_action_chunks(
    actions_tape: Tensor,
    horizon: int,
    *,
    frame_indices: Sequence[int] | Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Reconstruct RTC-native future action chunks ``a_exec[t : t+H]`` from a 30 Hz episode tape.

    Args:
        actions_tape: Executed episode actions of shape ``[T, A]``.
        horizon: Policy action chunk length ``H`` (e.g., 30 for SmolExpert, 50 for SmolVLA).
        frame_indices: Optional subset of frame indices ``[N_sub]`` where visual embeddings were
            cached. Defaults to all ``0..T-1``.

    Returns:
        ``(action_chunks, action_is_pad)`` of shapes ``[N_sub, H, A]`` and ``[N_sub, H]`` (bool).
    """
    if actions_tape.ndim != 2 or actions_tape.shape[0] == 0:
        raise ValueError(f"actions_tape must have shape [T, A] with T > 0, got {tuple(actions_tape.shape)}")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    t_ep, action_dim = actions_tape.shape
    if frame_indices is None:
        indices = list(range(t_ep))
    elif isinstance(frame_indices, Tensor):
        indices = [int(i) for i in frame_indices.reshape(-1).tolist()]
    else:
        indices = [int(i) for i in frame_indices]

    n_sub = len(indices)
    chunks = torch.empty((n_sub, horizon, action_dim), dtype=actions_tape.dtype, device=actions_tape.device)
    is_pad = torch.zeros((n_sub, horizon), dtype=torch.bool, device=actions_tape.device)

    for out_i, t in enumerate(indices):
        if t < 0 or t >= t_ep:
            raise IndexError(f"frame index {t} out of range for episode length {t_ep}")
        end = min(t_ep, t + horizon)
        valid_len = end - t
        chunks[out_i, :valid_len] = actions_tape[t:end]
        if valid_len < horizon:
            chunks[out_i, valid_len:] = actions_tape[-1]
            is_pad[out_i, valid_len:] = True

    return chunks, is_pad


@dataclass
class FlowEpisodeRecord:
    """Compact stored episode tape with pre-cached frozen visual embeddings."""

    cached_vis_emb: Tensor  # [N_sub, S_vis, D] or [N_sub, M, S_vis, D] (typically bf16 on CPU/GPU)
    states: Tensor  # [N_sub, D_st]
    action_chunks: Tensor  # [N_sub, H, A]
    action_is_pad: Tensor  # [N_sub, H] bool
    is_intervention: Tensor  # [N_sub] bool
    reward: float
    group_id: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = int(self.cached_vis_emb.shape[0])
        if n <= 0:
            raise ValueError("Episode record must contain at least one frame")
        if self.states.shape[0] != n:
            raise ValueError(f"states length {self.states.shape[0]} != vis_emb length {n}")
        if self.action_chunks.shape[0] != n:
            raise ValueError(f"action_chunks length {self.action_chunks.shape[0]} != vis_emb length {n}")
        if self.action_is_pad.shape != self.action_chunks.shape[:2]:
            raise ValueError(
                f"action_is_pad shape {tuple(self.action_is_pad.shape)} != {tuple(self.action_chunks.shape[:2])}"
            )
        if self.is_intervention.shape != (n,):
            raise ValueError(f"is_intervention shape {tuple(self.is_intervention.shape)} != ({n},)")

    @property
    def num_frames(self) -> int:
        return int(self.cached_vis_emb.shape[0])


@dataclass
class FlowRLBatch:
    """Mini-batch sampled from :class:`OnlineFlowRLBuffer`."""

    cached_vis_emb: Tensor
    states: Tensor
    action_chunks: Tensor
    action_is_pad: Tensor
    is_intervention: Tensor
    rewards: Tensor
    group_ids: list[str]
    group_baselines: dict[str, float]


class OnlineFlowRLBuffer:
    """Episode-tape replay buffer for online ``LoRA-Flow-KTO`` plus SFT demo anchor replay."""

    def __init__(
        self,
        *,
        max_online_episodes: int | None = 200,
        storage_device: torch.device | str = "cpu",
        vis_dtype: torch.dtype | None = torch.bfloat16,
    ) -> None:
        self.max_online_episodes = max_online_episodes
        self.storage_device = torch.device(storage_device)
        self.vis_dtype = vis_dtype
        self.online_episodes: list[FlowEpisodeRecord] = []
        self.demo_episodes: list[FlowEpisodeRecord] = []

    def _prepare_record(
        self,
        *,
        cached_vis_emb: Tensor,
        states: Tensor,
        reward: float,
        group_id: str,
        action_chunks: Tensor | None = None,
        action_is_pad: Tensor | None = None,
        actions_tape: Tensor | None = None,
        horizon: int | None = None,
        frame_indices: Sequence[int] | Tensor | None = None,
        is_intervention: Tensor | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FlowEpisodeRecord:
        if action_chunks is None:
            if actions_tape is None or horizon is None:
                raise ValueError("Provide either (action_chunks, action_is_pad) or (actions_tape, horizon)")
            action_chunks, action_is_pad = reconstruct_executed_action_chunks(
                actions_tape, horizon, frame_indices=frame_indices
            )
        elif action_is_pad is None:
            action_is_pad = torch.zeros(
                action_chunks.shape[:2], dtype=torch.bool, device=action_chunks.device
            )

        n_sub = int(cached_vis_emb.shape[0])
        if is_intervention is None:
            inter = torch.zeros((n_sub,), dtype=torch.bool, device=self.storage_device)
        else:
            inter = is_intervention.detach().to(device=self.storage_device, dtype=torch.bool)

        vis = cached_vis_emb.detach().to(device=self.storage_device)
        if self.vis_dtype is not None and vis.is_floating_point():
            vis = vis.to(dtype=self.vis_dtype)

        return FlowEpisodeRecord(
            cached_vis_emb=vis.contiguous(),
            states=states.detach().to(device=self.storage_device, dtype=torch.float32).contiguous(),
            action_chunks=action_chunks.detach()
            .to(device=self.storage_device, dtype=torch.float32)
            .contiguous(),
            action_is_pad=action_is_pad.detach()
            .to(device=self.storage_device, dtype=torch.bool)
            .contiguous(),
            is_intervention=inter.contiguous(),
            reward=float(reward),
            group_id=str(group_id),
            metadata=dict(metadata) if metadata is not None else {},
        )

    def add_episode(
        self,
        *,
        cached_vis_emb: Tensor,
        states: Tensor,
        reward: float,
        group_id: str = "default",
        action_chunks: Tensor | None = None,
        action_is_pad: Tensor | None = None,
        actions_tape: Tensor | None = None,
        horizon: int | None = None,
        frame_indices: Sequence[int] | Tensor | None = None,
        is_intervention: Tensor | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FlowEpisodeRecord:
        """Add an executed online rollout episode to the RL replay buffer."""
        rec = self._prepare_record(
            cached_vis_emb=cached_vis_emb,
            states=states,
            reward=reward,
            group_id=group_id,
            action_chunks=action_chunks,
            action_is_pad=action_is_pad,
            actions_tape=actions_tape,
            horizon=horizon,
            frame_indices=frame_indices,
            is_intervention=is_intervention,
            metadata=metadata,
        )
        self.online_episodes.append(rec)
        if self.max_online_episodes is not None and len(self.online_episodes) > self.max_online_episodes:
            self.online_episodes.pop(0)
        return rec

    def add_demo_episode(
        self,
        *,
        cached_vis_emb: Tensor,
        states: Tensor,
        action_chunks: Tensor | None = None,
        action_is_pad: Tensor | None = None,
        actions_tape: Tensor | None = None,
        horizon: int | None = None,
        frame_indices: Sequence[int] | Tensor | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> FlowEpisodeRecord:
        """Add a pre-cached SFT demonstration episode for 50/50 anchor replay."""
        rec = self._prepare_record(
            cached_vis_emb=cached_vis_emb,
            states=states,
            reward=1.0,
            group_id="demo",
            action_chunks=action_chunks,
            action_is_pad=action_is_pad,
            actions_tape=actions_tape,
            horizon=horizon,
            frame_indices=frame_indices,
            is_intervention=None,
            metadata=metadata,
        )
        self.demo_episodes.append(rec)
        return rec

    @property
    def num_online_episodes(self) -> int:
        return len(self.online_episodes)

    @property
    def num_demo_episodes(self) -> int:
        return len(self.demo_episodes)

    @property
    def num_online_samples(self) -> int:
        return sum(ep.num_frames for ep in self.online_episodes)

    @property
    def num_demo_samples(self) -> int:
        return sum(ep.num_frames for ep in self.demo_episodes)

    @property
    def num_success_episodes(self) -> int:
        return sum(1 for ep in self.online_episodes if ep.reward > 0.5)

    @property
    def success_rate(self) -> float:
        if not self.online_episodes:
            return 0.0
        return self.num_success_episodes / len(self.online_episodes)

    def get_group_baselines(self) -> dict[str, float]:
        """Compute exact episode-level Dr. GRPO mean reward ``R_bar_g`` per ``group_id``."""
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        for ep in self.online_episodes:
            sums[ep.group_id] = sums.get(ep.group_id, 0.0) + float(ep.reward)
            counts[ep.group_id] = counts.get(ep.group_id, 0) + 1
        return {g: sums[g] / counts[g] for g in sums}

    def _sample_from_pool(
        self,
        episodes: list[FlowEpisodeRecord],
        batch_size: int,
        *,
        baselines: dict[str, float],
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> FlowRLBatch:
        if not episodes:
            raise ValueError("Cannot sample from an empty episode pool")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        lengths = [ep.num_frames for ep in episodes]
        total = sum(lengths)
        flat_indices = torch.randint(0, total, (batch_size,), generator=generator).tolist()

        # Map flat frame index -> (episode_idx, frame_idx)
        cum: list[int] = []
        acc = 0
        for length in lengths:
            acc += length
            cum.append(acc)

        vis_list: list[Tensor] = []
        st_list: list[Tensor] = []
        act_list: list[Tensor] = []
        pad_list: list[Tensor] = []
        inter_list: list[Tensor] = []
        rew_list: list[float] = []
        gid_list: list[str] = []

        for flat_i in flat_indices:
            lo, hi = 0, len(cum) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if flat_i < cum[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            ep = episodes[lo]
            prev_end = cum[lo - 1] if lo > 0 else 0
            local_i = flat_i - prev_end
            vis_list.append(ep.cached_vis_emb[local_i])
            st_list.append(ep.states[local_i])
            act_list.append(ep.action_chunks[local_i])
            pad_list.append(ep.action_is_pad[local_i])
            inter_list.append(ep.is_intervention[local_i])
            rew_list.append(ep.reward)
            gid_list.append(ep.group_id)

        target_dev = torch.device(device) if device is not None else self.storage_device
        non_blocking = target_dev.type == "cuda"
        return FlowRLBatch(
            cached_vis_emb=torch.stack(vis_list, dim=0).to(device=target_dev, non_blocking=non_blocking),
            states=torch.stack(st_list, dim=0).to(device=target_dev, non_blocking=non_blocking),
            action_chunks=torch.stack(act_list, dim=0).to(device=target_dev, non_blocking=non_blocking),
            action_is_pad=torch.stack(pad_list, dim=0).to(device=target_dev, non_blocking=non_blocking),
            is_intervention=torch.stack(inter_list, dim=0).to(device=target_dev, non_blocking=non_blocking),
            rewards=torch.tensor(rew_list, dtype=torch.float32, device=target_dev),
            group_ids=gid_list,
            group_baselines=baselines,
        )

    def sample_online_batch(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> FlowRLBatch:
        return self._sample_from_pool(
            self.online_episodes,
            batch_size,
            baselines=self.get_group_baselines(),
            device=device,
            generator=generator,
        )

    def sample_demo_batch(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> FlowRLBatch | None:
        if not self.demo_episodes:
            return None
        return self._sample_from_pool(
            self.demo_episodes,
            batch_size,
            baselines={"demo": 1.0},
            device=device,
            generator=generator,
        )

    def save_demo_cache(self, path: str | Path) -> Path:
        """Persist pre-cached SFT demo episodes to a compact ``.pt`` file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "cached_vis_emb": ep.cached_vis_emb.cpu(),
                "states": ep.states.cpu(),
                "action_chunks": ep.action_chunks.cpu(),
                "action_is_pad": ep.action_is_pad.cpu(),
                "metadata": ep.metadata,
            }
            for ep in self.demo_episodes
        ]
        torch.save({"format": "lerobot_flow_rl_demo_cache_v1", "episodes": payload}, str(p))
        return p

    def load_demo_cache(self, path: str | Path) -> int:
        """Load pre-cached SFT demo episodes from a ``.pt`` file; returns episode count added."""
        raw = torch.load(str(path), map_location="cpu", weights_only=False)
        episodes = raw["episodes"] if isinstance(raw, dict) and "episodes" in raw else raw
        added = 0
        for item in episodes:
            self.add_demo_episode(
                cached_vis_emb=item["cached_vis_emb"],
                states=item["states"],
                action_chunks=item["action_chunks"],
                action_is_pad=item.get("action_is_pad"),
                metadata=item.get("metadata"),
            )
            added += 1
        return added


# ---------------------------------------------------------------------------
# Policy Velocity Adapters & FlowRLTrainer
# ---------------------------------------------------------------------------


def _pad_last_dim(tensor: Tensor, target_dim: int) -> Tensor:
    cur = tensor.shape[-1]
    if cur == target_dim:
        return tensor
    if cur > target_dim:
        return tensor[..., :target_dim]
    return F.pad(tensor, (0, target_dim - cur))


class FlowRLTrainer:
    """Persistent episodic trainer for direct ``LoRA-Flow-KTO`` fine-tuning.

    - Supports ``SmolVLAPolicy`` / ``VLAFlowMatching``, ``VideoVAMPolicy`` /
      ``SmolExpertActionDecoder``, and custom flow policies (via ``velocity_fn`` or a
      ``predict_flow_velocity(vis_emb, state, x_t, t)`` method).
    - Uses a persistent fused ``AdamW`` optimizer whose in-place steps preserve GPU tensor
      storage addresses for live CUDA-graph inference.
    """

    def __init__(
        self,
        policy: nn.Module,
        handle: FlowLoRAHandle,
        buffer: OnlineFlowRLBuffer,
        *,
        config: FlowKTOConfig | None = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        grad_clip_norm: float = 1.0,
        lang_tokens: Tensor | None = None,
        lang_masks: Tensor | None = None,
        actions_are_normalized: bool | None = None,
        velocity_fn: VelocityFn | None = None,
        device: torch.device | str | None = None,
        seed: int | None = None,
    ) -> None:
        self.policy = policy
        self.handle = handle
        self.buffer = buffer
        self.config = config if config is not None else FlowKTOConfig()
        self.grad_clip_norm = float(grad_clip_norm)
        self.velocity_fn = velocity_fn
        self.total_update_steps = 0

        trainable = handle.trainable_parameters()
        if not trainable:
            raise ValueError("FlowLoRAHandle exposes zero trainable parameters")

        self.device = torch.device(device) if device is not None else trainable[0].device
        self.lang_tokens = lang_tokens.to(self.device) if lang_tokens is not None else None
        self.lang_masks = lang_masks.to(self.device) if lang_masks is not None else None

        # SmolExpertActionDecoder normalizes raw actions internally via `decoder.normalizer`.
        # SmolVLAPolicy expects already-normalized states/actions from the preprocessor.
        if actions_are_normalized is None:
            self.actions_are_normalized = handle.policy_kind != "video_vam"
        else:
            self.actions_are_normalized = bool(actions_are_normalized)

        use_fused = self.device.type == "cuda" and all(p.is_cuda for p in trainable)
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=float(lr),
            weight_decay=float(weight_decay),
            fused=use_fused,
        )
        self._rng = torch.Generator(device="cpu")
        if seed is not None:
            self._rng.manual_seed(int(seed))

    def _compute_velocities_for_batch(
        self,
        batch: FlowRLBatch,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute ``(v_theta, v_ref, u_t)`` on the exact same ``(x_t, t, eps)``."""
        vis_emb = batch.cached_vis_emb
        states = batch.states
        actions = batch.action_chunks
        bsize = actions.shape[0]
        device = self.device

        # 1. Explicit custom velocity_fn or duck-typed policy method
        if self.velocity_fn is not None or hasattr(self.policy, "predict_flow_velocity"):
            fn: VelocityFn = (
                self.velocity_fn
                if self.velocity_fn is not None
                else lambda pol, v, s, xt, tt: pol.predict_flow_velocity(v, s, xt, tt)
            )
            noise = sample_noise(actions.shape, device=device, dtype=torch.float32)
            t = sample_time_beta(bsize, device=device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)
            x_t, u_t, _ = make_flow_matching_inputs(
                actions.float(), noise, t, convention=FlowConvention.NOISE_AT_ONE
            )
            with torch.no_grad(), disable_flow_lora(self.policy):
                v_ref = fn(self.policy, vis_emb, states, x_t, t)
            v_theta = fn(self.policy, vis_emb, states, x_t, t)
            return v_theta, v_ref, u_t

        # 2. SmolVLAPolicy / VLAFlowMatching
        if self.handle.policy_kind == "smolvla":
            return self._smolvla_velocities(vis_emb, states, actions)

        # 3. VideoVAMPolicy / SmolExpertActionDecoder
        if self.handle.policy_kind == "video_vam":
            return self._smol_expert_velocities(vis_emb, states, actions)

        raise RuntimeError(
            f"Unsupported policy_kind={self.handle.policy_kind!r}: supply `velocity_fn` or "
            "implement `predict_flow_velocity(vis_emb, state, x_t, t)`."
        )

    def _smolvla_velocities(
        self,
        vis_emb: Tensor,
        states: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        from .vla_utils import make_att_2d_masks

        vla_model: Any = getattr(self.policy, "model", self.policy)
        device = self.device
        bsize = actions.shape[0]
        max_action_dim = int(vla_model.config.max_action_dim)
        max_state_dim = int(vla_model.config.max_state_dim)
        chunk_size = int(vla_model.config.chunk_size)

        actions_padded = _pad_last_dim(actions.to(device=device, dtype=torch.float32), max_action_dim)
        state_in = states.to(device=device, dtype=torch.float32)
        groups = str(getattr(vla_model.config, "state_feature_groups", "pos"))
        if groups == "pos" and state_in.shape[-1] > 6:
            state_in = state_in[..., :6]
        elif groups == "pos_vel_load_curr" and state_in.shape[-1] > 24:
            state_in = state_in[..., :24]
        state_padded = _pad_last_dim(state_in, max_state_dim)

        if vis_emb.ndim == 4 and vis_emb.shape[1] != 3:
            images = [vis_emb[:, i].to(device=device) for i in range(vis_emb.shape[1])]
        else:
            images = [vis_emb.to(device=device)]
        img_masks = [torch.ones((bsize,), dtype=torch.bool, device=device) for _ in images]

        if self.lang_tokens is None or self.lang_masks is None:
            raise ValueError(
                "SmolVLA FlowRLTrainer requires `lang_tokens` and `lang_masks` "
                "(tokenized task prompt from the SmolVLA preprocessor)."
            )
        lang_tokens = (
            self.lang_tokens.expand(bsize, -1) if self.lang_tokens.shape[0] == 1 else self.lang_tokens[:bsize]
        )
        lang_masks = (
            self.lang_masks.expand(bsize, -1) if self.lang_masks.shape[0] == 1 else self.lang_masks[:bsize]
        )

        noise = vla_model.sample_noise(actions_padded.shape, device)
        time_t = vla_model.sample_time(bsize, device)
        x_t, u_t, _ = make_flow_matching_inputs(
            actions_padded, noise, time_t, convention=FlowConvention.NOISE_AT_ONE
        )

        # Prefix & suffix input embeddings are 100% frozen -> compute once and share across v_ref & v_theta.
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = vla_model.embed_prefix(
                images, img_masks, lang_tokens, lang_masks, state=state_padded
            )
            suffix_embs, suffix_pad_masks, suffix_att_masks = vla_model.embed_suffix(x_t, time_t)
            pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
            att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
            att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks, dim=1) - 1
            adarms_cond = (
                vla_model._compute_adarms_cond(time_t, state_padded, device=suffix_embs.device)
                if hasattr(vla_model, "_compute_adarms_cond")
                else None
            )

            fwd_kwargs: dict[str, Any] = {
                "attention_mask": att_2d_masks,
                "position_ids": position_ids,
                "past_key_values": None,
                "inputs_embeds": [prefix_embs, suffix_embs],
                "use_cache": False,
                "return_prefix_output": False,
            }
            if adarms_cond is not None:
                fwd_kwargs["adarms_cond"] = adarms_cond

            with disable_flow_lora(self.policy):
                (_, suffix_out_ref), _ = vla_model.vlm_with_expert.forward(**fwd_kwargs)
                v_ref = vla_model.action_out_proj(suffix_out_ref[:, -chunk_size:].to(dtype=torch.float32))

        (_, suffix_out), _ = vla_model.vlm_with_expert.forward(**fwd_kwargs)
        v_theta = vla_model.action_out_proj(suffix_out[:, -chunk_size:].to(dtype=torch.float32))
        return v_theta, v_ref, u_t

    def _smol_expert_velocities(
        self,
        vis_emb: Tensor,
        states: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        decoder: Any = getattr(self.policy, "decoder", self.policy)
        device = self.device
        bsize = actions.shape[0]
        max_action_dim = int(decoder.max_action_dim)

        act_in = actions.to(device=device, dtype=torch.float32)
        if not self.actions_are_normalized and getattr(decoder, "normalizer", None) is not None:
            act_in = decoder.normalizer.normalize_action(act_in)
        act_padded = _pad_last_dim(act_in, max_action_dim)

        state_dim = int(getattr(decoder, "state_dim", states.shape[-1]))
        state_in = states.to(device=device, dtype=torch.float32)
        if state_in.shape[-1] > state_dim:
            state_in = state_in[..., :state_dim]

        noise = sample_noise(act_padded.shape, device=device, dtype=torch.float32)
        time_t = sample_time_beta(bsize, device=device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)
        x_t, u_t, _ = make_flow_matching_inputs(
            act_padded, noise, time_t, convention=FlowConvention.NOISE_AT_ONE
        )

        # Prefix adapter & KV projections are frozen -> compute prefix once and reuse for v_ref & v_theta.
        with torch.no_grad():
            prefix = decoder._prepare_prefix(state_in, vis_emb.to(device=device))
            with disable_flow_lora(self.policy):
                v_ref = decoder._vector_field(prefix, x_t, time_t)

        v_theta = decoder._vector_field(prefix, x_t, time_t)
        return v_theta, v_ref, u_t

    def update(
        self,
        num_steps: int = 30,
        batch_size: int = 16,
        *,
        use_amp: bool | None = None,
    ) -> dict[str, float]:
        """Run ``num_steps`` of 50/50 online + SFT demo ``LoRA-Flow-KTO`` updates.

        Restores ``policy.eval()`` on exit so live inference & CUDA graphs resume immediately.
        """
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        has_online = self.buffer.num_online_samples > 0
        has_demo = self.buffer.num_demo_samples > 0
        if not has_online and not has_demo:
            raise ValueError("Cannot run FlowRLTrainer.update() with both online and demo buffers empty")

        if has_online and has_demo:
            n_online = max(1, batch_size // 2)
            n_demo = max(1, batch_size - n_online)
        elif has_online:
            n_online = batch_size
            n_demo = 0
        else:
            n_online = 0
            n_demo = batch_size

        amp_enabled = (self.device.type == "cuda") if use_amp is None else bool(use_amp)
        trainable_params = self.handle.trainable_parameters()

        was_training = self.policy.training
        t0 = time.perf_counter()
        accum: dict[str, float] = {}
        grad_norms: list[float] = []

        try:
            for _ in range(num_steps):
                online_batch = (
                    self.buffer.sample_online_batch(n_online, device=self.device, generator=self._rng)
                    if n_online > 0
                    else None
                )
                demo_batch = (
                    self.buffer.sample_demo_batch(n_demo, device=self.device, generator=self._rng)
                    if n_demo > 0
                    else None
                )

                self.optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16)
                    if amp_enabled
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    v_th = v_ref = u_t = None
                    if online_batch is not None:
                        v_th, v_ref, u_t = self._compute_velocities_for_batch(online_batch)

                    v_th_demo = v_ref_demo = u_t_demo = None
                    if demo_batch is not None:
                        v_th_demo, v_ref_demo, u_t_demo = self._compute_velocities_for_batch(demo_batch)

                    loss, step_metrics = compute_flow_kto_loss(
                        v_th,
                        v_ref,
                        u_t,
                        online_batch.rewards if online_batch is not None else None,
                        action_is_pad=online_batch.action_is_pad if online_batch is not None else None,
                        group_ids=online_batch.group_ids if online_batch is not None else None,
                        group_baselines=online_batch.group_baselines if online_batch is not None else None,
                        is_intervention=online_batch.is_intervention if online_batch is not None else None,
                        v_theta_demo=v_th_demo,
                        v_ref_demo=v_ref_demo,
                        u_t_demo=u_t_demo,
                        action_is_pad_demo=demo_batch.action_is_pad if demo_batch is not None else None,
                        config=self.config,
                    )

                if loss.requires_grad:
                    loss.backward()
                    gn = float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.grad_clip_norm).item()
                    )
                    self.optimizer.step()
                else:
                    gn = 0.0
                grad_norms.append(gn)
                self.total_update_steps += 1

                for k, v in step_metrics.items():
                    accum[k] = accum.get(k, 0.0) + float(v)
        finally:
            self.policy.train(was_training)

        update_s = time.perf_counter() - t0
        summary = {k: v / float(num_steps) for k, v in accum.items()}
        summary["grad_norm"] = sum(grad_norms) / max(len(grad_norms), 1)
        summary["update_s"] = update_s
        summary["total_update_steps"] = float(self.total_update_steps)
        summary["num_online_episodes"] = float(self.buffer.num_online_episodes)
        summary["online_success_rate"] = float(self.buffer.success_rate)
        return summary
