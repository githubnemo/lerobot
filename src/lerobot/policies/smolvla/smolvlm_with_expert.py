# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import copy
import math
import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from lerobot.policies.vam.triton_kernels import (
    triton_apply_qk_rope,
    triton_apply_rope,
    triton_fused_add_rms_norm,
    triton_prefix_causal_flash_attn,
)
from lerobot.utils.import_utils import _transformers_available, require_package

if TYPE_CHECKING or _transformers_available:
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForImageTextToText,
        AutoProcessor,
        DynamicCache,
        SmolVLMForConditionalGeneration,
    )
else:
    AutoConfig = None
    AutoModel = None
    AutoModelForImageTextToText = None
    AutoProcessor = None
    DynamicCache = None
    SmolVLMForConditionalGeneration = None


def apply_rope(x, positions, max_wavelength=10_000):
    """Applies RoPE positions [B, L] to x [B, L, H, D] using fused Triton kernel on CUDA."""
    return triton_apply_rope(x, positions, max_wavelength=max_wavelength)


def get_intermediate_size(hidden_dim, ffn_dim_multiplier=4, multiple_of=256):
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
    return hidden_dim


def _module_cuda_devices(module: nn.Module) -> list[int]:
    """Return CUDA generator indices used by a module's parameters or buffers."""
    devices = {
        tensor.device.index
        for tensor in (*module.parameters(), *module.buffers())
        if tensor.device.type == "cuda"
    }
    return sorted(device for device in devices if device is not None)


@torch.no_grad()
def _reinitialize_module(module: nn.Module, seed: int) -> None:
    """Reinitialize a module without consuming the caller CPU/CUDA RNG states."""
    cuda_devices = _module_cuda_devices(module)
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        for device_index in cuda_devices:
            with torch.cuda.device(device_index):
                torch.cuda.manual_seed(seed)

        init_weights = getattr(module, "init_weights", None)
        if callable(init_weights):
            # Transformers marks modules initialized during construction. Clear those markers so
            # post-load init_weights() actually re-randomizes the checkpoint-loaded tower.
            for submodule in module.modules():
                if hasattr(submodule, "_is_hf_initialized"):
                    submodule._is_hf_initialized = False
                # Transformers guards torch.nn.init functions with per-tensor markers as well as
                # module markers. Clear both so a loaded checkpoint is genuinely reinitialized.
                for parameter in submodule.parameters(recurse=False):
                    if hasattr(parameter, "_is_hf_initialized"):
                        parameter._is_hf_initialized = False
                for buffer in submodule.buffers(recurse=False):
                    if hasattr(buffer, "_is_hf_initialized"):
                        buffer._is_hf_initialized = False
            # PreTrainedModel.init_weights() applies the architecture-specific initializer.
            init_weights()
        else:
            # Keep the helper usable with tiny synthetic modules in focused tests.
            for submodule in module.modules():
                reset_parameters = getattr(submodule, "reset_parameters", None)
                if callable(reset_parameters):
                    reset_parameters()


class VLMLoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA adapter around ``nn.Linear`` with zero-init ``lora_B``.

    Guarantees exact step-0 identity (``lora_B == 0``) and supports lossless ``merge_and_unload()``.
    """

    def __init__(self, base_layer: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"VLMLoRALinear rank must be > 0, got {rank}")
        self.base_layer = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        device = base_layer.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.rank), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_lora = x.to(dtype=self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_lora, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        """Fold LoRA update into ``base_layer.weight`` and return the plain ``nn.Linear``."""
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base_layer.weight.add_(
            delta.to(dtype=self.base_layer.weight.dtype, device=self.base_layer.weight.device)
        )
        return self.base_layer


class SmolVLMWithExpertModel(nn.Module):
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights: bool = True,
        train_expert_only: bool = True,
        freeze_vision_encoder: bool = False,
        attention_mode: str = "self_attn",
        num_expert_layers: int = -1,
        num_vlm_layers: int = -1,
        self_attn_every_n_layers: int = -1,
        expert_width_multiplier: float = 0.5,
        device: str = "auto",
        use_gated_attention: bool = False,
        use_adarms_zero: bool = False,
        adarms_bottleneck_dim: int = 128,
        use_value_residuals: bool = False,
        use_block_attnres: bool = False,
        attnres_num_blocks: int = 4,
        use_telemetry_adarms_bypass: bool = False,
        use_visual_attn_res: bool = False,
        vlm_lora_start_layer: int = -1,
        vlm_lora_rank: int = 8,
        vlm_lora_alpha: float = 16.0,
    ):
        super().__init__()
        require_package("transformers", extra="smolvla")
        if load_vlm_weights:
            print(f"Loading  {model_id} weights ...")
            self.vlm = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype="bfloat16",
                low_cpu_mem_usage=True,
            )
            config = self.vlm.config
        else:
            config = AutoConfig.from_pretrained(model_id)
            self.vlm = SmolVLMForConditionalGeneration(config=config)
        self.processor = AutoProcessor.from_pretrained(model_id)
        if num_vlm_layers > 0:
            print(f"Reducing the number of VLM layers to {num_vlm_layers} ...")
            self.get_vlm_model().text_model.layers = self.get_vlm_model().text_model.layers[:num_vlm_layers]
        self.num_vlm_layers = len(self.get_vlm_model().text_model.layers)
        self.config = config
        # Smaller lm expert
        lm_expert_config = copy.deepcopy(config.text_config)
        hidden_size = lm_expert_config.hidden_size
        lm_expert_config.hidden_size = int(hidden_size * expert_width_multiplier)  # hidden_size // 2
        lm_expert_config.intermediate_size = get_intermediate_size(int(hidden_size * expert_width_multiplier))
        lm_expert_config.num_hidden_layers = self.num_vlm_layers
        if num_expert_layers > 0:
            assert len(self.get_vlm_model().text_model.layers) % num_expert_layers == 0, (
                f"Number of layers in the VLM {len(self.get_vlm_model().text_model.layers)} are not multiple of num_expert_layers {num_expert_layers}"
            )
            lm_expert_config.num_hidden_layers = num_expert_layers
        self.lm_expert = AutoModel.from_config(lm_expert_config)

        self.num_expert_layers = len(self.lm_expert.layers)
        self.self_attn_every_n_layers = self_attn_every_n_layers
        if "cross" in attention_mode:
            # Reshape qkv projections to have the same input dimension as the vlm
            for layer_idx in range(len(self.lm_expert.layers)):
                if self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0:
                    continue
                self.lm_expert.layers[layer_idx].self_attn.k_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    lm_expert_config.num_key_value_heads * lm_expert_config.head_dim,
                    bias=lm_expert_config.attention_bias,
                )
                self.lm_expert.layers[layer_idx].self_attn.v_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    lm_expert_config.num_key_value_heads * lm_expert_config.head_dim,
                    bias=lm_expert_config.attention_bias,
                )
        # Remove unused embed_tokens
        self.lm_expert.embed_tokens = None

        self.num_attention_heads = self.config.text_config.num_attention_heads
        self.num_key_value_heads = self.config.text_config.num_key_value_heads

        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_mode = attention_mode
        self.expert_hidden_size = lm_expert_config.hidden_size

        # Opt-in warm-startable upgrades (all disabled by default)
        self.use_gated_attention = bool(use_gated_attention)
        self.use_adarms_zero = bool(use_adarms_zero)
        self.adarms_bottleneck_dim = int(adarms_bottleneck_dim)
        self.use_value_residuals = bool(use_value_residuals)
        self.use_block_attnres = bool(use_block_attnres)
        self.attnres_num_blocks = int(attnres_num_blocks)
        self.use_telemetry_adarms_bypass = bool(use_telemetry_adarms_bypass)
        self.use_visual_attn_res = bool(use_visual_attn_res)
        self.vlm_lora_start_layer = int(vlm_lora_start_layer)
        self.vlm_lora_rank = int(vlm_lora_rank)
        self.vlm_lora_alpha = float(vlm_lora_alpha)

        self._init_upgrade_modules()
        self.set_requires_grad()

    def _is_self_attn_layer(self, layer_idx: int) -> bool:
        return "cross" not in self.attention_mode or (
            self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0
        )

    def _init_upgrade_modules(self) -> None:
        """Initialize opt-in zero-init architectural upgrade modules."""
        self.has_adarms = bool(self.use_adarms_zero or self.use_telemetry_adarms_bypass)

        if self.use_gated_attention:
            gates = nn.ModuleList()
            for _ in range(self.num_expert_layers):
                proj = nn.Linear(self.expert_hidden_size, self.num_attention_heads, bias=True)
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
                gates.append(proj)
            self.expert_attn_gate_projs: nn.ModuleList | None = gates
        else:
            self.expert_attn_gate_projs = None

        if self.has_adarms:
            adarms_layers = nn.ModuleList()
            for _ in range(self.num_expert_layers):
                proj = nn.Linear(
                    self.adarms_bottleneck_dim, 4 * self.expert_hidden_size, bias=True, dtype=torch.float32
                )
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
                adarms_layers.append(proj)
            self.expert_adarms_layers: nn.ModuleList | None = adarms_layers
        else:
            self.expert_adarms_layers = None

        if self.use_value_residuals:
            multiple_of = self.num_vlm_layers // self.num_expert_layers
            seen_self = False
            seen_cross = False
            vres_params = nn.ParameterDict()
            exp_idx = 0
            for layer_idx in range(self.num_vlm_layers):
                if multiple_of > 0 and layer_idx > 0 and layer_idx % multiple_of != 0:
                    continue
                if self._is_self_attn_layer(layer_idx):
                    if seen_self:
                        vres_params[str(exp_idx)] = nn.Parameter(torch.zeros(self.num_key_value_heads))
                    else:
                        seen_self = True
                else:
                    if seen_cross:
                        vres_params[str(exp_idx)] = nn.Parameter(torch.zeros(self.num_key_value_heads))
                    else:
                        seen_cross = True
                exp_idx += 1
            self.expert_value_res_logits: nn.ParameterDict | None = vres_params
        else:
            self.expert_value_res_logits = None

        if self.use_block_attnres:
            n_blocks = max(1, min(self.attnres_num_blocks, self.num_expert_layers))
            boundaries = sorted(
                {
                    (b * self.num_expert_layers) // n_blocks
                    for b in range(1, n_blocks)
                    if 0 < (b * self.num_expert_layers) // n_blocks < self.num_expert_layers
                }
            )
            self._attnres_boundary_to_qidx: dict[int, int] = {
                layer_b: idx for idx, layer_b in enumerate(boundaries)
            }
            # One zero-init query per internal block boundary + 1 final boundary before lm_expert.norm
            self.expert_attnres_queries: nn.ParameterList | None = nn.ParameterList(
                [nn.Parameter(torch.zeros(self.expert_hidden_size)) for _ in range(len(boundaries) + 1)]
            )
        else:
            self._attnres_boundary_to_qidx = {}
            self.expert_attnres_queries = None

        if self.use_visual_attn_res:
            n_taps = min(4, self.num_vlm_layers)
            self._visual_attnres_taps: list[int] = sorted(
                {((m + 1) * self.num_vlm_layers) // n_taps - 1 for m in range(n_taps)}
            )
            multiple_of = self.num_vlm_layers // self.num_expert_layers
            alpha_params = nn.ParameterDict()
            logit_params = nn.ParameterDict()
            exp_idx = 0
            for layer_idx in range(self.num_vlm_layers):
                if multiple_of > 0 and layer_idx > 0 and layer_idx % multiple_of != 0:
                    continue
                if not self._is_self_attn_layer(layer_idx):
                    # Strictly zero-init alpha guarantees exact step-0 identity (k_eff == k_l, v_eff == v_l);
                    # zero-init logits gives uniform tap weights so d(loss)/d(alpha) != 0 on step 1
                    # and d(loss)/d(logits) != 0 on step 2.
                    alpha_params[str(exp_idx)] = nn.Parameter(torch.zeros(1))
                    logit_params[str(exp_idx)] = nn.Parameter(torch.zeros(len(self._visual_attnres_taps)))
                exp_idx += 1
            self.visual_attnres_alpha: nn.ParameterDict | None = alpha_params
            self.visual_attnres_logits: nn.ParameterDict | None = logit_params
        else:
            self._visual_attnres_taps = []
            self.visual_attnres_alpha = None
            self.visual_attnres_logits = None

        if self.vlm_lora_start_layer >= 0:
            self.attach_vlm_lora(
                start_layer=self.vlm_lora_start_layer,
                rank=self.vlm_lora_rank,
                alpha=self.vlm_lora_alpha,
            )

    def attach_vlm_lora(self, start_layer: int, rank: int = 8, alpha: float = 16.0) -> int:
        """Attach lightweight zero-init ``VLMLoRALinear`` adapters on VLM text layers ``[start_layer:]``."""
        layers = self.get_vlm_model().text_model.layers
        attached = 0
        for layer_idx in range(max(0, start_layer), len(layers)):
            attn = layers[layer_idx].self_attn
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(attn, proj_name)
                if isinstance(proj, VLMLoRALinear):
                    continue
                setattr(attn, proj_name, VLMLoRALinear(proj, rank=rank, alpha=alpha))
                attached += 1
        self.vlm_lora_start_layer = int(start_layer)
        self.vlm_lora_rank = int(rank)
        self.vlm_lora_alpha = float(alpha)
        return attached

    @torch.no_grad()
    def merge_and_unload_vlm_lora(self) -> int:
        """Merge all ``VLMLoRALinear`` adapters back into base ``nn.Linear`` weights."""
        layers = self.get_vlm_model().text_model.layers
        merged = 0
        for layer in layers:
            attn = layer.self_attn
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(attn, proj_name)
                if isinstance(proj, VLMLoRALinear):
                    setattr(attn, proj_name, proj.merge_and_unload())
                    merged += 1
        self.vlm_lora_start_layer = -1
        return merged

    def _get_expert_adarms(
        self, adarms_cond: torch.Tensor | None, exp_idx: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if not self.has_adarms or adarms_cond is None or self.expert_adarms_layers is None:
            return None
        proj = self.expert_adarms_layers[exp_idx]
        mod = F.linear(adarms_cond.float(), proj.weight.float(), proj.bias.float())
        s_attn, g_attn, s_mlp, g_mlp = mod.chunk(4, dim=-1)
        return (
            s_attn.unsqueeze(1).to(dtype=dtype),
            g_attn.unsqueeze(1).to(dtype=dtype),
            s_mlp.unsqueeze(1).to(dtype=dtype),
            g_mlp.unsqueeze(1).to(dtype=dtype),
        )

    def _apply_expert_attn_gate(
        self, att_e: torch.Tensor, he_norm: torch.Tensor, exp_idx: int
    ) -> torch.Tensor:
        if not self.use_gated_attention or self.expert_attn_gate_projs is None:
            return att_e
        gate_proj = self.expert_attn_gate_projs[exp_idx]
        gate = 2.0 * torch.sigmoid(gate_proj(he_norm.to(dtype=gate_proj.weight.dtype)))  # [B, S, H_q]
        b, s, _ = att_e.shape
        h_q = gate.shape[-1]
        att_4d = att_e.view(b, s, h_q, -1)
        att_4d = att_4d * gate.to(dtype=att_4d.dtype).unsqueeze(-1)
        return att_4d.reshape(b, s, -1)

    def _mix_value_residual(self, v_cur: torch.Tensor, v_ref: torch.Tensor, exp_idx: int) -> torch.Tensor:
        if not self.use_value_residuals or self.expert_value_res_logits is None:
            return v_cur
        key = str(exp_idx)
        if key not in self.expert_value_res_logits:
            return v_cur
        lam = torch.tanh(self.expert_value_res_logits[key]).view(1, 1, -1, 1).to(dtype=v_cur.dtype)
        return (1.0 - lam) * v_cur + lam * v_ref.to(dtype=v_cur.dtype)

    def _apply_block_attnres(self, blocks: list[torch.Tensor], q_idx: int) -> torch.Tensor:
        assert self.expert_attnres_queries is not None
        v_stack = torch.stack(blocks, dim=0)  # [N_cur, B, S, H]
        v_f = v_stack.float()
        v_norm = v_f * torch.rsqrt(v_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        q = self.expert_attnres_queries[q_idx].float()
        logits = torch.einsum("nbsh,h->nbs", v_norm, q)
        alpha = F.softmax(logits, dim=0).to(dtype=v_stack.dtype)
        n_cur = float(len(blocks))
        return n_cur * (alpha.unsqueeze(-1) * v_stack).sum(dim=0)

    def _blend_visual_attnres_kv(
        self,
        k_l: torch.Tensor,
        v_l: torch.Tensor,
        tap_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        exp_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-layer visual residual blend over strided VLM tap K/V tensors (exact identity at alpha=0)."""
        if (
            not self.use_visual_attn_res
            or self.visual_attnres_alpha is None
            or self.visual_attnres_logits is None
        ):
            return k_l, v_l
        key = str(exp_idx)
        if key not in self.visual_attnres_alpha:
            return k_l, v_l
        alpha = self.visual_attnres_alpha[key].float()  # (1,)
        w = F.softmax(self.visual_attnres_logits[key].float(), dim=0)  # (M,)
        k_stack = torch.stack([tk for tk, _ in tap_kvs], dim=0)  # [M, B, P, H_kv, D]
        v_stack = torch.stack([tv for _, tv in tap_kvs], dim=0)  # [M, B, P, H_kv, D]
        w_view = w.view(-1, 1, 1, 1, 1).to(dtype=k_stack.dtype)
        k_mix = (w_view * k_stack).sum(dim=0).to(dtype=k_l.dtype)
        v_mix = (w_view * v_stack).sum(dim=0).to(dtype=v_l.dtype)
        a_view = alpha.view(1, 1, 1, 1).to(dtype=k_l.dtype)
        k_eff = k_l + a_view * (k_mix - k_l)
        v_eff = v_l + a_view * (v_mix - v_l)
        return k_eff, v_eff

    def get_vlm_model(self):
        return self.vlm.model

    def set_requires_grad(self):
        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()
            for params in self.get_vlm_model().vision_model.parameters():
                params.requires_grad = False
        if self.train_expert_only:
            self.vlm.eval()
            for params in self.vlm.parameters():
                params.requires_grad = False
            if getattr(self, "vlm_lora_start_layer", -1) >= 0:
                for module in self.get_vlm_model().text_model.modules():
                    if isinstance(module, VLMLoRALinear):
                        module.lora_A.requires_grad = True
                        module.lora_B.requires_grad = True
        else:
            # To avoid unused params issue with distributed training
            last_layers = [self.num_vlm_layers - 1]
            if (
                self.num_vlm_layers != self.num_expert_layers
                and self.num_vlm_layers % self.num_expert_layers == 0
            ):
                last_layers.append(self.num_vlm_layers - 2)
            frozen_layers = [
                "lm_head",
                "text_model.norm.weight",
            ]
            for layer in last_layers:
                frozen_layers.append(f"text_model.layers.{layer}.")

            unmatched_patterns = set(frozen_layers)
            for name, params in self.vlm.named_parameters():
                matched_patterns = [k for k in frozen_layers if k in name]
                if matched_patterns:
                    params.requires_grad = False
                    unmatched_patterns.difference_update(matched_patterns)
            if unmatched_patterns:
                raise RuntimeError(
                    "Some frozen layer patterns matched no VLM parameters, so the corresponding layers "
                    "would silently remain trainable (parameter naming may have changed in transformers): "
                    f"{sorted(unmatched_patterns)}"
                )
        # To avoid unused params issue with distributed training
        for name, params in self.lm_expert.named_parameters():
            if "lm_head" in name:
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)

        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()

        if self.train_expert_only:
            self.vlm.eval()

    def embed_image(self, image: torch.Tensor):
        patch_attention_mask = None
        vlm_model = self.get_vlm_model()
        # Avoid building autograd graphs through the frozen 400M SigLIP vision tower.
        if self.freeze_vision_encoder:
            with torch.no_grad():
                image_hidden_states = vlm_model.vision_model(
                    pixel_values=image.to(dtype=vlm_model.vision_model.dtype),
                    patch_attention_mask=patch_attention_mask,
                ).last_hidden_state
                if self.train_expert_only:
                    return vlm_model.connector(image_hidden_states)
            return vlm_model.connector(image_hidden_states)
        image_hidden_states = vlm_model.vision_model(
            pixel_values=image.to(dtype=vlm_model.vision_model.dtype),
            patch_attention_mask=patch_attention_mask,
        ).last_hidden_state
        image_hidden_states = vlm_model.connector(image_hidden_states)
        return image_hidden_states

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.get_vlm_model().text_model.get_input_embeddings()(tokens)

    def forward_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        batch_size,
        head_dim,
        use_cache: bool = True,
        past_key_values: "DynamicCache | None" = None,
        expert_layer_idx: int | None = None,
        expert_s_attn: torch.Tensor | None = None,
        value_res_state: dict[str, torch.Tensor | None] | None = None,
    ) -> "tuple[list[torch.Tensor], DynamicCache | None]":
        query_states = []
        key_states = []
        value_states = []
        expert_he_norm: torch.Tensor | None = None
        for i, hidden_states in enumerate(inputs_embeds):
            layer = model_layers[i][layer_idx]
            if hidden_states is None or layer is None:
                continue
            hidden_states = layer.input_layernorm(hidden_states)
            if i == 1:
                if expert_s_attn is not None:
                    hidden_states = hidden_states * (1.0 + expert_s_attn.to(dtype=hidden_states.dtype))
                expert_he_norm = hidden_states

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            if (
                i == 1
                and self.use_value_residuals
                and value_res_state is not None
                and expert_layer_idx is not None
            ):
                if value_res_state["self"] is None:
                    value_res_state["self"] = value_state
                else:
                    value_state = self._mix_value_residual(
                        value_state, value_res_state["self"], expert_layer_idx
                    )

            query_states.append(query_state)
            key_states.append(key_state)
            value_states.append(value_state)

        # B,L,H,D with L sequence length, H number of heads, D head dim
        # concatenate on the number of embeddings/tokens
        query_states = torch.cat(query_states, dim=1)
        key_states = torch.cat(key_states, dim=1)
        value_states = torch.cat(value_states, dim=1)
        seq_len = query_states.shape[1]
        if seq_len < position_ids.shape[1]:
            _position_ids = position_ids[:, :seq_len]
            _attention_mask = attention_mask[:, :seq_len, :seq_len]
        else:
            _position_ids = position_ids
            _attention_mask = attention_mask

        attention_mask_ = _attention_mask
        position_ids_ = _position_ids

        query_states, key_states = triton_apply_qk_rope(query_states, key_states, position_ids_)

        if use_cache:
            if isinstance(past_key_values, tuple):
                # Static immutable KV cache (video-VAM compiled path): no in-place mutation.
                prefix_k, prefix_v = past_key_values[layer_idx]
                key_states = torch.cat([prefix_k, key_states.transpose(1, 2)], dim=2).transpose(1, 2)
                value_states = torch.cat([prefix_v, value_states.transpose(1, 2)], dim=2).transpose(1, 2)
            else:
                if past_key_values is None:
                    raise ValueError(
                        "`use_cache=True` requires a `past_key_values` cache (forward() creates one on prefill)."
                    )
                # `DynamicCache` stores tensors as [batch, heads, seq, head_dim]; this module works with
                # [batch, seq, heads, head_dim]. During prefix prefill this stores the (post-RoPE) K/V and
                # returns them unchanged; during denoising it appends the suffix K/V and returns
                # [prefix; suffix], exactly like the previous hand-rolled dict cache.
                key_states, value_states = past_key_values.update(
                    key_states.transpose(1, 2), value_states.transpose(1, 2), layer_idx
                )
                key_states = key_states.transpose(1, 2)
                value_states = value_states.transpose(1, 2)

        attention_interface = self.get_attention_interface()

        att_output = attention_interface(
            attention_mask_, batch_size, head_dim, query_states, key_states, value_states
        )
        if self.use_gated_attention and expert_he_norm is not None and expert_layer_idx is not None:
            if len(inputs_embeds) > 1 and inputs_embeds[0] is not None:
                s_len = inputs_embeds[1].shape[1]
                exp_att = self._apply_expert_attn_gate(
                    att_output[:, -s_len:], expert_he_norm, expert_layer_idx
                )
                att_output = torch.cat([att_output[:, :-s_len], exp_att], dim=1)
            else:
                att_output = self._apply_expert_attn_gate(att_output, expert_he_norm, expert_layer_idx)
        return [att_output], past_key_values

    def forward_cross_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        batch_size,
        head_dim,
        use_cache: bool = True,
        past_key_values: "DynamicCache | None" = None,
        expert_layer_idx: int | None = None,
        expert_s_attn: torch.Tensor | None = None,
        value_res_state: dict[str, torch.Tensor | None] | None = None,
    ) -> "tuple[list[torch.Tensor], DynamicCache | None]":
        attention_interface = self.get_attention_interface()

        att_outputs = []
        assert len(inputs_embeds) == 2 or (use_cache and past_key_values is not None), (
            f"Both len(inputs_embeds) == {len(inputs_embeds)} and past_key_values is {past_key_values}"
        )

        if len(inputs_embeds) == 2 and not past_key_values:
            # Prefix attention
            seq_len = inputs_embeds[0].shape[1]
            position_id, expert_position_id = position_ids[:, :seq_len], position_ids[:, seq_len:]
            prefix_attention_mask = attention_mask[:, :seq_len, :seq_len]

            layer = model_layers[0][layer_idx]

            hidden_states = layer.input_layernorm(inputs_embeds[0])

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            # B,L,H,D with L sequence length, H number of heads, D head dim
            query_states, key_states = triton_apply_qk_rope(query_state, key_state, position_id)

            att_output = attention_interface(
                prefix_attention_mask, batch_size, head_dim, query_states, key_states, value_states
            )
            att_outputs.append(att_output)
        else:
            expert_position_id = position_ids

        if use_cache and past_key_values is not None:
            if isinstance(past_key_values, tuple):
                prefix_k, prefix_v = past_key_values[layer_idx]
                key_states = prefix_k.transpose(1, 2)
                value_states = prefix_v.transpose(1, 2)
                if self.use_visual_attn_res and expert_layer_idx is not None:
                    tap_kvs = [
                        (past_key_values[t][0].transpose(1, 2), past_key_values[t][1].transpose(1, 2))
                        for t in self._visual_attnres_taps
                    ]
                    key_states, value_states = self._blend_visual_attnres_kv(
                        key_states, value_states, tap_kvs, expert_layer_idx
                    )
            else:
                key_states = past_key_values.layers[layer_idx].keys.transpose(1, 2)
                value_states = past_key_values.layers[layer_idx].values.transpose(1, 2)
                if self.use_visual_attn_res and expert_layer_idx is not None:
                    prefix_len = key_states.shape[1]
                    tap_kvs = [
                        (
                            past_key_values.layers[t].keys[:, :, :prefix_len, :].transpose(1, 2),
                            past_key_values.layers[t].values[:, :, :prefix_len, :].transpose(1, 2),
                        )
                        for t in self._visual_attnres_taps
                    ]
                    key_states, value_states = self._blend_visual_attnres_kv(
                        key_states, value_states, tap_kvs, expert_layer_idx
                    )

        # Expert
        expert_layer = model_layers[1][layer_idx]
        if expert_layer is not None:
            expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])
            if expert_s_attn is not None:
                expert_hidden_states = expert_hidden_states * (
                    1.0 + expert_s_attn.to(dtype=expert_hidden_states.dtype)
                )
            expert_he_norm = expert_hidden_states

            expert_input_shape = expert_hidden_states.shape[:-1]
            expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)

            expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
            expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)

            # reshape (not view): K/V read back from the cache are transposed, hence non-contiguous
            _key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).reshape(
                *key_states.shape[:2], -1
            )
            expert_key_states = expert_layer.self_attn.k_proj(_key_states).view(
                *_key_states.shape[:-1], -1, expert_layer.self_attn.head_dim
            )  # k_proj should have same dim as kv

            _value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).reshape(
                *value_states.shape[:2], -1
            )
            expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(
                *_value_states.shape[:-1], -1, expert_layer.self_attn.head_dim
            )
            if self.use_value_residuals and value_res_state is not None and expert_layer_idx is not None:
                if value_res_state["cross"] is None:
                    value_res_state["cross"] = expert_value_states
                else:
                    expert_value_states = self._mix_value_residual(
                        expert_value_states, value_res_state["cross"], expert_layer_idx
                    )

            expert_position_id = (
                expert_position_id - torch.min(expert_position_id, dim=1, keepdim=True).values
            )  # start from 0
            expert_attention_mask = attention_mask[
                :, -inputs_embeds[1].shape[1] :, : expert_key_states.shape[1] :
            ]  # take into account kv

            expert_query_states = apply_rope(expert_query_state, expert_position_id)

            att_output = attention_interface(
                expert_attention_mask,
                batch_size,
                head_dim,
                expert_query_states,
                expert_key_states,
                expert_value_states,
            )
            if self.use_gated_attention and expert_layer_idx is not None:
                att_output = self._apply_expert_attn_gate(att_output, expert_he_norm, expert_layer_idx)
            att_outputs.append(att_output)
        else:
            att_outputs.append(None)

        # att_output = att_output.to(dtype=models[i].dtype)
        return att_outputs, past_key_values

    def get_model_layers(self, models: list) -> list:
        vlm_layers = []
        expert_layers = []
        multiple_of = self.num_vlm_layers // self.num_expert_layers
        for i in range(self.num_vlm_layers):
            if multiple_of > 0 and i > 0 and i % multiple_of != 0:
                expert_layer = None
            else:
                expert_layer_index = i // multiple_of if multiple_of > 0 else i
                expert_layer = models[1].layers[expert_layer_index]
            vlm_layers.append(models[0].layers[i])
            expert_layers.append(expert_layer)
        return [vlm_layers, expert_layers]

    def _fused_res_norm(
        self, x: torch.Tensor, res: torch.Tensor, ln: nn.Module, use_triton_norm: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_triton_norm and x.is_cuda and hasattr(ln, "weight") and hasattr(ln, "variance_epsilon"):
            return triton_fused_add_rms_norm(x, res, ln.weight, float(ln.variance_epsilon))
        new_res = x + res
        return ln(new_res), new_res

    def _forward_split_prefix_train(
        self,
        models: list,
        model_layers: list,
        prefix_embs: torch.Tensor,
        suffix_embs: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        batch_size: int,
        head_dim: int,
        static_prefix_len: int,
        unpadded_prefix_causal: bool,
        return_prefix_output: bool,
        adarms_cond: torch.Tensor | None = None,
        static_prefix_requires_grad: bool = False,
    ) -> tuple[list[torch.Tensor | None], None]:
        """Exact training fast path when VLM is frozen (train_expert_only=True, use_cache=False).

        Splits prefix into frozen `img+lang` (`0..P_s-1`, run under `torch.no_grad()` unless
        `vlm_lora_start_layer >= 0` or `static_prefix_requires_grad=True`) and trainable `state`
        (`P_s..P-1`), eliminating ~98.7% of VLM backward compute with 100% mathematical gradient
        parity. Also skips dead final-layer VLM projections/MLP when `return_prefix_output=False`,
        fuses residual-add + RMSNorm across layer boundaries, and uses custom Triton
        FlashAttention-2 + fused Q+K RoPE when `unpadded_prefix_causal=True`.
        """
        num_layers = self.num_vlm_layers
        P = prefix_embs.shape[1]
        P_s = static_prefix_len
        P_r = P - P_s
        S = suffix_embs.shape[1]

        prefix_grad_start: int | None = None
        if static_prefix_requires_grad:
            prefix_grad_start = 0
        elif self.vlm_lora_start_layer >= 0:
            prefix_grad_start = self.vlm_lora_start_layer

        h_static = prefix_embs[:, :P_s] if static_prefix_requires_grad else prefix_embs[:, :P_s].detach()
        h_state = prefix_embs[:, P_s:]
        h_expert = suffix_embs

        pos_static = position_ids[:, :P_s]
        pos_state = position_ids[:, P_s:P]
        pos_expert = position_ids[:, P:]
        exp_pos_zero = pos_expert - torch.min(pos_expert, dim=1, keepdim=True).values

        use_triton_norm = os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
        use_flash = (
            unpadded_prefix_causal
            and prefix_embs.is_cuda
            and os.environ.get("LEROBOT_TRITON_FLASH_ATTN", "1") != "0"
        )

        static_pending: torch.Tensor | None = None
        state_pending: torch.Tensor | None = None
        exp_pending: torch.Tensor | None = None

        v_ref_self: torch.Tensor | None = None
        v_ref_cross: torch.Tensor | None = None
        attnres_blocks: list[torch.Tensor] | None = [h_expert] if self.use_block_attnres else None
        attnres_partial: torch.Tensor | None = None
        exp_idx = 0

        # Phase 1: Run VLM prefix layers (prefix never attends to expert suffix).
        # Collecting per-layer (k_prefix, v_prefix) cleanly supports cross-layer visual AttnRes
        # across all tap depths up to num_layers - 1 with zero numerical or gradient change.
        k_prefix_all: list[torch.Tensor] = []
        v_prefix_all: list[torch.Tensor] = []
        for layer_idx in range(num_layers):
            is_last = layer_idx == num_layers - 1
            skip_vlm_post = is_last and (not return_prefix_output)
            vlm_layer = model_layers[0][layer_idx]

            # 1. img+lang prefix (0..P_s-1): no_grad unless VLM LoRA (layer >= start) or trainable spatial bias
            run_static_with_grad = (prefix_grad_start is not None) and (layer_idx >= prefix_grad_start)
            with torch.set_grad_enabled(run_static_with_grad):
                if static_pending is not None:
                    hs_norm, h_static = self._fused_res_norm(
                        static_pending, h_static, vlm_layer.input_layernorm, use_triton_norm
                    )
                    static_pending = None
                else:
                    hs_norm = vlm_layer.input_layernorm(h_static)
                hs_in = hs_norm.to(dtype=vlm_layer.self_attn.k_proj.weight.dtype)
                s_shape = (*hs_in.shape[:-1], -1, vlm_layer.self_attn.head_dim)
                k_s = vlm_layer.self_attn.k_proj(hs_in).view(s_shape)
                v_s = vlm_layer.self_attn.v_proj(hs_in).view(s_shape)
                if skip_vlm_post:
                    k_s = apply_rope(k_s, pos_static)
                else:
                    q_s = vlm_layer.self_attn.q_proj(hs_in).view(s_shape)
                    q_s, k_s = triton_apply_qk_rope(q_s, k_s, pos_static)
                    if use_flash:
                        att_s = triton_prefix_causal_flash_attn(q_s, k_s, v_s, prefix_len=-1).reshape(
                            batch_size, P_s, -1
                        )
                    else:
                        att_s = self.eager_attention_forward(
                            attention_mask[:, :P_s, :P_s], batch_size, head_dim, q_s, k_s, v_s
                        )
                    if att_s.dtype != vlm_layer.self_attn.o_proj.weight.dtype:
                        att_s = att_s.to(vlm_layer.self_attn.o_proj.weight.dtype)
                    o_s = vlm_layer.self_attn.o_proj(att_s)
                    mlp_in_s, h_static = self._fused_res_norm(
                        o_s, h_static, vlm_layer.post_attention_layernorm, use_triton_norm
                    )
                    static_pending = vlm_layer.mlp(mlp_in_s)

            # 2. Trainable state token(s) (P_s..P-1) with autograd enabled
            if state_pending is not None:
                hr_norm, h_state = self._fused_res_norm(
                    state_pending, h_state, vlm_layer.input_layernorm, use_triton_norm
                )
                state_pending = None
            else:
                hr_norm = vlm_layer.input_layernorm(h_state)
            hr_in = hr_norm.to(dtype=vlm_layer.self_attn.k_proj.weight.dtype)
            r_shape = (*hr_in.shape[:-1], -1, vlm_layer.self_attn.head_dim)
            k_r = vlm_layer.self_attn.k_proj(hr_in).view(r_shape)
            v_r = vlm_layer.self_attn.v_proj(hr_in).view(r_shape)
            if skip_vlm_post:
                k_r = apply_rope(k_r, pos_state)
                k_prefix = torch.cat([k_s, k_r], dim=1)
                v_prefix = torch.cat([v_s, v_r], dim=1)
            else:
                q_r = vlm_layer.self_attn.q_proj(hr_in).view(r_shape)
                q_r, k_r = triton_apply_qk_rope(q_r, k_r, pos_state)
                k_prefix = torch.cat([k_s, k_r], dim=1)
                v_prefix = torch.cat([v_s, v_r], dim=1)
                if use_flash:
                    att_r = triton_prefix_causal_flash_attn(q_r, k_prefix, v_prefix, prefix_len=P_s).reshape(
                        batch_size, P_r, -1
                    )
                else:
                    att_r = self.eager_attention_forward(
                        attention_mask[:, P_s:P, :P], batch_size, head_dim, q_r, k_prefix, v_prefix
                    )
                if att_r.dtype != vlm_layer.self_attn.o_proj.weight.dtype:
                    att_r = att_r.to(vlm_layer.self_attn.o_proj.weight.dtype)
                o_r = vlm_layer.self_attn.o_proj(att_r)
                mlp_in_r, h_state = self._fused_res_norm(
                    o_r, h_state, vlm_layer.post_attention_layernorm, use_triton_norm
                )
                state_pending = vlm_layer.mlp(mlp_in_r)

            k_prefix_all.append(k_prefix)
            v_prefix_all.append(v_prefix)

        tap_kvs: list[tuple[torch.Tensor, torch.Tensor]] = (
            [(k_prefix_all[t], v_prefix_all[t]) for t in self._visual_attnres_taps]
            if self.use_visual_attn_res
            else []
        )

        # Phase 2: Action Expert (suffix tokens P..P+S-1)
        for layer_idx in range(num_layers):
            is_self_attn = self._is_self_attn_layer(layer_idx)
            expert_layer = model_layers[1][layer_idx]
            if expert_layer is not None:
                k_prefix = k_prefix_all[layer_idx]
                v_prefix = v_prefix_all[layer_idx]
                if (
                    self.use_block_attnres
                    and attnres_blocks is not None
                    and exp_idx in self._attnres_boundary_to_qidx
                ):
                    if exp_pending is not None:
                        attnres_partial = (
                            exp_pending if attnres_partial is None else (attnres_partial + exp_pending)
                        )
                        exp_pending = None
                    if attnres_partial is not None:
                        attnres_blocks.append(attnres_partial)
                        attnres_partial = None
                    h_expert = self._apply_block_attnres(
                        attnres_blocks, self._attnres_boundary_to_qidx[exp_idx]
                    )
                    he_norm = expert_layer.input_layernorm(h_expert)
                elif exp_pending is not None:
                    if self.use_block_attnres:
                        attnres_partial = (
                            exp_pending if attnres_partial is None else (attnres_partial + exp_pending)
                        )
                    he_norm, h_expert = self._fused_res_norm(
                        exp_pending, h_expert, expert_layer.input_layernorm, use_triton_norm
                    )
                    exp_pending = None
                else:
                    he_norm = expert_layer.input_layernorm(h_expert)

                adarms_mods = self._get_expert_adarms(adarms_cond, exp_idx, he_norm.dtype)
                if adarms_mods is not None:
                    s_attn, g_attn, s_mlp, g_mlp = adarms_mods
                    he_norm = he_norm * (1.0 + s_attn)
                else:
                    g_attn = s_mlp = g_mlp = None

                he_in = he_norm.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
                e_shape = (*he_in.shape[:-1], -1, expert_layer.self_attn.head_dim)
                q_e = expert_layer.self_attn.q_proj(he_in).view(e_shape)
                if is_self_attn:
                    k_e = expert_layer.self_attn.k_proj(he_in).view(e_shape)
                    v_e = expert_layer.self_attn.v_proj(he_in).view(e_shape)
                    if self.use_value_residuals:
                        if v_ref_self is None:
                            v_ref_self = v_e
                        else:
                            v_e = self._mix_value_residual(v_e, v_ref_self, exp_idx)
                    q_e, k_e = triton_apply_qk_rope(q_e, k_e, pos_expert)
                    k_all = torch.cat([k_prefix, k_e], dim=1)
                    v_all = torch.cat([v_prefix, v_e], dim=1)
                    if use_flash:
                        att_e = triton_prefix_causal_flash_attn(q_e, k_all, v_all, prefix_len=P).reshape(
                            batch_size, S, -1
                        )
                    else:
                        att_e = self.eager_attention_forward(
                            attention_mask[:, P:, :], batch_size, head_dim, q_e, k_all, v_all
                        )
                else:
                    if self.use_visual_attn_res:
                        k_prefix, v_prefix = self._blend_visual_attnres_kv(
                            k_prefix, v_prefix, tap_kvs, exp_idx
                        )
                    _ks = k_prefix.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).reshape(
                        batch_size, P, -1
                    )
                    k_e = expert_layer.self_attn.k_proj(_ks).view(
                        batch_size, P, -1, expert_layer.self_attn.head_dim
                    )
                    _vs = v_prefix.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).reshape(
                        batch_size, P, -1
                    )
                    v_e = expert_layer.self_attn.v_proj(_vs).view(
                        batch_size, P, -1, expert_layer.self_attn.head_dim
                    )
                    if self.use_value_residuals:
                        if v_ref_cross is None:
                            v_ref_cross = v_e
                        else:
                            v_e = self._mix_value_residual(v_e, v_ref_cross, exp_idx)
                    q_e = apply_rope(q_e, exp_pos_zero)
                    if use_flash:
                        att_e = triton_prefix_causal_flash_attn(q_e, k_e, v_e, prefix_len=-1).reshape(
                            batch_size, S, -1
                        )
                    else:
                        att_e = self.eager_attention_forward(
                            attention_mask[:, P:, :P], batch_size, head_dim, q_e, k_e, v_e
                        )

                if self.use_gated_attention:
                    att_e = self._apply_expert_attn_gate(att_e, he_norm, exp_idx)
                if att_e.dtype != expert_layer.self_attn.o_proj.weight.dtype:
                    att_e = att_e.to(expert_layer.self_attn.o_proj.weight.dtype)
                o_e = expert_layer.self_attn.o_proj(att_e)
                if g_attn is not None:
                    o_e = o_e * (1.0 + g_attn.to(dtype=o_e.dtype))
                if self.use_block_attnres:
                    attnres_partial = o_e if attnres_partial is None else (attnres_partial + o_e)
                mlp_in_e, h_expert = self._fused_res_norm(
                    o_e, h_expert, expert_layer.post_attention_layernorm, use_triton_norm
                )
                if s_mlp is not None:
                    mlp_in_e = mlp_in_e * (1.0 + s_mlp.to(dtype=mlp_in_e.dtype))
                exp_mlp_out = expert_layer.mlp(mlp_in_e)
                if g_mlp is not None:
                    exp_mlp_out = exp_mlp_out * (1.0 + g_mlp.to(dtype=exp_mlp_out.dtype))
                exp_pending = exp_mlp_out
                exp_idx += 1

        # Final norm
        if self.use_block_attnres and attnres_blocks is not None and self.expert_attnres_queries is not None:
            if exp_pending is not None:
                attnres_partial = exp_pending if attnres_partial is None else (attnres_partial + exp_pending)
                exp_pending = None
            if attnres_partial is not None:
                attnres_blocks.append(attnres_partial)
            h_expert = self._apply_block_attnres(attnres_blocks, len(self.expert_attnres_queries) - 1)
            suffix_out = models[1].norm(h_expert)
        elif exp_pending is not None:
            suffix_out, _ = self._fused_res_norm(exp_pending, h_expert, models[1].norm, use_triton_norm)
        else:
            suffix_out = models[1].norm(h_expert)

        if return_prefix_output:
            with torch.set_grad_enabled(prefix_grad_start is not None):
                if static_pending is not None:
                    static_out, _ = self._fused_res_norm(
                        static_pending, h_static, models[0].norm, use_triton_norm
                    )
                else:
                    static_out = models[0].norm(h_static)
            if state_pending is not None:
                state_out, _ = self._fused_res_norm(state_pending, h_state, models[0].norm, use_triton_norm)
            else:
                state_out = models[0].norm(h_state)
            prefix_out: torch.Tensor | None = torch.cat([static_out, state_out], dim=1)
        else:
            prefix_out = None

        return [prefix_out, suffix_out], None

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: "DynamicCache | None" = None,
        inputs_embeds: list[torch.Tensor | None] | None = None,
        use_cache: bool | None = None,
        static_prefix_len: int | None = None,
        unpadded_prefix_causal: bool = False,
        return_prefix_output: bool = True,
        adarms_cond: torch.Tensor | None = None,
        static_prefix_requires_grad: bool = False,
    ):
        if inputs_embeds is None:
            raise ValueError(
                "`inputs_embeds` is required: pass the [prefix, suffix] embeddings (either may be None)."
            )
        # `None` means "no cache", like `False`.
        use_cache = bool(use_cache)
        models = [self.get_vlm_model().text_model, self.lm_expert]
        model_layers = self.get_model_layers(models)
        for hidden_states in inputs_embeds:
            # TODO this is very inefficient
            # dtype is always the same, batch size too (if > 1 len)
            # device could be trickier in multi gpu edge cases but that's it
            if hidden_states is None:
                continue
            batch_size = hidden_states.shape[0]

        head_dim = self.vlm.config.text_config.head_dim

        # Fast split-prefix path when VLM is frozen during training (100% mathematically identical grads)
        if (
            self.train_expert_only
            and not use_cache
            and past_key_values is None
            and len(inputs_embeds) == 2
            and inputs_embeds[0] is not None
            and inputs_embeds[1] is not None
            and static_prefix_len is not None
            and 0 < static_prefix_len < inputs_embeds[0].shape[1]
            and os.environ.get("LEROBOT_FAST_SPLIT_PREFIX", "1") != "0"
        ):
            return self._forward_split_prefix_train(
                models=models,
                model_layers=model_layers,
                prefix_embs=inputs_embeds[0],
                suffix_embs=inputs_embeds[1],
                position_ids=position_ids,
                attention_mask=attention_mask,
                batch_size=batch_size,
                head_dim=head_dim,
                static_prefix_len=static_prefix_len,
                unpadded_prefix_causal=unpadded_prefix_causal,
                return_prefix_output=return_prefix_output,
                adarms_cond=adarms_cond,
                static_prefix_requires_grad=static_prefix_requires_grad,
            )

        # When cross-layer Visual AttnRes is active on generic uncached joint [prefix, suffix] forward,
        # run the VLM prefix pass first so all strided VLM tap K/V layers are available to every
        # cross-attention expert layer (prefix never attends to suffix).
        if (
            self.use_visual_attn_res
            and not use_cache
            and past_key_values is None
            and len(inputs_embeds) == 2
            and inputs_embeds[0] is not None
            and inputs_embeds[1] is not None
        ):
            p_len = inputs_embeds[0].shape[1]
            prefix_mask = None if attention_mask is None else attention_mask[:, :p_len, :p_len]
            prefix_pos = position_ids[:, :p_len]
            vlm_hidden = inputs_embeds[0]
            prefix_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
            attention_interface = self.get_attention_interface()
            use_triton_norm = os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
            for layer_idx in range(self.num_vlm_layers):
                vlm_layer = model_layers[0][layer_idx]
                h_norm = vlm_layer.input_layernorm(vlm_hidden)
                h_in = h_norm.to(dtype=vlm_layer.self_attn.q_proj.weight.dtype)
                h_shape = (*h_in.shape[:-1], -1, vlm_layer.self_attn.head_dim)
                q_s = vlm_layer.self_attn.q_proj(h_in).view(h_shape)
                k_s = vlm_layer.self_attn.k_proj(h_in).view(h_shape)
                v_s = vlm_layer.self_attn.v_proj(h_in).view(h_shape)
                q_s, k_s = triton_apply_qk_rope(q_s, k_s, prefix_pos)
                prefix_kv_list.append((k_s.transpose(1, 2), v_s.transpose(1, 2)))
                if layer_idx == self.num_vlm_layers - 1 and not return_prefix_output:
                    continue
                att_out = attention_interface(prefix_mask, batch_size, head_dim, q_s, k_s, v_s)
                if att_out.dtype != vlm_layer.self_attn.o_proj.weight.dtype:
                    att_out = att_out.to(vlm_layer.self_attn.o_proj.weight.dtype)
                o_s = vlm_layer.self_attn.o_proj(att_out)
                mlp_in, after_res = self._fused_res_norm(
                    o_s, vlm_hidden, vlm_layer.post_attention_layernorm, use_triton_norm
                )
                if mlp_in.dtype != vlm_layer.mlp.gate_proj.weight.dtype:
                    mlp_in = mlp_in.to(vlm_layer.mlp.gate_proj.weight.dtype)
                vlm_hidden = vlm_layer.mlp(mlp_in) + after_res
            prefix_out = models[0].norm(vlm_hidden) if return_prefix_output else None
            prefix_kv = tuple(prefix_kv_list)
            suffix_mask = None if attention_mask is None else attention_mask[:, p_len:, :]
            suffix_pos = position_ids[:, p_len:]
            (_, suffix_out), _ = self.forward(
                attention_mask=suffix_mask,
                position_ids=suffix_pos,
                past_key_values=prefix_kv,
                inputs_embeds=[None, inputs_embeds[1]],
                use_cache=True,
                adarms_cond=adarms_cond,
            )
            return [prefix_out, suffix_out], None

        # Prefix prefill: no cache was passed, so create one and fill it (every layer runs
        # self-attention over the prefix). When a filled cache is passed (denoising), layers
        # read from it instead.
        fill_kv_cache = use_cache and past_key_values is None
        if fill_kv_cache:
            past_key_values = DynamicCache()

        has_expert_input = len(inputs_embeds) > 1 and inputs_embeds[1] is not None
        value_res_state: dict[str, torch.Tensor | None] | None = (
            {"self": None, "cross": None} if (self.use_value_residuals and has_expert_input) else None
        )
        attnres_blocks: list[torch.Tensor] | None = (
            [inputs_embeds[1]] if (self.use_block_attnres and has_expert_input) else None
        )
        attnres_partial: torch.Tensor | None = None
        exp_idx = 0

        # RMSNorm
        num_layers = self.num_vlm_layers
        for layer_idx in range(num_layers):
            expert_layer = model_layers[1][layer_idx]
            cur_exp_idx: int | None = None
            adarms_mods: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if expert_layer is not None and len(inputs_embeds) > 1 and inputs_embeds[1] is not None:
                cur_exp_idx = exp_idx
                if (
                    self.use_block_attnres
                    and attnres_blocks is not None
                    and cur_exp_idx in self._attnres_boundary_to_qidx
                ):
                    if attnres_partial is not None:
                        attnres_blocks.append(attnres_partial)
                        attnres_partial = None
                    inputs_embeds = [
                        inputs_embeds[0],
                        self._apply_block_attnres(
                            attnres_blocks, self._attnres_boundary_to_qidx[cur_exp_idx]
                        ),
                    ]
                adarms_mods = self._get_expert_adarms(adarms_cond, cur_exp_idx, inputs_embeds[1].dtype)
                exp_idx += 1

            s_attn = adarms_mods[0] if adarms_mods is not None else None
            g_attn = adarms_mods[1] if adarms_mods is not None else None
            s_mlp = adarms_mods[2] if adarms_mods is not None else None
            g_mlp = adarms_mods[3] if adarms_mods is not None else None

            if fill_kv_cache or self._is_self_attn_layer(layer_idx):
                att_outputs, past_key_values = self.forward_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    past_key_values=past_key_values,
                    expert_layer_idx=cur_exp_idx,
                    expert_s_attn=s_attn,
                    value_res_state=value_res_state,
                )
            else:
                att_outputs, past_key_values = self.forward_cross_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    past_key_values=past_key_values,
                    expert_layer_idx=cur_exp_idx,
                    expert_s_attn=s_attn,
                    value_res_state=value_res_state,
                )
            outputs_embeds = []
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):
                layer = model_layers[i][layer_idx]
                att_output = (
                    att_outputs[i] if i < len(att_outputs) else att_outputs[0]
                )  # in case of self_attn
                if hidden_states is not None:
                    if layer is None:
                        outputs_embeds.append(hidden_states)
                        continue
                    end = start + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    att_out = att_output[:, start:end]
                    out_emb = layer.self_attn.o_proj(att_out)
                    if i == 1 and g_attn is not None:
                        out_emb = out_emb * (1.0 + g_attn.to(dtype=out_emb.dtype))
                    if i == 1 and self.use_block_attnres:
                        attnres_partial = out_emb if attnres_partial is None else (attnres_partial + out_emb)

                    post_ln = layer.post_attention_layernorm
                    if (
                        out_emb.is_cuda
                        and hasattr(post_ln, "weight")
                        and hasattr(post_ln, "variance_epsilon")
                        and os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
                    ):
                        out_emb, after_first_residual = triton_fused_add_rms_norm(
                            out_emb, hidden_states, post_ln.weight, float(post_ln.variance_epsilon)
                        )
                    else:
                        out_emb = out_emb + hidden_states
                        after_first_residual = out_emb
                        out_emb = post_ln(out_emb)
                    if i == 1 and s_mlp is not None:
                        out_emb = out_emb * (1.0 + s_mlp.to(dtype=out_emb.dtype))
                    if out_emb.dtype != layer.mlp.gate_proj.weight.dtype:
                        out_emb = out_emb.to(layer.mlp.gate_proj.weight.dtype)
                    out_emb = layer.mlp(out_emb)
                    if i == 1 and g_mlp is not None:
                        out_emb = out_emb * (1.0 + g_mlp.to(dtype=out_emb.dtype))
                    if i == 1 and self.use_block_attnres:
                        attnres_partial = out_emb if attnres_partial is None else (attnres_partial + out_emb)

                    out_emb = out_emb + after_first_residual

                    outputs_embeds.append(out_emb)

                    start = end if len(att_outputs) == 1 else 0
                else:
                    outputs_embeds.append(None)

            inputs_embeds = outputs_embeds

        if (
            self.use_block_attnres
            and attnres_blocks is not None
            and self.expert_attnres_queries is not None
            and len(inputs_embeds) > 1
            and inputs_embeds[1] is not None
        ):
            if attnres_partial is not None:
                attnres_blocks.append(attnres_partial)
            inputs_embeds = [
                inputs_embeds[0],
                self._apply_block_attnres(attnres_blocks, len(self.expert_attnres_queries) - 1),
            ]

        # final norm
        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            if hidden_states is not None:
                out_emb = models[i].norm(hidden_states)
                outputs_embeds.append(out_emb)
            else:
                outputs_embeds.append(None)
        return outputs_embeds, past_key_values

    def fast_prefill_prefix(
        self,
        prefix_embs: torch.Tensor,
        position_ids: torch.Tensor,
        static_prefix_len: int,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """Exact fast prefix prefill for inference (all-valid prefix, `[img+lang; state]`).

        Skips dead final-layer VLM attention/MLP/norm, pre-projects cross-attention K/V once
        for all denoising steps, stores K/V in native `[B, P, H_kv, D]` layout, and uses fused
        Triton FlashAttention-2 + QK-RoPE + cross-layer Add+RMSNorm.
        """
        models = [self.get_vlm_model().text_model, self.lm_expert]
        model_layers = self.get_model_layers(models)
        num_layers = self.num_vlm_layers
        batch_size = prefix_embs.shape[0]
        head_dim = self.vlm.config.text_config.head_dim
        P_s = static_prefix_len
        P = prefix_embs.shape[1]
        P_r = P - P_s

        h_static = prefix_embs[:, :P_s]
        h_state = prefix_embs[:, P_s:]
        pos_static = position_ids[:, :P_s]
        pos_state = position_ids[:, P_s:P]

        use_triton_norm = os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
        use_flash = prefix_embs.is_cuda and os.environ.get("LEROBOT_TRITON_FLASH_ATTN", "1") != "0"

        state_causal_mask: torch.Tensor | None = None
        if (not use_flash) and P_r > 1:
            m = torch.ones((1, P_r, P), dtype=torch.bool, device=prefix_embs.device)
            m[:, :, P_s:] = torch.tril(torch.ones((P_r, P_r), dtype=torch.bool, device=prefix_embs.device))
            state_causal_mask = m.expand(batch_size, -1, -1)

        pending_static_mlp: torch.Tensor | None = None
        pending_state_mlp: torch.Tensor | None = None
        cached_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        raw_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        v_ref_cross: torch.Tensor | None = None
        exp_idx = 0

        for layer_idx in range(num_layers):
            vlm_layer = model_layers[0][layer_idx]
            exp_layer = model_layers[1][layer_idx]
            is_last = layer_idx == num_layers - 1
            is_cross = not self._is_self_attn_layer(layer_idx)

            # Cross-layer fused residual add + input_layernorm
            if pending_static_mlp is not None:
                norm_static, h_static = self._fused_res_norm(
                    pending_static_mlp, h_static, vlm_layer.input_layernorm, use_triton_norm
                )
                norm_state, h_state = self._fused_res_norm(
                    pending_state_mlp, h_state, vlm_layer.input_layernorm, use_triton_norm
                )
                pending_static_mlp = None
                pending_state_mlp = None
            else:
                norm_static = vlm_layer.input_layernorm(h_static)
                norm_state = vlm_layer.input_layernorm(h_state)

            vlm_w_dtype = vlm_layer.self_attn.k_proj.weight.dtype
            if norm_static.dtype != vlm_w_dtype:
                norm_static = norm_static.to(vlm_w_dtype)
                norm_state = norm_state.to(vlm_w_dtype)

            k_static = vlm_layer.self_attn.k_proj(norm_static).view(batch_size, P_s, -1, head_dim)
            v_static = vlm_layer.self_attn.v_proj(norm_static).view(batch_size, P_s, -1, head_dim)
            k_state = vlm_layer.self_attn.k_proj(norm_state).view(batch_size, P_r, -1, head_dim)
            v_state = vlm_layer.self_attn.v_proj(norm_state).view(batch_size, P_r, -1, head_dim)

            if is_last:
                # Only post-RoPE K and V are needed for the final layer cache; skip dead Q/attn/O/MLP/norm.
                k_static = apply_rope(k_static, pos_static)
                k_state = apply_rope(k_state, pos_state)
            else:
                q_static = vlm_layer.self_attn.q_proj(norm_static).view(batch_size, P_s, -1, head_dim)
                q_state = vlm_layer.self_attn.q_proj(norm_state).view(batch_size, P_r, -1, head_dim)
                q_static, k_static = triton_apply_qk_rope(q_static, k_static, pos_static)
                q_state, k_state = triton_apply_qk_rope(q_state, k_state, pos_state)

            k_prefix = torch.cat([k_static, k_state], dim=1)
            v_prefix = torch.cat([v_static, v_state], dim=1)

            if self.use_visual_attn_res:
                raw_kv.append((k_prefix, v_prefix))
            elif is_cross and exp_layer is not None:
                k_in = k_prefix.to(dtype=exp_layer.self_attn.k_proj.weight.dtype).reshape(batch_size, P, -1)
                v_in = v_prefix.to(dtype=exp_layer.self_attn.v_proj.weight.dtype).reshape(batch_size, P, -1)
                exp_k = exp_layer.self_attn.k_proj(k_in).view(batch_size, P, -1, exp_layer.self_attn.head_dim)
                exp_v = exp_layer.self_attn.v_proj(v_in).view(batch_size, P, -1, exp_layer.self_attn.head_dim)
                if self.use_value_residuals:
                    if v_ref_cross is None:
                        v_ref_cross = exp_v
                    else:
                        exp_v = self._mix_value_residual(exp_v, v_ref_cross, exp_idx)
                cached_kv.append((exp_k, exp_v))
            else:
                cached_kv.append((k_prefix, v_prefix))

            if (not self.use_visual_attn_res) and exp_layer is not None:
                exp_idx += 1

            if is_last:
                break

            if use_flash:
                att_static = triton_prefix_causal_flash_attn(
                    q_static, k_static, v_static, prefix_len=-1
                ).reshape(batch_size, P_s, -1)
                att_state = triton_prefix_causal_flash_attn(
                    q_state, k_prefix, v_prefix, prefix_len=(P_s if P_r > 1 else -1)
                ).reshape(batch_size, P_r, -1)
            else:
                att_static = self.eager_attention_forward(
                    None, batch_size, head_dim, q_static, k_static, v_static
                )
                att_state = self.eager_attention_forward(
                    state_causal_mask, batch_size, head_dim, q_state, k_prefix, v_prefix
                )

            o_dtype = vlm_layer.self_attn.o_proj.weight.dtype
            if att_static.dtype != o_dtype:
                att_static = att_static.to(o_dtype)
                att_state = att_state.to(o_dtype)
            out_static = vlm_layer.self_attn.o_proj(att_static)
            out_state = vlm_layer.self_attn.o_proj(att_state)

            mlp_in_static, h_static = self._fused_res_norm(
                out_static, h_static, vlm_layer.post_attention_layernorm, use_triton_norm
            )
            mlp_in_state, h_state = self._fused_res_norm(
                out_state, h_state, vlm_layer.post_attention_layernorm, use_triton_norm
            )
            mlp_dtype = vlm_layer.mlp.gate_proj.weight.dtype
            if mlp_in_static.dtype != mlp_dtype:
                mlp_in_static = mlp_in_static.to(mlp_dtype)
                mlp_in_state = mlp_in_state.to(mlp_dtype)
            pending_static_mlp = vlm_layer.mlp(mlp_in_static)
            pending_state_mlp = vlm_layer.mlp(mlp_in_state)

        if self.use_visual_attn_res:
            tap_kvs = [raw_kv[t] for t in self._visual_attnres_taps]
            exp_idx = 0
            for layer_idx in range(num_layers):
                exp_layer = model_layers[1][layer_idx]
                is_cross = not self._is_self_attn_layer(layer_idx)
                k_prefix, v_prefix = raw_kv[layer_idx]
                if is_cross and exp_layer is not None:
                    k_eff, v_eff = self._blend_visual_attnres_kv(k_prefix, v_prefix, tap_kvs, exp_idx)
                    k_in = k_eff.to(dtype=exp_layer.self_attn.k_proj.weight.dtype).reshape(batch_size, P, -1)
                    v_in = v_eff.to(dtype=exp_layer.self_attn.v_proj.weight.dtype).reshape(batch_size, P, -1)
                    exp_k = exp_layer.self_attn.k_proj(k_in).view(
                        batch_size, P, -1, exp_layer.self_attn.head_dim
                    )
                    exp_v = exp_layer.self_attn.v_proj(v_in).view(
                        batch_size, P, -1, exp_layer.self_attn.head_dim
                    )
                    if self.use_value_residuals:
                        if v_ref_cross is None:
                            v_ref_cross = exp_v
                        else:
                            exp_v = self._mix_value_residual(exp_v, v_ref_cross, exp_idx)
                    cached_kv.append((exp_k, exp_v))
                else:
                    cached_kv.append((k_prefix, v_prefix))
                if exp_layer is not None:
                    exp_idx += 1

        return tuple(cached_kv)

    def fast_denoise_step(
        self,
        suffix_embs: torch.Tensor,
        cached_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...],
        self_position_ids: torch.Tensor,
        cross_position_ids: torch.Tensor,
        adarms_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact fast denoising forward pass using pre-projected KV cache and fused Triton kernels."""
        models = [self.get_vlm_model().text_model, self.lm_expert]
        model_layers = self.get_model_layers(models)
        num_layers = self.num_vlm_layers
        batch_size = suffix_embs.shape[0]
        S = suffix_embs.shape[1]
        head_dim = self.vlm.config.text_config.head_dim

        use_triton_norm = os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0"
        use_flash = suffix_embs.is_cuda and os.environ.get("LEROBOT_TRITON_FLASH_ATTN", "1") != "0"

        h_exp = suffix_embs
        pending_mlp: torch.Tensor | None = None
        v_ref_self: torch.Tensor | None = None
        attnres_blocks: list[torch.Tensor] | None = [h_exp] if self.use_block_attnres else None
        attnres_partial: torch.Tensor | None = None
        exp_idx = 0

        for layer_idx in range(num_layers):
            exp_layer = model_layers[1][layer_idx]
            if exp_layer is None:
                continue
            prefix_k, prefix_v = cached_kv[layer_idx]
            P = prefix_k.shape[1]
            is_self = self._is_self_attn_layer(layer_idx)

            if (
                self.use_block_attnres
                and attnres_blocks is not None
                and exp_idx in self._attnres_boundary_to_qidx
            ):
                if pending_mlp is not None:
                    attnres_partial = (
                        pending_mlp if attnres_partial is None else (attnres_partial + pending_mlp)
                    )
                    pending_mlp = None
                if attnres_partial is not None:
                    attnres_blocks.append(attnres_partial)
                    attnres_partial = None
                h_exp = self._apply_block_attnres(attnres_blocks, self._attnres_boundary_to_qidx[exp_idx])
                norm_exp = exp_layer.input_layernorm(h_exp)
            elif pending_mlp is not None:
                if self.use_block_attnres:
                    attnres_partial = (
                        pending_mlp if attnres_partial is None else (attnres_partial + pending_mlp)
                    )
                norm_exp, h_exp = self._fused_res_norm(
                    pending_mlp, h_exp, exp_layer.input_layernorm, use_triton_norm
                )
                pending_mlp = None
            else:
                norm_exp = exp_layer.input_layernorm(h_exp)

            adarms_mods = self._get_expert_adarms(adarms_cond, exp_idx, norm_exp.dtype)
            if adarms_mods is not None:
                s_attn, g_attn, s_mlp, g_mlp = adarms_mods
                norm_exp = norm_exp * (1.0 + s_attn)
            else:
                g_attn = s_mlp = g_mlp = None

            he_norm_for_gate = norm_exp
            q_dtype = exp_layer.self_attn.q_proj.weight.dtype
            if norm_exp.dtype != q_dtype:
                norm_exp = norm_exp.to(q_dtype)

            exp_hd = exp_layer.self_attn.head_dim
            q_exp = exp_layer.self_attn.q_proj(norm_exp).view(batch_size, S, -1, exp_hd)

            if is_self:
                k_exp = exp_layer.self_attn.k_proj(norm_exp).view(batch_size, S, -1, exp_hd)
                v_exp = exp_layer.self_attn.v_proj(norm_exp).view(batch_size, S, -1, exp_hd)
                if self.use_value_residuals:
                    if v_ref_self is None:
                        v_ref_self = v_exp
                    else:
                        v_exp = self._mix_value_residual(v_exp, v_ref_self, exp_idx)
                q_exp, k_exp = triton_apply_qk_rope(q_exp, k_exp, self_position_ids)
                k_full = torch.cat([prefix_k.to(k_exp.dtype), k_exp], dim=1)
                v_full = torch.cat([prefix_v.to(v_exp.dtype), v_exp], dim=1)
                if use_flash:
                    att_exp = triton_prefix_causal_flash_attn(q_exp, k_full, v_full, prefix_len=P).reshape(
                        batch_size, S, -1
                    )
                else:
                    causal = torch.ones((1, S, P + S), dtype=torch.bool, device=h_exp.device)
                    causal[:, :, P:] = torch.tril(torch.ones((S, S), dtype=torch.bool, device=h_exp.device))
                    att_exp = self.eager_attention_forward(
                        causal.expand(batch_size, -1, -1), batch_size, head_dim, q_exp, k_full, v_full
                    )
            else:
                q_exp = apply_rope(q_exp, cross_position_ids)
                if use_flash:
                    att_exp = triton_prefix_causal_flash_attn(
                        q_exp, prefix_k, prefix_v, prefix_len=-1
                    ).reshape(batch_size, S, -1)
                else:
                    att_exp = self.eager_attention_forward(
                        None, batch_size, head_dim, q_exp, prefix_k, prefix_v
                    )

            if self.use_gated_attention:
                att_exp = self._apply_expert_attn_gate(att_exp, he_norm_for_gate, exp_idx)

            o_dtype = exp_layer.self_attn.o_proj.weight.dtype
            if att_exp.dtype != o_dtype:
                att_exp = att_exp.to(o_dtype)
            out_exp = exp_layer.self_attn.o_proj(att_exp)
            if g_attn is not None:
                out_exp = out_exp * (1.0 + g_attn.to(dtype=out_exp.dtype))
            if self.use_block_attnres:
                attnres_partial = out_exp if attnres_partial is None else (attnres_partial + out_exp)

            mlp_in, h_exp = self._fused_res_norm(
                out_exp, h_exp, exp_layer.post_attention_layernorm, use_triton_norm
            )
            if s_mlp is not None:
                mlp_in = mlp_in * (1.0 + s_mlp.to(dtype=mlp_in.dtype))
            mlp_dtype = exp_layer.mlp.gate_proj.weight.dtype
            if mlp_in.dtype != mlp_dtype:
                mlp_in = mlp_in.to(mlp_dtype)
            mlp_out = exp_layer.mlp(mlp_in)
            if g_mlp is not None:
                mlp_out = mlp_out * (1.0 + g_mlp.to(dtype=mlp_out.dtype))
            pending_mlp = mlp_out
            exp_idx += 1

        if self.use_block_attnres and attnres_blocks is not None and self.expert_attnres_queries is not None:
            if pending_mlp is not None:
                attnres_partial = pending_mlp if attnres_partial is None else (attnres_partial + pending_mlp)
                pending_mlp = None
            if attnres_partial is not None:
                attnres_blocks.append(attnres_partial)
            h_exp = self._apply_block_attnres(attnres_blocks, len(self.expert_attnres_queries) - 1)
            h_exp = models[1].norm(h_exp)
        elif pending_mlp is not None:
            h_exp, _ = self._fused_res_norm(pending_mlp, h_exp, models[1].norm, use_triton_norm)
        else:
            h_exp = models[1].norm(h_exp)
        return h_exp

    def get_attention_interface(self):
        attention_interface = self.eager_attention_forward
        return attention_interface

    def eager_attention_forward(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        num_att_heads = self.num_attention_heads
        num_key_value_heads = self.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        # Fast Flash/Memory-Efficient SDPA path on CUDA (avoids materializing FP32 [B, H, L, L] scores).
        if query_states.is_cuda and os.environ.get("LEROBOT_FAST_SDPA", "1") != "0":
            q = query_states.transpose(1, 2)
            k = key_states.transpose(1, 2)
            v = value_states.transpose(1, 2)
            attn_dtype = v.dtype
            if q.dtype != attn_dtype:
                q = q.to(attn_dtype)
            if k.dtype != attn_dtype:
                k = k.to(attn_dtype)
            sdpa_mask = None
            if attention_mask is not None:
                m = attention_mask[:, None, :, :]
                # Guard padded query rows that are all-False (SDPA bool mask yields NaN on all-False rows).
                has_any = m.any(dim=-1, keepdim=True)
                sdpa_mask = m | ~has_any
            att_output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                enable_gqa=(num_key_value_groups > 1),
            )
            return att_output.transpose(1, 2).reshape(
                batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim
            )

        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        # Attention here is upcasted to float32 to match the original eager implementation.
        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5

        att_weights = att_weights.to(dtype=torch.float32)
        big_neg = torch.finfo(att_weights.dtype).min  # -2.3819763e38  # See gemma/modules.py
        if attention_mask is not None:
            masked_att_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)
        else:
            masked_att_weights = att_weights
        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        probs = probs.to(dtype=value_states.dtype)

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output
