#!/usr/bin/env python
"""Fast CPU unit tests for SmolVLA warm-startable upgrades and network-health diagnostics.

Runs in <10s on CPU with zero Hugging Face Hub downloads using a tiny synthetic VLM+Expert
that executes 100% of the real `VLAFlowMatching` and `SmolVLMWithExpertModel` forward,
split-prefix training, cached denoising, and `fast_prefill_prefix`/`fast_denoise_step` paths.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel, VLMLoRALinear

# ---------------------------------------------------------------------------
# Load diagnostic module directly by path (scripts/ is not a package)
# ---------------------------------------------------------------------------


def _load_diag_module():
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "video_vam" / "diagnose_smolvla_health.py"
    spec = importlib.util.spec_from_file_location("diagnose_smolvla_health", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_smolvla_health"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_fast_trainer_module():
    script_path = Path(__file__).resolve().parents[3] / "scripts" / "video_vam" / "train_smolvla_fast.py"
    spec = importlib.util.spec_from_file_location("train_smolvla_fast", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_smolvla_fast"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Tiny synthetic VLM + Expert matching SmolVLM2 / SmolVLA module interfaces
# ---------------------------------------------------------------------------


class _TinyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (out * self.weight.float()).to(dtype=x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyAttention(nn.Module):
    def __init__(self, hidden_size: int, kv_in_dim: int, num_q_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(kv_in_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(kv_in_dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)


class _TinyLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        kv_in_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(hidden_size)
        self.self_attn = _TinyAttention(hidden_size, kv_in_dim, num_q_heads, num_kv_heads, head_dim)
        self.post_attention_layernorm = _TinyRMSNorm(hidden_size)
        self.mlp = _TinySwiGLUMLP(hidden_size, intermediate_size)


class _TinyTextModel(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        vocab_size: int = 64,
        cross_kv_in_dim: int | None = None,
        self_attn_every_n: int = 2,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size) if cross_kv_in_dim is None else None
        layers = []
        for idx in range(num_layers):
            is_cross = cross_kv_in_dim is not None and (idx % self_attn_every_n != 0)
            kv_in = cross_kv_in_dim if is_cross else hidden_size
            layers.append(
                _TinyLayer(hidden_size, intermediate_size, kv_in, num_q_heads, num_kv_heads, head_dim)
            )
        self.layers = nn.ModuleList(layers)
        self.norm = _TinyRMSNorm(hidden_size)

    def get_input_embeddings(self):
        return self.embed_tokens


def _build_tiny_vla(
    cfg: SmolVLAConfig,
    *,
    seed: int = 0,
    base_state_dict: dict[str, torch.Tensor] | None = None,
    vlm_hidden: int = 32,
    exp_hidden: int = 24,
    num_layers: int = 4,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 8,
) -> VLAFlowMatching:
    """Instantiate a real ``VLAFlowMatching`` backed by a tiny synthetic VLM+Expert (CPU, zero HF downloads)."""
    torch.manual_seed(seed)
    vwe = object.__new__(SmolVLMWithExpertModel)
    nn.Module.__init__(vwe)

    text_cfg = SimpleNamespace(
        hidden_size=vlm_hidden,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
    )
    vwe.config = SimpleNamespace(text_config=text_cfg)

    vlm_inner = nn.Module()
    vlm_inner.vision_model = nn.Linear(4, 4)
    vlm_inner.connector = nn.Linear(4, vlm_hidden)
    vlm_inner.text_model = _TinyTextModel(
        vlm_hidden, vlm_hidden * 2, num_layers, num_q_heads, num_kv_heads, head_dim
    )
    vwe.vlm = nn.Module()
    vwe.vlm.model = vlm_inner
    vwe.vlm.config = vwe.config

    vwe.lm_expert = _TinyTextModel(
        exp_hidden,
        exp_hidden * 2,
        num_layers,
        num_q_heads,
        num_kv_heads,
        head_dim,
        cross_kv_in_dim=num_kv_heads * head_dim,
        self_attn_every_n=cfg.self_attn_every_n_layers,
    )
    vwe.num_vlm_layers = num_layers
    vwe.num_expert_layers = num_layers
    vwe.self_attn_every_n_layers = cfg.self_attn_every_n_layers
    vwe.num_attention_heads = num_q_heads
    vwe.num_key_value_heads = num_kv_heads
    vwe.freeze_vision_encoder = cfg.freeze_vision_encoder
    vwe.train_expert_only = cfg.train_expert_only
    vwe.attention_mode = cfg.attention_mode
    vwe.expert_hidden_size = exp_hidden

    vwe.use_gated_attention = bool(cfg.use_gated_attention)
    vwe.use_adarms_zero = bool(cfg.use_adarms_zero)
    vwe.adarms_bottleneck_dim = int(cfg.adarms_bottleneck_dim)
    vwe.use_value_residuals = bool(cfg.use_value_residuals)
    vwe.use_block_attnres = bool(cfg.use_block_attnres)
    vwe.attnres_num_blocks = int(cfg.attnres_num_blocks)
    vwe.use_telemetry_adarms_bypass = bool(cfg.use_telemetry_adarms_bypass)
    vwe.use_visual_attn_res = bool(cfg.use_visual_attn_res)
    vwe.vlm_lora_start_layer = int(cfg.vlm_lora_start_layer)
    vwe.vlm_lora_rank = int(cfg.vlm_lora_rank)
    vwe.vlm_lora_alpha = float(cfg.vlm_lora_alpha)

    vla = object.__new__(VLAFlowMatching)
    nn.Module.__init__(vla)
    vla.config = cfg
    vla.vlm_with_expert = vwe
    vla.state_proj = nn.Linear(cfg.max_state_dim, vlm_hidden)
    vla.action_in_proj = nn.Linear(cfg.max_action_dim, exp_hidden)
    vla.action_out_proj = nn.Linear(exp_hidden, cfg.max_action_dim)
    vla.action_time_mlp_in = nn.Linear(exp_hidden * 2, exp_hidden)
    vla.action_time_mlp_out = nn.Linear(exp_hidden, exp_hidden)
    vla.add_image_special_tokens = False
    vla.prefix_length = cfg.prefix_length
    vla.rtc_processor = None

    # Copy base weights BEFORE attaching upgrade modules (e.g. VLMLoRALinear wraps base_layer)
    if base_state_dict is not None:
        vla.load_state_dict(base_state_dict, strict=False)

    vwe._init_upgrade_modules()
    vwe.set_requires_grad()
    vla._init_upgrade_modules()
    vla.set_requires_grad()
    return vla


def _make_cfg(**overrides) -> SmolVLAConfig:
    defaults: dict = {
        "device": "cpu",
        "chunk_size": 6,
        "n_action_steps": 6,
        "num_steps": 3,
        "max_state_dim": 32,
        "max_action_dim": 8,
        "num_vlm_layers": 4,
        "num_expert_layers": 4,
        "self_attn_every_n_layers": 2,
        "attention_mode": "cross_attn",
        "train_expert_only": True,
        "freeze_vision_encoder": True,
        "train_state_proj": True,
        "adarms_bottleneck_dim": 16,
        "attnres_num_blocks": 2,
        "state_feature_groups": "pos",
        "input_features": {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        },
        "output_features": {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(6,)),
        },
    }
    defaults.update(overrides)
    return SmolVLAConfig(**defaults)


def _make_dummy_inputs(
    batch_size: int = 2,
    n_img_tok: int = 8,
    vlm_hidden: int = 32,
    n_lang_tok: int = 5,
    chunk_size: int = 6,
    max_state_dim: int = 32,
    max_action_dim: int = 8,
    active_state_dims: int = 6,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    img_emb = torch.randn(batch_size, n_img_tok, vlm_hidden, generator=g)
    img_mask = torch.ones(batch_size, dtype=torch.bool)
    lang_tokens = torch.randint(0, 64, (batch_size, n_lang_tok), generator=g)
    lang_masks = torch.ones(batch_size, n_lang_tok, dtype=torch.bool)
    state = torch.zeros(batch_size, max_state_dim)
    state[:, :active_state_dims] = torch.randn(batch_size, active_state_dims, generator=g)
    actions = torch.randn(batch_size, chunk_size, max_action_dim, generator=g)
    noise = torch.randn(batch_size, chunk_size, max_action_dim, generator=g)
    time = torch.rand(batch_size, generator=g).clamp(0.05, 0.95)
    return {
        "images": [img_emb],
        "img_masks": [img_mask],
        "lang_tokens": lang_tokens,
        "lang_masks": lang_masks,
        "state": state,
        "actions": actions,
        "noise": noise,
        "time": time,
    }


def _run_fast_prefill_denoise(vla: VLAFlowMatching, inp: dict[str, torch.Tensor]) -> torch.Tensor:
    """Exercise ``fast_prefill_prefix`` + ``fast_denoise_step`` directly on CPU."""
    prefix_embs, _, _ = vla.embed_prefix(
        inp["images"], inp["img_masks"], inp["lang_tokens"], inp["lang_masks"], state=inp["state"]
    )
    b, p_total, _ = prefix_embs.shape
    s_len = vla.config.chunk_size
    p_static = p_total - vla._get_states_seq_len(inp["state"])
    pos_v = torch.arange(p_total, dtype=torch.long).unsqueeze(0).expand(b, -1)
    self_pos = torch.arange(p_total, p_total + s_len, dtype=torch.long).unsqueeze(0).expand(b, -1)
    cross_pos = torch.arange(0, s_len, dtype=torch.long).unsqueeze(0).expand(b, -1)
    kv = vla.vlm_with_expert.fast_prefill_prefix(prefix_embs, pos_v, static_prefix_len=p_static)
    se = vla._embed_suffix_only(inp["noise"], inp["time"])
    adarms_cond = vla._compute_adarms_cond(inp["time"], inp["state"], device=se.device)
    so = vla.vlm_with_expert.fast_denoise_step(se, kv, self_pos, cross_pos, adarms_cond=adarms_cond)
    return vla.action_out_proj(so[:, -s_len:].float())


# ---------------------------------------------------------------------------
# 1. Step-0 Exact Identity Tests (Individual + Combined, All Paths)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,flags",
    [
        ("gated_attention", {"use_gated_attention": True}),
        ("adarms_zero", {"use_adarms_zero": True}),
        ("value_residuals", {"use_value_residuals": True}),
        ("block_attnres", {"use_block_attnres": True, "attnres_num_blocks": 2}),
        ("factorized_telemetry_6d", {"use_factorized_telemetry_tokens": True}),
        ("telemetry_adarms_bypass_alone", {"use_telemetry_adarms_bypass": True}),
        (
            "telemetry_adarms_bypass_with_adarms",
            {"use_adarms_zero": True, "use_telemetry_adarms_bypass": True},
        ),
        ("spatial_2d_bias", {"use_2d_spatial_bias": True}),
        ("visual_attn_res", {"use_visual_attn_res": True}),
        ("vlm_lora", {"vlm_lora_start_layer": 2, "vlm_lora_rank": 4, "vlm_lora_alpha": 8.0}),
        (
            "all_combined",
            {
                "use_gated_attention": True,
                "use_adarms_zero": True,
                "use_value_residuals": True,
                "use_block_attnres": True,
                "attnres_num_blocks": 2,
                "use_factorized_telemetry_tokens": True,
                "use_telemetry_adarms_bypass": True,
                "use_2d_spatial_bias": True,
                "use_visual_attn_res": True,
                "vlm_lora_start_layer": 2,
                "vlm_lora_rank": 4,
                "vlm_lora_alpha": 8.0,
            },
        ),
    ],
)
def test_step0_exact_identity(name: str, flags: dict, monkeypatch: pytest.MonkeyPatch):
    base_cfg = _make_cfg()
    base = _build_tiny_vla(base_cfg, seed=7)
    base.eval()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}

    up_cfg = _make_cfg(**flags)
    up = _build_tiny_vla(up_cfg, seed=7, base_state_dict=base_sd)
    up.eval()

    inp = _make_dummy_inputs(active_state_dims=6)

    with torch.no_grad():
        # A. Split-prefix training forward path
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_base_split = base.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        loss_up_split = up.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        assert (loss_up_split - loss_base_split).abs().max().item() < 1e-5, f"{name}: split forward drift"

        # B. Generic non-split forward path
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "0")
        loss_base_gen = base.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        loss_up_gen = up.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        assert (loss_up_gen - loss_base_gen).abs().max().item() < 1e-5, f"{name}: generic forward drift"
        assert (loss_up_split - loss_up_gen).abs().max().item() < 1e-5, f"{name}: split vs generic drift"

        # C. sample_actions (cached denoise_step path)
        act_base = base.sample_actions(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            noise=inp["noise"],
        )
        act_up = up.sample_actions(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            noise=inp["noise"],
        )
        assert (act_up - act_base).abs().max().item() < 1e-5, f"{name}: sample_actions drift"

        # D. fast_prefill_prefix + fast_denoise_step
        vt_base = _run_fast_prefill_denoise(base, inp)
        vt_up = _run_fast_prefill_denoise(up, inp)
        assert (vt_up - vt_base).abs().max().item() < 1e-5, f"{name}: fast_prefill/denoise drift"


def test_factorized_telemetry_tokens_24d_step0_invariance_and_path_parity(monkeypatch: pytest.MonkeyPatch):
    """On 24-D state, 3 extra zero-init telemetry tokens are added, invariant to vel/load/curr at step 0,
    and bit-consistent across split-prefix, generic forward, and fast_prefill_prefix+fast_denoise_step."""
    cfg = _make_cfg(
        use_factorized_telemetry_tokens=True,
        state_feature_groups="pos_vel_load_curr",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(24,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        },
    )
    vla = _build_tiny_vla(cfg, seed=11)
    vla.eval()

    inp_a = _make_dummy_inputs(active_state_dims=24, seed=101)
    inp_b = {
        k: (v.clone() if isinstance(v, torch.Tensor) else [t.clone() for t in v]) for k, v in inp_a.items()
    }
    # Perturb vel, load, curr wildly while keeping pos[0:6] identical
    inp_b["state"][:, 6:24] = torch.randn_like(inp_b["state"][:, 6:24]) * 10.0

    with torch.no_grad():
        assert vla._get_states_seq_len(inp_a["state"]) == 4

        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_a_split = vla.forward(
            inp_a["images"],
            inp_a["img_masks"],
            inp_a["lang_tokens"],
            inp_a["lang_masks"],
            inp_a["state"],
            inp_a["actions"],
            noise=inp_a["noise"],
            time=inp_a["time"],
        )
        loss_b_split = vla.forward(
            inp_b["images"],
            inp_b["img_masks"],
            inp_b["lang_tokens"],
            inp_b["lang_masks"],
            inp_b["state"],
            inp_b["actions"],
            noise=inp_b["noise"],
            time=inp_b["time"],
        )
        assert (loss_a_split - loss_b_split).abs().max().item() < 1e-6

        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "0")
        loss_a_gen = vla.forward(
            inp_a["images"],
            inp_a["img_masks"],
            inp_a["lang_tokens"],
            inp_a["lang_masks"],
            inp_a["state"],
            inp_a["actions"],
            noise=inp_a["noise"],
            time=inp_a["time"],
        )
        assert (loss_a_split - loss_a_gen).abs().max().item() < 1e-5

        # Fast prefill + denoise vs denoise_step parity (verifies P_r=4 causal state mask!)
        vt_fast = _run_fast_prefill_denoise(vla, inp_a)
        prefix_embs, prefix_pad, prefix_att = vla.embed_prefix(
            inp_a["images"],
            inp_a["img_masks"],
            inp_a["lang_tokens"],
            inp_a["lang_masks"],
            state=inp_a["state"],
        )
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        _, kv = vla.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(prefix_pad, prefix_att),
            position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        kv_t = tuple((layer.keys, layer.values) for layer in kv.layers)
        vt_slow = vla.denoise_step(prefix_pad, kv_t, inp_a["noise"], inp_a["time"], state=inp_a["state"])
        assert (vt_fast - vt_slow).abs().max().item() < 1e-5


def test_spatial_2d_bias_handles_variable_token_counts():
    """Verify `use_2d_spatial_bias` cleanly handles both `<= 64` and `> 64` image tokens."""
    cfg = _make_cfg(use_2d_spatial_bias=True)
    vla = _build_tiny_vla(cfg, seed=13)
    with torch.no_grad():
        vla.visual_2d_spatial_bias.fill_(0.25)
        for n_tok in (16, 64, 80):
            inp = _make_dummy_inputs(n_img_tok=n_tok)
            embs, _, _ = vla.embed_prefix(
                inp["images"], inp["img_masks"], inp["lang_tokens"], inp["lang_masks"], state=inp["state"]
            )
            assert embs.shape[1] == n_tok + inp["lang_tokens"].shape[1] + 1


# ---------------------------------------------------------------------------
# 2. Gradient Flow Tests for Every New Trainable Module
# ---------------------------------------------------------------------------


def test_gradient_flow_all_upgrades(monkeypatch: pytest.MonkeyPatch):
    """Verify non-zero finite gradients reach every new trainable module under split-prefix training."""
    monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
    cfg = _make_cfg(
        use_gated_attention=True,
        use_adarms_zero=True,
        use_value_residuals=True,
        use_block_attnres=True,
        attnres_num_blocks=2,
        use_factorized_telemetry_tokens=True,
        use_telemetry_adarms_bypass=True,
        use_2d_spatial_bias=True,
        use_visual_attn_res=True,
        vlm_lora_start_layer=2,
        vlm_lora_rank=4,
        vlm_lora_alpha=8.0,
        state_feature_groups="pos_vel_load_curr",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(24,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        },
    )
    vla = _build_tiny_vla(cfg, seed=21)
    vla.train()
    vwe = vla.vlm_with_expert

    # Verify frozen VLM base weights stay frozen while LoRA params are trainable
    for idx, layer in enumerate(vwe.get_vlm_model().text_model.layers):
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(layer.self_attn, pname)
            if idx < 2:
                assert not isinstance(proj, VLMLoRALinear)
                assert not proj.weight.requires_grad
            else:
                assert isinstance(proj, VLMLoRALinear)
                assert not proj.base_layer.weight.requires_grad
                assert proj.lora_A.requires_grad and proj.lora_B.requires_grad

    opt = torch.optim.AdamW([p for p in vla.parameters() if p.requires_grad], lr=1e-2)
    inp = _make_dummy_inputs(active_state_dims=24, seed=22)

    # Take 2 steps so 2-stage zero-init chains (e.g. time_adarms_proj -> expert_adarms_layers,
    # lora_A -> lora_B, telemetry_token_projs[i][0] -> [2]) also receive non-zero gradients on step 2.
    for _step in range(2):
        opt.zero_grad()
        loss = vla.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        ).mean()
        assert torch.isfinite(loss)
        loss.backward()
        if _step == 0:
            opt.step()

    # Check non-zero finite gradients on every new module
    assert vwe.expert_attn_gate_projs is not None
    for proj in vwe.expert_attn_gate_projs:
        assert proj.weight.grad is not None and proj.weight.grad.abs().sum().item() > 0

    assert vla.time_adarms_proj is not None and vwe.expert_adarms_layers is not None
    assert (
        vla.time_adarms_proj[0].weight.grad is not None
        and vla.time_adarms_proj[0].weight.grad.abs().sum().item() > 0
    )
    for proj in vwe.expert_adarms_layers:
        assert proj.weight.grad is not None and proj.weight.grad.abs().sum().item() > 0

    assert vla.telemetry_adarms_proj is not None
    assert (
        vla.telemetry_adarms_proj.weight.grad is not None
        and vla.telemetry_adarms_proj.weight.grad.abs().sum().item() > 0
    )

    assert vwe.expert_value_res_logits is not None and len(vwe.expert_value_res_logits) > 0
    for key, param in vwe.expert_value_res_logits.items():
        assert param.grad is not None and param.grad.abs().sum().item() > 0, f"zero grad on vres[{key}]"

    assert vwe.expert_attnres_queries is not None and len(vwe.expert_attnres_queries) == 2
    for q_idx, q_param in enumerate(vwe.expert_attnres_queries):
        assert q_param.grad is not None and q_param.grad.abs().sum().item() > 0, (
            f"zero grad on attnres[{q_idx}]"
        )

    assert vla.telemetry_token_projs is not None
    for g_idx, mlp in enumerate(vla.telemetry_token_projs):
        assert mlp[0].weight.grad is not None and mlp[0].weight.grad.abs().sum().item() > 0, (
            f"zero grad on telem_in[{g_idx}]"
        )
        assert mlp[2].weight.grad is not None and mlp[2].weight.grad.abs().sum().item() > 0, (
            f"zero grad on telem_out[{g_idx}]"
        )

    assert vla.visual_2d_spatial_bias is not None
    assert (
        vla.visual_2d_spatial_bias.grad is not None and vla.visual_2d_spatial_bias.grad.abs().sum().item() > 0
    )

    assert vwe.visual_attnres_alpha is not None and len(vwe.visual_attnres_alpha) > 0
    assert vwe.visual_attnres_logits is not None and len(vwe.visual_attnres_logits) == len(
        vwe.visual_attnres_alpha
    )
    for key, alpha_p in vwe.visual_attnres_alpha.items():
        assert alpha_p.grad is not None and alpha_p.grad.abs().sum().item() > 0, (
            f"zero grad on vis_alpha[{key}]"
        )
    for key, logit_p in vwe.visual_attnres_logits.items():
        assert logit_p.grad is not None and logit_p.grad.abs().sum().item() > 0, (
            f"zero grad on vis_logits[{key}]"
        )

    # VLM LoRA layers: layer 2 has all 4 {q,k,v,o}_proj active; last layer (3) has {k,v}_proj active when return_prefix_output=False
    l2_attn = vwe.get_vlm_model().text_model.layers[2].self_attn
    for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
        lora = getattr(l2_attn, pname)
        assert lora.lora_A.grad is not None and lora.lora_A.grad.abs().sum().item() > 0, f"l2.{pname}.lora_A"
        assert lora.lora_B.grad is not None and lora.lora_B.grad.abs().sum().item() > 0, f"l2.{pname}.lora_B"
    l3_attn = vwe.get_vlm_model().text_model.layers[3].self_attn
    for pname in ("k_proj", "v_proj"):
        lora = getattr(l3_attn, pname)
        assert lora.lora_A.grad is not None and lora.lora_A.grad.abs().sum().item() > 0, f"l3.{pname}.lora_A"
        assert lora.lora_B.grad is not None and lora.lora_B.grad.abs().sum().item() > 0, f"l3.{pname}.lora_B"


def test_telemetry_adarms_bypass_alone_gradient_flow(monkeypatch: pytest.MonkeyPatch):
    """Verify `use_telemetry_adarms_bypass=True` with `use_adarms_zero=False` avoids any (0, 0) saddle point."""
    monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
    cfg = _make_cfg(
        use_adarms_zero=False,
        use_telemetry_adarms_bypass=True,
        state_feature_groups="pos_vel_load_curr",
    )
    vla = _build_tiny_vla(cfg, seed=29)
    vla.train()
    opt = torch.optim.AdamW([p for p in vla.parameters() if p.requires_grad], lr=1e-2)
    inp = _make_dummy_inputs(active_state_dims=24, seed=30)

    for step in range(2):
        opt.zero_grad()
        loss = vla.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        ).mean()
        loss.backward()
        if step == 0:
            # Step 0 must ALREADY produce non-zero grads on expert_adarms_layers!
            assert any(p.weight.grad.abs().sum().item() > 0 for p in vla.vlm_with_expert.expert_adarms_layers)
            opt.step()

    assert vla.telemetry_adarms_proj is not None
    assert vla.telemetry_adarms_proj[0].weight.grad is not None
    assert vla.telemetry_adarms_proj[0].weight.grad.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# 3. VLM LoRA merge_and_unload() Exact Parity Test
# ---------------------------------------------------------------------------


def test_vlm_lora_merge_and_unload_exact_parity():
    cfg = _make_cfg(vlm_lora_start_layer=2, vlm_lora_rank=4, vlm_lora_alpha=12.0)
    vla = _build_tiny_vla(cfg, seed=37)
    vla.eval()

    # Give non-zero random values to lora_B so LoRA actually changes outputs!
    g = torch.Generator().manual_seed(38)
    for mod in vla.vlm_with_expert.get_vlm_model().text_model.modules():
        if isinstance(mod, VLMLoRALinear):
            with torch.no_grad():
                mod.lora_B.copy_(torch.randn(mod.lora_B.shape, generator=g) * 0.2)

    inp = _make_dummy_inputs(seed=39)
    with torch.no_grad():
        loss_before = vla.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        act_before = vla.sample_actions(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            noise=inp["noise"],
        )
        vt_before = _run_fast_prefill_denoise(vla, inp)

    merged_count = vla.vlm_with_expert.merge_and_unload_vlm_lora()
    assert merged_count == 8  # 2 layers (2, 3) x 4 projections (q, k, v, o)
    assert vla.vlm_with_expert.vlm_lora_start_layer == -1
    assert not any(
        isinstance(m, VLMLoRALinear) for m in vla.vlm_with_expert.get_vlm_model().text_model.modules()
    )

    with torch.no_grad():
        loss_after = vla.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        act_after = vla.sample_actions(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            noise=inp["noise"],
        )
        vt_after = _run_fast_prefill_denoise(vla, inp)

    assert (loss_after - loss_before).abs().max().item() < 1e-5
    assert (act_after - act_before).abs().max().item() < 1e-5
    assert (vt_after - vt_before).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. CUDA Graph pos_v Lifetime Regression Test
# ---------------------------------------------------------------------------


def test_cuda_graph_entry_preserves_pos_v():
    """Regression check: `_get_or_capture_infer_graphs` must retain `pos_v` and `static_state` in `entry`."""
    src = inspect.getsource(VLAFlowMatching._get_or_capture_infer_graphs)
    assert '"pos_v": pos_v' in src
    assert '"static_state": static_state' in src

    if torch.cuda.is_available():
        cfg = _make_cfg(use_adarms_zero=True, use_telemetry_adarms_bypass=True)
        vla = _build_tiny_vla(cfg, seed=41).cuda().eval()
        inp = _make_dummy_inputs(batch_size=1, active_state_dims=24, seed=42)
        prefix_embs, _, _ = vla.embed_prefix(
            [inp["images"][0].cuda()],
            [inp["img_masks"][0].cuda()],
            inp["lang_tokens"].cuda(),
            inp["lang_masks"].cuda(),
            state=inp["state"].cuda(),
        )
        entry = vla._get_or_capture_infer_graphs(
            prefix_embs,
            p_static=prefix_embs.shape[1] - 1,
            s_len=cfg.chunk_size,
            noise_template=inp["noise"].cuda(),
            state_template=inp["state"].cuda(),
        )
        if entry is not None:
            assert "pos_v" in entry and entry["pos_v"] is not None
            assert "static_state" in entry and entry["static_state"] is not None


# ---------------------------------------------------------------------------
# 5. Diagnostic Suite Unit Tests (Pure Functions + Tiny Policy Audits)
# ---------------------------------------------------------------------------


def test_diagnostic_math_primitives():
    diag = _load_diag_module()

    # state_proj audit
    torch.manual_seed(0)
    w = torch.randn(32, 32)
    w[:, 24:32] = 0.0
    bw = w.clone()
    bw[:, 0:6] += 0.5
    audit = diag.audit_state_proj_weights(w, base_weight=bw)
    assert set(audit.keys()) == {"pos", "vel", "load", "curr", "pad"}
    assert audit["pad"]["frob_norm"] == 0.0
    assert audit["pos"]["delta_frob_norm"] > 1.0
    assert audit["vel"]["delta_frob_norm"] == 0.0
    assert 1.0 <= audit["pos"]["erank"] <= 6.0

    # RankMe: rank-1 vs full-rank
    rank1 = torch.ones(64, 16)
    full = torch.eye(16).repeat(4, 1)
    assert abs(diag.compute_rankme(rank1) - 1.0) < 1e-4
    assert abs(diag.compute_rankme(full) - 16.0) < 1e-3

    # Gini: uniform vs one-hot
    unif = torch.ones(48) / 48.0
    spike = torch.zeros(48)
    spike[0] = 1.0
    assert diag.compute_gini(unif) < 1e-5
    assert diag.compute_gini(spike) > 0.95

    # 5-bucket attention decomposition
    # Layout: 16 pad + 48 rgb = 64 img, 8 lang, 1 state, 6 action = 79 keys
    probs = torch.zeros(2, 4, 6, 79)
    probs[:, :, :, 0:16] = 0.20 / 16
    probs[:, :, :, 16:64] = 0.50 / 48
    probs[:, :, :, 64:72] = 0.10 / 8
    probs[:, :, :, 72:73] = 0.05
    probs[:, :, :, 73:79] = 0.15 / 6
    buckets = diag.compute_attention_buckets(
        probs, n_img_tokens=64, n_pad_img_tokens=16, n_lang_tokens=8, n_state_tokens=1, logits=probs * 10.0
    )
    assert abs(buckets["pad_sink_frac"] - 0.20) < 1e-5
    assert abs(buckets["rgb_frac"] - 0.50) < 1e-5
    assert abs(buckets["lang_frac"] - 0.10) < 1e-5
    assert abs(buckets["state_frac"] - 0.05) < 1e-5
    assert abs(buckets["action_self_frac"] - 0.15) < 1e-5
    assert abs(buckets["jaw_workspace_mass"] - (12.0 / 48.0)) < 1e-5  # uniform over 6x8 -> 3x4 = 12/48
    assert buckets["rgb_heatmap_6x8"] is not None and len(buckets["rgb_heatmap_6x8"]) == 6

    # SwiGLU health & residual stream metrics
    sw = diag.compute_swiglu_health(
        gate_silu_abs_max=torch.tensor([0.5, 60.0, 0.0, 2.0]),
        gate_silu_dead_frac=torch.tensor([0.1, 0.0, 1.0, 0.2]),
        mlp_out_abs_max=torch.tensor([1.0, 2.0, 3.0, 4.0]),
    )
    assert abs(sw["dead_swiglu_pct"] - 25.0) < 1e-5
    assert abs(sw["outlier_gate_pct"] - 25.0) < 1e-5

    h0 = torch.randn(4, 6, 16)
    h1 = h0 * 2.0
    h2 = h0 * 10.0
    rm = diag.compute_residual_stream_metrics([h0, h1, h2])
    assert len(rm) == 2
    assert abs(rm[-1]["growth_vs_h0"] - 10.0) < 1e-4

    # Attribution metrics + red flag detection + markdown summary
    gt = torch.zeros(6, 10, 6)
    clean = torch.zeros(6, 10, 6)
    zero_d = {"pos": torch.ones(6, 10, 6) * 2.0, "img": torch.ones(6, 10, 6) * 0.1}
    perm_d = {"pos": torch.ones(6, 10, 6) * 3.0, "img": torch.ones(6, 10, 6) * 0.1}
    fw = torch.tensor([4.0, 4.0, 0.1, 1.0, 1.0, 0.1])
    attr = diag.compute_group_attribution_metrics(clean, zero_d, perm_d, gt, fw)
    assert attr["critical"]["_meta"]["n_frames"] == 2.0
    assert attr["transit"]["_meta"]["n_frames"] == 4.0
    assert abs(attr["all"]["pos"]["delta_zero_arm"] - 2.0) < 1e-5
    assert abs(attr["all"]["pos"]["delta_rmse_f5"] - 3.0) < 1e-5

    fake_report = {
        "meta": {"checkpoint": "dummy", "state_feature_groups": "pos_vel_load_curr"},
        "state_proj_audit": audit,
        "attribution": attr,
        "jacobian": {
            "R_vis_vs_state": 0.05,
            "vis_grad_frob": 0.1,
            "state_grad_frob": 2.0,
            "group_frob": {"pos": 2.0},
        },
        "attention_summary": {"mean_pad_sink_frac": 0.35, "mean_rgb_frac": 0.15},
        "layer_health": [
            {
                "layer": 0,
                "growth_vs_h0": 9.5,
                "dead_swiglu_pct": 25.0,
                "max_gate_silu": 55.0,
                "rankme": 5.0,
                "max_logit": 45.0,
            }
        ],
    }
    flags = diag.detect_red_flags(fake_report)
    assert any("HIGH_PAD_SINK" in f for f in flags)
    assert any("PRENORM_DILUTION" in f for f in flags)
    assert any("STATE_DOMINATED_JACOBIAN" in f for f in flags)
    fake_report["red_flags"] = flags
    md = diag.format_markdown_summary(fake_report)
    assert "SmolVLA Network-Health Report" in md


def test_diagnostic_policy_audits_on_tiny_cpu_model():
    """Run ``run_jacobian_audit`` and ``run_attention_and_layer_health_audit`` end-to-end on tiny CPU policy."""
    diag = _load_diag_module()
    cfg = _make_cfg(state_feature_groups="pos_vel_load_curr")
    vla = _build_tiny_vla(cfg, seed=55)
    policy = object.__new__(SmolVLAPolicy)
    nn.Module.__init__(policy)
    policy.config = cfg
    policy.model = vla
    policy.eval()

    inp = _make_dummy_inputs(batch_size=4, n_img_tok=64, n_lang_tok=6, active_state_dims=24, seed=56)
    img_embs = inp["images"][0]
    states_pad = inp["state"]
    lt1 = inp["lang_tokens"][:1]
    lm1 = inp["lang_masks"][:1]

    jac = diag.run_jacobian_audit(
        policy,
        img_embs,
        states_pad,
        lt1,
        lm1,
        device=torch.device("cpu"),
        max_anchors=4,
        batch_size=2,
        timesteps=(0.1, 0.5),
    )
    assert jac["n_anchors"] == 4
    assert jac["vis_grad_frob"] > 0.0
    assert jac["state_grad_frob"] > 0.0
    assert jac["R_vis_vs_state"] > 0.0
    assert len(jac["jacobian_6x24_mean_abs"]) == 6 and len(jac["jacobian_6x24_mean_abs"][0]) == 24

    ah = diag.run_attention_and_layer_health_audit(
        policy, img_embs, states_pad, lt1, lm1, device=torch.device("cpu"), max_anchors=4, batch_size=2
    )
    assert len(ah["layer_health"]) == cfg.num_expert_layers
    for row in ah["layer_health"]:
        bucket_sum = (
            row["pad_sink_frac"]
            + row["rgb_frac"]
            + row["lang_frac"]
            + row["state_frac"]
            + row["action_self_frac"]
        )
        assert abs(bucket_sum - 1.0) < 1e-4
        assert row["rankme"] > 0.0
        assert row["growth_vs_h0"] > 0.0
    assert ah["per_sample_heatmaps_6x8"] is not None
    assert tuple(ah["per_sample_heatmaps_6x8"].shape) == (4, 6, 8)


def test_nonzero_upgraded_weights_cross_path_parity(monkeypatch: pytest.MonkeyPatch):
    """After all zero-init upgrades take non-zero values, split-prefix, generic forward,
    cached denoise_step, and fast_prefill_prefix+fast_denoise_step must still match (<1e-5)."""
    cfg = _make_cfg(
        use_gated_attention=True,
        use_adarms_zero=True,
        use_value_residuals=True,
        use_block_attnres=True,
        attnres_num_blocks=2,
        use_factorized_telemetry_tokens=True,
        use_telemetry_adarms_bypass=True,
        use_2d_spatial_bias=True,
        use_visual_attn_res=True,
        vlm_lora_start_layer=2,
        vlm_lora_rank=4,
        vlm_lora_alpha=8.0,
        state_feature_groups="pos_vel_load_curr",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(24,)),
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        },
    )
    vla = _build_tiny_vla(cfg, seed=71)
    vla.eval()

    # Randomize every previously zero-init upgrade parameter to verify non-trivial parity
    g = torch.Generator().manual_seed(72)
    with torch.no_grad():
        for name, param in vla.named_parameters():
            if any(
                k in name
                for k in (
                    "expert_attn_gate_projs",
                    "expert_adarms_layers",
                    "telemetry_adarms_proj",
                    "expert_value_res_logits",
                    "expert_attnres_queries",
                    "telemetry_token_projs",
                    "visual_2d_spatial_bias",
                    "visual_attnres_alpha",
                    "visual_attnres_logits",
                    "lora_B",
                )
            ):
                param.copy_(torch.randn(param.shape, generator=g, dtype=param.dtype) * 0.15)

    inp = _make_dummy_inputs(batch_size=2, active_state_dims=24, seed=73)
    with torch.no_grad():
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_split = vla.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "0")
        loss_gen = vla.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        assert (loss_split - loss_gen).abs().max().item() < 1e-5

        # Compare fast_prefill_prefix + fast_denoise_step vs cached denoise_step
        vt_fast = _run_fast_prefill_denoise(vla, inp)
        prefix_embs, prefix_pad, prefix_att = vla.embed_prefix(
            inp["images"], inp["img_masks"], inp["lang_tokens"], inp["lang_masks"], state=inp["state"]
        )
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        _, kv = vla.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(prefix_pad, prefix_att),
            position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        kv_t = tuple((layer.keys, layer.values) for layer in kv.layers)
        vt_cached = vla.denoise_step(prefix_pad, kv_t, inp["noise"], inp["time"], state=inp["state"])
        assert (vt_fast - vt_cached).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 6. Cross-Layer Visual AttnRes, val_dir_cos, & Multi-Frame History Tests
# ---------------------------------------------------------------------------


def test_visual_attn_res_step0_grad_and_fast_prefill_parity(monkeypatch: pytest.MonkeyPatch):
    """Verify Visual AttnRes step-0 identity, step-1 alpha grad, step-2 logits grad, tap scaling,
    and exact fast_prefill_prefix / forward / cached denoise_step parity with non-zero weights."""
    # Check 16-layer strided tap layout ([3, 7, 11, 15]) and small-layer scaling
    cfg16 = _make_cfg(use_visual_attn_res=True, num_vlm_layers=16, num_expert_layers=16)
    vla16 = _build_tiny_vla(cfg16, seed=90, num_layers=16)
    assert vla16.vlm_with_expert._visual_attnres_taps == [3, 7, 11, 15]
    assert len(vla16.vlm_with_expert.visual_attnres_alpha) == 8  # odd cross-attn layers 1,3,...,15

    cfg2 = _make_cfg(use_visual_attn_res=True, num_vlm_layers=2, num_expert_layers=2)
    vla2 = _build_tiny_vla(cfg2, seed=91, num_layers=2)
    assert vla2.vlm_with_expert._visual_attnres_taps == [0, 1]

    # Step-0 exact identity vs disabled baseline
    base_cfg = _make_cfg(use_visual_attn_res=False)
    base = _build_tiny_vla(base_cfg, seed=92).eval()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    up_cfg = _make_cfg(use_visual_attn_res=True)
    up = _build_tiny_vla(up_cfg, seed=92, base_state_dict=base_sd).eval()
    assert up.vlm_with_expert._visual_attnres_taps == [0, 1, 2, 3]

    inp = _make_dummy_inputs(batch_size=2, seed=93)
    with torch.no_grad():
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_base = base.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        loss_up = up.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        assert (loss_up - loss_base).abs().max().item() < 1e-5
        vt_base = _run_fast_prefill_denoise(base, inp)
        vt_up = _run_fast_prefill_denoise(up, inp)
        assert (vt_up - vt_base).abs().max().item() < 1e-5

    # Step 1: nonzero grad on alpha; Step 2: nonzero grad on logits (and alpha)
    up.train()
    opt = torch.optim.AdamW([p for p in up.parameters() if p.requires_grad], lr=5e-2)
    opt.zero_grad()
    loss1 = up.forward(
        inp["images"],
        inp["img_masks"],
        inp["lang_tokens"],
        inp["lang_masks"],
        inp["state"],
        inp["actions"],
        noise=inp["noise"],
        time=inp["time"],
    ).mean()
    loss1.backward()
    vwe = up.vlm_with_expert
    assert vwe.visual_attnres_alpha is not None and vwe.visual_attnres_logits is not None
    for key, alpha_p in vwe.visual_attnres_alpha.items():
        assert alpha_p.grad is not None and torch.isfinite(alpha_p.grad).all()
        assert alpha_p.grad.abs().sum().item() > 0.0, f"step 1 zero grad on alpha[{key}]"
    opt.step()

    opt.zero_grad()
    loss2 = up.forward(
        inp["images"],
        inp["img_masks"],
        inp["lang_tokens"],
        inp["lang_masks"],
        inp["state"],
        inp["actions"],
        noise=inp["noise"],
        time=inp["time"],
    ).mean()
    loss2.backward()
    for key, logit_p in vwe.visual_attnres_logits.items():
        assert logit_p.grad is not None and torch.isfinite(logit_p.grad).all()
        assert logit_p.grad.abs().sum().item() > 0.0, f"step 2 zero grad on logits[{key}]"

    # Non-zero Visual AttnRes parity across split-prefix, generic forward, cached denoise, & fast_prefill_prefix
    up.eval()
    g = torch.Generator().manual_seed(94)
    with torch.no_grad():
        for p in vwe.visual_attnres_alpha.values():
            p.copy_(torch.tensor([0.35]))
        for p in vwe.visual_attnres_logits.values():
            p.copy_(torch.randn(p.shape, generator=g))

        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_split = up.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "0")
        loss_gen = up.forward(
            inp["images"],
            inp["img_masks"],
            inp["lang_tokens"],
            inp["lang_masks"],
            inp["state"],
            inp["actions"],
            noise=inp["noise"],
            time=inp["time"],
        )
        assert (loss_split - loss_gen).abs().max().item() < 1e-5

        # Ensure non-zero alpha actually changes output vs base
        vt_fast = _run_fast_prefill_denoise(up, inp)
        assert (vt_fast - vt_base).abs().max().item() > 1e-3

        prefix_embs, prefix_pad, prefix_att = up.embed_prefix(
            inp["images"], inp["img_masks"], inp["lang_tokens"], inp["lang_masks"], state=inp["state"]
        )
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        _, kv = up.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(prefix_pad, prefix_att),
            position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        kv_t = tuple((layer.keys, layer.values) for layer in kv.layers)
        vt_cached = up.denoise_step(prefix_pad, kv_t, inp["noise"], inp["time"], state=inp["state"])
        assert (vt_fast - vt_cached).abs().max().item() < 1e-5
        # Also verify mutable DynamicCache path (prefix_len slicing for self-attn tap layers)
        vt_dyn = up.denoise_step(prefix_pad, kv, inp["noise"], inp["time"], state=inp["state"])
        assert (vt_fast - vt_dyn).abs().max().item() < 1e-5


def test_val_dir_cos_helper():
    """Verify `compute_val_dir_cos` returns +1.0 on identical, -1.0 on negated, and ignores static/padded anchors."""
    trainer = _load_fast_trainer_module()
    n, horizon, dim = 4, 30, 6
    t = torch.arange(horizon, dtype=torch.float32).view(1, horizon, 1)
    tgt = torch.zeros(n, horizon, dim)
    # Anchor 0 & 1: moving (~2.0 deg/step on arm joints)
    tgt[0, :, :5] = t * torch.tensor([1.5, -1.0, 0.8, 0.5, -0.4])
    tgt[1, :, :5] = t * torch.tensor([-0.6, 1.2, -1.1, 0.7, 0.9])
    # Anchor 2: static (0.05 deg/step -> norm ~0.11 <= 0.5)
    tgt[2, :, :5] = t * 0.05
    # Anchor 3: moving, but padded on steps 1..10
    tgt[3, :, :5] = t * 2.0

    is_pad = torch.zeros(n, horizon, dtype=torch.bool)
    is_pad[3, 1:11] = True

    # Identical -> +1.0
    assert abs(trainer.compute_val_dir_cos(tgt, tgt, is_pad) - 1.0) < 1e-5

    # Negated -> -1.0
    assert abs(trainer.compute_val_dir_cos(-tgt, tgt, is_pad) - (-1.0)) < 1e-5

    # Perturb static anchor (2) and padded anchor (3) wildly -> still +1.0!
    pred_noisy_static = tgt.clone()
    pred_noisy_static[2] = -10.0 * tgt[2]
    pred_noisy_static[3] = -tgt[3]
    assert abs(trainer.compute_val_dir_cos(pred_noisy_static, tgt, is_pad) - 1.0) < 1e-5

    # All-static returns 0.0 cleanly (no NaN)
    static_only = torch.zeros(2, horizon, dim)
    assert (
        trainer.compute_val_dir_cos(static_only, static_only, torch.zeros(2, horizon, dtype=torch.bool))
        == 0.0
    )


def test_multiframe_history_clamping_and_prepare_images_order():
    """Verify episode-boundary clamping in `build_history_indices` and `oldest -> newest` ordering in `prepare_images`."""
    trainer = _load_fast_trainer_module()
    # Two episodes: ep0 = [0..49] (start=0), ep1 = [50..99] (start=50)
    ep_start_idx = torch.cat([torch.zeros(50, dtype=torch.long), torch.full((50,), 50, dtype=torch.long)])
    query = torch.tensor([0, 10, 40, 50, 55, 70, 95], dtype=torch.long)

    # Single-frame passthrough
    h1 = trainer.build_history_indices(query, ep_start_idx, history_size=1, history_stride=15)
    assert len(h1) == 1 and torch.equal(h1[0], query)

    # Multi-frame (H=3, stride=15 -> offsets -30, -15, 0) clamped at episode start
    h3 = trainer.build_history_indices(query, ep_start_idx, history_size=3, history_stride=15)
    assert len(h3) == 3
    assert torch.equal(h3[0], torch.tensor([0, 0, 10, 50, 50, 50, 65]))  # oldest (t - 30)
    assert torch.equal(h3[1], torch.tensor([0, 0, 25, 50, 50, 55, 80]))  # middle (t - 15)
    assert torch.equal(h3[2], query)  # newest (t)
    # Never crosses from ep1 back into ep0
    for h_idx in h3:
        assert (h_idx[3:] >= 50).all()

    # Verify SmolVLAPolicy.prepare_images preserves oldest -> newest order even for H == 3 (T == C == 3!)
    cfg = _make_cfg(history_size=3, history_stride=15, resize_imgs_with_padding=(32, 32))
    policy = object.__new__(SmolVLAPolicy)
    nn.Module.__init__(policy)
    policy.config = cfg

    # Construct [B=1, T=3, C=3, H=32, W=32] where frame t has distinct constant value (0.0, 0.5, 1.0)
    hist_btchw = torch.zeros(1, 3, 3, 32, 32, dtype=torch.float32)
    hist_btchw[:, 0] = 0.0  # oldest -> -1.0 after SigLIP norm
    hist_btchw[:, 1] = 0.5  # middle ->  0.0 after SigLIP norm
    hist_btchw[:, 2] = 1.0  # newest -> +1.0 after SigLIP norm

    imgs, masks = policy.prepare_images({"observation.images.front.history": hist_btchw})
    assert len(imgs) == 3 and len(masks) == 3
    assert abs(imgs[0].mean().item() - (-1.0)) < 1e-5
    assert abs(imgs[1].mean().item() - 0.0) < 1e-5
    assert abs(imgs[2].mean().item() - 1.0) < 1e-5

    # Verify trainer CLI parsing for new flags & milestones
    args = trainer.parse_args(
        [
            "--output-dir",
            "/tmp/test_smolvla_out",
            "--use-visual-attn-res",
            "--history-size",
            "3",
            "--history-stride",
            "15",
            "--save-samples",
            "200000, 50000",
            "--save-minutes",
            "30, 15.5",
        ]
    )
    assert args.use_visual_attn_res is True
    assert args.history_size == 3
    assert args.history_stride == 15
    assert trainer._parse_int_milestones(args.save_samples) == [50000, 200000]
    assert trainer._parse_float_milestones(args.save_minutes) == [15.5, 30.0]


def test_evaluate_heldout_multiframe_and_val_dir_cos():
    """Run `evaluate_heldout` end-to-end on tiny CPU policy with H=3 history embeddings and verify `val_dir_cos`."""
    trainer = _load_fast_trainer_module()
    cfg = _make_cfg(
        chunk_size=30,
        n_action_steps=30,
        history_size=3,
        history_stride=15,
        use_visual_attn_res=True,
    )
    vla = _build_tiny_vla(cfg, seed=105)
    policy = object.__new__(SmolVLAPolicy)
    nn.Module.__init__(policy)
    policy.config = cfg
    policy.model = vla

    n_val = 4
    g = torch.Generator().manual_seed(106)
    val_embs_list = [torch.randn(n_val, 8, 32, generator=g) for _ in range(3)]
    val_states_pad = torch.randn(n_val, cfg.max_state_dim, generator=g)
    val_actions_phys = torch.cumsum(torch.randn(n_val, 30, 6, generator=g) * 2.0, dim=1)
    val_is_pad = torch.zeros(n_val, 30, dtype=torch.bool)
    lang_tokens_1 = torch.randint(0, 64, (1, 5), generator=g)
    lang_masks_1 = torch.ones(1, 5, dtype=torch.bool)
    act_mean = torch.zeros(6)
    act_std = torch.ones(6)

    vm = trainer.evaluate_heldout(
        policy,
        val_embs_list,
        val_states_pad,
        val_actions_phys,
        val_is_pad,
        lang_tokens_1,
        lang_masks_1,
        act_mean,
        act_std,
        eval_bs=2,
    )
    assert "val_dir_cos" in vm
    assert -1.0 <= vm["val_dir_cos"] <= 1.0
    assert vm["val_samples"] == n_val
    assert vm["val_first5"] >= 0.0
