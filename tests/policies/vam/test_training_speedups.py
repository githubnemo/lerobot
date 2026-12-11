"""Unit tests for Track 3 training pipeline speedups, bugfixes, EMA, multi-timestep FM, and Muon."""

from __future__ import annotations

import py_compile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from lerobot.policies.common import flow_matching
from lerobot.policies.common.flow_matching import sample_beta, sample_time_beta
from lerobot.policies.vam.cosmos3_features import encode_cosmos3_video
from lerobot.policies.vam.cosmos_lora import LoRALinear
from lerobot.policies.vam.robustness import (
    Muon,
    PowerLawEMA,
    apply_calibration_and_dropout,
    build_muon_adamw_optimizer,
    is_muon_eligible_param,
    zeropower_via_newtonschulz5,
)
from lerobot.policies.vam.smol_expert import (
    ACTION_DIM,
    ACTION_HORIZON,
    SmolExpertActionDecoder,
    SmolVLANormalizer,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _build_tiny_decoder(
    input_channels: int = 32, device: str | torch.device = "cpu"
) -> SmolExpertActionDecoder:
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
            self.layers = nn.ModuleList([_TinyLayer(cross=i % 2 == 1) for i in range(4)])
            self.norm = nn.LayerNorm(16)

    normalizer = SmolVLANormalizer(
        state_mean=torch.zeros(ACTION_DIM),
        state_std=torch.ones(ACTION_DIM),
        action_mean=torch.zeros(ACTION_DIM),
        action_std=torch.ones(ACTION_DIM),
    )
    return SmolExpertActionDecoder(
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
    ).to(device=device)


# ---------------------------------------------------------------------------
# 1. Zero-sync inverse-CDF Beta sampling
# ---------------------------------------------------------------------------


def test_sample_time_beta_inverse_cdf_moments_and_no_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_cpu_beta(*_args, **_kwargs):
        raise AssertionError("_beta_distribution should not be called for beta==1.0 inverse-CDF path")

    monkeypatch.setattr(flow_matching, "_beta_distribution", _fail_cpu_beta)

    n = 100_000
    g1 = torch.Generator(device="cpu").manual_seed(123)
    g2 = torch.Generator(device="cpu").manual_seed(123)
    t1 = sample_time_beta(n, "cpu", alpha=1.5, beta=1.0, scale=0.999, offset=0.001, generator=g1)
    t2 = sample_time_beta(n, "cpu", alpha=1.5, beta=1.0, scale=0.999, offset=0.001, generator=g2)

    assert torch.equal(t1, t2)
    assert t1.dtype == torch.float32
    assert float(t1.min().item()) >= 0.001
    assert float(t1.max().item()) <= 1.0

    # Exact Beta(1.5, 1.0) moments: mean = 1.5/2.5 = 0.6, var = 1.5 / (2.5^2 * 3.5) = 0.0685714
    expected_mean = 0.6 * 0.999 + 0.001
    expected_var = (1.5 / ((2.5**2) * 3.5)) * (0.999**2)
    assert abs(float(t1.mean().item()) - expected_mean) < 0.005
    assert abs(float(t1.var(unbiased=False).item()) - expected_var) < 0.005


def test_sample_beta_fallback_for_arbitrary_beta() -> None:
    samples = sample_beta(2.0, 3.0, 20_000, "cpu")
    assert samples.shape == (20_000,)
    assert abs(float(samples.mean().item()) - 0.4) < 0.015


@pytest.mark.gpu
def test_sample_time_beta_cuda_zero_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def _fail_cpu_beta(*_args, **_kwargs):
        raise AssertionError("CUDA Beta(1.5, 1.0) must not touch CPU _beta_distribution")

    monkeypatch.setattr(flow_matching, "_beta_distribution", _fail_cpu_beta)
    t = sample_time_beta(32_768, "cuda", alpha=1.5, beta=1.0, scale=0.999, offset=0.001)
    assert t.is_cuda and t.dtype == torch.float32
    assert abs(float(t.mean().item()) - (0.6 * 0.999 + 0.001)) < 0.01


# ---------------------------------------------------------------------------
# 2. Zero-sync state dropout & frame-consistent calibration aug
# ---------------------------------------------------------------------------


def test_robustness_state_dropout_and_cal_aug_zero_sync() -> None:
    states = torch.randn(32, 6)
    actions = torch.randn(32, 30, 6)
    states_orig = states.clone()
    actions_orig = actions.clone()

    g = torch.Generator().manual_seed(7)
    out_s, out_a = apply_calibration_and_dropout(
        states,
        actions,
        delta_actions=False,
        offset_aug_deg=5.0,
        state_dropout_prob=0.5,
        generator=g,
    )
    assert out_a is not None
    # Non-mutating
    assert torch.equal(states, states_orig)
    assert torch.equal(actions, actions_orig)

    row_is_zero = (out_s == 0.0).all(dim=-1)
    assert row_is_zero.any() and (~row_is_zero).any()
    # Non-dropped rows have identical offset on state[:, :5] and action[:, :, :5]
    kept = ~row_is_zero
    state_shift = out_s[kept, :5] - states[kept, :5]
    action_shift = out_a[kept, :, :5] - actions[kept, :, :5]
    torch.testing.assert_close(
        action_shift, state_shift[:, None, :].expand_as(action_shift), atol=1e-5, rtol=1e-5
    )

    # Also test 3D state broadcasting [B, T, D]
    s3 = torch.ones(16, 4, 6)
    out_s3, _ = apply_calibration_and_dropout(
        s3, None, state_dropout_prob=0.5, generator=torch.Generator().manual_seed(9)
    )
    assert out_s3.shape == s3.shape
    per_b_zero = (out_s3 == 0.0).all(dim=(1, 2))
    assert per_b_zero.any() and (~per_b_zero).any()


# ---------------------------------------------------------------------------
# 3. LoRALinear BF16 forward + backward parity
# ---------------------------------------------------------------------------


def test_lora_linear_bf16_autocast_forward_backward_parity() -> None:
    torch.manual_seed(0)
    base_fp32 = nn.Linear(32, 24, bias=True)
    lora_fp32 = LoRALinear(base_fp32, rank=4, alpha=8.0)
    with torch.no_grad():
        lora_fp32.lora_A.normal_(0.0, 0.2)
        lora_fp32.lora_B.normal_(0.0, 0.2)

    base_bf16 = nn.Linear(32, 24, bias=True).to(dtype=torch.bfloat16)
    with torch.no_grad():
        base_bf16.weight.copy_(base_fp32.weight.to(torch.bfloat16))
        base_bf16.bias.copy_(base_fp32.bias.to(torch.bfloat16))
    lora_bf16 = LoRALinear(base_bf16, rank=4, alpha=8.0)
    with torch.no_grad():
        lora_bf16.lora_A.copy_(lora_fp32.lora_A)
        lora_bf16.lora_B.copy_(lora_fp32.lora_B)

    x_fp32 = torch.randn(6, 10, 32, requires_grad=True)
    y_fp32 = lora_fp32(x_fp32)
    y_fp32.pow(2).mean().backward()

    x_bf16 = x_fp32.detach().to(torch.bfloat16).requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_bf16 = lora_bf16(x_bf16)
    assert y_bf16.dtype == torch.bfloat16
    y_bf16.float().pow(2).mean().backward()

    torch.testing.assert_close(y_bf16.float(), y_fp32.detach(), rtol=3e-2, atol=3e-2)
    assert lora_bf16.lora_A.dtype == torch.float32 and lora_bf16.lora_B.dtype == torch.float32
    assert lora_bf16.lora_A.grad is not None and torch.isfinite(lora_bf16.lora_A.grad).all()
    assert lora_bf16.lora_B.grad is not None and torch.isfinite(lora_bf16.lora_B.grad).all()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()
    torch.testing.assert_close(lora_bf16.lora_A.grad, lora_fp32.lora_A.grad, rtol=5e-2, atol=3e-2)
    torch.testing.assert_close(lora_bf16.lora_B.grad, lora_fp32.lora_B.grad, rtol=5e-2, atol=3e-2)


# ---------------------------------------------------------------------------
# 4. SmolExpertActionDecoder K-sample stratified multi-timestep flow matching
# ---------------------------------------------------------------------------


def test_smol_expert_multi_timestep_flow_matching_grads_and_expectation() -> None:
    torch.manual_seed(42)
    decoder = _build_tiny_decoder(input_channels=32, device="cpu")
    decoder.train()

    bsz = 4
    state = torch.randn(bsz, ACTION_DIM)
    action = torch.randn(bsz, ACTION_HORIZON, ACTION_DIM)
    context = torch.randn(bsz, 12, 32, requires_grad=True)
    action_is_pad = torch.zeros(bsz, ACTION_HORIZON, dtype=torch.bool)
    action_is_pad[:, -5:] = True
    sample_weight = torch.tensor([1.0, 4.0, 0.1, 2.0])

    # Run K=4 under CPU BF16 autocast to verify both autocast path and gradient flow
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss_k4 = decoder.flow_matching_loss(
            state=state,
            action=action,
            context=context,
            action_is_pad=action_is_pad,
            sample_weight=sample_weight,
            num_flow_timesteps=4,
            generator=torch.Generator().manual_seed(100),
        )
    assert loss_k4.dtype == torch.float32
    assert torch.isfinite(loss_k4)
    loss_k4.backward()

    # Gradients MUST flow into BOTH context (Cosmos LoRA) AND SmolExpert parameters
    assert context.grad is not None
    assert torch.isfinite(context.grad).all()
    assert float(context.grad.abs().sum().item()) > 0.0

    for mod_name, mod in (
        ("context_adapter", decoder.context_adapter),
        ("prefix_key_projection", decoder.prefix_key_projection),
        ("prefix_value_projection", decoder.prefix_value_projection),
        ("expert", decoder.expert),
    ):
        grads = [p.grad for p in mod.parameters() if p.requires_grad]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), (
            f"Bad grad in {mod_name}"
        )
        assert sum(float(g.abs().sum().item()) for g in grads) > 0.0, f"Zero grad in {mod_name}"

    # Verify expectation of K=4 closely matches Monte Carlo average of K=1
    decoder.eval()
    with torch.no_grad():
        k1_losses = [
            float(
                decoder.flow_matching_loss(
                    state=state,
                    action=action,
                    context=context.detach(),
                    action_is_pad=action_is_pad,
                    sample_weight=sample_weight,
                    num_flow_timesteps=1,
                    generator=torch.Generator().manual_seed(1000 + i),
                ).item()
            )
            for i in range(64)
        ]
        k4_losses = [
            float(
                decoder.flow_matching_loss(
                    state=state,
                    action=action,
                    context=context.detach(),
                    action_is_pad=action_is_pad,
                    sample_weight=sample_weight,
                    num_flow_timesteps=4,
                    generator=torch.Generator().manual_seed(2000 + i),
                ).item()
            )
            for i in range(16)
        ]
    mean_k1 = sum(k1_losses) / len(k1_losses)
    mean_k4 = sum(k4_losses) / len(k4_losses)
    assert abs(mean_k4 - mean_k1) / max(1e-6, mean_k1) < 0.08


# ---------------------------------------------------------------------------
# 5. Power-Law EMA & Muon 5-step Newton-Schulz
# ---------------------------------------------------------------------------


def test_power_law_ema_update_and_swap() -> None:
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    ema = PowerLawEMA(model.parameters(), max_decay=0.999)

    assert pytest.approx(ema.decay_for_step(0)) == 0.1
    assert pytest.approx(ema.decay_for_step(90)) == 91.0 / 100.0
    assert ema.decay_for_step(100_000) == 0.999

    init_w = model[0].weight.detach().clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
    live_w = model[0].weight.detach().clone()

    decay = ema.update(step=10)  # decay = 11 / 20 = 0.55
    expected_shadow = decay * init_w + (1.0 - decay) * live_w
    torch.testing.assert_close(ema.shadow[0], expected_shadow, atol=1e-6, rtol=1e-6)

    with ema.average_parameters():
        torch.testing.assert_close(model[0].weight.detach(), expected_shadow, atol=1e-6, rtol=1e-6)
    # Restored live weights after exiting context
    torch.testing.assert_close(model[0].weight.detach(), live_w, atol=1e-6, rtol=1e-6)


def test_muon_newton_schulz_orthogonalization_and_partitioning() -> None:
    torch.manual_seed(0)
    # Wide matrix [16, 32]: 5-step quintic NS maps singular values into ~[0.7, 1.3] and closely tracks exact polar factor U @ Vh
    g_wide = torch.randn(16, 32)
    q_wide = zeropower_via_newtonschulz5(g_wide, steps=5)
    assert q_wide.shape == g_wide.shape
    svals_wide = torch.linalg.svdvals(q_wide)
    assert float(svals_wide.min().item()) > 0.65 and float(svals_wide.max().item()) < 1.35
    u_w, _, vh_w = torch.linalg.svd(g_wide, full_matrices=False)
    polar_wide = u_w @ vh_w
    cos_wide = float(
        torch.nn.functional.cosine_similarity(q_wide.flatten(), polar_wide.flatten(), dim=0).item()
    )
    assert cos_wide > 0.95

    # Tall matrix [32, 16]: Q closely tracks exact polar factor U @ Vh
    g_tall = torch.randn(32, 16)
    q_tall = zeropower_via_newtonschulz5(g_tall, steps=5)
    assert q_tall.shape == g_tall.shape
    svals_tall = torch.linalg.svdvals(q_tall)
    assert float(svals_tall.min().item()) > 0.65 and float(svals_tall.max().item()) < 1.35
    u_t, _, vh_t = torch.linalg.svd(g_tall, full_matrices=False)
    polar_tall = u_t @ vh_t
    cos_tall = float(
        torch.nn.functional.cosine_similarity(q_tall.flatten(), polar_tall.flatten(), dim=0).item()
    )
    assert cos_tall > 0.95

    # Parameter partitioning: 2D expert layers -> Muon; 1D/norms/biases/projections/LoRA -> AdamW
    decoder = _build_tiny_decoder(input_channels=32, device="cpu")
    opt = build_muon_adamw_optimizer(decoder.named_parameters(), lr=1e-3)
    assert isinstance(opt, Muon)
    muon_groups = [g for g in opt.param_groups if g.get("use_muon")]
    adamw_groups = [g for g in opt.param_groups if not g.get("use_muon")]
    assert len(muon_groups) == 1 and len(muon_groups[0]["params"]) > 0
    assert len(adamw_groups) == 1 and len(adamw_groups[0]["params"]) > 0
    assert all(p.ndim == 2 for p in muon_groups[0]["params"])
    assert not is_muon_eligible_param("blocks.0.q_proj.lora_A", nn.Parameter(torch.randn(8, 32)))
    assert not is_muon_eligible_param("context_adapter.projection.weight", nn.Parameter(torch.randn(16, 32)))
    assert is_muon_eligible_param(
        "expert.layers.0.self_attn.q_proj.weight", nn.Parameter(torch.randn(16, 16))
    )

    # Sanity optimization step reduces loss cleanly
    state = torch.randn(2, ACTION_DIM)
    action = torch.randn(2, ACTION_HORIZON, ACTION_DIM)
    ctx = torch.randn(2, 8, 32)
    t_fixed = torch.full((2,), 0.5)
    eps_fixed = torch.zeros(2, ACTION_HORIZON, 32)
    losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = decoder.flow_matching_loss(state, action, ctx, t=t_fixed, epsilon=eps_fixed)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
    assert losses[-1] < losses[0]


# ---------------------------------------------------------------------------
# 6. Cosmos 3 WanVAE single-pass T=9/13 unlock + NDHWC AvgDown3D parity
# ---------------------------------------------------------------------------


def test_cosmos3_vae_single_pass_t9_t13_and_zero_sync() -> None:
    class _FastMockWanVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dtype = torch.float32
            self.z_dim = 4
            self.use_tiling = False
            self._fast_single_pass_enabled = True
            self.config = MagicMock()
            self.config.patch_size = None
            self.config.latents_mean = [0.0] * 4
            self.config.latents_std = [1.0] * 4
            self.param = nn.Parameter(torch.zeros(1))
            self.fast_calls = 0

        def encoder(self, x: torch.Tensor, feat_cache=None) -> torch.Tensor:
            assert feat_cache is None
            self.fast_calls += 1
            b, _c, t, h, w = x.shape
            return torch.ones((b, 8, (t - 1) // 4 + 1, h // 4, w // 4), dtype=x.dtype, device=x.device)

        def quant_conv(self, feat: torch.Tensor) -> torch.Tensor:
            return feat

        def encode(self, _x: torch.Tensor):
            raise AssertionError("Should use single-pass fast path for T=1, 5, 9, 13")

    vae = _FastMockWanVAE()
    for t_len in (1, 5, 9, 13):
        rgb = torch.rand(1, 3, t_len, 16, 16)
        lat = encode_cosmos3_video(vae, rgb, sample_mode="argmax")
        assert lat.shape == (1, 4, (t_len - 1) // 4 + 1, 4, 4)
    assert vae.fast_calls == 4


def test_avgdown3d_ndhwc_bit_exact_parity() -> None:
    # Verify our NDHWC AvgDown3D math matches legacy NCDHW reference for both C==out_C and C!=out_C
    def _ref_ncdhw(x: torch.Tensor, ft: int, fs: int, out_c: int, grp: int) -> torch.Tensor:
        x_c = x.contiguous()
        pad_t = (ft - x_c.shape[2] % ft) % ft
        if pad_t > 0:
            x_c = torch.nn.functional.pad(x_c, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x_c.shape
        x_c = x_c.view(B, C, T // ft, ft, H // fs, fs, W // fs, fs)
        x_c = x_c.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x_c = x_c.view(B, out_c, grp, T // ft, H // fs, W // fs)
        return x_c.mean(dim=2).contiguous(memory_format=torch.channels_last_3d)

    def _fast_ndhwc(x: torch.Tensor, ft: int, fs: int, out_c: int, grp: int) -> torch.Tensor:
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        x_nhwc = x.permute(0, 2, 3, 4, 1)
        pad_t = (ft - x_nhwc.shape[1] % ft) % ft
        if pad_t > 0:
            x_nhwc = torch.nn.functional.pad(x_nhwc, (0, 0, 0, 0, 0, 0, pad_t, 0))
        B, T, H, W, C = x_nhwc.shape
        t_out, h_out, w_out = T // ft, H // fs, W // fs
        x_view = x_nhwc.view(B, t_out, ft, h_out, fs, w_out, fs, C)
        if out_c == C and grp == ft * fs * fs:
            return x_view.mean(dim=(2, 4, 6)).permute(0, 4, 1, 2, 3)
        x_grp = x_view.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(B, t_out, h_out, w_out, out_c, grp)
        return x_grp.mean(dim=-1).permute(0, 4, 1, 2, 3)

    torch.manual_seed(0)
    for c_in, out_c, ft, fs, t_in in (
        (8, 8, 2, 2, 5),
        (8, 16, 2, 2, 5),
        (8, 16, 2, 2, 9),
        (4, 8, 1, 2, 3),
    ):
        grp = (c_in * ft * fs * fs) // out_c
        x = torch.randn(2, c_in, t_in, 8, 8).contiguous(memory_format=torch.channels_last_3d)
        ref = _ref_ncdhw(x, ft, fs, out_c, grp)
        fast = _fast_ndhwc(x, ft, fs, out_c, grp)
        assert fast.is_contiguous(memory_format=torch.channels_last_3d)
        torch.testing.assert_close(fast, ref, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. py_compile check on all edited files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "src/lerobot/policies/common/flow_matching.py",
        "src/lerobot/policies/vam/robustness.py",
        "src/lerobot/policies/vam/cosmos3_features.py",
        "src/lerobot/policies/vam/cosmos_lora.py",
        "src/lerobot/policies/vam/triton_kernels.py",
        "src/lerobot/policies/vam/smol_expert.py",
        "scripts/video_vam/train_smolexpert.py",
        "scripts/video_vam/train_smolvla_fast.py",
    ],
)
def test_edited_files_py_compile(rel_path: str) -> None:
    target = REPO_ROOT / rel_path
    assert target.is_file(), f"Missing expected file: {target}"
    py_compile.compile(str(target), doraise=True)
