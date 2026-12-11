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

"""Focused CPU tests for Track 4 direct Flow-Policy Live RL (LoRA-Flow-KTO)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.common.flow_rl import (
    FlowKTOConfig,
    FlowLoRALinear,
    FlowRefTrackedLinear,
    FlowRLTrainer,
    OnlineFlowRLBuffer,
    attach_flow_expert_lora,
    compute_executed_prefix_flow_error,
    compute_flow_kto_advantages,
    compute_flow_kto_loss,
    disable_flow_lora,
    load_flow_lora_adapter,
    merge_and_unload,
    reconstruct_executed_action_chunks,
    sample_exploration_noise,
    save_flow_lora_adapter,
)

# ---------------------------------------------------------------------------
# Lightweight Mock SmolVLA & Mock VideoVAM/SmolExpert Hierarchies
# ---------------------------------------------------------------------------


class _MockSelfAttn(nn.Module):
    def __init__(self, d_model: int, kv_dim: int | None = None) -> None:
        super().__init__()
        kv = d_model if kv_dim is None else kv_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(kv, kv, bias=False)
        self.v_proj = nn.Linear(kv, kv, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)


class _MockExpertLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.self_attn = _MockSelfAttn(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        # Explicitly access `.weight.dtype` just like smolvlm_with_expert.py & smol_expert.py
        h = h.to(dtype=self.self_attn.q_proj.weight.dtype)
        q = self.self_attn.q_proj(h)
        k = self.self_attn.k_proj(h)
        v = self.self_attn.v_proj(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        attn = torch.matmul(torch.softmax(scores, dim=-1), v)
        x = x + self.self_attn.o_proj(attn)
        return x + self.mlp(self.norm2(x))


class _MockSmolVLAPolicy(nn.Module):
    """Mimics ``SmolVLAPolicy.model.vlm_with_expert.lm_expert.layers`` + ``model.action_out_proj``."""

    def __init__(
        self,
        vis_dim: int = 16,
        state_dim: int = 24,
        d_model: int = 32,
        max_action_dim: int = 32,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vlm_with_expert = nn.Module()
        self.model.vlm_with_expert.vlm = nn.Linear(vis_dim, d_model)
        self.model.vlm_with_expert.lm_expert = nn.Module()
        self.model.vlm_with_expert.lm_expert.layers = nn.ModuleList(
            [_MockExpertLayer(d_model) for _ in range(num_layers)]
        )
        self.model.state_proj = nn.Linear(state_dim, d_model)
        self.model.action_in_proj = nn.Linear(max_action_dim, d_model)
        self.model.time_proj = nn.Linear(1, d_model)
        self.model.action_out_proj = nn.Linear(d_model, max_action_dim)

    def predict_flow_velocity(self, vis_emb: Tensor, state: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        vis_ctx = self.model.vlm_with_expert.vlm(vis_emb.float()).mean(dim=1, keepdim=True)
        st_ctx = self.model.state_proj(state.float()).unsqueeze(1)
        t_ctx = self.model.time_proj(t.float().unsqueeze(-1)).unsqueeze(1)
        h = self.model.action_in_proj(x_t.float()) + vis_ctx + st_ctx + t_ctx
        for layer in self.model.vlm_with_expert.lm_expert.layers:  # type: ignore[union-attr]
            h = layer(h)
        return self.model.action_out_proj(h.to(dtype=self.model.action_out_proj.weight.dtype))


class _MockVideoVAMPolicy(nn.Module):
    """Mimics ``VideoVAMPolicy.decoder.expert.layers`` + ``decoder.action_out_proj``."""

    def __init__(
        self,
        vis_dim: int = 16,
        state_dim: int = 24,
        d_model: int = 32,
        max_action_dim: int = 32,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.extractor = nn.Linear(vis_dim, vis_dim)
        self.decoder = nn.Module()
        self.decoder.context_adapter = nn.Linear(vis_dim, d_model)
        self.decoder.state_proj = nn.Linear(state_dim, d_model)
        self.decoder.action_in_proj = nn.Linear(max_action_dim, d_model)
        self.decoder.time_proj = nn.Linear(1, d_model)
        self.decoder.expert = nn.Module()
        self.decoder.expert.layers = nn.ModuleList([_MockExpertLayer(d_model) for _ in range(num_layers)])
        self.decoder.action_out_proj = nn.Linear(d_model, max_action_dim)

    def predict_flow_velocity(self, vis_emb: Tensor, state: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        vis_ctx = self.decoder.context_adapter(vis_emb.float()).mean(dim=1, keepdim=True)
        st_ctx = self.decoder.state_proj(state.float()).unsqueeze(1)
        t_ctx = self.decoder.time_proj(t.float().unsqueeze(-1)).unsqueeze(1)
        h = self.decoder.action_in_proj(x_t.float()) + vis_ctx + st_ctx + t_ctx
        for layer in self.decoder.expert.layers:  # type: ignore[union-attr]
            h = layer(h)
        return self.decoder.action_out_proj(h.to(dtype=self.decoder.action_out_proj.weight.dtype))


# ---------------------------------------------------------------------------
# Test 1: LoRA Attachment, Disable Parity, Merge Parity (SmolVLA & SmolExpert)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy_cls,expected_kind", [(_MockSmolVLAPolicy, "smolvla"), (_MockVideoVAMPolicy, "video_vam")]
)
@pytest.mark.parametrize("train_action_out", [True, False])
def test_lora_attach_disable_and_merge_parity(
    policy_cls: type[nn.Module],
    expected_kind: str,
    train_action_out: bool,
) -> None:
    torch.manual_seed(0)
    policy = policy_cls()
    vis = torch.randn(2, 4, 16)
    state = torch.randn(2, 24)
    x_t = torch.randn(2, 16, 32)
    t = torch.tensor([0.25, 0.75])

    with torch.no_grad():
        base_out = policy.predict_flow_velocity(vis, state, x_t, t)  # type: ignore[operator]

    base_state_keys = set(policy.state_dict().keys())
    handle = attach_flow_expert_lora(policy, r=4, alpha=8.0, train_action_out=train_action_out)

    assert handle.policy_kind == expected_kind
    assert len(handle.lora_modules) == 2 * 4  # 2 layers x {q,k,v,o}_proj
    assert (handle.action_out_module is not None) == train_action_out

    # Non-target modules must remain strictly frozen
    for name, param in policy.named_parameters():
        is_lora = name.endswith(".lora_A") or name.endswith(".lora_B")
        is_action_out = train_action_out and "action_out_proj.linear." in name
        assert param.requires_grad == (is_lora or is_action_out), f"Unexpected requires_grad on {name}"

    # Step 0 must be BIT-IDENTICAL to base policy (lora_B == 0)
    with torch.no_grad():
        step0_out = policy.predict_flow_velocity(vis, state, x_t, t)  # type: ignore[operator]
    assert torch.equal(base_out, step0_out)

    # Perturb LoRA B and (if enabled) action_out_proj weights
    with torch.no_grad():
        for mod in handle.lora_modules.values():
            mod.lora_B.normal_(0.0, 0.1)
        if handle.action_out_module is not None:
            _, out_mod = handle.action_out_module
            out_mod.linear.weight.add_(0.05)
            if out_mod.linear.bias is not None:
                out_mod.linear.bias.add_(0.02)

        adapted_out = policy.predict_flow_velocity(vis, state, x_t, t)  # type: ignore[operator]
        with disable_flow_lora(policy):
            ref_out = policy.predict_flow_velocity(vis, state, x_t, t)  # type: ignore[operator]
        after_ctx_out = policy.predict_flow_velocity(vis, state, x_t, t)  # type: ignore[operator]

    # Output changed after adapter update, disable_flow_lora recovers exact base v_ref
    assert (adapted_out - base_out).abs().max().item() > 1e-3
    assert (ref_out - base_out).abs().max().item() < 1e-6
    assert torch.equal(adapted_out, after_ctx_out)

    # Merge and unload must match adapted_out (< 1e-5) and restore original nn.Linear keys
    merge_and_unload(policy)
    assert not any(isinstance(m, (FlowLoRALinear, FlowRefTrackedLinear)) for m in policy.modules())
    assert set(policy.state_dict().keys()) == base_state_keys
    with torch.no_grad():
        merged_out = policy.predict_flow_velocity(vis, state, x_t, t)  # type: ignore[operator]
    assert (merged_out - adapted_out).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# Test 2: Step-0 v_theta == v_ref => Delta_theta == 0, loss_kl == 0
# ---------------------------------------------------------------------------


def test_step0_zero_kl_and_zero_delta() -> None:
    torch.manual_seed(1)
    policy = _MockSmolVLAPolicy()
    attach_flow_expert_lora(policy, r=4, alpha=8.0, train_action_out=True)

    vis = torch.randn(4, 4, 16)
    state = torch.randn(4, 24)
    x_t = torch.randn(4, 20, 32)
    u_t = torch.randn(4, 20, 32)
    t = torch.rand(4)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])

    with torch.no_grad(), disable_flow_lora(policy):
        v_ref = policy.predict_flow_velocity(vis, state, x_t, t)
    v_theta = policy.predict_flow_velocity(vis, state, x_t, t)

    assert torch.equal(v_theta, v_ref)
    loss, metrics = compute_flow_kto_loss(v_theta, v_ref, u_t, rewards, config=FlowKTOConfig())
    assert loss.requires_grad
    assert metrics["loss_kl"] == 0.0
    assert metrics["kl_rms_deg_proxy"] == 0.0
    assert abs(metrics["mean_ell_theta"] - metrics["mean_ell_ref"]) < 1e-7


# ---------------------------------------------------------------------------
# Test 3: Bounded Flow-KTO Negative Gradient Saturation
# ---------------------------------------------------------------------------


def test_flow_kto_negative_gradient_strictly_saturates() -> None:
    """As ell_theta - ell_ref grows from 0 -> 5 -> 20, |d(loss_neg)/d(ell_theta)| strictly decays -> 0."""
    cfg = FlowKTOConfig(beta=1.5, lambda_neg=0.20, real_action_dim=6)
    ell_ref = torch.tensor([1.0])
    w_neg = torch.tensor([0.10])

    grad_mags: list[float] = []
    for gap in (0.0, 5.0, 20.0):
        ell_theta = torch.tensor([1.0 + gap], requires_grad=True)
        delta_theta = -cfg.beta * (ell_theta - ell_ref)
        loss_neg = (w_neg * F.softplus(delta_theta)).mean()
        loss_neg.backward()
        assert ell_theta.grad is not None
        grad_val = float(ell_theta.grad.item())
        # Gradient w.r.t. ell_theta is negative (pushes ell_theta up) and equals -w_neg * beta * sigmoid(delta)
        expected = -float(w_neg.item()) * cfg.beta * float(torch.sigmoid(delta_theta).item())
        assert abs(grad_val - expected) < 1e-7
        grad_mags.append(abs(grad_val))

    assert grad_mags[0] > grad_mags[1] > grad_mags[2]
    assert grad_mags[0] > 0.05
    assert grad_mags[1] < 1e-3
    assert grad_mags[2] < 1e-10

    # Also verify through compute_flow_kto_loss end-to-end with negative-only perturbation
    grads_v: list[float] = []
    u_t = torch.zeros(2, 12, 32)
    v_ref = torch.zeros(2, 12, 32)
    rewards = torch.tensor([1.0, 0.0])  # sample 0 pos, sample 1 neg (A_1 = -0.5)
    for err_scale in (0.0, 2.5, 5.0):
        # Sample 1 has ell_theta = err_scale^2 (0, 6.25, 25.0) while ell_ref = 0
        v_th = torch.zeros(2, 12, 32)
        v_th[1, :, :6] = err_scale
        v_th.requires_grad_(True)
        # Isolate loss_neg by setting lambda_kl=0 and evaluating gradient on sample 1 only
        _, _ = compute_flow_kto_loss(
            v_th, v_ref, u_t, rewards, config=FlowKTOConfig(beta=1.5, lambda_neg=0.2, lambda_kl=0.0)
        )
        loss, _ = compute_flow_kto_loss(
            v_th, v_ref, u_t, rewards, config=FlowKTOConfig(beta=1.5, lambda_neg=0.2, lambda_kl=0.0)
        )
        loss.backward()
        assert v_th.grad is not None
        grads_v.append(float(v_th.grad[1, :, :6].norm().item()))

    # At err_scale=2.5 (ell=6.25), delta=-9.375; at err_scale=5.0 (ell=25), delta=-37.5 -> grad -> 0
    assert grads_v[2] < grads_v[1] < 1e-3


# ---------------------------------------------------------------------------
# Test 4: Zero-Success Safety & Human DAgger Intervention Weighting
# ---------------------------------------------------------------------------


def test_zero_success_safety_and_dagger_interventions() -> None:
    cfg = FlowKTOConfig(min_pos_weight=0.25, lambda_neg=0.20, lambda_demo=0.50, lambda_kl=0.15)
    rewards_all_zero = torch.zeros(6)
    adv, w_pos, w_neg = compute_flow_kto_advantages(rewards_all_zero, config=cfg)

    assert torch.equal(adv, torch.zeros(6))
    assert torch.equal(w_pos, torch.zeros(6))
    assert torch.equal(w_neg, torch.zeros(6))

    # End-to-end loss with all R=0: online loss_pos and loss_neg are exact 0 and produce zero gradient
    v_th = torch.randn(6, 15, 32, requires_grad=True)
    v_ref = v_th.detach().clone() + 0.3
    u_t = torch.randn(6, 15, 32)
    v_th_demo = torch.randn(4, 15, 32, requires_grad=True)
    v_ref_demo = v_th_demo.detach().clone()
    u_t_demo = torch.randn(4, 15, 32)

    loss_no_kl, metrics = compute_flow_kto_loss(
        v_th,
        v_ref,
        u_t,
        rewards_all_zero,
        v_theta_demo=v_th_demo,
        v_ref_demo=v_ref_demo,
        u_t_demo=u_t_demo,
        config=FlowKTOConfig(lambda_kl=0.0, lambda_demo=0.50),
    )
    assert metrics["loss_pos"] == 0.0
    assert metrics["loss_neg"] == 0.0
    assert metrics["n_pos"] == 0.0
    assert metrics["n_neg"] == 0.0
    assert metrics["loss_demo"] > 0.0
    loss_no_kl.backward()
    assert v_th.grad is not None and torch.equal(v_th.grad, torch.zeros_like(v_th))
    assert v_th_demo.grad is not None and v_th_demo.grad.abs().sum().item() > 0.0

    # Human DAgger intervention steps get w_pos = 1.0 directly and w_neg = 0.0 even when R=0
    inter = torch.tensor([True, False, False, False, False, False])
    _, w_pos_i, w_neg_i = compute_flow_kto_advantages(rewards_all_zero, is_intervention=inter, config=cfg)
    assert float(w_pos_i[0].item()) == 1.0
    assert float(w_neg_i[0].item()) == 0.0
    assert torch.equal(w_pos_i[1:], torch.zeros(5))


# ---------------------------------------------------------------------------
# Test 5: Executed-Prefix Mask m_h & Real-Action-Dim [:6] Slicing
# ---------------------------------------------------------------------------


def test_executed_prefix_mask_and_real_action_dim_slicing() -> None:
    torch.manual_seed(2)
    cfg = FlowKTOConfig(real_action_dim=6, exec_prefix_len=12, tail_weight=0.25)

    v_th = torch.randn(4, 30, 32)
    v_ref = torch.randn(4, 30, 32)
    u_t = torch.randn(4, 30, 32)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    action_is_pad = torch.zeros(4, 30, dtype=torch.bool)
    action_is_pad[0, 20:] = True  # tail padded

    ell_a = compute_executed_prefix_flow_error(
        v_th, u_t, real_action_dim=6, exec_prefix_len=12, tail_weight=0.25, action_is_pad=action_is_pad
    )
    loss_a, metrics_a = compute_flow_kto_loss(
        v_th, v_ref, u_t, rewards, action_is_pad=action_is_pad, config=cfg
    )

    # Massively corrupt padded dims 6:32 -> must produce EXACT 0.0 change in ell_theta and loss_kl!
    v_th_mod = v_th.clone()
    v_ref_mod = v_ref.clone()
    u_t_mod = u_t.clone()
    v_th_mod[:, :, 6:] += 12345.0
    v_ref_mod[:, :, 6:] -= 67890.0
    u_t_mod[:, :, 6:] += 99999.0

    ell_b = compute_executed_prefix_flow_error(
        v_th_mod,
        u_t_mod,
        real_action_dim=6,
        exec_prefix_len=12,
        tail_weight=0.25,
        action_is_pad=action_is_pad,
    )
    loss_b, metrics_b = compute_flow_kto_loss(
        v_th_mod, v_ref_mod, u_t_mod, rewards, action_is_pad=action_is_pad, config=cfg
    )

    assert torch.equal(ell_a, ell_b)
    assert float((loss_a - loss_b).abs().item()) == 0.0
    assert metrics_a["loss_kl"] == metrics_b["loss_kl"]
    assert metrics_a["loss_pos"] == metrics_b["loss_pos"]
    assert metrics_a["loss_neg"] == metrics_b["loss_neg"]

    # Verify exact prefix vs tail weighting: unit error on prefix vs unit error on tail -> ratio 1.0 / 0.25 = 4x
    zeros = torch.zeros(1, 20, 32)
    err_prefix = torch.zeros(1, 20, 32)
    err_prefix[0, 0, :6] = 1.0  # h=0 < 12 -> weight 1.0
    err_tail = torch.zeros(1, 20, 32)
    err_tail[0, 15, :6] = 1.0  # h=15 >= 12 -> weight 0.25
    e_p = compute_executed_prefix_flow_error(
        err_prefix, zeros, real_action_dim=6, exec_prefix_len=12, tail_weight=0.25
    )
    e_t = compute_executed_prefix_flow_error(
        err_tail, zeros, real_action_dim=6, exec_prefix_len=12, tail_weight=0.25
    )
    assert abs(float((e_p / e_t).item()) - 4.0) < 1e-6

    # Verify action_is_pad=True zeroes out padded timesteps completely
    err_pad = torch.zeros(1, 20, 32)
    err_pad[0, 18:, :6] = 999.0
    pad_m = torch.zeros(1, 20, dtype=torch.bool)
    pad_m[0, 18:] = True
    e_pad = compute_executed_prefix_flow_error(err_pad, zeros, real_action_dim=6, action_is_pad=pad_m)
    assert float(e_pad.item()) == 0.0

    # Verify executed-tape chunk reconstruction
    tape = torch.arange(10 * 6, dtype=torch.float32).reshape(10, 6)
    chunks, is_pad = reconstruct_executed_action_chunks(tape, horizon=4, frame_indices=[0, 8])
    assert chunks.shape == (2, 4, 6)
    assert not is_pad[0].any()
    assert torch.equal(chunks[0], tape[0:4])
    assert is_pad[1].tolist() == [False, False, True, True]
    assert torch.equal(chunks[1, :2], tape[8:10])
    assert torch.equal(chunks[1, 2], tape[-1])
    assert torch.equal(chunks[1, 3], tape[-1])


# ---------------------------------------------------------------------------
# Test 6: Full Multi-Step Trainer Convergence, Pointer Invariance & Adapter Save/Reload
# ---------------------------------------------------------------------------


def test_full_trainer_convergence_pointer_invariance_and_adapter_reload(tmp_path: Path) -> None:
    torch.manual_seed(42)
    base_policy = _MockVideoVAMPolicy(vis_dim=16, state_dim=24, d_model=32, max_action_dim=32, num_layers=2)
    fresh_policy = copy.deepcopy(base_policy)

    handle = attach_flow_expert_lora(base_policy, r=8, alpha=16.0, train_action_out=True)
    initial_ptrs = handle.param_data_ptrs()

    buf = OnlineFlowRLBuffer(storage_device="cpu", vis_dtype=torch.float32)

    # Consistent positive target pattern & distinct negative pattern
    t_len = 24
    horizon = 16
    vis_pos = torch.ones(8, 4, 16) * 0.8
    st_pos = torch.ones(8, 24) * 0.4
    act_pos_tape = torch.zeros(t_len, 32)
    act_pos_tape[:, :6] = 1.25

    vis_neg = torch.ones(8, 4, 16) * -0.8
    st_neg = torch.ones(8, 24) * -0.4
    act_neg_tape = torch.zeros(t_len, 32)
    act_neg_tape[:, :6] = -1.25

    idx = list(range(0, t_len, 3))
    buf.add_demo_episode(
        cached_vis_emb=vis_pos, states=st_pos, actions_tape=act_pos_tape, frame_indices=idx, horizon=horizon
    )
    buf.add_episode(
        cached_vis_emb=vis_pos,
        states=st_pos,
        actions_tape=act_pos_tape,
        frame_indices=idx,
        horizon=horizon,
        reward=1.0,
        group_id="g0",
    )
    buf.add_episode(
        cached_vis_emb=vis_neg,
        states=st_neg,
        actions_tape=act_neg_tape,
        frame_indices=idx,
        horizon=horizon,
        reward=0.0,
        group_id="g0",
    )

    # Measure initial flow error on positive episode
    def _eval_pos_flow_mse(pol: nn.Module) -> float:
        gen = torch.Generator().manual_seed(999)
        chunks, is_pad = reconstruct_executed_action_chunks(act_pos_tape, horizon, frame_indices=idx)
        noise = torch.randn(chunks.shape, generator=gen)
        t_val = torch.full((chunks.shape[0],), 0.5)
        x_t = 0.5 * chunks + 0.5 * noise
        u_t = noise - chunks
        with torch.no_grad():
            v_pred = pol.predict_flow_velocity(vis_pos, st_pos, x_t, t_val)  # type: ignore[operator]
        return float(
            compute_executed_prefix_flow_error(v_pred, u_t, real_action_dim=6, action_is_pad=is_pad)
            .mean()
            .item()
        )

    mse_before = _eval_pos_flow_mse(base_policy)

    trainer = FlowRLTrainer(
        base_policy,
        handle,
        buf,
        config=FlowKTOConfig(real_action_dim=6, exec_prefix_len=8, lambda_kl=0.15, lambda_demo=0.50),
        lr=3e-3,
        weight_decay=1e-2,
        seed=42,
    )
    stats = trainer.update(num_steps=40, batch_size=8, use_amp=False)

    mse_after = _eval_pos_flow_mse(base_policy)

    # Positive episode flow loss must drop significantly while KL stays tightly bounded
    assert mse_after < 0.65 * mse_before, (
        f"Expected flow MSE drop: before={mse_before:.4f}, after={mse_after:.4f}"
    )
    assert stats["loss_kl"] < 1.5
    assert stats["update_s"] > 0.0
    assert stats["total_update_steps"] == 40.0

    # CUDA-graph safety: every trainable parameter keeps its exact storage address across AdamW.step()
    assert handle.param_data_ptrs() == initial_ptrs

    # Save LoRA adapter -> reload onto fresh base policy -> BIT-EXACT output match
    adapter_file = save_flow_lora_adapter(base_policy, tmp_path / "adapter.safetensors")
    assert adapter_file.is_file()

    load_flow_lora_adapter(fresh_policy, adapter_file)
    x_probe = torch.randn(2, horizon, 32)
    t_probe = torch.tensor([0.3, 0.7])
    with torch.no_grad():
        out_orig = base_policy.predict_flow_velocity(vis_pos[:2], st_pos[:2], x_probe, t_probe)
        out_reloaded = fresh_policy.predict_flow_velocity(vis_pos[:2], st_pos[:2], x_probe, t_probe)
    assert torch.equal(out_orig, out_reloaded)

    # Demo cache save / load round-trip
    demo_cache_file = buf.save_demo_cache(tmp_path / "demo_cache.pt")
    buf2 = OnlineFlowRLBuffer(storage_device="cpu", vis_dtype=torch.float32)
    assert buf2.load_demo_cache(demo_cache_file) == 1
    assert buf2.num_demo_samples == buf.num_demo_samples

    # Exploration noise temperature helper
    gen1 = torch.Generator().manual_seed(7)
    gen2 = torch.Generator().manual_seed(7)
    n_eval = sample_exploration_noise((4, 30, 32), "cpu", tau=1.0, generator=gen1)
    n_exp = sample_exploration_noise((4, 30, 32), "cpu", tau=1.10, generator=gen2)
    assert torch.allclose(n_exp, 1.10 * n_eval, atol=1e-6)


# ---------------------------------------------------------------------------
# Test 7: Offline Dry-Run CLI Runner Smoke Test (Zero Hardware)
# ---------------------------------------------------------------------------


def test_run_live_flow_rl_dry_run_offline_cli(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "video_vam" / "run_live_flow_rl.py"
    spec = importlib.util.spec_from_file_location("run_live_flow_rl", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    save_dir = tmp_path / "live_rl_out"
    rc = mod.main(
        [
            "--policy-path",
            "synthetic",
            "--policy-type",
            "smolvla",
            "--dry-run-offline",
            "--offline-episodes",
            "3",
            "--update-steps",
            "4",
            "--batch-size",
            "6",
            "--device",
            "cpu",
            "--save-dir",
            str(save_dir),
            "--export-merged",
        ]
    )
    assert rc == 0
    assert (save_dir / "flow_lora_adapter.safetensors").is_file()
    assert (save_dir / "flow_lora_adapter.json").is_file()
    assert (save_dir / "metrics.jsonl").is_file()
    assert (save_dir / "merged_checkpoint" / "model.safetensors").is_file()
    lines = (save_dir / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3
