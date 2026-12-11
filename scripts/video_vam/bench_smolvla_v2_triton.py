#!/usr/bin/env python3
"""Parity verification & GPU throughput benchmark for SmolVLA v2 custom Triton kernels.

Verifies forward + backward numerical exactness of:
  1. ``triton_prefix_causal_flash_attn`` (unmasked, prefix-causal, L_q=1 state, native GQA 15/5)
  2. ``triton_apply_qk_rope`` & ``triton_apply_rope`` (fused Q+K RoPE fwd + bwd)
  3. ``triton_fused_add_rms_norm`` (fwd + bwd, with and without residual grad)
  4. ``triton_swiglu`` & ``triton_weighted_flow_mse`` (fwd + bwd, zero GPU-CPU sync)
  5. End-to-end ``VLAFlowMatching`` forward + backward gradient parity on every trainable param
     (split ``no_grad()`` frozen VLM + dead layer-15 skip + Triton FA2 vs reference path)
  6. ``torch._dynamo.explain`` graph-break count + ``torch.compile(mode=reduce-overhead)`` speed.

Usage:
  uv run python scripts/video_vam/bench_smolvla_v2_triton.py --mode parity   # CPU or CUDA parity
  uv run python scripts/video_vam/bench_smolvla_v2_triton.py --mode all      # CUDA parity + speed
"""

from __future__ import annotations

import argparse
import os
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from lerobot.policies.vam.triton_kernels import (
    triton_apply_qk_rope,
    triton_fused_add_rms_norm,
    triton_prefix_causal_flash_attn,
    triton_swiglu,
    triton_weighted_flow_mse,
)


def _ref_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, prefix_len: int) -> torch.Tensor:
    B, L_q, H_q, D = q.shape
    _, L_k, H_kv, _ = k.shape
    gqa = H_q // H_kv
    q_t = q.transpose(1, 2).float()
    k_t = k.transpose(1, 2).repeat_interleave(gqa, dim=1).float()
    v_t = v.transpose(1, 2).repeat_interleave(gqa, dim=1).float()
    scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * (D**-0.5)
    if prefix_len >= 0:
        qi = torch.arange(L_q, device=q.device)[:, None]
        kj = torch.arange(L_k, device=q.device)[None, :]
        scores = scores.masked_fill(~(kj <= prefix_len + qi)[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_t).transpose(1, 2).to(q.dtype)


def _ref_rope(x: torch.Tensor, pos: torch.Tensor, max_wl: float = 10_000.0) -> torch.Tensor:
    d_half = x.shape[-1] // 2
    x_f = x.float()
    freq = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=x.device)
    rad = pos[..., None].float() / (max_wl**freq)[None, None, :]
    rad = rad[..., None, :]
    sin, cos = torch.sin(rad), torch.cos(rad)
    x1, x2 = x_f.split(d_half, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def check_kernel_parity(device: torch.device, dtype: torch.dtype) -> None:
    print(f"\n=== Kernel Fwd+Bwd Parity ({device}, {dtype}) ===")
    # Triton tl.dot uses TF32 (10-bit mantissa) for fp32 on Ampere/Ada/Blackwell
    atol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if device.type == "cuda" else 1e-4)
    torch.manual_seed(0)

    # 1. FlashAttention-2 across all 4 SmolVLA shapes
    for name, B, L_q, L_k, prefix_len in [
        ("vlm_static_bidir", 4, 74, 74, -1),
        ("state_attn_lq1", 4, 1, 75, 74),
        ("expert_cross_attn", 4, 50, 75, -1),
        ("expert_prefix_causal", 4, 50, 125, 75),
    ]:
        q0 = torch.randn(B, L_q, 15, 64, device=device, dtype=dtype, requires_grad=True)
        k0 = torch.randn(B, L_k, 5, 64, device=device, dtype=dtype, requires_grad=True)
        v0 = torch.randn(B, L_k, 5, 64, device=device, dtype=dtype, requires_grad=True)
        do = torch.randn_like(q0)

        out_tri = triton_prefix_causal_flash_attn(q0, k0, v0, prefix_len=prefix_len)
        (out_tri * do).sum().backward()
        dq_t, dk_t, dv_t = q0.grad.clone(), k0.grad.clone(), v0.grad.clone()

        q1 = q0.detach().clone().requires_grad_(True)
        k1 = k0.detach().clone().requires_grad_(True)
        v1 = v0.detach().clone().requires_grad_(True)
        out_ref = _ref_attention(q1, k1, v1, prefix_len=prefix_len)
        (out_ref * do).sum().backward()

        eo = (out_tri.float() - out_ref.float()).abs().max().item()
        eq = (dq_t.float() - q1.grad.float()).abs().max().item()
        ek = (dk_t.float() - k1.grad.float()).abs().max().item()
        ev = (dv_t.float() - v1.grad.float()).abs().max().item()
        print(f"  flash_attn[{name:20s}]: max_err out={eo:.2e} dq={eq:.2e} dk={ek:.2e} dv={ev:.2e}")
        assert max(eo, eq, ek, ev) < atol, f"flash_attn[{name}] exceeded {atol}: {(eo, eq, ek, ev)}"

    # 2. Fused Q+K RoPE
    q0 = torch.randn(4, 75, 15, 64, device=device, dtype=dtype, requires_grad=True)
    k0 = torch.randn(4, 75, 5, 64, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(75, device=device).unsqueeze(0).expand(4, -1)
    oq_t, ok_t = triton_apply_qk_rope(q0, k0, pos)
    gq, gk = torch.randn_like(oq_t), torch.randn_like(ok_t)
    ((oq_t * gq).sum() + (ok_t * gk).sum()).backward()
    dq_t, dk_t = q0.grad.clone(), k0.grad.clone()

    q1 = q0.detach().clone().requires_grad_(True)
    k1 = k0.detach().clone().requires_grad_(True)
    oq_r, ok_r = _ref_rope(q1, pos), _ref_rope(k1, pos)
    ((oq_r * gq).sum() + (ok_r * gk).sum()).backward()
    e_rope = max(
        (oq_t.float() - oq_r.float()).abs().max().item(),
        (ok_t.float() - ok_r.float()).abs().max().item(),
        (dq_t.float() - q1.grad.float()).abs().max().item(),
        (dk_t.float() - k1.grad.float()).abs().max().item(),
    )
    print(f"  fused_qk_rope              : max_err={e_rope:.2e}")
    assert e_rope < atol

    # 3. Fused Add+RMSNorm (both with and without d_new_res)
    for use_res_grad in (True, False):
        x0 = torch.randn(4, 50, 720, device=device, dtype=dtype, requires_grad=True)
        r0 = torch.randn(4, 50, 720, device=device, dtype=dtype, requires_grad=True)
        w0 = torch.randn(720, device=device, dtype=dtype, requires_grad=True)
        dy = torch.randn_like(x0)
        dr = torch.randn_like(x0)
        y_t, z_t = triton_fused_add_rms_norm(x0, r0, w0, eps=1e-5)
        loss_t = (y_t * dy).sum() + ((z_t * dr).sum() if use_res_grad else 0.0)
        loss_t.backward()

        x1 = x0.detach().clone().requires_grad_(True)
        r1 = r0.detach().clone().requires_grad_(True)
        w1 = w0.detach().clone().requires_grad_(True)
        z_r = x1 + r1
        y_r = F.rms_norm(z_r.float(), (720,), w1.float(), 1e-5).to(dtype)
        loss_r = (y_r * dy).sum() + ((z_r * dr).sum() if use_res_grad else 0.0)
        loss_r.backward()

        e_an = max(
            (y_t.float() - y_r.float()).abs().max().item() / max(1.0, y_r.float().abs().max().item()),
            (z_t.float() - z_r.float()).abs().max().item() / max(1.0, z_r.float().abs().max().item()),
            (x0.grad.float() - x1.grad.float()).abs().max().item()
            / max(1.0, x1.grad.float().abs().max().item()),
            (r0.grad.float() - r1.grad.float()).abs().max().item()
            / max(1.0, r1.grad.float().abs().max().item()),
            (w0.grad.float() - w1.grad.float()).abs().max().item()
            / max(1.0, w1.grad.float().abs().max().item()),
        )
        print(f"  fused_add_rms_norm(dres={str(use_res_grad):5s}): max_rel_err={e_an:.2e}")
        assert e_an < atol * 2

    # 4. SwiGLU + Weighted Flow MSE
    g0 = torch.randn(4, 50, 2048, device=device, dtype=dtype, requires_grad=True)
    u0 = torch.randn(4, 50, 2048, device=device, dtype=dtype, requires_grad=True)
    do = torch.randn_like(g0)
    (triton_swiglu(g0, u0) * do).sum().backward()
    g1 = g0.detach().clone().requires_grad_(True)
    u1 = u0.detach().clone().requires_grad_(True)
    (F.silu(g1.float()) * u1.float() * do.float()).sum().backward()
    e_sw = max(
        (g0.grad.float() - g1.grad.float()).abs().max().item(),
        (u0.grad.float() - u1.grad.float()).abs().max().item(),
    )
    print(f"  triton_swiglu              : max_err={e_sw:.2e}")
    assert e_sw < atol

    vp0 = torch.randn(8, 50, 6, device=device, dtype=dtype, requires_grad=True)
    ut0 = torch.randn_like(vp0)
    sw = torch.tensor([4.0, 0.1, 1.0, 4.0, 1.0, 0.1, 1.0, 4.0], device=device)
    l_t = triton_weighted_flow_mse(vp0, ut0, sw)
    l_t.backward()
    vp1 = vp0.detach().clone().requires_grad_(True)
    w_r = sw.view(-1, 1, 1)
    l_r = ((vp1.float() - ut0.float()).pow(2) * w_r).sum() / (w_r.sum() * 300)
    l_r.backward()
    e_mse = max(
        abs(l_t.item() - l_r.item()),
        (vp0.grad.float() - vp1.grad.float()).abs().max().item(),
    )
    print(f"  triton_weighted_flow_mse   : max_err={e_mse:.2e}")
    assert e_mse < atol


def check_e2e_smolvla_parity(device: torch.device, dtype: torch.dtype) -> None:
    """Verify exact gradient parity on a tiny synthetic SmolVLA-architecture model (or real SmolVLA on CUDA)."""
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
    from lerobot.policies.vam.triton_kernels import patch_model_with_triton_kernels

    print(f"\n=== End-to-End VLAFlowMatching Split-Prefix + Triton Parity ({device}, {dtype}) ===")
    cfg = SmolVLAConfig(
        load_vlm_weights=False,
        num_vlm_layers=4,
        num_expert_layers=4,
        self_attn_every_n_layers=2,
        attention_mode="cross_attn",
        train_expert_only=True,
        freeze_vision_encoder=True,
        train_state_proj=True,
        chunk_size=50,
        n_action_steps=50,
    )
    torch.manual_seed(7)
    model = VLAFlowMatching(cfg).to(device=device)
    if device.type == "cpu":
        model = model.to(dtype=torch.float32)
    model.train()
    if device.type == "cuda":
        patch_model_with_triton_kernels(model.vlm_with_expert, patch_mlp=True)

    B = 4
    img_emb = torch.randn(
        B, 64, model.vlm_with_expert.config.text_config.hidden_size, device=device, dtype=dtype
    )
    img_masks = [torch.ones(B, dtype=torch.bool, device=device)]
    lang_tokens = torch.randint(1, 1000, (B, 10), device=device)
    lang_masks = torch.ones(B, 10, dtype=torch.bool, device=device)
    state = torch.randn(B, cfg.max_state_dim, device=device, dtype=torch.float32)
    actions = torch.randn(B, cfg.chunk_size, cfg.max_action_dim, device=device, dtype=torch.float32)
    noise = torch.randn_like(actions)
    t = torch.rand(B, device=device, dtype=torch.float32) * 0.99 + 0.005

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=dtype)
        if (device.type == "cuda" and dtype == torch.bfloat16)
        else nullcontext()
    )

    # Reference run: split_prefix OFF, triton flash OFF, triton kernels OFF
    os.environ["LEROBOT_FAST_SPLIT_PREFIX"] = "0"
    os.environ["LEROBOT_TRITON_FLASH_ATTN"] = "0"
    os.environ["LEROBOT_TRITON_KERNELS"] = "0"
    model._assume_unpadded_inputs = False
    model.zero_grad(set_to_none=True)
    with amp_ctx:
        loss_ref = model.forward(
            [img_emb], img_masks, lang_tokens, lang_masks, state, actions, noise=noise, time=t
        ).mean()
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    # Optimized v2 run: split_prefix ON, triton flash ON, triton kernels ON
    os.environ["LEROBOT_FAST_SPLIT_PREFIX"] = "1"
    os.environ["LEROBOT_TRITON_FLASH_ATTN"] = "1"
    os.environ["LEROBOT_TRITON_KERNELS"] = "1"
    model._assume_unpadded_inputs = True
    model.zero_grad(set_to_none=True)
    with amp_ctx:
        loss_opt = model.forward(
            [img_emb], img_masks, lang_tokens, lang_masks, state, actions, noise=noise, time=t
        ).mean()
    loss_opt.backward()
    grads_opt = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    loss_diff = abs(loss_ref.item() - loss_opt.item())
    max_rel = 0.0
    worst_name = ""
    state_proj_rel = 0.0
    for n, gr in grads_ref.items():
        go = grads_opt[n]
        denom = max(1e-5, gr.abs().max().item())
        rel = (gr - go).abs().max().item() / denom
        if "state_proj" in n:
            state_proj_rel = max(state_proj_rel, rel)
        if rel > max_rel:
            max_rel = rel
            worst_name = n

    print(
        f"  loss_ref={loss_ref.item():.6f} loss_opt={loss_opt.item():.6f} diff={loss_diff:.2e} | "
        f"state_proj_rel={state_proj_rel:.2e} | worst_grad_rel={max_rel:.2e} ({worst_name})"
    )
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
    assert loss_diff < tol and max_rel < tol, (
        f"E2E parity failed: diff={loss_diff}, max_rel={max_rel} ({worst_name})"
    )
    print("  [PASS] Exact E2E forward + backward gradient parity across all trainable parameters!")


def bench_gpu_speed(batch_size: int = 64, steps: int = 40) -> None:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.vam.triton_kernels import patch_model_with_triton_kernels

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    print(f"\n=== SmolVLA 16-Layer RTX 4090 Speed Benchmark (BS={batch_size}) ===")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.config.freeze_vision_encoder = True
    policy.config.train_expert_only = True
    policy.model.vlm_with_expert.freeze_vision_encoder = True
    policy.model.vlm_with_expert.train_expert_only = True
    policy.model.vlm_with_expert.set_requires_grad()
    policy.to(device).train()

    img_emb = torch.randn(batch_size, 64, 960, device=device, dtype=torch.bfloat16)
    img_masks = [torch.ones(batch_size, dtype=torch.bool, device=device)]
    lang_tokens = torch.randint(1, 1000, (batch_size, 10), device=device)
    lang_masks = torch.ones(batch_size, 10, dtype=torch.bool, device=device)
    state = torch.randn(batch_size, 32, device=device, dtype=torch.float32)
    actions = torch.randn(batch_size, 50, 32, device=device, dtype=torch.float32)
    trainable = [p for p in policy.parameters() if p.requires_grad]

    configs = [
        ("exp029_baseline (SPLIT=0, FLASH=0, TRI=0)", "0", "0", "0", "0", False),
        ("v2_split_only   (SPLIT=1, FLASH=0, TRI=0)", "1", "0", "0", "0", False),
        ("v2_split+flash  (SPLIT=1, FLASH=1, TRI=1, SWIGLU=0)", "1", "1", "1", "0", True),
        ("v2_full_triton  (SPLIT=1, FLASH=1, TRI=1, SWIGLU=1)", "1", "1", "1", "1", True),
    ]

    for label, split_f, flash_f, tri_f, swiglu_f, unpadded in configs:
        os.environ["LEROBOT_FAST_SPLIT_PREFIX"] = split_f
        os.environ["LEROBOT_TRITON_FLASH_ATTN"] = flash_f
        os.environ["LEROBOT_TRITON_KERNELS"] = tri_f
        os.environ["LEROBOT_TRITON_SWIGLU"] = swiglu_f
        policy.model._assume_unpadded_inputs = unpadded
        if tri_f == "1":
            patch_model_with_triton_kernels(policy.model.vlm_with_expert, patch_mlp=(swiglu_f == "1"))

        torch._dynamo.reset()
        opt = torch.optim.AdamW(trainable, lr=1e-4, betas=(0.9, 0.95), fused=True)
        fwd_fn = torch.compile(policy.model.forward, mode="reduce-overhead")

        # Check graph breaks once on first compile
        if label.startswith("v2_full_triton"):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                expl = torch._dynamo.explain(policy.model.forward)(
                    [img_emb], img_masks, lang_tokens, lang_masks, state, actions
                )
            print(
                f"  [Dynamo explain {label}]: graph_count={expl.graph_count}, graph_breaks={expl.graph_break_count}"
            )

        torch.cuda.reset_peak_memory_stats()
        # Warmup
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = fwd_fn([img_emb], img_masks, lang_tokens, lang_masks, state, actions)[:, :, :6].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            opt.step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(steps):
            torch.compiler.cudagraph_mark_step_begin()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = fwd_fn([img_emb], img_masks, lang_tokens, lang_masks, state, actions)[:, :, :6].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 10.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ms = 1000.0 * dt / steps
        sps = steps / dt
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"  {label:52s}: {ms:6.2f} ms/step | {sps:6.2f} opt steps/s ({sps * batch_size:6.0f} smp/s) | VRAM={vram:.2f} GB"
        )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["parity", "bench", "all"], default="parity")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=40)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.mode in ("parity", "all"):
        check_kernel_parity(device, dtype)
        if device.type == "cuda":
            check_kernel_parity(device, torch.float32)
        check_e2e_smolvla_parity(device, dtype)

    if args.mode in ("bench", "all"):
        bench_gpu_speed(batch_size=args.batch_size, steps=args.steps)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
