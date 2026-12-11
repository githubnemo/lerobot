#!/usr/bin/env python3
"""GPU Profiler & Triton Kernel Benchmark for SmolVLA and Cosmos 3 Edge on Blackwell (sm_120).

Run BEFORE the three 30-minute training runs to:
  1. Numerically verify and microbenchmark our custom Triton forward+backward kernels
     (RoPE, RMSNorm, SwiGLU, Weighted Flow-Matching MSE) vs PyTorch eager on CUDA.
  2. Profile SmolVLA (data loading vs VLM/Expert forward vs backward vs optimizer) across
     baseline vs Triton + fused AdamW + BF16 + torch.compile + larger batch sizes.
  3. Profile Cosmos 3 Edge Joint Action-LoRA (h=1 and h=3) across baseline (grad_ckpt, BS 16)
     vs Blackwell-optimized (no grad_ckpt, Triton kernels, fused AdamW, compile_dit, BS 32/64).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from lerobot.policies.vam.triton_kernels import (
    patch_model_with_triton_kernels,
    triton_apply_rope,
    triton_available,
    triton_rms_norm,
    triton_swiglu,
    triton_weighted_flow_mse,
)


def _cuda_time_ms(fn, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e)) / iters


def bench_triton_microkernels() -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")
    results: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "triton_available": triton_available(),
    }

    # 1. RoPE [B=32, L=128, H=15, D=64] (SmolVLA / SmolExpert exact dims)
    B, L, H, D = 32, 128, 15, 64
    x = torch.randn(B, L, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L).contiguous()
    go = torch.randn_like(x)

    def rope_eager(inp):
        d_half = inp.shape[-1] // 2
        xf = inp.float()
        freq = (2.0 / inp.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=inp.device)
        rad = pos[..., None].float() / (10000.0**freq)[None, None, :]
        rad = rad[..., None, :]
        s, c = torch.sin(rad), torch.cos(rad)
        x1, x2 = xf.split(d_half, dim=-1)
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(inp.dtype)

    x1 = x.detach().clone().requires_grad_(True)
    y_ref = rope_eager(x1)
    y_ref.backward(go)
    x2 = x.detach().clone().requires_grad_(True)
    y_tri = triton_apply_rope(x2, pos)
    y_tri.backward(go)
    rope_fwd_err = float((y_ref - y_tri).abs().max().item())
    rope_bwd_err = float((x1.grad - x2.grad).abs().max().item())

    t_rope_eager = _cuda_time_ms(lambda: (rope_eager(x).backward(go), setattr(x, "grad", None)))
    t_rope_triton = _cuda_time_ms(lambda: (triton_apply_rope(x, pos).backward(go), setattr(x, "grad", None)))
    results["rope"] = {
        "fwd_max_err": round(rope_fwd_err, 5),
        "bwd_max_err": round(rope_bwd_err, 5),
        "eager_ms": round(t_rope_eager, 4),
        "triton_ms": round(t_rope_triton, 4),
        "speedup": round(t_rope_eager / max(1e-6, t_rope_triton), 2),
    }

    # 2. RMSNorm [B*L=4096, N=960]
    M, N = 4096, 960
    rx = torch.randn(M, N, device=device, dtype=torch.bfloat16, requires_grad=True)
    rw = torch.ones(N, device=device, dtype=torch.bfloat16, requires_grad=True)
    rgo = torch.randn_like(rx)

    def rms_eager(inp, w):
        xf = inp.float()
        return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(inp.dtype)

    rx1, rw1 = rx.detach().clone().requires_grad_(True), rw.detach().clone().requires_grad_(True)
    rms_eager(rx1, rw1).backward(rgo)
    rx2, rw2 = rx.detach().clone().requires_grad_(True), rw.detach().clone().requires_grad_(True)
    triton_rms_norm(rx2, rw2, 1e-6).backward(rgo)

    t_rms_eager = _cuda_time_ms(
        lambda: (rms_eager(rx, rw).backward(rgo), setattr(rx, "grad", None), setattr(rw, "grad", None))
    )
    t_rms_triton = _cuda_time_ms(
        lambda: (
            triton_rms_norm(rx, rw, 1e-6).backward(rgo),
            setattr(rx, "grad", None),
            setattr(rw, "grad", None),
        )
    )
    results["rms_norm"] = {
        "fwd_max_err": round(
            float(
                (rms_eager(rx.detach(), rw.detach()) - triton_rms_norm(rx.detach(), rw.detach(), 1e-6))
                .abs()
                .max()
                .item()
            ),
            5,
        ),
        "bwd_dx_err": round(float((rx1.grad - rx2.grad).abs().max().item()), 5),
        "bwd_dw_err": round(float((rw1.grad - rw2.grad).abs().max().item()), 4),
        "eager_ms": round(t_rms_eager, 4),
        "triton_ms": round(t_rms_triton, 4),
        "speedup": round(t_rms_eager / max(1e-6, t_rms_triton), 2),
    }

    # 3. SwiGLU [B*L=4096, H_ff=2560]
    sg = torch.randn(4096, 2560, device=device, dtype=torch.bfloat16, requires_grad=True)
    su = torch.randn(4096, 2560, device=device, dtype=torch.bfloat16, requires_grad=True)
    sgo = torch.randn_like(sg)

    sg1, su1 = sg.detach().clone().requires_grad_(True), su.detach().clone().requires_grad_(True)
    (F.silu(sg1) * su1).backward(sgo)
    sg2, su2 = sg.detach().clone().requires_grad_(True), su.detach().clone().requires_grad_(True)
    triton_swiglu(sg2, su2).backward(sgo)

    t_sw_eager = _cuda_time_ms(
        lambda: ((F.silu(sg) * su).backward(sgo), setattr(sg, "grad", None), setattr(su, "grad", None))
    )
    t_sw_triton = _cuda_time_ms(
        lambda: (triton_swiglu(sg, su).backward(sgo), setattr(sg, "grad", None), setattr(su, "grad", None))
    )
    results["swiglu"] = {
        "fwd_max_err": round(
            float(
                ((F.silu(sg.detach()) * su.detach()) - triton_swiglu(sg.detach(), su.detach()))
                .abs()
                .max()
                .item()
            ),
            5,
        ),
        "bwd_dg_err": round(float((sg1.grad - sg2.grad).abs().max().item()), 5),
        "bwd_du_err": round(float((su1.grad - su2.grad).abs().max().item()), 5),
        "eager_ms": round(t_sw_eager, 4),
        "triton_ms": round(t_sw_triton, 4),
        "speedup": round(t_sw_eager / max(1e-6, t_sw_triton), 2),
    }

    # 4. Weighted Flow MSE [B=64, H=30, D=6]
    vp = torch.randn(64, 30, 6, device=device, dtype=torch.bfloat16, requires_grad=True)
    ut = torch.randn(64, 30, 6, device=device, dtype=torch.bfloat16)
    sw = torch.rand(64, device=device, dtype=torch.float32) * 3.0 + 0.1

    def mse_eager(v):
        w = sw.view(64, 1, 1)
        return ((v.float() - ut.float()).pow(2) * w).sum() / (w.sum() * 180.0)

    vp1 = vp.detach().clone().requires_grad_(True)
    l1 = mse_eager(vp1)
    l1.backward()
    vp2 = vp.detach().clone().requires_grad_(True)
    l2 = triton_weighted_flow_mse(vp2, ut, sw)
    l2.backward()
    t_mse_e = _cuda_time_ms(lambda: (mse_eager(vp).backward(), setattr(vp, "grad", None)))
    t_mse_t = _cuda_time_ms(
        lambda: (triton_weighted_flow_mse(vp, ut, sw).backward(), setattr(vp, "grad", None))
    )
    results["weighted_flow_mse"] = {
        "loss_err": round(abs(float(l1.item() - l2.item())), 6),
        "grad_err": round(float((vp1.grad - vp2.grad).abs().max().item()), 6),
        "eager_ms": round(t_mse_e, 4),
        "triton_ms": round(t_mse_t, 4),
        "speedup": round(t_mse_e / max(1e-6, t_mse_t), 2),
    }
    return results


def bench_smolvla_step(
    *,
    batch_size: int,
    use_triton: bool,
    compile_model: bool,
    fused_adamw: bool,
    bf16: bool,
    steps: int = 20,
) -> dict[str, Any]:
    os.environ["LEROBOT_TRITON_KERNELS"] = "1" if use_triton else "0"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.config.compile_model = compile_model
    policy.config.compile_mode = "default"
    if compile_model:
        policy.model.forward = torch.compile(policy.model.forward, mode="default")
    policy.to(device).train()

    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10, fused=fused_adamw
    )

    # Synthetic batch matching real Orellius/so101_stack_cubes_full_telemetry shapes
    batch = {
        "observation.images.front": torch.rand(batch_size, 3, 480, 640, device=device),
        "observation.state": torch.randn(batch_size, 6, device=device),
        "action": torch.randn(batch_size, 50, 6, device=device),
        "action_is_pad": torch.zeros(batch_size, 50, dtype=torch.bool, device=device),
        "observation.language.tokens": torch.ones(batch_size, 48, dtype=torch.long, device=device),
        "observation.language.attention_mask": torch.ones(batch_size, 48, dtype=torch.bool, device=device),
    }
    # Align input_features to single camera 'front'
    from lerobot.configs.types import FeatureType, PolicyFeature

    policy.config.input_features = {
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
    }

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else torch.autocast("cuda", enabled=False)

    def one_step():
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()

    torch.cuda.reset_peak_memory_stats()
    # Warmup (includes torch.compile graph capture if enabled)
    for _ in range(5):
        one_step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "batch_size": batch_size,
        "use_triton": use_triton,
        "compile_model": compile_model,
        "fused_adamw": fused_adamw,
        "bf16": bf16,
        "ms_per_step": round((dt / steps) * 1000.0, 2),
        "samples_per_s": round((batch_size * steps) / dt, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }
    del policy, opt, batch
    gc.collect()
    torch.cuda.empty_cache()
    return res


def bench_cosmos3_step(
    *,
    cosmos_ckpt: str,
    batch_size: int,
    history_size: int,
    grad_ckpt: bool,
    compile_dit: bool,
    use_triton: bool,
    fused_adamw: bool,
    steps: int = 10,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    from lerobot.policies.vam.cosmos3_features import Cosmos3ExtractorConfig, Cosmos3FeatureExtractor
    from lerobot.policies.vam.smol_expert import SmolExpertActionDecoder, SmolVLANormalizer

    b_cfg = Cosmos3ExtractorConfig(
        checkpoint_path=cosmos_ckpt,
        hidden_layers=(20,),
        device="cuda",
        dtype="bfloat16",
        fps=30.0,
        base_fps=24.0,
        prompt="Stack the cubes on top of each other",
        lora_rank=16,
        lora_alpha=32,
        trainable_lora=True,
        lora_pathway="gen_only",
        gradient_checkpointing=grad_ckpt,
        compile_dit=compile_dit,
        compile_vae=True,
        vae_compile_mode="default",
    )
    ext = Cosmos3FeatureExtractor(b_cfg)
    norm = SmolVLANormalizer(
        state_mean=torch.zeros(6),
        state_std=torch.ones(6),
        action_mean=torch.zeros(6),
        action_std=torch.ones(6),
    )
    dec = SmolExpertActionDecoder.from_smolvla_checkpoint(
        "lerobot/smolvla_base",
        normalizer=norm,
        input_channels=2048,
        state_dim=6,
        device="cuda",
    ).train()
    if use_triton:
        patch_model_with_triton_kernels(dec)
    loss_fn = torch.compile(dec.flow_matching_loss, mode="default")

    bb_params = [p for p in ext.parameters() if p.requires_grad]
    dec_params = [p for p in dec.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": dec_params, "lr": 3e-4}, {"params": bb_params, "lr": 5e-5}],
        weight_decay=1e-4,
        betas=(0.9, 0.95),
        fused=fused_adamw,
    )

    rgb = torch.rand(batch_size, 3, history_size, 192, 320, device=device, dtype=torch.bfloat16)
    st = torch.randn(batch_size, 6, device=device)
    act = torch.randn(batch_size, 30, 6, device=device)
    pad = torch.zeros(batch_size, 30, dtype=torch.bool, device=device)

    def one_step():
        opt.zero_grad(set_to_none=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lat = ext.encode_latents(rgb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ctx = ext.extract_from_latents(lat, seed=0)
            loss = loss_fn(ctx, st, act, pad)
        loss.backward()
        opt.step()

    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        one_step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "batch_size": batch_size,
        "history_size": history_size,
        "grad_ckpt": grad_ckpt,
        "compile_dit": compile_dit,
        "use_triton": use_triton,
        "fused_adamw": fused_adamw,
        "ms_per_step": round((dt / steps) * 1000.0, 2),
        "samples_per_s": round((batch_size * steps) / dt, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }
    del ext, dec, opt, rgb, st, act, pad
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("micro", "smolvla", "cosmos3", "all"), default="all")
    p.add_argument(
        "--cosmos-ckpt",
        default=os.environ.get("VAM_CACHE_DIR", "/workspace/.cache/video-vam") + "/cosmos3-edge",
    )
    p.add_argument("--out-json", type=Path, default=Path("outputs/blackwell_profile.json"))
    args = p.parse_args()

    report: dict[str, Any] = {}
    if args.mode in ("micro", "all"):
        print("=== [1] Triton Microkernels (Fwd + Bwd) ===", flush=True)
        report["microkernels"] = bench_triton_microkernels()
        print(json.dumps(report["microkernels"], indent=2), flush=True)

    if args.mode in ("smolvla", "all"):
        print("=== [2] SmolVLA Step Benchmarks ===", flush=True)
        report["smolvla"] = []
        configs = [
            {
                "batch_size": 32,
                "use_triton": False,
                "compile_model": False,
                "fused_adamw": False,
                "bf16": True,
            },
            {"batch_size": 32, "use_triton": True, "compile_model": False, "fused_adamw": True, "bf16": True},
            {"batch_size": 32, "use_triton": True, "compile_model": True, "fused_adamw": True, "bf16": True},
            {"batch_size": 64, "use_triton": True, "compile_model": True, "fused_adamw": True, "bf16": True},
        ]
        for c in configs:
            r = bench_smolvla_step(**c)
            report["smolvla"].append(r)
            print(" ", r, flush=True)

    if args.mode in ("cosmos3", "all"):
        print("=== [3] Cosmos 3 Edge Joint Action-LoRA Benchmarks ===", flush=True)
        report["cosmos3"] = []
        configs = [
            {
                "batch_size": 16,
                "history_size": 1,
                "grad_ckpt": True,
                "compile_dit": False,
                "use_triton": False,
                "fused_adamw": False,
            },
            {
                "batch_size": 16,
                "history_size": 1,
                "grad_ckpt": False,
                "compile_dit": False,
                "use_triton": True,
                "fused_adamw": True,
            },
            {
                "batch_size": 32,
                "history_size": 1,
                "grad_ckpt": False,
                "compile_dit": False,
                "use_triton": True,
                "fused_adamw": True,
            },
            {
                "batch_size": 32,
                "history_size": 1,
                "grad_ckpt": False,
                "compile_dit": True,
                "use_triton": True,
                "fused_adamw": True,
            },
            {
                "batch_size": 32,
                "history_size": 3,
                "grad_ckpt": False,
                "compile_dit": True,
                "use_triton": True,
                "fused_adamw": True,
            },
        ]
        for c in configs:
            try:
                r = bench_cosmos3_step(cosmos_ckpt=args.cosmos_ckpt, **c)
            except Exception as exc:
                r = {**c, "error": f"{type(exc).__name__}: {exc}"}
            report["cosmos3"].append(r)
            print(" ", r, flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved profile report to", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
