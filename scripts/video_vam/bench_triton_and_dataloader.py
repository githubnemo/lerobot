#!/usr/bin/env python3
"""Verify forward+backward accuracy & benchmark Triton kernels, Flash SDPA, and RAM DataLoader on CUDA."""

from __future__ import annotations

import os
import time

import torch

from lerobot.policies.vam.triton_kernels import (
    triton_apply_rope,
    triton_fused_add_rms_norm,
)


def _sync_time(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def verify_and_bench_microkernels():
    print("\n=== [1] Custom Triton Kernel Forward + Backward Accuracy & Speed ===")
    device = torch.device("cuda")
    torch.manual_seed(0)

    # 1. Fused Add + RMSNorm (fwd + bwd)
    B, L, D = 64, 128, 960
    x = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn(B, L, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(D, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(B, L, D, device=device, dtype=torch.bfloat16)
    dr_out = torch.randn(B, L, D, device=device, dtype=torch.bfloat16)

    # Reference PyTorch
    x_ref, r_ref, w_ref = (
        x.detach().clone().requires_grad_(True),
        r.detach().clone().requires_grad_(True),
        w.detach().clone().requires_grad_(True),
    )
    z_ref = x_ref + r_ref
    zf = z_ref.float()
    y_ref = (zf * torch.rsqrt(zf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(w_ref.dtype) * w_ref
    (y_ref * dy + z_ref * dr_out).sum().backward()

    # Triton fused
    y_tri, z_tri = triton_fused_add_rms_norm(x, r, w, 1e-6)
    (y_tri * dy + z_tri * dr_out).sum().backward()

    err_y = (y_tri - y_ref).abs().max().item()
    err_z = (z_tri - z_ref).abs().max().item()
    err_dx = (x.grad - x_ref.grad).abs().max().item()
    err_dr = (r.grad - r_ref.grad).abs().max().item()
    err_dw = (w.grad - w_ref.grad).abs().max().item() / (w_ref.grad.abs().max().item() + 1e-6)
    print(
        f"FusedAddRMSNorm err: y={err_y:.4f}, z={err_z:.4f}, dx={err_dx:.4f}, dr={err_dr:.4f}, dw_rel={err_dw:.4f}"
    )
    assert err_y < 0.1 and err_dx < 0.1 and err_dw < 0.02, "FusedAddRMSNorm accuracy mismatch!"

    def ref_step():
        x.grad = r.grad = w.grad = None
        z = x + r
        zf = z.float()
        y = (zf * torch.rsqrt(zf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(w.dtype) * w
        (y * dy + z * dr_out).sum().backward()

    def tri_step():
        x.grad = r.grad = w.grad = None
        y, z = triton_fused_add_rms_norm(x, r, w, 1e-6)
        (y * dy + z * dr_out).sum().backward()

    t_ref = _sync_time(ref_step)
    t_tri = _sync_time(tri_step)
    print(
        f"FusedAddRMSNorm (fwd+bwd): PyTorch={t_ref:.3f} ms -> Triton={t_tri:.3f} ms ({t_ref / t_tri:.2f}x)"
    )

    # 2. RoPE (fwd + bwd)
    xr = torch.randn(64, 150, 15, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    pos = torch.arange(150, device=device)[None].expand(64, -1)
    dyr = torch.randn_like(xr)
    xr_ref = xr.detach().clone().requires_grad_(True)
    d_half = 32
    freq = (2.0 / 64) * torch.arange(d_half, dtype=torch.float32, device=device)
    rad = pos[..., None].float() / (10000.0**freq)[None, None, :]
    rad = rad[..., None, :]
    s, c = torch.sin(rad), torch.cos(rad)
    x1, x2 = xr_ref.float().split(d_half, dim=-1)
    yr_ref = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(torch.bfloat16)
    (yr_ref * dyr).sum().backward()
    yr_tri = triton_apply_rope(xr, pos, 10000.0)
    (yr_tri * dyr).sum().backward()
    print(
        f"TritonRoPE err: y={(yr_tri - yr_ref).abs().max().item():.4f}, dx={(xr.grad - xr_ref.grad).abs().max().item():.4f}"
    )
    t_rr = _sync_time(
        lambda: (
            (
                torch.cat(
                    [
                        xr_ref.float().split(32, -1)[0] * c - xr_ref.float().split(32, -1)[1] * s,
                        xr_ref.float().split(32, -1)[1] * c + xr_ref.float().split(32, -1)[0] * s,
                    ],
                    -1,
                ).to(torch.bfloat16)
                * dyr
            )
            .sum()
            .backward()
        )
    )
    t_rt = _sync_time(lambda: (triton_apply_rope(xr, pos, 10000.0) * dyr).sum().backward())
    print(f"TritonRoPE (fwd+bwd): PyTorch={t_rr:.3f} ms -> Triton={t_rt:.3f} ms ({t_rr / t_rt:.2f}x)")


def bench_smolvla_step():
    print("\n=== [2] SmolVLA Training Step (BS=64, 4090) — Eager vs Flash SDPA + Triton + Compile ===")
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    for label, env_flags, compile_flag in [
        (
            "OLD (Eager FP32 Attn, no SDPA, compiled)",
            {"LEROBOT_FAST_SDPA": "0", "LEROBOT_TRITON_KERNELS": "1"},
            True,
        ),
        (
            "NEW (Flash SDPA + FusedAddRMSNorm + Triton RoPE + no_grad SigLIP, compiled)",
            {"LEROBOT_FAST_SDPA": "1", "LEROBOT_TRITON_KERNELS": "1"},
            True,
        ),
    ]:
        for k, v in env_flags.items():
            os.environ[k] = v
        pol = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
        pol.config.compile_model = compile_flag
        pol.config.compile_mode = "default"
        pol.config.state_feature_groups = "pos"
        pol.config.state_dropout_prob = 0.25
        pol.config.freeze_vision_encoder = True
        pol.config.train_expert_only = True
        pol.model.vlm_with_expert.freeze_vision_encoder = True
        pol.model.vlm_with_expert.train_expert_only = True
        pol.model.vlm_with_expert.set_requires_grad()
        pol.to("cuda").train()
        if compile_flag:
            pol.model.forward = torch.compile(pol.model.forward, mode="default")

        opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=1e-4, fused=True)
        B = 64
        batch = {
            "observation.images.front": torch.rand(B, 3, 480, 640, device="cuda"),
            "observation.state": torch.randn(B, 6, device="cuda"),
            "observation.language.tokens": torch.ones(B, 16, dtype=torch.long, device="cuda"),
            "observation.language.attention_mask": torch.cat(
                [
                    torch.ones(B, 10, dtype=torch.bool, device="cuda"),
                    torch.zeros(B, 6, dtype=torch.bool, device="cuda"),
                ],
                dim=1,
            ),
            "action": torch.randn(B, 50, 6, device="cuda"),
            "action_is_pad": torch.zeros(B, 50, dtype=torch.bool, device="cuda"),
        }
        # Make sure input_features matches front camera
        pol.config.input_features = {k: v for k, v in pol.config.input_features.items() if "camera" not in k}
        from lerobot.configs.types import FeatureType, PolicyFeature

        pol.config.input_features["observation.images.front"] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, 480, 640)
        )
        pol.config.output_features["action"] = PolicyFeature(type=FeatureType.ACTION, shape=(6,))

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = pol.forward(batch)
            loss.backward()
            opt.step()
            return loss

        torch.cuda.reset_peak_memory_stats()
        l0 = step()
        assert torch.isfinite(l0).item(), f"Non-finite loss in {label}: {l0}"
        ms = _sync_time(step, warmup=3, iters=10)
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"  {label}: {ms:.1f} ms/step ({1000.0 / ms:.2f} opt steps/s | {B * 1000.0 / ms:.1f} smp/s | {peak_gb:.2f} GB VRAM | loss={l0.item():.4f})"
        )
        del pol, opt
        torch.cuda.empty_cache()


def bench_ram_dataloader():
    print("\n=== [3] Real Dataset DataLoader (BS=64, 52 eps): Disk PyAV vs Shared RAM Preload ===")
    from torch.utils.data import DataLoader

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for label, preload, nw in [
        ("OLD (PyAV disk decode, num_workers=8)", "0", 8),
        ("NEW (Shared RAM preload, num_workers=0)", "1", 0),
        ("NEW (Shared RAM preload, num_workers=2)", "1", 2),
    ]:
        os.environ["LEROBOT_PRELOAD_RAM"] = preload
        ds = LeRobotDataset(
            "Orellius/so101_stack_cubes_full_telemetry",
            revision="d7fc3c81f124886f9a1ec4840891660d60691424",
            episodes=list(range(52)),
            video_backend="pyav",
            return_uint8=True,
        )
        dl = DataLoader(ds, batch_size=64, shuffle=True, num_workers=nw, pin_memory=True)
        it = iter(dl)
        _ = next(it)
        t0 = time.perf_counter()
        for _ in range(20):
            b = next(it)
        dt = (time.perf_counter() - t0) / 20 * 1000.0
        print(f"  {label}: {dt:.2f} ms/batch ({64000.0 / dt:.0f} smp/s)")
        del dl, ds


def bench_cosmos3_breakdown():
    print("\n=== [4] Cosmos 3 Edge (L20, h=1 & h=3, 4090) Component Breakdown & SDPA+Triton Speedup ===")
    from lerobot.policies.vam.cosmos3_features import Cosmos3ExtractorConfig, Cosmos3FeatureExtractor
    from lerobot.policies.vam.smol_expert import SmolExpertActionDecoder, SmolVLANormalizer

    device = torch.device("cuda")
    norm = SmolVLANormalizer(
        state_mean=torch.zeros(6),
        state_std=torch.ones(6),
        action_mean=torch.zeros(6),
        action_std=torch.ones(6),
    )
    for label, fast in [("OLD (Eager FP32 Attn)", "0"), ("NEW (Flash SDPA + FusedAddRMSNorm + Triton)", "1")]:
        os.environ["LEROBOT_FAST_SDPA"] = fast
        os.environ["LEROBOT_TRITON_KERNELS"] = fast
        dec = SmolExpertActionDecoder.from_pretrained(
            "lerobot/smolvla_base", normalizer=norm, device=device
        ).train()
        dec.to(device)
        ctx = torch.randn(32, 300, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
        st = torch.randn(32, 6, device=device)
        act = torch.randn(32, 30, 6, device=device)
        sw = torch.ones(32, device=device)
        opt = torch.optim.AdamW([p for p in dec.parameters() if p.requires_grad], lr=3e-4, fused=True)

        def dec_step():
            opt.zero_grad(set_to_none=True)
            ctx.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = dec.flow_matching_loss(st, act, ctx, sample_weight=sw)
            loss.backward()
            opt.step()

        ms = _sync_time(dec_step, warmup=5, iters=20)
        print(f"  SmolExpert BS=32 {label}: {ms:.2f} ms/step ({32000.0 / ms:.0f} smp/s)")
        del dec, opt
        torch.cuda.empty_cache()

    # Profile WanVAE vs Cosmos3 DiT 20L LoRA (h=1 BS=16 vs h=3 BS=16)
    ext_cfg = Cosmos3ExtractorConfig(
        checkpoint_path=os.path.expanduser("~/.cache/video-vam/cosmos3-edge"),
        layer_index=20,
        device="cuda",
        dtype="bfloat16",
        prompt_text="Stack the cubes on top of each other",
        trainable_lora=True,
        lora_pathway="gen_only",
        lora_rank=16,
        lora_alpha=32.0,
        gradient_checkpointing=True,
    )
    ext = Cosmos3FeatureExtractor(ext_cfg)
    for h_sz in (1, 3):
        imgs = torch.randint(0, 255, (16, 3, h_sz, 240, 320), dtype=torch.uint8, device=device)
        t_vae = (
            _sync_time(
                lambda: ext.encode_frames(imgs) if hasattr(ext, "encode_frames") else None, warmup=2, iters=5
            )
            if hasattr(ext, "encode_frames")
            else -1.0
        )

        def full_ext():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feat = ext.extract_features(imgs)
            feat.float().mean().backward()

        t_full = _sync_time(full_ext, warmup=2, iters=5)
        print(
            f"  Cosmos3-Edge L20 LoRA (BS=16, h={h_sz}, grad_ckpt=True): full fwd+bwd={t_full:.1f} ms/microbatch ({16000.0 / t_full:.1f} smp/s) | vae_only={t_vae:.1f} ms"
        )


if __name__ == "__main__":
    verify_and_bench_microkernels()
    bench_smolvla_step()
    bench_ram_dataloader()
    bench_cosmos3_breakdown()
