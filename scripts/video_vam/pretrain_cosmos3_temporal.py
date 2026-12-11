#!/usr/bin/env python3
"""Clean 2-stage temporal pretraining curriculum for Cosmos 3 Edge before Stage-3 action SFT.

Supports two stages selectable via ``--stage``:

1. ``--stage video_pred`` (Stage 1 — Native Cosmos 3 Video Denoising LoRA):
   Encodes logarithmic multi-scale frames (e.g. ``-150,-75,-30,-10,0`` -> ``T_lat = 2`` WanVAE
   latents with zero padding waste, or optional ``--future-offsets`` for ``T_lat >= 3``) and
   trains Cosmos 3 ``gen_only`` LoRA with native Cosmos 3 rectified-flow denoising loss on the
   target latent frame(s) conditioned on the clean past latent frame(s).
   Saves ``stage1_backbone_lora.safetensors`` + ``stage1_summary.json``.

2. ``--stage state_pred`` (Stage 2 — Current State ``q_t`` Prediction from Past Poses + Frames):
   Optionally initializes from Stage-1 ``--init-backbone-lora``. Feeds visual frames plus ONLY
   past joint poses (``k < T - 1``; current state ``q_t`` is strictly withheld) through Cosmos 3
   LoRA + ``SmolExpertActionDecoder`` (with ``history_pose_dim > 0`` and
   ``enable_state_pred_head=True``) to predict current physical 6-D arm+gripper state ``q_t``.
   Saves ``stage2_backbone_lora.safetensors``, ``stage2_decoder.safetensors``, and
   ``stage2_summary.json``.

Includes a fast ``--dry-run`` mode using architecture-matched synthetic tiny modules (exercising
the real ``inject_cosmos3_lora`` / ``save_cosmos3_lora`` / ``load_init_backbone_lora`` and
``SmolExpertActionDecoder`` code paths on CPU in < 5 seconds).
"""

from __future__ import annotations

import argparse
import bisect
import gc
import hashlib
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from safetensors.torch import save_file
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lerobot.common.run_artifacts import atomic_write_json  # noqa: E402
from lerobot.datasets.vam import CUBE_OUT_OF_BOX_CONTRACT  # noqa: E402
from lerobot.policies.vam.cosmos3_features import (  # noqa: E402
    Cosmos3ExtractorConfig,
    Cosmos3FeatureExtractor,
    encode_cosmos3_video,
)
from lerobot.policies.vam.cosmos3_lora import (  # noqa: E402
    DUAL_PATHWAY_TARGET_MODULES,
    GEN_TARGET_MODULES,
    UND_TARGET_MODULES,
    inject_cosmos3_lora,
    save_cosmos3_lora,
)
from lerobot.policies.vam.smol_expert import (  # noqa: E402
    ACTION_DIM,
    SMOLVLA_CHECKPOINT,
    SmolExpertActionDecoder,
    SmolVLANormalizer,
)
from scripts.video_vam.train_smolexpert import (  # noqa: E402
    OnlineVideoDataset,
    _default_vam_cache_dir,
    _normalize_negative_list_args,
    build_synthetic_tiny_decoder,
    clamp_history_window_indices,
    compute_online_training_normalizer,
    load_init_backbone_lora,
    parse_episodes,
    parse_history_offsets,
    set_seed,
)

DEFAULT_HISTORY_OFFSETS = "-150,-75,-30,-10,0"


def _resolve_target_modules(pathway: str) -> tuple[str, ...]:
    if pathway == "gen_only":
        return GEN_TARGET_MODULES
    if pathway == "und_only":
        return UND_TARGET_MODULES
    if pathway == "dual":
        return DUAL_PATHWAY_TARGET_MODULES
    raise ValueError(f"Unsupported --lora-pathway: {pathway!r}")


def _build_stage1_frame_offsets(
    history_offsets: tuple[int, ...],
    future_offsets_spec: str,
) -> tuple[int, ...]:
    """Combine causal history offsets with optional strictly positive future offsets."""
    cleaned = future_offsets_spec.strip()
    if not cleaned:
        return history_offsets
    future = parse_history_offsets(cleaned, allow_future=True)
    if not future:
        return history_offsets
    if any(o <= 0 for o in future):
        raise ValueError(f"--future-offsets must be strictly positive, got {list(future)}")
    combined = history_offsets + future
    for idx in range(1, len(combined)):
        if combined[idx] < combined[idx - 1]:
            raise ValueError(f"Combined frame offsets must be non-decreasing, got {list(combined)}")
    return combined


# ---------------------------------------------------------------------------
# Architecture-matched tiny synthetic Cosmos 3 transformer for CPU --dry-run
# ---------------------------------------------------------------------------


class _TinyCosmos3GenAttn(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.add_q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.add_k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.add_v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_add_out = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        q = self.add_q_proj(x)
        k = self.add_k_proj(x)
        v = self.add_v_proj(x)
        scale = q.shape[-1] ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        return self.to_add_out(torch.matmul(attn, v))


class _TinyCosmos3GenMLP(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        mid = hidden_dim * 2
        self.gate_proj = nn.Linear(hidden_dim, mid, bias=False)
        self.up_proj = nn.Linear(hidden_dim, mid, bias=False)
        self.down_proj = nn.Linear(mid, hidden_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyCosmos3Block(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.input_layernorm_moe_gen = nn.LayerNorm(hidden_dim)
        self.self_attn = _TinyCosmos3GenAttn(hidden_dim)
        self.post_attention_layernorm_moe_gen = nn.LayerNorm(hidden_dim)
        self.mlp_moe_gen = _TinyCosmos3GenMLP(hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm_moe_gen(x))
        x = x + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(x))
        return x


class SyntheticTinyCosmos3Transformer(nn.Module):
    """Minimal Cosmos-3-compatible transformer matching ``GEN_TARGET_MODULES`` names exactly."""

    def __init__(
        self,
        *,
        num_layers: int = 4,
        hidden_dim: int = 16,
        latent_channels: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_channels = int(latent_channels)
        self.proj_in = nn.Linear(latent_channels, hidden_dim)
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([_TinyCosmos3Block(hidden_dim) for _ in range(num_layers)])
        self.norm_moe_gen = nn.LayerNorm(hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, latent_channels)

    def forward_tokens(
        self,
        latents: Tensor,
        *,
        timestep: float | Tensor | None = None,
        cond_latents: int = 0,
        max_layers: int | None = None,
    ) -> Tensor:
        # latents: [B, C, T_lat, H, W]
        bsz, c_ch, t_lat, h_lat, w_lat = latents.shape
        tokens = latents.permute(0, 2, 3, 4, 1).reshape(bsz, t_lat * h_lat * w_lat, c_ch)
        h = self.proj_in(tokens)
        if timestep is not None and cond_latents < t_lat:
            if isinstance(timestep, Tensor):
                t_in = timestep.to(device=h.device, dtype=h.dtype).view(bsz, 1, 1) / 1000.0
            else:
                t_in = torch.full((bsz, 1, 1), float(timestep) / 1000.0, device=h.device, dtype=h.dtype)
            t_emb = self.time_embed(t_in)
            spatial = h_lat * w_lat
            noisy_start = cond_latents * spatial
            h = h.clone()
            h[:, noisy_start:, :] = h[:, noisy_start:, :] + t_emb
        n_run = len(self.layers) if max_layers is None else min(len(self.layers), int(max_layers))
        for idx in range(n_run):
            h = self.layers[idx](h)
        return h

    def predict_velocity(self, x_noisy: Tensor, timestep: float | Tensor, *, cond_latents: int = 1) -> Tensor:
        bsz, c_ch, t_lat, h_lat, w_lat = x_noisy.shape
        h = self.forward_tokens(x_noisy, timestep=timestep, cond_latents=cond_latents)
        pred_tok = self.proj_out(self.norm_moe_gen(h))
        return pred_tok.reshape(bsz, t_lat, h_lat, w_lat, c_ch).permute(0, 4, 1, 2, 3).contiguous()


# ---------------------------------------------------------------------------
# Fast streaming WanVAE precaching with history_offsets disk cache key
# ---------------------------------------------------------------------------


def _precache_split_latents(
    *,
    vae: nn.Module,
    dataset: OnlineVideoDataset,
    frame_offsets: tuple[int, ...],
    device: torch.device,
    image_height: int,
    image_width: int,
    vae_cache_dir: str,
    cache_tag: str,
    seed: int,
    dataset_repo_id: str,
    dataset_revision: str,
    episodes: tuple[int, ...],
    stride: int,
) -> Tensor:
    """Stream-encode all windows of ``dataset`` using WanVAE with content-addressed disk caching."""
    import av

    t0 = time.perf_counter()
    n_items = len(dataset)
    n_frames = len(frame_offsets)

    with (
        torch.no_grad(),
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")),
    ):
        probe_rgb = torch.zeros(
            (1, 3, n_frames, image_height, image_width), device=device, dtype=torch.float32
        )
        probe_lat = encode_cosmos3_video(vae, probe_rgb, sample_mode="argmax")
    lat_shape = tuple(int(d) for d in probe_lat.shape[1:])
    full_shape = (n_items, *lat_shape)
    expected_bytes = int(np.prod(full_shape)) * 2

    cache_bin_path: Path | None = None
    cache_meta_path: Path | None = None
    if vae_cache_dir and vae_cache_dir.lower() != "none":
        key_payload = {
            "v": 1,
            "tag": cache_tag,
            "dataset_repo_id": str(dataset_repo_id),
            "dataset_revision": str(dataset_revision),
            "episodes": list(episodes),
            "stride": int(stride),
            "history_offsets": list(frame_offsets),
            "image_height": int(image_height),
            "image_width": int(image_width),
            "shape": list(full_shape),
            "seed": int(seed),
        }
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        cdir = Path(vae_cache_dir).expanduser()
        cdir.mkdir(parents=True, exist_ok=True)
        cache_bin_path = cdir / f"wanvae_pretrain_{cache_tag}_{digest}.bf16.bin"
        cache_meta_path = cdir / f"wanvae_pretrain_{cache_tag}_{digest}.json"
        if cache_bin_path.is_file() and cache_bin_path.stat().st_size == expected_bytes:
            raw_u16 = np.fromfile(cache_bin_path, dtype=np.uint16).reshape(full_shape)
            latents = torch.from_numpy(raw_u16).view(torch.bfloat16)
            print(
                f"[pretrain-vae] Disk cache HIT ({cache_bin_path.name}): shape={full_shape} "
                f"loaded in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
            return latents

    latents = torch.empty(full_shape, dtype=torch.bfloat16, device="cpu")
    by_mp4_eps: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for item_idx, (ep_i, frame_i, _local_i) in enumerate(dataset.index_map):
        vp, _from_ts, _q_ts = dataset._ep_video_info[ep_i]
        by_mp4_eps.setdefault(str(vp), {}).setdefault(ep_i, []).append((item_idx, frame_i))

    base_bs = 32 if image_height <= 288 else 12
    encode_bs = max(2, base_bs // max(1, (n_frames + 1) // 2))

    with torch.no_grad():
        for vp_idx, (vp_str, ep_map) in enumerate(by_mp4_eps.items(), start=1):
            # Stream one episode at a time (~200 frames = ~180 MB RAM instead of 40+ GB for a full MP4).
            sorted_eps: list[tuple[int, list[tuple[int, int]], float, np.ndarray, float, float]] = []
            for ep_i, ep_items in ep_map.items():
                _vp, from_ts, q_ts = dataset._ep_video_info[ep_i]
                q_arr = np.asarray(q_ts, dtype=np.float64)
                if len(q_arr) == 0:
                    continue
                ep_min_ts = float(q_arr.min()) + float(from_ts)
                ep_max_ts = float(q_arr.max()) + float(from_ts)
                sorted_eps.append((ep_i, ep_items, float(from_ts), q_arr, ep_min_ts, ep_max_ts))
            sorted_eps.sort(key=lambda item: item[4])

            def _encode_episode_windows(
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
                for s in range(0, len(ep_items_in), encode_bs):
                    chunk = ep_items_in[s : s + encode_bs]
                    dst_slice = [c[0] for c in chunk]
                    win_np_list = []
                    for _d, frame_i in chunk:
                        win = clamp_history_window_indices(frame_i, len(fmap), frame_offsets)
                        win_np_list.append(np.stack([buf_frames[fmap[w]] for w in win], axis=0))
                    b_np = np.stack(win_np_list, axis=0)  # [B, T, H, W, 3]
                    b_u8 = torch.from_numpy(b_np).permute(0, 4, 1, 2, 3).to(device=device)  # [B, 3, T, H, W]
                    x = b_u8.float().mul_(1.0 / 255.0)
                    if x.shape[-2] != image_height or x.shape[-1] != image_width:
                        b, c, t, h, w = x.shape
                        flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
                        flat = F.interpolate(
                            flat, size=(image_height, image_width), mode="bilinear", align_corners=False
                        )
                        x = (
                            flat.reshape(b, t, c, image_height, image_width)
                            .permute(0, 2, 1, 3, 4)
                            .contiguous()
                        )
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                    ):
                        lat_out = encode_cosmos3_video(vae, x, sample_mode="argmax")
                    latents[dst_slice] = lat_out.to(dtype=torch.bfloat16).cpu()
                return len(ep_items_in)

            margin_s = 0.25
            buf_frames: list[np.ndarray] = []
            buf_ts: list[float] = []
            ep_ptr = 0
            total_windows = 0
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
                        total_windows += _encode_episode_windows(e_items, f_ts, q_arr, buf_frames, buf_ts)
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
                total_windows += _encode_episode_windows(e_items, f_ts, q_arr, buf_frames, buf_ts)
                ep_ptr += 1
            buf_frames.clear()
            buf_ts.clear()
            print(
                f"[pretrain-vae] Encoded MP4 {vp_idx}/{len(by_mp4_eps)} ({total_windows} windows)",
                flush=True,
            )

    if cache_bin_path is not None and cache_meta_path is not None:
        tmp_bin = cache_bin_path.with_suffix(".tmp")
        latents.contiguous().view(torch.uint16).numpy().tofile(tmp_bin)
        tmp_bin.replace(cache_bin_path)
        atomic_write_json(cache_meta_path, key_payload)
    print(
        f"[pretrain-vae] Precached {cache_tag} latents: shape={full_shape} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return latents


def _resolve_online_datasets(
    args: argparse.Namespace,
    frame_offsets: tuple[int, ...],
) -> tuple[OnlineVideoDataset, OnlineVideoDataset, Any, tuple[int, ...], tuple[int, ...]]:
    train_eps = parse_episodes(args.train_episodes) if args.train_episodes else tuple(range(32))
    val_eps = parse_episodes(args.val_episodes) if args.val_episodes else tuple(range(32, 40))
    overlap = set(train_eps) & set(val_eps)
    if overlap:
        raise ValueError(f"Train/val episode overlap is forbidden: {sorted(overlap)}")

    dataset_contract = CUBE_OUT_OF_BOX_CONTRACT
    repo_id = args.dataset_repo_id or CUBE_OUT_OF_BOX_CONTRACT.repo_id
    if repo_id != CUBE_OUT_OF_BOX_CONTRACT.repo_id:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.datasets.vam.config import VideoVAMDatasetConfig

        if args.dataset_revision is None and args.dataset_root is None:
            raise ValueError(f"--dataset-revision is required for non-canonical dataset {repo_id}")
        ds_rev = None if args.dataset_root is not None else args.dataset_revision
        meta = LeRobotDatasetMetadata(repo_id, root=args.dataset_root, revision=ds_rev)
        dataset_contract = VideoVAMDatasetConfig(
            repo_id=repo_id,
            revision=args.dataset_revision or "local",
            fps=meta.fps,
            total_episodes=meta.total_episodes,
            total_frames=meta.total_frames,
            task=args.prompt,
        )

    causal_offsets = tuple(o for o in frame_offsets if o <= 0) or (0,)
    train_ds = OnlineVideoDataset(
        repo_id=repo_id,
        root=args.dataset_root,
        episodes=train_eps,
        stride=args.train_stride,
        contract=dataset_contract,
        history_offsets=causal_offsets,
        skip_video_preload=True,
    )
    val_ds = OnlineVideoDataset(
        repo_id=repo_id,
        root=args.dataset_root,
        episodes=val_eps,
        stride=args.val_stride,
        contract=dataset_contract,
        history_offsets=causal_offsets,
        skip_video_preload=True,
    )
    return train_ds, val_ds, dataset_contract, train_eps, val_eps


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(1e-2, float(step + 1) / float(max(1, warmup_steps)))
        progress = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Stage 1: Native Cosmos 3 Video Denoising LoRA
# ---------------------------------------------------------------------------


def run_stage1_video_pred(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    set_seed(args.seed)
    history_offsets = parse_history_offsets(args.history_offsets)
    assert history_offsets is not None
    frame_offsets = _build_stage1_frame_offsets(history_offsets, args.future_offsets)
    targets = _resolve_target_modules(args.lora_pathway)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_out_path = output_dir / "stage1_backbone_lora.safetensors"
    summary_path = output_dir / "stage1_summary.json"

    t_start = time.time()

    if args.dry_run:
        # Architecture-matched synthetic tiny Cosmos 3 (4 layers -> tests 4->2 truncation in Stage 2/3!)
        n_train, n_val = 12, 6
        c_lat, t_lat, h_lat, w_lat = 8, 2, 2, 2
        cond_latents = 1
        g = torch.Generator().manual_seed(args.seed)
        train_latents = torch.randn((n_train, c_lat, t_lat, h_lat, w_lat), generator=g)
        val_latents = torch.randn((n_val, c_lat, t_lat, h_lat, w_lat), generator=g)

        transformer = SyntheticTinyCosmos3Transformer(num_layers=4, hidden_dim=16, latent_channels=c_lat).to(
            device=device
        )
        inject_cosmos3_lora(
            transformer,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            block_indices=range(len(transformer.layers)),
            target_modules=targets,
            use_dora=args.use_dora,
        )
        if args.init_backbone_lora is not None:
            load_init_backbone_lora(
                transformer,
                args.init_backbone_lora,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                use_dora=args.use_dora,
            )

        trainable_params = [p for p in transformer.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
        scheduler = _build_cosine_scheduler(
            optimizer, warmup_steps=args.warmup_steps, max_steps=args.max_steps
        )

        def _eval_val_dry() -> float:
            transformer.eval()
            val_gen = torch.Generator(device=device).manual_seed(args.seed + 999)
            losses: list[float] = []
            with torch.no_grad():
                for v_i in range(n_val):
                    v_clean = val_latents[v_i : v_i + 1].to(device=device)
                    for t_eval in (250.0, 500.0, 750.0):
                        sig = t_eval / 1000.0
                        eps = torch.randn(
                            v_clean.shape, generator=val_gen, device=device, dtype=v_clean.dtype
                        )
                        v_noisy = v_clean.clone()
                        v_noisy[:, :, cond_latents:] = (1.0 - sig) * v_clean[:, :, cond_latents:] + sig * eps[
                            :, :, cond_latents:
                        ]
                        v_tgt = eps[:, :, cond_latents:] - v_clean[:, :, cond_latents:]
                        v_pred = transformer.predict_velocity(v_noisy, t_eval, cond_latents=cond_latents)[
                            :, :, cond_latents:
                        ]
                        losses.append(float((v_pred.float() - v_tgt.float()).square().mean().item()))
            transformer.train()
            return sum(losses) / max(1, len(losses))

        best_val_mse = float("inf")
        best_step = 0
        last_val_mse = float("inf")
        transformer.train()
        for step in range(1, args.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            b_idx = torch.randint(0, n_train, (min(args.batch_size, n_train),))
            x_clean = train_latents[b_idx].to(device=device)
            t_val = random.uniform(10.0, 990.0)
            sig = t_val / 1000.0
            eps = torch.randn_like(x_clean)
            x_noisy = x_clean.clone()
            x_noisy[:, :, cond_latents:] = (1.0 - sig) * x_clean[:, :, cond_latents:] + sig * eps[
                :, :, cond_latents:
            ]
            v_tgt = eps[:, :, cond_latents:] - x_clean[:, :, cond_latents:]
            v_pred = transformer.predict_velocity(x_noisy, t_val, cond_latents=cond_latents)[
                :, :, cond_latents:
            ]
            loss = (v_pred.float() - v_tgt.float()).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            scheduler.step()

            if step % args.val_every == 0 or step == args.max_steps:
                last_val_mse = _eval_val_dry()
                if last_val_mse < best_val_mse:
                    best_val_mse = last_val_mse
                    best_step = step
                    save_cosmos3_lora(
                        transformer,
                        lora_out_path,
                        rank=args.lora_rank,
                        alpha=args.lora_alpha,
                        target_modules=targets,
                        use_dora=args.use_dora,
                    )

        if not lora_out_path.is_file():
            save_cosmos3_lora(
                transformer,
                lora_out_path,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                target_modules=targets,
                use_dora=args.use_dora,
            )
        summary = {
            "stage": "video_pred",
            "dry_run": True,
            "history_offsets": list(history_offsets),
            "frame_offsets": list(frame_offsets),
            "cond_latents": cond_latents,
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "lora_pathway": args.lora_pathway,
            "use_dora": bool(args.use_dora),
            "total_steps": int(args.max_steps),
            "best_step": int(best_step),
            "best_val_video_mse": float(best_val_mse),
            "final_val_video_mse": float(last_val_mse),
            "backbone_lora_path": str(lora_out_path),
            "elapsed_seconds": float(time.time() - t_start),
        }
        atomic_write_json(summary_path, summary)
        print(
            f"[stage1 dry-run] Complete: best_val_video_mse={best_val_mse:.6f} -> {lora_out_path}",
            flush=True,
        )
        return summary

    # Real Cosmos 3 Edge Stage-1 native rectified-flow denoising LoRA
    from diffusers import Cosmos3OmniPipeline

    train_ds, val_ds, dataset_contract, train_eps, val_eps = _resolve_online_datasets(args, frame_offsets)
    video_fps = float(args.backbone_fps) if args.backbone_fps is not None else float(dataset_contract.fps)
    ckpt_dir = Path(args.backbone_checkpoint).expanduser().resolve()
    print(f"[stage1] Loading Cosmos3OmniPipeline from {ckpt_dir}...", flush=True)
    pipe = Cosmos3OmniPipeline.from_pretrained(str(ckpt_dir), torch_dtype=torch.bfloat16).to(device)

    train_latents = _precache_split_latents(
        vae=pipe.vae,
        dataset=train_ds,
        frame_offsets=frame_offsets,
        device=device,
        image_height=args.image_height,
        image_width=args.image_width,
        vae_cache_dir=args.vae_cache_dir,
        cache_tag="s1_train",
        seed=args.seed,
        dataset_repo_id=train_ds.repo_id,
        dataset_revision=str(args.dataset_revision or getattr(dataset_contract, "revision", "local")),
        episodes=train_eps,
        stride=args.train_stride,
    )
    val_latents = _precache_split_latents(
        vae=pipe.vae,
        dataset=val_ds,
        frame_offsets=frame_offsets,
        device=device,
        image_height=args.image_height,
        image_width=args.image_width,
        vae_cache_dir=args.vae_cache_dir,
        cache_tag="s1_val",
        seed=args.seed,
        dataset_repo_id=val_ds.repo_id,
        dataset_revision=str(args.dataset_revision or getattr(dataset_contract, "revision", "local")),
        episodes=val_eps,
        stride=args.val_stride,
    )

    # Free WanVAE from VRAM once latents are precached
    pipe.vae.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t_lat = int(train_latents.shape[2])
    if t_lat < 2:
        raise ValueError(
            f"Stage-1 video_pred requires T_lat >= 2 latents (e.g. >=5 frames), got T_lat={t_lat} "
            f"from frame_offsets={list(frame_offsets)}"
        )
    cond_latents = max(1, t_lat - 1)
    cond_frame_indices = list(range(cond_latents))

    pipe.transformer.enable_gradient_checkpointing()
    inject_cosmos3_lora(
        pipe.transformer,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        block_indices=range(len(pipe.transformer.layers)),
        target_modules=targets,
        use_dora=args.use_dora,
    )
    if args.init_backbone_lora is not None:
        info = load_init_backbone_lora(
            pipe.transformer,
            args.init_backbone_lora,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            use_dora=args.use_dora,
            require_nonzero=True,
        )
        print(
            f"[stage1] Initialized LoRA from {info['path']} (l2_norm={info['total_l2_norm']:.4f})", flush=True
        )

    trainable_params = [p for p in pipe.transformer.parameters() if p.requires_grad]
    print(
        f"[stage1] Trainable LoRA params: {sum(p.numel() for p in trainable_params) / 1e6:.2f}M "
        f"(pathway={args.lora_pathway}, r={args.lora_rank}, alpha={args.lora_alpha}, "
        f"T_lat={t_lat}, cond={cond_frame_indices})",
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
        fused=(device.type == "cuda"),
    )
    scheduler = _build_cosine_scheduler(optimizer, warmup_steps=args.warmup_steps, max_steps=args.max_steps)

    prompt_tokens = pipe.text_tokenizer(args.prompt).input_ids
    text_seg = pipe._prepare_text_segment(input_ids=prompt_tokens, device=device)
    sample_latent = torch.zeros_like(train_latents[:1], device=device)
    vision_seg = pipe._prepare_vision_segment(
        input_vision_tokens=sample_latent,
        has_image_condition=True,
        mrope_offset=text_seg["vision_start_temporal_offset"],
        vision_fps=video_fps,
        curr=text_seg["und_len"],
        device=device,
        condition_frame_indexes=cond_frame_indices,
    )
    num_noisy_tokens = vision_seg["num_noisy_vision_tokens"]
    position_ids = torch.cat([text_seg["text_mrope_ids"], vision_seg["vision_mrope_ids"]], dim=1)
    seq_len = text_seg["und_len"] + vision_seg["num_vision_tokens"]

    best_val_mse = float("inf")
    best_step = 0
    last_val_mse = float("inf")
    bad_evals = 0
    fixed_val_ts = (250.0, 500.0, 750.0)
    pipe.transformer.train()

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _micro in range(max(1, args.grad_accum_steps)):
            idx = random.randrange(len(train_latents))
            x_clean = train_latents[idx : idx + 1].to(device=device, dtype=torch.bfloat16)
            t_val = random.uniform(10.0, 990.0)
            sigma = t_val / 1000.0
            eps = torch.randn_like(x_clean)
            x_noisy = x_clean.clone()
            x_noisy[:, :, cond_latents:] = (1.0 - sigma) * x_clean[:, :, cond_latents:] + sigma * eps[
                :, :, cond_latents:
            ]
            v_target = eps[:, :, cond_latents:] - x_clean[:, :, cond_latents:]
            vision_ts = torch.full((num_noisy_tokens,), t_val, device=device)
            with (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else nullcontext()
            ):
                preds_vision, _, _ = pipe.transformer(
                    input_ids=text_seg["input_ids"],
                    text_indexes=text_seg["text_indexes"],
                    position_ids=position_ids,
                    und_len=text_seg["und_len"],
                    sequence_length=seq_len,
                    vision_tokens=[x_noisy],
                    vision_token_shapes=vision_seg["vision_token_shapes"],
                    vision_sequence_indexes=vision_seg["vision_sequence_indexes"],
                    vision_mse_loss_indexes=vision_seg["vision_mse_loss_indexes"],
                    vision_timesteps=vision_ts,
                    vision_noisy_frame_indexes=vision_seg["vision_noisy_frame_indexes"],
                    return_dict=False,
                )
                v_pred = preds_vision[0][:, :, cond_latents:]
                loss = (v_pred.float() - v_target.float()).square().mean() / max(1, args.grad_accum_steps)
            torch.autograd.backward(loss, inputs=trainable_params)
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == 1:
            print(
                f"[stage1] Step {step}/{args.max_steps} | Train MSE: {step_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e} | Elapsed: {time.time() - t_start:.1f}s",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.max_steps:
            pipe.transformer.eval()
            val_losses: list[float] = []
            val_rng = random.Random(args.seed + 999)
            val_gen = torch.Generator(device=device).manual_seed(args.seed + 999)
            val_indices = val_rng.sample(range(len(val_latents)), min(32, len(val_latents)))
            with torch.no_grad():
                for v_i in val_indices:
                    v_clean = val_latents[v_i : v_i + 1].to(device=device, dtype=torch.bfloat16)
                    for t_eval in fixed_val_ts:
                        sig = t_eval / 1000.0
                        eps = torch.randn(
                            v_clean.shape, generator=val_gen, device=device, dtype=v_clean.dtype
                        )
                        v_noisy = v_clean.clone()
                        v_noisy[:, :, cond_latents:] = (1.0 - sig) * v_clean[:, :, cond_latents:] + sig * eps[
                            :, :, cond_latents:
                        ]
                        v_tgt = eps[:, :, cond_latents:] - v_clean[:, :, cond_latents:]
                        v_ts = torch.full((num_noisy_tokens,), t_eval, device=device)
                        preds, _, _ = pipe.transformer(
                            input_ids=text_seg["input_ids"],
                            text_indexes=text_seg["text_indexes"],
                            position_ids=position_ids,
                            und_len=text_seg["und_len"],
                            sequence_length=seq_len,
                            vision_tokens=[v_noisy],
                            vision_token_shapes=vision_seg["vision_token_shapes"],
                            vision_sequence_indexes=vision_seg["vision_sequence_indexes"],
                            vision_mse_loss_indexes=vision_seg["vision_mse_loss_indexes"],
                            vision_timesteps=v_ts,
                            vision_noisy_frame_indexes=vision_seg["vision_noisy_frame_indexes"],
                            return_dict=False,
                        )
                        v_mse = float(
                            (preds[0][:, :, cond_latents:].float() - v_tgt.float()).square().mean().item()
                        )
                        val_losses.append(v_mse)
            last_val_mse = sum(val_losses) / max(1, len(val_losses))
            pipe.transformer.train()
            is_best = last_val_mse < best_val_mse
            if is_best:
                best_val_mse = last_val_mse
                best_step = step
                bad_evals = 0
                save_cosmos3_lora(
                    pipe.transformer,
                    lora_out_path,
                    rank=args.lora_rank,
                    alpha=args.lora_alpha,
                    target_modules=targets,
                    use_dora=args.use_dora,
                )
            else:
                bad_evals += 1
            marker = " *** BEST ***" if is_best else ""
            print(
                f"[stage1 Val @ {step}] Val Video MSE: {last_val_mse:.5f} (best: {best_val_mse:.5f}){marker}",
                flush=True,
            )
            if bad_evals >= args.patience:
                print(f"[stage1] Early stopping after {bad_evals} non-improving evals.", flush=True)
                break

    summary = {
        "stage": "video_pred",
        "dry_run": False,
        "history_offsets": list(history_offsets),
        "frame_offsets": list(frame_offsets),
        "cond_latents": cond_latents,
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "lora_pathway": args.lora_pathway,
        "use_dora": bool(args.use_dora),
        "train_episodes": list(train_eps),
        "val_episodes": list(val_eps),
        "total_steps": int(step),
        "best_step": int(best_step),
        "best_val_video_mse": float(best_val_mse),
        "final_val_video_mse": float(last_val_mse),
        "backbone_lora_path": str(lora_out_path),
        "elapsed_seconds": float(time.time() - t_start),
    }
    atomic_write_json(summary_path, summary)
    print(f"[stage1] Finished! Summary -> {summary_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Current State q_t Prediction from Past Frames + Past Poses ONLY
# ---------------------------------------------------------------------------


def _apply_stage2_consistent_offset(
    past_poses: Tensor,
    target_q_t: Tensor,
    *,
    offset_aug_deg: float,
    arm_dim: int = 5,
) -> tuple[Tensor, Tensor]:
    """Apply the SAME constant calibration offset ``c`` to arm joints of ``past_poses`` and ``target_q_t``."""
    if offset_aug_deg <= 0.0:
        return past_poses, target_q_t
    bsz = target_q_t.shape[0]
    cal_off = (
        torch.rand((bsz, arm_dim), device=target_q_t.device, dtype=target_q_t.dtype) * 2.0 - 1.0
    ) * float(offset_aug_deg)
    out_past = past_poses.clone()
    out_tgt = target_q_t.clone()
    out_past[:, :, :arm_dim] = out_past[:, :, :arm_dim] + cal_off[:, None, :]
    out_tgt[:, :arm_dim] = out_tgt[:, :arm_dim] + cal_off
    return out_past, out_tgt


def run_stage2_state_pred(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    set_seed(args.seed)
    history_offsets = parse_history_offsets(args.history_offsets)
    assert history_offsets is not None
    if len(history_offsets) < 2:
        raise ValueError(
            f"Stage-2 state_pred requires at least 2 history offsets so past poses (k < T-1) are non-empty; "
            f"got {list(history_offsets)}"
        )
    targets = _resolve_target_modules(args.lora_pathway)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_out_path = output_dir / "stage2_backbone_lora.safetensors"
    decoder_out_path = output_dir / "stage2_decoder.safetensors"
    summary_path = output_dir / "stage2_summary.json"
    t_start = time.time()

    if args.dry_run:
        n_train, n_val = 16, 8
        t_hist = len(history_offsets)
        c_lat, t_lat, h_lat, w_lat = 8, 2, 2, 2
        hidden_dim = 16
        g = torch.Generator().manual_seed(args.seed + 7)
        train_latents = torch.randn((n_train, c_lat, t_lat, h_lat, w_lat), generator=g)
        val_latents = torch.randn((n_val, c_lat, t_lat, h_lat, w_lat), generator=g)
        # Full [N, T, 6] states; current state q_t = full[:, -1, :] is strictly withheld from past_poses!
        train_hist_full = torch.randn((n_train, t_hist, ACTION_DIM), generator=g) * 20.0
        val_hist_full = torch.randn((n_val, t_hist, ACTION_DIM), generator=g) * 20.0
        train_past_poses = train_hist_full[:, :-1, :].contiguous()
        train_target_q = train_hist_full[:, -1, :].contiguous()
        val_past_poses = val_hist_full[:, :-1, :].contiguous()
        val_target_q = val_hist_full[:, -1, :].contiguous()
        past_rel_times = torch.tensor(
            [float(o) / 30.0 for o in history_offsets[:-1]], device=device, dtype=torch.float32
        )

        # 2-layer synthetic transformer mirrors 28 -> 20 truncation when loading Stage-1 LoRA
        transformer = SyntheticTinyCosmos3Transformer(
            num_layers=2, hidden_dim=hidden_dim, latent_channels=c_lat
        ).to(device=device)
        inject_cosmos3_lora(
            transformer,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            block_indices=range(len(transformer.layers)),
            target_modules=targets,
            use_dora=args.use_dora,
        )
        init_lora_info = None
        if args.init_backbone_lora is not None:
            init_lora_info = load_init_backbone_lora(
                transformer,
                args.init_backbone_lora,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                use_dora=args.use_dora,
                require_nonzero=True,
            )

        normalizer = SmolVLANormalizer.from_training_tensors(
            state=train_target_q,
            action=train_target_q.unsqueeze(1).expand(-1, 30, -1),
        )
        save_file(
            normalizer.state_dict(),
            str(output_dir / "normalizer.safetensors"),
            metadata={"artifact": "smolvla_mean_std_normalizer", "source_split": "train"},
        )
        decoder = build_synthetic_tiny_decoder(
            input_channels=hidden_dim,
            normalizer=normalizer,
            device=device,
            history_pose_dim=ACTION_DIM,
            history_offsets=history_offsets,
            history_fps=30.0,
            enable_state_pred_head=True,
        )
        # Keep pretrained action expert frozen during Stage 2; train visual/pose adapters + state_pred_head + LoRA
        decoder.expert.requires_grad_(False)
        decoder.prefix_key_projection.requires_grad_(False)
        decoder.prefix_value_projection.requires_grad_(False)

        bb_params = [p for p in transformer.parameters() if p.requires_grad]
        dec_params = [p for p in decoder.parameters() if p.requires_grad]
        dec_lr = float(args.decoder_lr) if args.decoder_lr is not None else float(args.lr)
        optimizer = torch.optim.AdamW(
            [{"params": bb_params, "lr": args.lr}, {"params": dec_params, "lr": dec_lr}],
            weight_decay=args.weight_decay,
        )
        scheduler = _build_cosine_scheduler(
            optimizer, warmup_steps=args.warmup_steps, max_steps=args.max_steps
        )

        def _eval_state_dry() -> dict[str, float]:
            transformer.eval()
            decoder.eval()
            with torch.no_grad():
                ctx_v = transformer.forward_tokens(val_latents.to(device=device))
                pred_v = decoder.predict_state(
                    ctx_v,
                    history_poses=val_past_poses.to(device=device),
                    history_rel_times=past_rel_times,
                )
                tgt_v = val_target_q.to(device=device)
                sq = (pred_v.float() - tgt_v.float()).square()
                mse = float(sq.mean().item())
                rmse = math.sqrt(mse)
                arm_rmse = math.sqrt(float(sq[:, :5].mean().item()))
                grip_rmse = math.sqrt(float(sq[:, 5].mean().item()))
            transformer.train()
            decoder.train()
            return {
                "val_state_mse": mse,
                "val_state_rmse_deg": rmse,
                "val_arm_rmse_deg": arm_rmse,
                "val_gripper_rmse": grip_rmse,
            }

        best_val_rmse = float("inf")
        best_metrics: dict[str, float] = {}
        best_step = 0
        transformer.train()
        decoder.train()
        for step in range(1, args.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            b_idx = torch.randint(0, n_train, (min(args.batch_size, n_train),))
            lat_b = train_latents[b_idx].to(device=device)
            past_b = train_past_poses[b_idx].to(device=device)
            tgt_b = train_target_q[b_idx].to(device=device)
            past_b, tgt_b = _apply_stage2_consistent_offset(
                past_b, tgt_b, offset_aug_deg=args.state_offset_aug_deg
            )
            ctx_b = transformer.forward_tokens(lat_b)
            pred_q = decoder.predict_state(ctx_b, history_poses=past_b, history_rel_times=past_rel_times)
            loss = F.mse_loss(pred_q, tgt_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bb_params + dec_params, args.grad_clip)
            optimizer.step()
            scheduler.step()

            if step % args.val_every == 0 or step == args.max_steps:
                metrics = _eval_state_dry()
                if metrics["val_state_rmse_deg"] < best_val_rmse:
                    best_val_rmse = metrics["val_state_rmse_deg"]
                    best_metrics = metrics
                    best_step = step
                    save_cosmos3_lora(
                        transformer,
                        lora_out_path,
                        rank=args.lora_rank,
                        alpha=args.lora_alpha,
                        target_modules=targets,
                        use_dora=args.use_dora,
                    )
                    save_file(decoder.state_dict(), str(decoder_out_path))

        summary = {
            "stage": "state_pred",
            "dry_run": True,
            "history_offsets": list(history_offsets),
            "past_pose_offsets": list(history_offsets[:-1]),
            "current_state_withheld": True,
            "lora_rank": int(args.lora_rank),
            "lora_alpha": float(args.lora_alpha),
            "lora_pathway": args.lora_pathway,
            "use_dora": bool(args.use_dora),
            "init_backbone_lora": init_lora_info,
            "total_steps": int(args.max_steps),
            "best_step": int(best_step),
            "best_val_state_rmse_deg": float(best_val_rmse),
            "best_val_arm_rmse_deg": float(best_metrics.get("val_arm_rmse_deg", best_val_rmse)),
            "best_val_gripper_rmse": float(best_metrics.get("val_gripper_rmse", best_val_rmse)),
            "best_val_state_mse": float(best_metrics.get("val_state_mse", best_val_rmse**2)),
            "backbone_lora_path": str(lora_out_path),
            "decoder_weights_path": str(decoder_out_path),
            "elapsed_seconds": float(time.time() - t_start),
        }
        atomic_write_json(summary_path, summary)
        print(
            f"[stage2 dry-run] Complete: best_val_state_rmse_deg={best_val_rmse:.4f} -> "
            f"{lora_out_path}, {decoder_out_path}",
            flush=True,
        )
        return summary

    # Real Cosmos 3 Edge Stage-2 state prediction from past poses + frames ONLY
    train_ds, val_ds, dataset_contract, train_eps, val_eps = _resolve_online_datasets(args, history_offsets)
    ds_fps = float(getattr(dataset_contract, "fps", 30.0) or 30.0)
    resolved_fps = float(args.backbone_fps) if args.backbone_fps is not None else ds_fps
    ckpt_dir = Path(args.backbone_checkpoint).expanduser().resolve()

    ext_cfg = Cosmos3ExtractorConfig(
        backbone_name="cosmos3-edge",
        checkpoint_path=ckpt_dir,
        hidden_layers=(int(args.backbone_layer),),
        device=str(device),
        dtype="bfloat16",
        fps=resolved_fps,
        base_fps=24.0,
        prompt=args.prompt,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        trainable_lora=True,
        lora_use_dora=args.use_dora,
        lora_pathway=args.lora_pathway,
        gradient_checkpointing=True,
        compile_dit=False,
        compile_vae=False,
    )
    print(
        f"[stage2] Loading Cosmos3FeatureExtractor (layer {args.backbone_layer}, {args.lora_pathway})...",
        flush=True,
    )
    extractor = Cosmos3FeatureExtractor(ext_cfg)
    init_lora_info = None
    if args.init_backbone_lora is not None:
        init_lora_info = load_init_backbone_lora(
            extractor.transformer,
            args.init_backbone_lora,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            use_dora=args.use_dora,
            require_nonzero=True,
        )
        print(
            f"[stage2] Loaded Stage-1 LoRA from {init_lora_info['path']} "
            f"(l2_norm={init_lora_info['total_l2_norm']:.4f}, max_abs_B={init_lora_info['max_abs_lora_B']:.4e})",
            flush=True,
        )

    assert extractor.vae is not None
    train_latents = _precache_split_latents(
        vae=extractor.vae,
        dataset=train_ds,
        frame_offsets=history_offsets,
        device=device,
        image_height=args.image_height,
        image_width=args.image_width,
        vae_cache_dir=args.vae_cache_dir,
        cache_tag="s2_train",
        seed=args.seed,
        dataset_repo_id=train_ds.repo_id,
        dataset_revision=str(args.dataset_revision or getattr(dataset_contract, "revision", "local")),
        episodes=train_eps,
        stride=args.train_stride,
    )
    val_latents = _precache_split_latents(
        vae=extractor.vae,
        dataset=val_ds,
        frame_offsets=history_offsets,
        device=device,
        image_height=args.image_height,
        image_width=args.image_width,
        vae_cache_dir=args.vae_cache_dir,
        cache_tag="s2_val",
        seed=args.seed,
        dataset_repo_id=val_ds.repo_id,
        dataset_revision=str(args.dataset_revision or getattr(dataset_contract, "revision", "local")),
        episodes=val_eps,
        stride=args.val_stride,
    )
    extractor.vae.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _gather_past_and_target(ds: OnlineVideoDataset) -> tuple[Tensor, Tensor]:
        past_list: list[Tensor] = []
        tgt_list: list[Tensor] = []
        for idx_i, (ep_i, frame_i, _local_i) in enumerate(ds.index_map):
            ep_st = ds._ram_ep_states[ep_i]
            win = clamp_history_window_indices(frame_i, int(ep_st.shape[0]), history_offsets)
            # Strictly withhold k = T - 1 (current state q_t); feed ONLY past poses k < T - 1!
            past_list.append(ep_st[win[:-1]])
            tgt_list.append(ds._ram_states[idx_i][:ACTION_DIM].to(dtype=torch.float32))
        return torch.stack(past_list, dim=0), torch.stack(tgt_list, dim=0)

    train_past_poses, train_target_q = _gather_past_and_target(train_ds)
    val_past_poses, val_target_q = _gather_past_and_target(val_ds)
    past_rel_times = torch.tensor(
        [float(o) / ds_fps for o in history_offsets[:-1]], device=device, dtype=torch.float32
    )

    normalizer = compute_online_training_normalizer(train_ds, train_eps, output_dir)
    decoder = SmolExpertActionDecoder.from_pretrained(
        args.smolvla_checkpoint,
        normalizer=normalizer,
        device=device,
        input_channels=int(ext_cfg.hidden_dim),
        history_pose_dim=ACTION_DIM,
        history_offsets=history_offsets,
        history_fps=ds_fps,
        enable_state_pred_head=True,
    )
    # Keep action expert untouched during Stage-2 visual+pose pretraining
    decoder.expert.requires_grad_(False)
    decoder.prefix_key_projection.requires_grad_(False)
    decoder.prefix_value_projection.requires_grad_(False)

    bb_params = [p for p in extractor.parameters() if p.requires_grad]
    dec_params = [p for p in decoder.parameters() if p.requires_grad]
    dec_lr = float(args.decoder_lr) if args.decoder_lr is not None else float(args.lr)
    optimizer = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr}, {"params": dec_params, "lr": dec_lr}],
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )
    scheduler = _build_cosine_scheduler(optimizer, warmup_steps=args.warmup_steps, max_steps=args.max_steps)

    @torch.no_grad()
    def _eval_state_real() -> dict[str, float]:
        extractor.eval()
        decoder.eval()
        sq_total = torch.zeros(ACTION_DIM, dtype=torch.float64, device=device)
        n_v = len(val_latents)
        eval_bs = max(1, args.batch_size)
        for s in range(0, n_v, eval_bs):
            e = min(n_v, s + eval_bs)
            lat_b = val_latents[s:e].to(device=device, non_blocking=True)
            past_b = val_past_poses[s:e].to(device=device, dtype=torch.float32, non_blocking=True)
            tgt_b = val_target_q[s:e].to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                ctx_b = extractor.forward_transformer_blocks(lat_b)[int(args.backbone_layer)]
                pred_b = decoder.predict_state(ctx_b, history_poses=past_b, history_rel_times=past_rel_times)
            sq_total += (pred_b.double() - tgt_b.double()).square().sum(dim=0)
        per_j_mse = sq_total / max(1, n_v)
        mse = float(per_j_mse.mean().item())
        rmse = math.sqrt(mse)
        arm_rmse = math.sqrt(float(per_j_mse[:5].mean().item()))
        grip_rmse = math.sqrt(float(per_j_mse[5].item()))
        decoder.train()
        return {
            "val_state_mse": mse,
            "val_state_rmse_deg": rmse,
            "val_arm_rmse_deg": arm_rmse,
            "val_gripper_rmse": grip_rmse,
        }

    best_val_rmse = float("inf")
    best_metrics: dict[str, float] = {}
    best_step = 0
    bad_evals = 0
    n_train = len(train_latents)
    decoder.train()

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _micro in range(max(1, args.grad_accum_steps)):
            b_idx = torch.randint(0, n_train, (args.batch_size,))
            lat_b = train_latents[b_idx].to(device=device, non_blocking=True)
            past_b = train_past_poses[b_idx].to(device=device, dtype=torch.float32, non_blocking=True)
            tgt_b = train_target_q[b_idx].to(device=device, dtype=torch.float32, non_blocking=True)
            past_b, tgt_b = _apply_stage2_consistent_offset(
                past_b, tgt_b, offset_aug_deg=args.state_offset_aug_deg
            )
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                ctx_b = extractor.forward_transformer_blocks(lat_b)[int(args.backbone_layer)]
                pred_b = decoder.predict_state(ctx_b, history_poses=past_b, history_rel_times=past_rel_times)
                loss = F.mse_loss(pred_b, tgt_b) / max(1, args.grad_accum_steps)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(bb_params + dec_params, args.grad_clip)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == 1:
            print(
                f"[stage2] Step {step}/{args.max_steps} | Train State MSE: {step_loss:.3f} "
                f"(RMSE ~{math.sqrt(max(0.0, step_loss)):.2f} deg) | "
                f"LR: {scheduler.get_last_lr()[0]:.2e} | Elapsed: {time.time() - t_start:.1f}s",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.max_steps:
            metrics = _eval_state_real()
            is_best = metrics["val_state_rmse_deg"] < best_val_rmse
            if is_best:
                best_val_rmse = metrics["val_state_rmse_deg"]
                best_metrics = metrics
                best_step = step
                bad_evals = 0
                save_cosmos3_lora(
                    extractor.transformer,
                    lora_out_path,
                    rank=args.lora_rank,
                    alpha=args.lora_alpha,
                    target_modules=targets,
                    use_dora=args.use_dora,
                )
                save_file(decoder.state_dict(), str(decoder_out_path))
            else:
                bad_evals += 1
            marker = " *** BEST ***" if is_best else ""
            print(
                f"[stage2 Val @ {step}] state_rmse_deg={metrics['val_state_rmse_deg']:.3f} "
                f"(Arm: {metrics['val_arm_rmse_deg']:.3f} deg, Grip: {metrics['val_gripper_rmse']:.3f}) "
                f"(best: {best_val_rmse:.3f}){marker}",
                flush=True,
            )
            if bad_evals >= args.patience:
                print(f"[stage2] Early stopping after {bad_evals} non-improving evals.", flush=True)
                break

    summary = {
        "stage": "state_pred",
        "dry_run": False,
        "history_offsets": list(history_offsets),
        "past_pose_offsets": list(history_offsets[:-1]),
        "current_state_withheld": True,
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "lora_pathway": args.lora_pathway,
        "use_dora": bool(args.use_dora),
        "init_backbone_lora": init_lora_info,
        "train_episodes": list(train_eps),
        "val_episodes": list(val_eps),
        "total_steps": int(step),
        "best_step": int(best_step),
        "best_val_state_rmse_deg": float(best_val_rmse),
        "best_val_arm_rmse_deg": float(best_metrics.get("val_arm_rmse_deg", best_val_rmse)),
        "best_val_gripper_rmse": float(best_metrics.get("val_gripper_rmse", best_val_rmse)),
        "best_val_state_mse": float(best_metrics.get("val_state_mse", best_val_rmse**2)),
        "backbone_lora_path": str(lora_out_path),
        "decoder_weights_path": str(decoder_out_path),
        "elapsed_seconds": float(time.time() - t_start),
    }
    atomic_write_json(summary_path, summary)
    print(f"[stage2] Finished! Summary -> {summary_path}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=str,
        choices=("video_pred", "state_pred"),
        required=True,
        help="Pretraining stage: 'video_pred' (Stage 1 native Cosmos 3 denoising LoRA) or 'state_pred' (Stage 2 q_t prediction from past frames+poses).",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Output directory for stage artifacts."
    )
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        default=_default_vam_cache_dir() / "cosmos3-edge",
        help="Path to Cosmos 3 Edge checkpoint directory.",
    )
    parser.add_argument(
        "--smolvla-checkpoint",
        type=str,
        default=SMOLVLA_CHECKPOINT,
        help="Pretrained SmolVLA checkpoint for Stage-2 SmolExpert visual/pose encoder initialization.",
    )
    parser.add_argument("--dataset-repo-id", type=str, default=CUBE_OUT_OF_BOX_CONTRACT.repo_id)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--dataset-revision", type=str, default=None)
    parser.add_argument("--train-episodes", type=str, default=None)
    parser.add_argument("--val-episodes", type=str, default=None)
    parser.add_argument("--train-stride", type=int, default=3)
    parser.add_argument("--val-stride", type=int, default=20)
    parser.add_argument(
        "--history-offsets",
        type=str,
        default=DEFAULT_HISTORY_OFFSETS,
        help="Comma-separated causal frame offsets ending at 0 (default: '-150,-75,-30,-10,0').",
    )
    parser.add_argument(
        "--future-offsets",
        type=str,
        default="",
        help="Optional strictly positive future offsets for Stage-1 video_pred (e.g. '5,10,15,20').",
    )
    parser.add_argument("--prompt", type=str, default="take cube out of box")
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--backbone-fps", type=float, default=None)
    parser.add_argument("--backbone-layer", type=int, default=20)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument(
        "--lora-pathway",
        type=str,
        choices=("gen_only", "dual", "und_only"),
        default="gen_only",
    )
    parser.add_argument("--use-dora", "--dora", dest="use_dora", action="store_true", default=False)
    parser.add_argument(
        "--init-backbone-lora",
        type=Path,
        default=None,
        help="Optional pretrained LoRA safetensors (e.g. Stage-1 stage1_backbone_lora.safetensors).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--state-offset-aug-deg", type=float, default=0.0)
    parser.add_argument("--vae-cache-dir", type=str, default=str(_default_vam_cache_dir() / "vae_cache"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run fast synthetic CPU end-to-end pretraining without downloading external checkpoints.",
    )
    return parser.parse_args(_normalize_negative_list_args(argv))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir.expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory {out_dir} is not empty; pass --overwrite to reuse it.")
    if args.stage == "video_pred":
        run_stage1_video_pred(args)
    elif args.stage == "state_pred":
        run_stage2_state_pred(args)
    else:
        raise ValueError(f"Unknown stage: {args.stage!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
