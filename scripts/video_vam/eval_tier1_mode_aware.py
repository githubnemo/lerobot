#!/usr/bin/env python3
"""Tier-1 Mode-Aware & Closed-Loop-Proxy Offline Evaluation Suite for SmolVLA Checkpoints.

Designed to test which offline metrics actually agree with real-robot performance when naive
single-sample L2 RMSE fails (e.g. exp029 live on shabby: 20k >> 5k > 2.5k, while naive First-5
RMSE ranked 2.5k < 5k < 20k).

Computes 6 metric families on held-out episodes (`52:60` of `Orellius/so101_stack_cubes_full_telemetry`):
  1. Standard L2 baselines: `single_f5`, `single_full30`, `mean_k_f5`
  2. Mode-aware Best-of-K (K=16 stochastic flow draws): `best_of_k_f5`, `best_of_k_full30`, `k_spread_std`
  3. Phase/speed-invariant geometry: `lag_tol_full30` (±6 frames = ±0.2s), `best_of_k_lag_tol`, `chamfer_arm`
  4. Decisiveness / non-hedging: `vel_ratio_moving`, `grip_event_recall`, `grip_peak_delta_ratio`
  5. Visual grounding & robustness: `cvs` (vis/state ratio), `vis_resp_deg`, `cal_shift_sens_deg`
  6. Temporal consistency: `chunk_consistency_deg` (consecutive overlapping frames)
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE


def load_heldout_anchors(
    repo_id: str,
    revision: str,
    val_episodes: list[int],
    stride: int = 12,
    history_size: int = 1,
    history_stride: int = 1,
) -> dict[str, torch.Tensor]:
    """Decode held-out episodes sequentially via PyAV and build anchor tensors (with t+1 pairs).

    When ``history_size == 1``, returns ``imgs`` shaped ``[N, 3, H, W]`` (backward compatible).
    When ``history_size > 1``, returns ``imgs`` shaped ``[N, T, 3, H, W]`` with causal clamping.
    """
    ds = LeRobotDataset(
        repo_id, revision=revision, episodes=val_episodes, video_backend="pyav", return_uint8=True
    )
    meta = ds.meta
    root = ds.root
    hf = ds.hf_dataset
    ep_col = np.asarray(hf["episode_index"])
    ts_col = np.asarray(hf["timestamp"], dtype=np.float64)
    st_col = np.asarray(hf["observation.state"], dtype=np.float32)
    act_col = np.asarray(hf["action"], dtype=np.float32)
    cam_key = "observation.images.front"

    # Decode each MP4 once
    decoded: dict[str, tuple[list[np.ndarray], list[float]]] = {}
    for ep_idx in val_episodes:
        vp = str(root / meta.get_video_file_path(ep_idx, cam_key))
        if vp in decoded:
            continue
        frames, tss = [], []
        with av.open(vp) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            tb = float(stream.time_base) if stream.time_base is not None else 1.0 / float(meta.fps)
            fps_v = float(stream.average_rate) if stream.average_rate is not None else float(meta.fps)
            for fr in container.decode(stream):
                frames.append(fr.to_ndarray(format="rgb24"))
                tss.append(float(fr.pts * tb) if fr.pts is not None else len(tss) / fps_v)
        decoded[vp] = (frames, tss)

    def _get_frame(vp: str, qt: float) -> np.ndarray:
        frames, tss = decoded[vp]
        pos = bisect.bisect_left(tss, qt)
        if pos <= 0:
            fi = 0
        elif pos >= len(frames):
            fi = len(frames) - 1
        else:
            fi = pos if abs(tss[pos] - qt) < abs(qt - tss[pos - 1]) else pos - 1
        return frames[fi]

    def _get_window(vp: str, ep_ts: np.ndarray, t_idx: int) -> np.ndarray:
        if history_size <= 1:
            return _get_frame(vp, float(ep_ts[t_idx]))
        win = [
            _get_frame(vp, float(ep_ts[max(0, t_idx - (history_size - 1 - k) * history_stride)]))
            for k in range(history_size)
        ]
        return np.stack(win, axis=0)  # [T, H, W, 3]

    imgs, imgs_next, states, states_next, act_chunks, act_padded, is_pad, ep_ids = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    lag_pad = 6  # allow +/- 6 frames around t for lag-tolerant matching
    horizon = 30
    for ep_idx in val_episodes:
        idxs = np.nonzero(ep_col == ep_idx)[0]
        if len(idxs) < horizon + lag_pad + 2:
            continue
        from_ts = float(meta.episodes[ep_idx][f"videos/{cam_key}/from_timestamp"])
        vp = str(root / meta.get_video_file_path(ep_idx, cam_key))
        ep_ts = ts_col[idxs] + from_ts
        ep_st = st_col[idxs]
        ep_act = act_col[idxs]
        T_ep = len(idxs)

        for t in range(lag_pad, T_ep - horizon - lag_pad - 1, stride):
            imgs.append(_get_window(vp, ep_ts, t))
            imgs_next.append(_get_window(vp, ep_ts, t + 1))
            states.append(ep_st[t])
            states_next.append(ep_st[t + 1])
            act_chunks.append(ep_act[t : t + horizon])
            # Window [t - lag_pad : t + horizon + lag_pad] of length horizon + 2*lag_pad
            act_padded.append(ep_act[t - lag_pad : t + horizon + lag_pad])
            is_pad.append(np.zeros(horizon, dtype=bool))
            ep_ids.append(ep_idx)

    imgs_t = torch.from_numpy(np.stack(imgs))
    imgs_next_t = torch.from_numpy(np.stack(imgs_next))
    if history_size <= 1:
        imgs_t = imgs_t.permute(0, 3, 1, 2).float() / 255.0
        imgs_next_t = imgs_next_t.permute(0, 3, 1, 2).float() / 255.0
    else:
        imgs_t = imgs_t.permute(0, 1, 4, 2, 3).float() / 255.0  # [N, T, 3, H, W]
        imgs_next_t = imgs_next_t.permute(0, 1, 4, 2, 3).float() / 255.0

    return {
        "imgs": imgs_t,
        "imgs_next": imgs_next_t,
        "states": torch.from_numpy(np.stack(states)),
        "states_next": torch.from_numpy(np.stack(states_next)),
        "actions": torch.from_numpy(np.stack(act_chunks)),  # [N, 30, 6]
        "actions_window": torch.from_numpy(np.stack(act_padded)),  # [N, 42, 6]
        "ep_ids": torch.tensor(ep_ids, dtype=torch.long),
    }


@torch.no_grad()
def encode_images_once(policy: SmolVLAPolicy, imgs: torch.Tensor, bs: int = 64) -> torch.Tensor:
    device = torch.device("cuda")
    out = []
    for s in range(0, len(imgs), bs):
        batch = imgs[s : s + bs].to(device)
        prep, _ = policy.prepare_images({"observation.images.front": batch})
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = policy.model.vlm_with_expert.embed_image(prep[0]).to(torch.bfloat16)
        out.append(emb.cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def sample_chunks(
    policy: SmolVLAPolicy,
    img_embs: torch.Tensor,
    states_pad: torch.Tensor,
    lang_tokens_1: torch.Tensor,
    lang_masks_1: torch.Tensor,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    k_samples: int = 1,
    seed: int = 42,
    eval_bs: int = 32,
    states_phys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Returns `[N, K, 30, 6]` physical-degree action predictions."""
    device = act_mean.device
    N = img_embs.shape[0]
    use_delta = bool(getattr(policy.config, "delta_actions", False))
    eff_mean = act_mean.clone()
    eff_std = act_std.clone()
    if use_delta and getattr(policy.config, "delta_action_mean", None) is not None:
        eff_mean[:5] = torch.tensor(policy.config.delta_action_mean, device=device, dtype=torch.float32)
        eff_std[:5] = torch.tensor(policy.config.delta_action_std, device=device, dtype=torch.float32)
    preds_k = []
    for k in range(k_samples):
        preds_n = []
        for s in range(0, N, eval_bs):
            e = min(N, s + eval_bs)
            bs = e - s
            im = img_embs[s:e].to(device)
            st = states_pad[s:e].to(device)
            img_m = [torch.ones(bs, dtype=torch.bool, device=device)]
            lt = lang_tokens_1.expand(bs, -1)
            lm = lang_masks_1.expand(bs, -1)
            gen = torch.Generator(device=device).manual_seed(seed + k * 10007 + s)
            noise = torch.randn(
                (bs, policy.config.chunk_size, policy.config.max_action_dim),
                device=device,
                dtype=torch.float32,
                generator=gen,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_norm = policy.model.sample_actions([im], img_m, lt, lm, st, noise=noise)
            pred_phys = pred_norm[:, :30, :6].float() * eff_std + eff_mean
            if use_delta and states_phys is not None:
                pred_phys = pred_phys.clone()
                pred_phys[:, :, :5] = pred_phys[:, :, :5] + states_phys[s:e, None, :5].to(
                    device=device, dtype=torch.float32
                )
            preds_n.append(pred_phys.cpu())
        preds_k.append(torch.cat(preds_n, dim=0))
    return torch.stack(preds_k, dim=1)  # [N, K, 30, 6]


def make_nuisance_jitter(imgs: torch.Tensor, seed: int = 123) -> torch.Tensor:
    """Apply small realistic lighting (+12% brightness/contrast) + 4px translation jitter.

    Works on both ``[N, 3, H, W]`` single frames and ``[N, T, 3, H, W]`` temporal windows
    (applying identical transform across all ``T`` frames of each window).
    """
    torch.manual_seed(seed)
    aug = T.Compose(
        [
            T.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02),
            T.RandomAffine(degrees=1.5, translate=(0.015, 0.015)),
        ]
    )
    if imgs.ndim == 5:
        out = [aug(imgs[i]).clamp(0.0, 1.0) for i in range(len(imgs))]
        return torch.stack(out, dim=0)
    out = []
    for i in range(0, len(imgs), 64):
        out.append(aug(imgs[i : i + 64]).clamp(0.0, 1.0))
    return torch.cat(out, dim=0)


def compute_tier1_metrics(
    *,
    label: str,
    preds: torch.Tensor,
    preds_swap_img: torch.Tensor,
    preds_swap_st: torch.Tensor,
    preds_jit_val: torch.Tensor,
    preds_cal: torch.Tensor,
    preds_next: torch.Tensor,
    anchors: dict[str, torch.Tensor],
    train_anchors: dict[str, torch.Tensor] | None,
    preds_tr: torch.Tensor | None,
    preds_tr_jit: torch.Tensor | None,
    elapsed_s: float,
) -> dict[str, float]:
    """Compute all 6 Tier-1 mode-aware & visual-overfitting metrics from physical-unit predictions."""
    tgt = anchors["actions"]  # [N, 30, 6]
    tgt_win = anchors["actions_window"]  # [N, 42, 6], lag_pad=6
    N = tgt.shape[0]

    single_f5 = math.sqrt((preds[:, 0, :5] - tgt[:, :5]).square().mean().item())
    single_full30 = math.sqrt((preds[:, 0] - tgt).square().mean().item())
    mean_k_f5 = math.sqrt((preds.mean(dim=1)[:, :5] - tgt[:, :5]).square().mean().item())

    err_f5_k = (preds[:, :, :5] - tgt[:, None, :5]).square().mean(dim=(2, 3)).sqrt()
    err_30_k = (preds - tgt[:, None]).square().mean(dim=(2, 3)).sqrt()
    best_of_k_f5 = err_f5_k.min(dim=1).values.mean().item()
    best_of_k_full30 = err_30_k.min(dim=1).values.mean().item()
    k_spread_std = preds.std(dim=1).mean().item()

    lag_pad = 6
    lag_errs_single, lag_errs_k = [], []
    for delta in range(-lag_pad, lag_pad + 1):
        t_shift = tgt_win[:, lag_pad + delta : lag_pad + delta + 30]
        lag_errs_single.append((preds[:, 0] - t_shift).square().mean(dim=(1, 2)).sqrt())
        lag_errs_k.append((preds - t_shift[:, None]).square().mean(dim=(2, 3)).sqrt())
    lag_tol_full30 = torch.stack(lag_errs_single, dim=1).min(dim=1).values.mean().item()
    best_of_k_lag_tol = torch.stack(lag_errs_k, dim=2).amin(dim=(1, 2)).mean().item()

    p_arm = preds[:, 0, :, :5]
    t_arm = tgt[:, :, :5]
    dmat = torch.cdist(p_arm, t_arm)
    chamfer_arm = (
        (0.5 * (dmat.min(dim=2).values.mean(dim=1) + dmat.min(dim=1).values.mean(dim=1))).mean().item()
    )

    gt_disp = (tgt[:, -1, :5] - tgt[:, 0, :5]).norm(dim=-1)
    pred_disp = (preds[:, 0, -1, :5] - preds[:, 0, 0, :5]).norm(dim=-1)
    moving = gt_disp > 5.0
    vel_ratio_moving = (pred_disp[moving] / gt_disp[moving]).mean().item() if moving.any() else float("nan")

    gt_path = (tgt[:, 1:, :5] - tgt[:, :-1, :5]).norm(dim=-1).sum(dim=-1)
    pred_path = (preds[:, 0, 1:, :5] - preds[:, 0, :-1, :5]).norm(dim=-1).sum(dim=-1)
    path_energy_ratio = (pred_path[moving] / gt_path[moving]).mean().item() if moving.any() else float("nan")

    gt_g_delta = tgt[:, :, 5].max(dim=1).values - tgt[:, :, 5].min(dim=1).values
    pred_g_delta = preds[:, 0, :, 5].max(dim=1).values - preds[:, 0, :, 5].min(dim=1).values
    g_events = gt_g_delta > 10.0
    if g_events.any():
        grip_event_recall = (pred_g_delta[g_events] > 10.0).float().mean().item()
        grip_amp_ratio = (pred_g_delta[g_events] / gt_g_delta[g_events]).mean().item()
        gt_g_sign = (tgt[g_events, -1, 5] - tgt[g_events, 0, 5]).sign()
        pred_g_sign = (preds[g_events, 0, -1, 5] - preds[g_events, 0, 0, 5]).sign()
        grip_dir_acc = (gt_g_sign == pred_g_sign).float().mean().item()
    else:
        grip_event_recall = grip_amp_ratio = grip_dir_acc = float("nan")

    vis_resp = (preds[:, 0, :5] - preds_swap_img[:, :5]).abs().mean().item()
    st_resp = (preds[:, 0, :5] - preds_swap_st[:, :5]).abs().mean().item()
    cvs = vis_resp / max(1e-6, st_resp)
    nuisance_val = (preds[:, 0, :5] - preds_jit_val[:, :5]).abs().mean().item()
    v_snr = vis_resp / max(1e-6, nuisance_val)

    if train_anchors is not None and preds_tr is not None and preds_tr_jit is not None:
        nuisance_train = (preds_tr[:, :5] - preds_tr_jit[:, :5]).abs().mean().item()
        overfit_ratio = nuisance_val / max(1e-6, nuisance_train)
        train_f5 = math.sqrt((preds_tr[:, :5] - train_anchors["actions"][:, :5]).square().mean().item())
        f5_gen_gap = single_f5 - train_f5
    else:
        nuisance_train = overfit_ratio = train_f5 = f5_gen_gap = float("nan")

    cal_shift_f5 = math.sqrt((preds_cal[:, :5] - tgt[:, :5]).square().mean().item())
    cal_shift_delta = (preds_cal[:, :5] - preds[:, 0, :5]).abs().mean().item()
    chunk_consistency = (preds[:, 0, 1:16] - preds_next[:, :15]).abs().mean().item()

    return {
        "ckpt": label,
        "anchors": int(N),
        "single_f5": round(single_f5, 3),
        "single_full30": round(single_full30, 3),
        "train_f5": round(train_f5, 3),
        "f5_gen_gap": round(f5_gen_gap, 3),
        "mean_k_f5": round(mean_k_f5, 3),
        "best_of_k_f5": round(best_of_k_f5, 3),
        "best_of_k_full30": round(best_of_k_full30, 3),
        "k_spread_std": round(k_spread_std, 3),
        "lag_tol_full30": round(lag_tol_full30, 3),
        "best_of_k_lag_tol": round(best_of_k_lag_tol, 3),
        "chamfer_arm": round(chamfer_arm, 3),
        "vel_ratio_moving": round(vel_ratio_moving, 3),
        "path_energy_ratio": round(path_energy_ratio, 3),
        "grip_event_recall": round(grip_event_recall, 3),
        "grip_amp_ratio": round(grip_amp_ratio, 3),
        "grip_dir_acc": round(grip_dir_acc, 3),
        "vis_resp_deg": round(vis_resp, 3),
        "st_resp_deg": round(st_resp, 3),
        "cvs": round(cvs, 3),
        "nuisance_val_deg": round(nuisance_val, 3),
        "nuisance_train_deg": round(nuisance_train, 3),
        "v_snr": round(v_snr, 3),
        "overfit_ratio": round(overfit_ratio, 3),
        "cal_shift_f5": round(cal_shift_f5, 3),
        "cal_shift_delta": round(cal_shift_delta, 3),
        "chunk_consistency": round(chunk_consistency, 3),
        "elapsed_s": round(elapsed_s, 1),
    }


def _is_video_vam_checkpoint(ckpt_dir: Path) -> bool:
    cfg_path = ckpt_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("type") == "video_vam":
            return True
    return (ckpt_dir / "best.safetensors").is_file() or (ckpt_dir / "last.safetensors").is_file()


@torch.no_grad()
def evaluate_video_vam_checkpoint(
    ckpt_dir: Path,
    repo_id: str,
    revision: str,
    val_episodes: list[int],
    train_episodes: list[int],
    stride: int,
    k_samples: int = 16,
    task: str = "Stack the cubes on top of each other",
    weights_name: str = "best",
) -> dict[str, float]:
    """Evaluate a Cosmos 3 / Video-VAM checkpoint using the exact same Tier-1 V-SNR & overfit_ratio suite."""
    from safetensors.torch import load_file

    from lerobot.policies.vam.cosmos3_features import Cosmos3ExtractorConfig, Cosmos3FeatureExtractor
    from lerobot.policies.vam.modeling_video_vam import _resolve_cosmos3_checkpoint_path
    from lerobot.policies.vam.smol_expert import SmolExpertActionDecoder, SmolVLANormalizer

    t0 = time.perf_counter()
    device = torch.device("cuda")

    cfg = json.loads((ckpt_dir / "config.json").read_text()) if (ckpt_dir / "config.json").is_file() else {}
    manifest = (
        json.loads((ckpt_dir / "run_manifest.json").read_text())
        if (ckpt_dir / "run_manifest.json").is_file()
        else {}
    )
    m_args = manifest.get("arguments", {})
    history_size = int(cfg.get("history_size", m_args.get("history_size", 1)))
    history_stride = int(cfg.get("history_stride", m_args.get("history_stride", 1)))
    delta_actions = bool(cfg.get("delta_actions", m_args.get("delta_actions", False)))
    tap_layer = int(cfg.get("cosmos3_layer", m_args.get("backbone_layer", 20)) or 20)
    prompt = str(cfg.get("cosmos3_prompt", m_args.get("backbone_prompt", task)) or task)
    fps = float(cfg.get("cosmos3_fps", 30.0))
    img_h = int(cfg.get("cosmos3_image_height", m_args.get("image_height", 480)) or 480)
    img_w = int(cfg.get("cosmos3_image_width", m_args.get("image_width", 640)) or 640)

    anchors = load_heldout_anchors(
        repo_id,
        revision,
        val_episodes,
        stride=stride,
        history_size=history_size,
        history_stride=history_stride,
    )
    train_anchors = load_heldout_anchors(
        repo_id,
        revision,
        train_episodes,
        stride=stride * 2,
        history_size=history_size,
        history_stride=history_stride,
    )

    norm_sd = load_file(str(ckpt_dir / "normalizer.safetensors"))
    normalizer = SmolVLANormalizer(
        state_mean=norm_sd["state_mean"],
        state_std=norm_sd["state_std"],
        action_mean=norm_sd["action_mean"],
        action_std=norm_sd["action_std"],
        eps=float(norm_sd.get("eps", 1e-8)),
    )
    eff_st = int(normalizer.state_mean.shape[0])

    w_file = ckpt_dir / f"{weights_name}.safetensors"
    if not w_file.is_file():
        w_file = ckpt_dir / "best.safetensors"
    lora_file = ckpt_dir / f"{weights_name}_backbone_lora.safetensors"
    if not lora_file.is_file():
        cand = ckpt_dir / "best_backbone_lora.safetensors"
        lora_file = cand if cand.is_file() else None

    decoder = SmolExpertActionDecoder.from_training_checkpoint(
        w_file, normalizer=normalizer, device=device, input_channels=2048
    ).eval()
    extractor = Cosmos3FeatureExtractor(
        Cosmos3ExtractorConfig(
            backbone_name="cosmos3-edge",
            checkpoint_path=_resolve_cosmos3_checkpoint_path(
                Path(cfg.get("cosmos3_checkpoint", "~/.cache/video-vam/cosmos3-edge")).expanduser(),
                backend="cosmos3_edge",
            ),
            hidden_layers=(tap_layer,),
            device="cuda",
            dtype="bfloat16",
            fps=fps,
            prompt=prompt,
            lora_checkpoint=lora_file,
        )
    )

    def _encode_ctx(imgs: torch.Tensor, bs: int = 8) -> torch.Tensor:
        out = []
        for s in range(0, len(imgs), bs):
            b = imgs[s : s + bs].to(device)
            if b.ndim == 4:
                b = b.unsqueeze(2)  # [B, 3, 1, H, W]
            else:
                b = b.permute(0, 2, 1, 3, 4).contiguous()  # [B, 3, T, H, W]
            if b.shape[-2] != img_h or b.shape[-1] != img_w:
                bn, bc, bt, bh, bw = b.shape
                b = (
                    F.interpolate(
                        b.permute(0, 2, 1, 3, 4).reshape(bn * bt, bc, bh, bw),
                        size=(img_h, img_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .reshape(bn, bt, bc, img_h, img_w)
                    .permute(0, 2, 1, 3, 4)
                    .contiguous()
                )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feat = extractor.extract(rgb_frames=b).features.to(torch.bfloat16)
            out.append(feat.cpu())
        return torch.cat(out, dim=0)

    def _sample_vam(
        ctx_all: torch.Tensor, states_all: torch.Tensor, k_n: int, seed: int = 42, bs: int = 16
    ) -> torch.Tensor:
        N_s = ctx_all.shape[0]
        preds_k = []
        for k in range(k_n):
            preds_n = []
            for s in range(0, N_s, bs):
                e = min(N_s, s + bs)
                st = states_all[s:e, :eff_st].to(device=device, dtype=torch.float32)
                cx = ctx_all[s:e].to(device=device, dtype=torch.bfloat16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = decoder.sample_actions(st, cx, seed=seed + k * 10007 + s, use_cuda_graph=False)
                if delta_actions:
                    pred = pred.clone()
                    pred[:, :, :5] = pred[:, :, :5] + st[:, None, :5]
                preds_n.append(pred.float().cpu())
            preds_k.append(torch.cat(preds_n, dim=0))
        return torch.stack(preds_k, dim=1)

    ctx_val = _encode_ctx(anchors["imgs"])
    ctx_next = _encode_ctx(anchors["imgs_next"])
    ctx_jit = _encode_ctx(make_nuisance_jitter(anchors["imgs"], seed=123))
    ctx_tr = _encode_ctx(train_anchors["imgs"])
    ctx_tr_jit = _encode_ctx(make_nuisance_jitter(train_anchors["imgs"], seed=456))

    N = len(anchors["actions"])
    perm = torch.roll(torch.arange(N), shifts=N // 2)
    preds = _sample_vam(ctx_val, anchors["states"], k_n=k_samples, seed=42)
    preds_swap_img = _sample_vam(ctx_val[perm], anchors["states"], k_n=1, seed=42)[:, 0]
    preds_swap_st = _sample_vam(ctx_val, anchors["states"][perm], k_n=1, seed=42)[:, 0]
    preds_jit_val = _sample_vam(ctx_jit, anchors["states"], k_n=1, seed=42)[:, 0]
    preds_next = _sample_vam(ctx_next, anchors["states_next"], k_n=1, seed=42)[:, 0]
    st_shift = anchors["states"].clone()
    st_shift[:, :5] += 5.0
    preds_cal = _sample_vam(ctx_val, st_shift, k_n=1, seed=42)[:, 0]
    preds_tr = _sample_vam(ctx_tr, train_anchors["states"], k_n=1, seed=42)[:, 0]
    preds_tr_jit = _sample_vam(ctx_tr_jit, train_anchors["states"], k_n=1, seed=42)[:, 0]

    label = f"{ckpt_dir.name}:{weights_name}"
    return compute_tier1_metrics(
        label=label,
        preds=preds,
        preds_swap_img=preds_swap_img,
        preds_swap_st=preds_swap_st,
        preds_jit_val=preds_jit_val,
        preds_cal=preds_cal,
        preds_next=preds_next,
        anchors=anchors,
        train_anchors=train_anchors,
        preds_tr=preds_tr,
        preds_tr_jit=preds_tr_jit,
        elapsed_s=time.perf_counter() - t0,
    )


def evaluate_checkpoint(
    ckpt_dir: Path,
    anchors: dict[str, torch.Tensor],
    train_anchors: dict[str, torch.Tensor] | None,
    shared_cache: dict[str, torch.Tensor],
    k_samples: int = 16,
    task: str = "Stack the cubes on top of each other",
) -> dict[str, float]:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    policy = SmolVLAPolicy.from_pretrained(str(ckpt_dir)).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt_dir))

    # Reuse frozen SigLIP embeddings across checkpoints (bit-identical frozen VLM!)
    if "val_emb" not in shared_cache:
        shared_cache["val_emb"] = encode_images_once(policy, anchors["imgs"])
        shared_cache["val_next_emb"] = encode_images_once(policy, anchors["imgs_next"])
        shared_cache["val_jit_emb"] = encode_images_once(
            policy, make_nuisance_jitter(anchors["imgs"], seed=123)
        )
        if train_anchors is not None:
            shared_cache["tr_emb"] = encode_images_once(policy, train_anchors["imgs"])
            shared_cache["tr_jit_emb"] = encode_images_once(
                policy, make_nuisance_jitter(train_anchors["imgs"], seed=456)
            )
    img_embs_shared = shared_cache["val_emb"]
    img_embs_next_shared = shared_cache["val_next_emb"]
    img_embs_jit_shared = shared_cache["val_jit_emb"]

    # Extract state & action normalizer stats from pre/post processors
    st_shape = policy.config.input_features[OBS_STATE].shape[0]
    norm_step = next(s for s in pre.steps if hasattr(s, "_tensor_stats") and OBS_STATE in s._tensor_stats)
    st_mean = norm_step._tensor_stats[OBS_STATE]["mean"].to(device=device, dtype=torch.float32)
    st_std = norm_step._tensor_stats[OBS_STATE]["std"].to(device=device, dtype=torch.float32)

    unnorm_step = next(s for s in post.steps if hasattr(s, "_tensor_stats") and ACTION in s._tensor_stats)
    act_mean = unnorm_step._tensor_stats[ACTION]["mean"].to(device=device, dtype=torch.float32)
    act_std = unnorm_step._tensor_stats[ACTION]["std"].to(device=device, dtype=torch.float32)

    eff_st = int(st_shape)
    st_mean = st_mean[:eff_st]
    st_std = st_std[:eff_st]

    def _prep_state(st_raw: torch.Tensor) -> torch.Tensor:
        s_eff = st_raw[:, :eff_st].to(device)
        s_norm = (s_eff - st_mean) / (st_std + 1e-8)
        return F.pad(s_norm, (0, policy.config.max_state_dim - eff_st))

    st_pad = _prep_state(anchors["states"])
    st_next_pad = _prep_state(anchors["states_next"])

    # Prepare trimmed language tokens once
    dummy = pre(
        {"observation.images.front": torch.zeros(3, 480, 640), OBS_STATE: torch.zeros(st_shape), "task": task}
    )
    lt1 = dummy[OBS_LANGUAGE_TOKENS].to(device)
    lm1 = dummy[OBS_LANGUAGE_ATTENTION_MASK].to(device)
    real_len = max(1, int(lm1[0].sum().item()))
    lt1 = lt1[:, :real_len].contiguous()
    lm1 = lm1[:, :real_len].contiguous()

    # 1. Sample K=16 stochastic chunks per anchor: [N, K, 30, 6]
    preds = sample_chunks(
        policy,
        img_embs_shared,
        st_pad,
        lt1,
        lm1,
        act_mean,
        act_std,
        k_samples=k_samples,
        seed=42,
        states_phys=anchors["states"],
    )
    tgt = anchors["actions"]  # [N, 30, 6]
    tgt_win = anchors["actions_window"]  # [N, 42, 6], lag_pad=6
    N = tgt.shape[0]

    # --- Family 1: Standard L2 Baselines ---
    single_f5 = math.sqrt((preds[:, 0, :5] - tgt[:, :5]).square().mean().item())
    single_full30 = math.sqrt((preds[:, 0] - tgt).square().mean().item())
    mean_k_f5 = math.sqrt((preds.mean(dim=1)[:, :5] - tgt[:, :5]).square().mean().item())

    # --- Family 2: Mode-Aware Best-of-K ---
    err_f5_k = (preds[:, :, :5] - tgt[:, None, :5]).square().mean(dim=(2, 3)).sqrt()  # [N, K]
    err_30_k = (preds - tgt[:, None]).square().mean(dim=(2, 3)).sqrt()  # [N, K]
    best_of_k_f5 = err_f5_k.min(dim=1).values.mean().item()
    best_of_k_full30 = err_30_k.min(dim=1).values.mean().item()
    k_spread_std = preds.std(dim=1).mean().item()

    # --- Family 3: Phase/Speed-Invariant Geometry (Lag-Tolerant ±6 frames = ±0.2s & Chamfer) ---
    lag_pad = 6
    lag_errs_single = []
    lag_errs_k = []
    for delta in range(-lag_pad, lag_pad + 1):
        t_shift = tgt_win[:, lag_pad + delta : lag_pad + delta + 30]  # [N, 30, 6]
        lag_errs_single.append((preds[:, 0] - t_shift).square().mean(dim=(1, 2)).sqrt())  # [N]
        lag_errs_k.append((preds - t_shift[:, None]).square().mean(dim=(2, 3)).sqrt())  # [N, K]
    lag_tol_full30 = torch.stack(lag_errs_single, dim=1).min(dim=1).values.mean().item()
    best_of_k_lag_tol = torch.stack(lag_errs_k, dim=2).amin(dim=(1, 2)).mean().item()

    # Symmetric 5-D arm curve Chamfer distance (pure geometric path, 100% speed-invariant)
    p_arm = preds[:, 0, :, :5]  # [N, 30, 5]
    t_arm = tgt[:, :, :5]  # [N, 30, 5]
    dmat = torch.cdist(p_arm, t_arm)  # [N, 30, 30]
    chamfer_arm = (
        (0.5 * (dmat.min(dim=2).values.mean(dim=1) + dmat.min(dim=1).values.mean(dim=1))).mean().item()
    )

    # --- Family 4: Decisiveness / Non-Hedging (Action Energy & Gripper Event Recall) ---
    gt_disp = (tgt[:, -1, :5] - tgt[:, 0, :5]).norm(dim=-1)  # [N]
    pred_disp = (preds[:, 0, -1, :5] - preds[:, 0, 0, :5]).norm(dim=-1)  # [N]
    moving = gt_disp > 5.0
    vel_ratio_moving = (pred_disp[moving] / gt_disp[moving]).mean().item() if moving.any() else float("nan")

    # Path length ratio (step-by-step velocity energy)
    gt_path = (tgt[:, 1:, :5] - tgt[:, :-1, :5]).norm(dim=-1).sum(dim=-1)
    pred_path = (preds[:, 0, 1:, :5] - preds[:, 0, :-1, :5]).norm(dim=-1).sum(dim=-1)
    path_energy_ratio = (pred_path[moving] / gt_path[moving]).mean().item() if moving.any() else float("nan")

    # Gripper event decisiveness (on anchors where human opens/closes gripper by >10 units in 30 steps)
    gt_g_delta = tgt[:, :, 5].max(dim=1).values - tgt[:, :, 5].min(dim=1).values
    pred_g_delta = preds[:, 0, :, 5].max(dim=1).values - preds[:, 0, :, 5].min(dim=1).values
    g_events = gt_g_delta > 10.0
    if g_events.any():
        grip_event_recall = (pred_g_delta[g_events] > 10.0).float().mean().item()
        grip_amp_ratio = (pred_g_delta[g_events] / gt_g_delta[g_events]).mean().item()
        # Directional agreement on gripper events
        gt_g_sign = (tgt[g_events, -1, 5] - tgt[g_events, 0, 5]).sign()
        pred_g_sign = (preds[g_events, 0, -1, 5] - preds[g_events, 0, 0, 5]).sign()
        grip_dir_acc = (gt_g_sign == pred_g_sign).float().mean().item()
    else:
        grip_event_recall = grip_amp_ratio = grip_dir_acc = float("nan")

    # --- Family 5: Visual Grounding (CVS), V-SNR (Visual Signal-to-Noise), & Overfit Ratio ---
    perm = torch.roll(torch.arange(N), shifts=N // 2)
    # Swap image ONLY (keep state) -> measures how much policy reacts to real scene changes
    preds_swap_img = sample_chunks(
        policy,
        img_embs_shared[perm],
        st_pad,
        lt1,
        lm1,
        act_mean,
        act_std,
        k_samples=1,
        seed=42,
        states_phys=anchors["states"],
    )[:, 0]
    # Swap state ONLY (keep image) -> measures how much policy reacts to proprioception
    preds_swap_st = sample_chunks(
        policy,
        img_embs_shared,
        st_pad[perm],
        lt1,
        lm1,
        act_mean,
        act_std,
        k_samples=1,
        seed=42,
        states_phys=anchors["states"][perm],
    )[:, 0]
    # Nuisance lighting + 4px crop jitter on held-out val frames (same scene & state)
    preds_jit_val = sample_chunks(
        policy,
        img_embs_jit_shared,
        st_pad,
        lt1,
        lm1,
        act_mean,
        act_std,
        k_samples=1,
        seed=42,
        states_phys=anchors["states"],
    )[:, 0]

    vis_resp = (preds[:, 0, :5] - preds_swap_img[:, :5]).abs().mean().item()
    st_resp = (preds[:, 0, :5] - preds_swap_st[:, :5]).abs().mean().item()
    cvs = vis_resp / max(1e-6, st_resp)
    nuisance_val = (preds[:, 0, :5] - preds_jit_val[:, :5]).abs().mean().item()
    v_snr = vis_resp / max(1e-6, nuisance_val)

    # Train-vs-Val nuisance stability ratio (detects visual memorization / overfitting)
    if train_anchors is not None and "tr_emb" in shared_cache:
        tr_st_pad = _prep_state(train_anchors["states"])
        preds_tr = sample_chunks(
            policy,
            shared_cache["tr_emb"],
            tr_st_pad,
            lt1,
            lm1,
            act_mean,
            act_std,
            k_samples=1,
            seed=42,
            states_phys=train_anchors["states"],
        )[:, 0]
        preds_tr_jit = sample_chunks(
            policy,
            shared_cache["tr_jit_emb"],
            tr_st_pad,
            lt1,
            lm1,
            act_mean,
            act_std,
            k_samples=1,
            seed=42,
            states_phys=train_anchors["states"],
        )[:, 0]
        nuisance_train = (preds_tr[:, :5] - preds_tr_jit[:, :5]).abs().mean().item()
        overfit_ratio = nuisance_val / max(1e-6, nuisance_train)
        train_f5 = math.sqrt((preds_tr[:, :5] - train_anchors["actions"][:, :5]).square().mean().item())
        f5_gen_gap = single_f5 - train_f5
    else:
        nuisance_train = overfit_ratio = train_f5 = f5_gen_gap = float("nan")

    # +/-5 deg calibration shift sensitivity
    st_shift = anchors["states"].clone()
    st_shift[:, :5] += 5.0
    preds_cal = sample_chunks(
        policy,
        img_embs_shared,
        _prep_state(st_shift),
        lt1,
        lm1,
        act_mean,
        act_std,
        k_samples=1,
        seed=42,
        states_phys=st_shift,
    )[:, 0]
    cal_shift_f5 = math.sqrt((preds_cal[:, :5] - tgt[:, :5]).square().mean().item())
    cal_shift_delta = (preds_cal[:, :5] - preds[:, 0, :5]).abs().mean().item()

    # --- Family 6: Temporal Chunk Consistency (t vs t+1) ---
    preds_next = sample_chunks(
        policy,
        img_embs_next_shared,
        st_next_pad,
        lt1,
        lm1,
        act_mean,
        act_std,
        k_samples=1,
        seed=42,
        states_phys=anchors["states_next"],
    )[:, 0]
    chunk_consistency = (preds[:, 0, 1:16] - preds_next[:, :15]).abs().mean().item()

    label = ckpt_dir.parent.name if ckpt_dir.name == "pretrained_model" else ckpt_dir.name
    metrics = {
        "ckpt": label,
        "anchors": int(N),
        "single_f5": round(single_f5, 3),
        "single_full30": round(single_full30, 3),
        "train_f5": round(train_f5, 3),
        "f5_gen_gap": round(f5_gen_gap, 3),
        "mean_k_f5": round(mean_k_f5, 3),
        "best_of_k_f5": round(best_of_k_f5, 3),
        "best_of_k_full30": round(best_of_k_full30, 3),
        "k_spread_std": round(k_spread_std, 3),
        "lag_tol_full30": round(lag_tol_full30, 3),
        "best_of_k_lag_tol": round(best_of_k_lag_tol, 3),
        "chamfer_arm": round(chamfer_arm, 3),
        "vel_ratio_moving": round(vel_ratio_moving, 3),
        "path_energy_ratio": round(path_energy_ratio, 3),
        "grip_event_recall": round(grip_event_recall, 3),
        "grip_amp_ratio": round(grip_amp_ratio, 3),
        "grip_dir_acc": round(grip_dir_acc, 3),
        "vis_resp_deg": round(vis_resp, 3),
        "st_resp_deg": round(st_resp, 3),
        "cvs": round(cvs, 3),
        "nuisance_val_deg": round(nuisance_val, 3),
        "nuisance_train_deg": round(nuisance_train, 3),
        "v_snr": round(v_snr, 3),
        "overfit_ratio": round(overfit_ratio, 3),
        "cal_shift_f5": round(cal_shift_f5, 3),
        "cal_shift_delta": round(cal_shift_delta, 3),
        "chunk_consistency": round(chunk_consistency, 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return metrics


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--dataset-repo-id", default="Orellius/so101_stack_cubes_full_telemetry")
    p.add_argument("--dataset-revision", default="d7fc3c81f124886f9a1ec4840891660d60691424")
    p.add_argument("--val-episodes", default="52:60")
    p.add_argument("--train-episodes", default="0:8")
    p.add_argument("--stride", type=int, default=15)
    p.add_argument("--k-samples", type=int, default=16)
    p.add_argument("--weights-name", default="best", help="For VideoVAM/Cosmos3 dirs: 'best' or 'last'")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    vs, ve = (int(x) for x in args.val_episodes.split(":"))
    ts, te = (int(x) for x in args.train_episodes.split(":"))
    val_eps = list(range(vs, ve))
    tr_eps = list(range(ts, te))

    anchors: dict[str, torch.Tensor] | None = None
    train_anchors: dict[str, torch.Tensor] | None = None
    results = []
    shared_cache: dict[str, torch.Tensor] = {}
    for cp in args.checkpoints:
        ckpt_dir = Path(cp)
        if _is_video_vam_checkpoint(ckpt_dir):
            m = evaluate_video_vam_checkpoint(
                ckpt_dir,
                args.dataset_repo_id,
                args.dataset_revision,
                val_eps,
                tr_eps,
                stride=args.stride,
                k_samples=args.k_samples,
                weights_name=args.weights_name,
            )
        else:
            if anchors is None:
                print(
                    f"[tier1] Decoding val {vs}:{ve} & train-probe {ts}:{te} (stride={args.stride})...",
                    flush=True,
                )
                anchors = load_heldout_anchors(
                    args.dataset_repo_id, args.dataset_revision, val_eps, stride=args.stride
                )
                train_anchors = load_heldout_anchors(
                    args.dataset_repo_id, args.dataset_revision, tr_eps, stride=args.stride * 2
                )
                print(
                    f"[tier1] Loaded {len(anchors['actions'])} val anchors, {len(train_anchors['actions'])} train-probe anchors.",
                    flush=True,
                )
            m = evaluate_checkpoint(ckpt_dir, anchors, train_anchors, shared_cache, k_samples=args.k_samples)
        results.append(m)
        print(json.dumps(m), flush=True)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
