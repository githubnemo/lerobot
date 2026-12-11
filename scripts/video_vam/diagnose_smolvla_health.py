#!/usr/bin/env python3
"""SmolVLA Network-Health Diagnostic Suite.

Runs 5 complementary diagnostic audits on any SmolVLA checkpoint (6-D or 24-D telemetry,
standard or upgraded) in ~30-45 s on CUDA (and supports CPU for unit tests):

  1. `state_proj` Weight Slice Audit (`pos[0:6]`, `vel[6:12]`, `load[12:18]`, `curr[18:24]`,
     `pad[24:32]`): Frobenius norm, effective rank (eRank), and optional delta vs `--base-checkpoint`.
  2. Per-Group Zeroing & Permutation Attribution (`pos`, `vel`, `load`, `curr`, `img`):
     stratified across All / Critical (`frame_weight >= 2.0`) / Transit frames, reporting
     `delta_zero_arm`, `delta_zero_grip`, `delta_perm_arm`, `delta_perm_grip`, and `delta_rmse_f5`.
  3. Exact `6x24` Flow-Velocity Jacobian `||d v_t / d x_g||_F` at `t in {0.1, 0.5, 0.9}` on up to
     64 anchors, plus scalar visual-vs-state gradient ratio `R_vis_vs_state`.
  4. 5-Bucket Spatial Attention Decomposition (eager attention per expert layer `0..L-1`):
     `pad_sink_frac` (tokens 0..15), `rgb_frac` (tokens 16..63, 6x8 grid), `lang_frac`,
     `state_frac`, `action_self_frac`, plus RGB Focus Gini, Top-4 patch mass, bottom-center
     3x4 jaw-workspace mass, and optional 6-frame PNG heatmap overlay contact sheet.
  5. Layer-Wise Network Health: normalized Attention Entropy + `max_logit`, Dead/Outlier SwiGLU %,
     Representation Effective Rank (`RankMe`), Residual Stream Growth `||h_l|| / ||h_0||`, and
     update ratio `||f(h_l)|| / ||h_l||`.

Writes `<output-dir>/health_report.json` (plus optional `attention_heatmaps.png`) and prints a
markdown summary with automated red-flag detection.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

STATE_GROUPS: tuple[tuple[str, int, int], ...] = (
    ("pos", 0, 6),
    ("vel", 6, 12),
    ("load", 12, 18),
    ("curr", 18, 24),
    ("pad", 24, 32),
)


# ---------------------------------------------------------------------------
# Pure, CPU-testable diagnostic math primitives
# ---------------------------------------------------------------------------


def compute_effective_rank(matrix: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Roy & Vetterli / RankMe effective rank ``exp(-sum p_i log p_i)`` of a 2D matrix."""
    mat = matrix.detach().float()
    if mat.ndim != 2:
        mat = mat.reshape(-1, mat.shape[-1])
    if mat.numel() == 0 or min(mat.shape) == 0:
        return 0.0
    svals = torch.linalg.svdvals(mat)
    total = float(svals.sum().item())
    if total <= eps:
        return 0.0
    p = (svals / total).clamp_min(eps)
    entropy = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(entropy))


def compute_rankme(activations: torch.Tensor, max_rows: int = 2048, eps: float = 1e-12) -> float:
    """Compute RankMe representation effective rank over ``[N, ..., D]`` activations."""
    x = activations.detach().float().reshape(-1, activations.shape[-1])
    if x.shape[0] > max_rows:
        idx = torch.linspace(0, x.shape[0] - 1, max_rows, dtype=torch.long, device=x.device)
        x = x[idx]
    return compute_effective_rank(x, eps=eps)


def compute_gini(values: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Gini concentration coefficient in ``[0, 1]`` for non-negative 1D weights."""
    v = values.detach().float().reshape(-1).clamp_min(0.0)
    n = int(v.numel())
    if n == 0:
        return 0.0
    total = float(v.sum().item())
    if total <= eps:
        return 0.0
    v_sorted, _ = torch.sort(v)
    ranks = torch.arange(1, n + 1, device=v.device, dtype=torch.float32)
    gini = (2.0 * (ranks * v_sorted).sum().item()) / (n * total) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def audit_state_proj_weights(
    weight: torch.Tensor,
    base_weight: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """Slice ``state_proj.weight`` into telemetry groups and compute norm, eRank, and base deltas."""
    w = weight.detach().float().cpu()
    bw = base_weight.detach().float().cpu() if base_weight is not None else None
    total_frob = float(torch.linalg.norm(w, ord="fro").item())
    out: dict[str, dict[str, float]] = {}

    for name, start, end in STATE_GROUPS:
        s = min(start, w.shape[1])
        e = min(end, w.shape[1])
        if e <= s:
            out[name] = {"frob_norm": 0.0, "mean_col_norm": 0.0, "erank": 0.0, "norm_frac": 0.0}
            continue
        wg = w[:, s:e]
        frob = float(torch.linalg.norm(wg, ord="fro").item())
        col_norm = float(wg.norm(dim=0).mean().item())
        erank = compute_effective_rank(wg)
        entry: dict[str, float] = {
            "frob_norm": frob,
            "mean_col_norm": col_norm,
            "erank": erank,
            "norm_frac": frob / (total_frob + 1e-12),
        }
        if bw is not None and bw.shape == w.shape:
            bwg = bw[:, s:e]
            dfrob = float(torch.linalg.norm(wg - bwg, ord="fro").item())
            bfrob = float(torch.linalg.norm(bwg, ord="fro").item())
            entry["delta_frob_norm"] = dfrob
            entry["rel_delta_norm"] = dfrob / (bfrob + 1e-12)
        out[name] = entry
    return out


def compute_attention_buckets(
    probs: torch.Tensor,
    *,
    n_img_tokens: int = 64,
    n_pad_img_tokens: int = 16,
    n_lang_tokens: int = 48,
    n_state_tokens: int = 1,
    logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Decompose attention probabilities ``[B, H, Q, K]`` into 5 spatial/modality buckets + focus stats.

    Key layout follows SmolVLA prefix ordering:
      - ``[0 .. n_pad_img_tokens-1]``: top padding bar (tokens 0..15 for 480x640->512x512)
      - ``[n_pad_img_tokens .. n_img_tokens-1]``: valid RGB patch tokens (tokens 16..63 -> 6x8 grid)
      - ``[n_img_tokens .. n_img_tokens+n_lang_tokens-1]``: language tokens
      - ``[n_img_tokens+n_lang_tokens .. P-1]``: state / telemetry token(s)
      - ``[P .. K-1]``: action self-attention tokens (present on even self-attention layers)
    """
    p = probs.detach().float()
    if p.ndim != 4:
        raise ValueError(f"Expected 4D attention probs [B, H, Q, K], got shape {tuple(p.shape)}")
    k_len = int(p.shape[-1])
    key_mass = p.mean(dim=(0, 1, 2))  # [K]

    pad_end = min(n_pad_img_tokens, n_img_tokens, k_len)
    img_end = min(n_img_tokens, k_len)
    lang_end = min(img_end + n_lang_tokens, k_len)
    state_end = min(lang_end + n_state_tokens, k_len)

    pad_sink_frac = float(key_mass[:pad_end].sum().item()) if pad_end > 0 else 0.0
    rgb_slice = key_mass[pad_end:img_end] if img_end > pad_end else torch.zeros(0, device=p.device)
    rgb_frac = float(rgb_slice.sum().item()) if rgb_slice.numel() > 0 else 0.0
    lang_frac = float(key_mass[img_end:lang_end].sum().item()) if lang_end > img_end else 0.0
    state_frac = float(key_mass[lang_end:state_end].sum().item()) if state_end > lang_end else 0.0
    action_self_frac = float(key_mass[state_end:].sum().item()) if k_len > state_end else 0.0

    # Spatial focus metrics over the RGB patch grid (typically 48 tokens = 6x8)
    rgb_sum = float(rgb_slice.sum().item())
    if rgb_slice.numel() > 0 and rgb_sum > 1e-12:
        p_rgb = rgb_slice / rgb_sum
        rgb_focus_gini = compute_gini(p_rgb)
        topk = min(4, int(p_rgb.numel()))
        rgb_top4_mass = float(torch.topk(p_rgb, k=topk).values.sum().item())
        if int(p_rgb.numel()) == 48:
            grid = p_rgb.reshape(6, 8)
            jaw_workspace_mass = float(grid[3:6, 2:6].sum().item())
            heatmap_6x8: list[list[float]] | None = grid.cpu().tolist()
        else:
            jaw_workspace_mass = 0.0
            heatmap_6x8 = None
    else:
        rgb_focus_gini = 0.0
        rgb_top4_mass = 0.0
        jaw_workspace_mass = 0.0
        heatmap_6x8 = None

    # Normalized attention entropy in [0, 1]
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(dim=-1)  # [B, H, Q]
    max_ent = math.log(max(2, k_len))
    norm_entropy = float((ent / max_ent).mean().item())

    max_logit = float("nan")
    if logits is not None:
        lg = logits.detach().float()
        finite_lg = lg[torch.isfinite(lg) & (lg > -1e30)]
        if finite_lg.numel() > 0:
            max_logit = float(finite_lg.max().item())

    return {
        "pad_sink_frac": pad_sink_frac,
        "rgb_frac": rgb_frac,
        "lang_frac": lang_frac,
        "state_frac": state_frac,
        "action_self_frac": action_self_frac,
        "rgb_focus_gini": rgb_focus_gini,
        "rgb_top4_mass": rgb_top4_mass,
        "jaw_workspace_mass": jaw_workspace_mass,
        "norm_entropy": norm_entropy,
        "max_logit": max_logit,
        "rgb_heatmap_6x8": heatmap_6x8,
    }


def compute_swiglu_health(
    gate_silu_abs_max: torch.Tensor,
    gate_silu_dead_frac: torch.Tensor,
    mlp_out_abs_max: torch.Tensor,
    dead_threshold_frac: float = 0.99,
    outlier_threshold: float = 50.0,
) -> dict[str, float]:
    """Summarize dead and outlier SwiGLU neuron statistics for one layer."""
    dead_pct = float((gate_silu_dead_frac > dead_threshold_frac).float().mean().item() * 100.0)
    outlier_gate_pct = float((gate_silu_abs_max > outlier_threshold).float().mean().item() * 100.0)
    outlier_mlp_pct = float((mlp_out_abs_max > outlier_threshold).float().mean().item() * 100.0)
    return {
        "dead_swiglu_pct": dead_pct,
        "outlier_gate_pct": outlier_gate_pct,
        "outlier_mlp_pct": outlier_mlp_pct,
        "max_gate_silu": float(gate_silu_abs_max.max().item()) if gate_silu_abs_max.numel() > 0 else 0.0,
        "max_mlp_out": float(mlp_out_abs_max.max().item()) if mlp_out_abs_max.numel() > 0 else 0.0,
    }


def compute_residual_stream_metrics(layer_states: list[torch.Tensor]) -> list[dict[str, float]]:
    """Compute per-layer residual growth ``||h_{l+1}|| / ||h_0||``, update ratio, and RankMe."""
    if len(layer_states) < 2:
        return []
    h0_norm = float(layer_states[0].float().norm(dim=-1).mean().item())
    metrics: list[dict[str, float]] = []
    for l_idx in range(len(layer_states) - 1):
        h_in = layer_states[l_idx].float()
        h_out = layer_states[l_idx + 1].float()
        delta = h_out - h_in
        in_norm = float(h_in.norm(dim=-1).mean().item())
        out_norm = float(h_out.norm(dim=-1).mean().item())
        upd_norm = float(delta.norm(dim=-1).mean().item())
        metrics.append(
            {
                "layer": l_idx,
                "h_norm": out_norm,
                "growth_vs_h0": out_norm / (h0_norm + 1e-12),
                "update_ratio": upd_norm / (in_norm + 1e-12),
                "rankme": compute_rankme(h_out),
            }
        )
    return metrics


def compute_group_attribution_metrics(
    preds_clean: torch.Tensor,
    preds_zero: dict[str, torch.Tensor],
    preds_perm: dict[str, torch.Tensor],
    gt_actions: torch.Tensor,
    frame_weights: torch.Tensor,
    horizon_f5: int = 5,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute stratified (all / critical / transit) zeroing & permutation attribution metrics.

    Expects physical-degree predictions ``[N, H, 6]`` (arm joints 0..4, gripper joint 5).
    """
    clean = preds_clean.detach().float()
    gt = gt_actions.detach().float()
    w = frame_weights.detach().float()
    n = int(clean.shape[0])
    h5 = min(horizon_f5, int(clean.shape[1]), int(gt.shape[1]))

    strata_masks: dict[str, torch.Tensor] = {
        "all": torch.ones(n, dtype=torch.bool),
        "critical": w >= 2.0,
        "transit": w < 2.0,
    }
    results: dict[str, dict[str, dict[str, float]]] = {}

    for stratum_name, mask in strata_masks.items():
        count = int(mask.sum().item())
        stratum_out: dict[str, dict[str, float]] = {"_meta": {"n_frames": float(count)}}
        if count == 0:
            results[stratum_name] = stratum_out
            continue
        c_sub = clean[mask, :h5]
        gt_sub = gt[mask, :h5]
        rmse_clean = float(torch.sqrt((c_sub - gt_sub).square().mean()).item())
        stratum_out["_meta"]["rmse_clean_f5"] = rmse_clean

        for grp in sorted(set(preds_zero.keys()) | set(preds_perm.keys())):
            entry: dict[str, float] = {}
            if grp in preds_zero:
                z_sub = preds_zero[grp].detach().float()[mask, :h5]
                diff_z = (z_sub - c_sub).abs()
                entry["delta_zero_arm"] = float(diff_z[:, :, :5].mean().item())
                entry["delta_zero_grip"] = float(diff_z[:, :, 5].mean().item())
            if grp in preds_perm:
                p_sub = preds_perm[grp].detach().float()[mask, :h5]
                diff_p = (p_sub - c_sub).abs()
                rmse_perm = float(torch.sqrt((p_sub - gt_sub).square().mean()).item())
                entry["delta_perm_arm"] = float(diff_p[:, :, :5].mean().item())
                entry["delta_perm_grip"] = float(diff_p[:, :, 5].mean().item())
                entry["rmse_perm_f5"] = rmse_perm
                entry["delta_rmse_f5"] = rmse_perm - rmse_clean
            stratum_out[grp] = entry
        results[stratum_name] = stratum_out
    return results


def detect_red_flags(report: dict[str, Any]) -> list[str]:
    """Identify actionable network-health red flags from a diagnostic report."""
    flags: list[str] = []

    attn_summary = report.get("attention_summary", {})
    pad_sink = attn_summary.get("mean_pad_sink_frac")
    rgb_frac = attn_summary.get("mean_rgb_frac")
    if isinstance(pad_sink, (int, float)) and pad_sink > 0.25:
        flags.append(
            f"HIGH_PAD_SINK: mean pad_sink_frac={pad_sink:.3f} (>0.25) on top 128px black padding bar (tokens 0..15)."
        )
    if isinstance(rgb_frac, (int, float)) and rgb_frac < 0.20:
        flags.append(f"LOW_RGB_ATTENTION: mean rgb_frac={rgb_frac:.3f} (<0.20) across wrist RGB patches.")

    layer_health = report.get("layer_health", [])
    if layer_health:
        final_growth = layer_health[-1].get("growth_vs_h0")
        if isinstance(final_growth, (int, float)) and final_growth > 8.0:
            flags.append(
                f"PRENORM_DILUTION: final residual growth ||h_L||/||h_0||={final_growth:.2f} (>8.0)."
            )
        dead_layers = [
            int(lh["layer"])
            for lh in layer_health
            if isinstance(lh.get("dead_swiglu_pct"), (int, float)) and lh["dead_swiglu_pct"] > 20.0
        ]
        if dead_layers:
            flags.append(f"DEAD_SWIGLU: >20% dead SwiGLU neurons in expert layers {dead_layers}.")
        outlier_layers = [
            int(lh["layer"])
            for lh in layer_health
            if isinstance(lh.get("max_gate_silu"), (int, float)) and lh["max_gate_silu"] > 50.0
        ]
        if outlier_layers:
            flags.append(f"SWIGLU_OUTLIERS: max |silu(gate)| > 50 in expert layers {outlier_layers}.")
        low_rank_layers = [
            int(lh["layer"])
            for lh in layer_health
            if isinstance(lh.get("rankme"), (int, float)) and 0.0 < lh["rankme"] < 10.0
        ]
        if low_rank_layers:
            flags.append(f"RANK_COLLAPSE: RankMe < 10 in expert layers {low_rank_layers}.")
        logit_layers = [
            int(lh["layer"])
            for lh in layer_health
            if isinstance(lh.get("max_logit"), (int, float))
            and math.isfinite(lh["max_logit"])
            and lh["max_logit"] > 40.0
        ]
        if logit_layers:
            flags.append(f"ATTN_LOGIT_SPIKE: max attention logit > 40 in expert layers {logit_layers}.")

    state_groups_cfg = str(report.get("meta", {}).get("state_feature_groups", "pos"))
    attr_all = report.get("attribution", {}).get("all", {})
    if state_groups_cfg != "pos":
        for grp in ("vel", "load", "curr"):
            g_attr = attr_all.get(grp, {})
            d_perm = g_attr.get("delta_perm_arm", 0.0)
            if isinstance(d_perm, (int, float)) and d_perm < 0.05:
                flags.append(
                    f"DEAD_TELEMETRY_GROUP_{grp.upper()}: permutation arm delta={d_perm:.4f} deg (<0.05)."
                )
    img_attr = attr_all.get("img", {})
    if isinstance(img_attr.get("delta_perm_arm"), (int, float)) and img_attr["delta_perm_arm"] < 0.5:
        flags.append(
            f"WEAK_VISUAL_GROUNDING: image permutation arm delta={img_attr['delta_perm_arm']:.3f} deg (<0.5)."
        )

    jac = report.get("jacobian", {})
    r_vis = jac.get("R_vis_vs_state")
    if isinstance(r_vis, (int, float)) and r_vis < 0.15:
        flags.append(f"STATE_DOMINATED_JACOBIAN: R_vis_vs_state={r_vis:.3f} (<0.15).")

    return flags


# ---------------------------------------------------------------------------
# Eager-attention capture & runtime diagnostics on SmolVLAPolicy
# ---------------------------------------------------------------------------


@contextmanager
def _force_eager_env():
    keys = (
        "LEROBOT_FAST_INFER",
        "LEROBOT_FAST_SDPA",
        "LEROBOT_TRITON_FLASH_ATTN",
        "LEROBOT_FAST_SPLIT_PREFIX",
        "LEROBOT_TRITON_KERNELS",
        "LEROBOT_SMOLVLA_CUDA_GRAPH",
    )
    prev = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ[k] = "0"
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _parse_episode_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            s_str, e_str = part.split(":", 1)
            out.extend(range(int(s_str), int(e_str)))
        else:
            out.append(int(part))
    return out


def _load_anchors(
    repo_id: str,
    revision: str,
    val_episodes: list[int],
    n_anchors: int,
    cam_key: str = "observation.images.front",
) -> dict[str, torch.Tensor]:
    """Decode held-out episodes sequentially via PyAV and uniformly subsample up to ``n_anchors``."""
    import av

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.vam.robustness import compute_episode_frame_weights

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

    horizon = 30
    chunk_size = 50

    records: list[tuple[int, str, float, np.ndarray, np.ndarray, float]] = []
    for ep_idx in val_episodes:
        idxs = np.nonzero(ep_col == ep_idx)[0]
        if len(idxs) < horizon + 2:
            continue
        from_ts = float(meta.episodes[ep_idx][f"videos/{cam_key}/from_timestamp"])
        vp = str(root / meta.get_video_file_path(ep_idx, cam_key))
        ep_ts = ts_col[idxs] + from_ts
        ep_st = st_col[idxs]
        ep_act = act_col[idxs]
        t_ep = len(idxs)

        act_chunks = torch.zeros((t_ep, chunk_size, ep_act.shape[-1]), dtype=torch.float32)
        for t in range(t_ep):
            end = min(t_ep, t + chunk_size)
            vlen = end - t
            act_chunks[t, :vlen] = torch.from_numpy(ep_act[t:end])
            if vlen < chunk_size:
                act_chunks[t, vlen:] = torch.from_numpy(ep_act[-1])
        w = compute_episode_frame_weights(
            torch.from_numpy(ep_st[:, :6]),
            act_chunks,
            critical_weight=4.0,
            idle_weight=0.1,
            fps=int(meta.fps),
        ).numpy()

        for t in range(0, t_ep - horizon):
            records.append((ep_idx, vp, float(ep_ts[t]), ep_st[t], ep_act[t : t + horizon], float(w[t])))

    if len(records) > n_anchors:
        sel = np.linspace(0, len(records) - 1, n_anchors, dtype=int)
        records = [records[int(i)] for i in sel]

    needed_vps = sorted({r[1] for r in records})
    decoded: dict[str, tuple[list[np.ndarray], list[float]]] = {}
    for vp in needed_vps:
        frames: list[np.ndarray] = []
        tss: list[float] = []
        with av.open(vp) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            tb = float(stream.time_base) if stream.time_base is not None else 1.0 / float(meta.fps)
            fps_v = float(stream.average_rate) if stream.average_rate is not None else float(meta.fps)
            for fr in container.decode(stream):
                frames.append(fr.to_ndarray(format="rgb24"))
                tss.append(float(fr.pts * tb) if fr.pts is not None else len(tss) / fps_v)
        decoded[vp] = (frames, tss)

    imgs_list, states_list, acts_list, weights_list, ep_ids = [], [], [], [], []
    for ep_idx, vp, qt, st, act_c, fw in records:
        frames, tss = decoded[vp]
        pos = bisect.bisect_left(tss, qt)
        if pos <= 0:
            fi = 0
        elif pos >= len(frames):
            fi = len(frames) - 1
        else:
            fi = pos if abs(tss[pos] - qt) < abs(qt - tss[pos - 1]) else pos - 1
        imgs_list.append(frames[fi])
        states_list.append(st)
        acts_list.append(act_c)
        weights_list.append(fw)
        ep_ids.append(ep_idx)

    imgs_t = torch.from_numpy(np.stack(imgs_list)).permute(0, 3, 1, 2).float() / 255.0
    return {
        "imgs": imgs_t,
        "states": torch.from_numpy(np.stack(states_list)),
        "actions": torch.from_numpy(np.stack(acts_list)),
        "frame_weights": torch.tensor(weights_list, dtype=torch.float32),
        "ep_ids": torch.tensor(ep_ids, dtype=torch.long),
    }


def _extract_norm_stats(
    preprocessor: Any, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract observation.state and action mean/std tensors from SmolVLA preprocessor pipeline."""
    st_mean = st_std = act_mean = act_std = None
    for step in getattr(preprocessor, "steps", []):
        stats = getattr(step, "stats", None)
        if not isinstance(stats, dict):
            continue
        if OBS_STATE in stats and st_mean is None:
            st_mean = torch.as_tensor(stats[OBS_STATE]["mean"], dtype=torch.float32, device=device)
            st_std = torch.as_tensor(stats[OBS_STATE]["std"], dtype=torch.float32, device=device)
        if "action" in stats and act_mean is None:
            act_mean = torch.as_tensor(stats["action"]["mean"], dtype=torch.float32, device=device)
            act_std = torch.as_tensor(stats["action"]["std"], dtype=torch.float32, device=device)
    if st_mean is None or st_std is None or act_mean is None or act_std is None:
        raise RuntimeError(
            "Could not extract observation.state / action normalization stats from preprocessor."
        )
    return st_mean, st_std, act_mean, act_std


def _prepare_normalized_states(
    raw_states: torch.Tensor,
    st_mean: torch.Tensor,
    st_std: torch.Tensor,
    state_feature_groups: str,
    max_state_dim: int,
) -> torch.Tensor:
    s = raw_states.float()
    d = min(s.shape[-1], st_mean.shape[-1])
    norm = (s[:, :d] - st_mean[:d].cpu()) / (st_std[:d].cpu() + 1e-8)
    if state_feature_groups == "pos" and norm.shape[-1] > 6:
        norm = norm[:, :6]
    elif state_feature_groups == "pos_vel_load_curr" and norm.shape[-1] > 24:
        norm = norm[:, :24]
    out = torch.zeros((norm.shape[0], max_state_dim), dtype=torch.float32)
    out[:, : norm.shape[-1]] = norm
    return out


def _unnormalize_actions(
    policy: Any,
    pred_norm: torch.Tensor,
    states_pad: torch.Tensor,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
) -> torch.Tensor:
    """Convert normalized chunk ``[B, chunk, D]`` to physical degrees ``[B, 30, 6]`` (delta-aware)."""
    device = act_mean.device
    pred = pred_norm[:, :30, :6].float().to(device)
    cfg = policy.config
    use_delta = bool(getattr(cfg, "delta_actions", False)) and (
        getattr(cfg, "delta_action_mean", None) is not None
    )
    if use_delta:
        s_mean = torch.tensor(cfg.state_pos_mean, device=device, dtype=torch.float32)
        s_std = torch.tensor(cfg.state_pos_std, device=device, dtype=torch.float32)
        d_mean = torch.tensor(cfg.delta_action_mean, device=device, dtype=torch.float32)
        d_std = torch.tensor(cfg.delta_action_std, device=device, dtype=torch.float32)
        s_phys = states_pad[:, :5].float().to(device) * (s_std + 1e-8) + s_mean
        out = pred * act_std[:6] + act_mean[:6]
        out[:, :, :5] = pred[:, :, :5] * (d_std + 1e-8) + d_mean + s_phys[:, None, :]
        return out
    return pred * act_std[:6] + act_mean[:6]


@torch.no_grad()
def _encode_images_once(policy: Any, imgs: torch.Tensor, device: torch.device, bs: int = 32) -> torch.Tensor:
    out = []
    use_bf16 = device.type == "cuda"
    for s in range(0, len(imgs), bs):
        batch = imgs[s : s + bs].to(device)
        prep, _ = policy.prepare_images({"observation.images.front": batch})
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            emb = policy.model.vlm_with_expert.embed_image(prep[0])
        out.append(emb.to(dtype=torch.bfloat16 if use_bf16 else torch.float32).cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def _sample_physical_chunks(
    policy: Any,
    img_embs: torch.Tensor,
    states_pad: torch.Tensor,
    lang_tokens_1: torch.Tensor,
    lang_masks_1: torch.Tensor,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    device: torch.device,
    seed: int = 42,
    eval_bs: int = 32,
) -> torch.Tensor:
    """Sample deterministic physical-degree chunks ``[N, 30, 6]``."""
    n = int(img_embs.shape[0])
    use_bf16 = device.type == "cuda"
    preds = []
    for s in range(0, n, eval_bs):
        e = min(n, s + eval_bs)
        bs = e - s
        im = img_embs[s:e].to(device)
        st = states_pad[s:e].to(device)
        img_m = [torch.ones(bs, dtype=torch.bool, device=device)]
        lt = lang_tokens_1.expand(bs, -1)
        lm = lang_masks_1.expand(bs, -1)
        gen = torch.Generator(device=device).manual_seed(seed + s)
        noise = torch.randn(
            (bs, policy.config.chunk_size, policy.config.max_action_dim),
            device=device,
            dtype=torch.float32,
            generator=gen,
        )
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred_norm = policy.model.sample_actions([im], img_m, lt, lm, st, noise=noise)
        pred_phys = _unnormalize_actions(policy, pred_norm, st, act_mean, act_std)
        preds.append(pred_phys.cpu())
    return torch.cat(preds, dim=0)


def run_jacobian_audit(
    policy: Any,
    img_embs: torch.Tensor,
    states_pad: torch.Tensor,
    lang_tokens_1: torch.Tensor,
    lang_masks_1: torch.Tensor,
    device: torch.device,
    max_anchors: int = 64,
    batch_size: int = 16,
    timesteps: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> dict[str, Any]:
    """Compute exact 6x24 flow-velocity Jacobian ``||d v_t / d x_g||_F`` and ``R_vis_vs_state``."""
    model = policy.model
    n = min(max_anchors, int(img_embs.shape[0]))
    gen = torch.Generator(device=device).manual_seed(1234)
    x_t_all = torch.randn(
        (n, policy.config.chunk_size, policy.config.max_action_dim),
        device=device,
        dtype=torch.float32,
        generator=gen,
    )

    jac_abs_sum = torch.zeros((6, 24), dtype=torch.float64)
    group_frob_accum: dict[str, list[float]] = {g: [] for g, _, _ in STATE_GROUPS[:4]}
    vis_norms: list[float] = []
    state_norms: list[float] = []
    per_t: dict[str, dict[str, float]] = {}

    prev_training = policy.training
    policy.eval()
    prev_split = os.environ.get("LEROBOT_FAST_SPLIT_PREFIX")
    os.environ["LEROBOT_FAST_SPLIT_PREFIX"] = "0"
    try:
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        for t_val in timesteps:
            t_vis_norms: list[float] = []
            t_state_norms: list[float] = []
            t_grp_frobs: dict[str, list[float]] = {g: [] for g, _, _ in STATE_GROUPS[:4]}
            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                bs = e - s
                im_in = img_embs[s:e].to(device=device, dtype=torch.float32).detach().requires_grad_(True)
                st_in = states_pad[s:e].to(device=device, dtype=torch.float32).detach().requires_grad_(True)
                img_m = [torch.ones(bs, dtype=torch.bool, device=device)]
                lt = lang_tokens_1.expand(bs, -1)
                lm = lang_masks_1.expand(bs, -1)
                x_t = x_t_all[s:e]
                t_tensor = torch.full((bs,), float(t_val), device=device, dtype=torch.float32)

                prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
                    [im_in], img_m, lt, lm, state=st_in
                )
                suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(x_t, t_tensor)
                pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
                att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
                att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
                position_ids = torch.cumsum(pad_masks, dim=1) - 1
                adarms_cond = model._compute_adarms_cond(t_tensor, st_in, device=device)

                (_, suffix_out), _ = model.vlm_with_expert.forward(
                    attention_mask=att_2d_masks,
                    position_ids=position_ids,
                    past_key_values=None,
                    inputs_embeds=[prefix_embs, suffix_embs],
                    use_cache=False,
                    return_prefix_output=False,
                    adarms_cond=adarms_cond,
                )
                v_t = model.action_out_proj(suffix_out[:, -policy.config.chunk_size :].float())

                j_state_batch = torch.zeros((bs, 6, 24), device=device, dtype=torch.float32)
                vis_sq_batch = torch.zeros((bs,), device=device, dtype=torch.float32)
                st_sq_batch = torch.zeros((bs,), device=device, dtype=torch.float32)

                for j in range(6):
                    target_j = v_t[:, :5, j].mean(dim=1).sum()
                    g_st, g_im = torch.autograd.grad(
                        target_j, [st_in, im_in], retain_graph=(j < 5), allow_unused=True
                    )
                    if g_st is not None:
                        d_avail = min(24, g_st.shape[-1])
                        j_state_batch[:, j, :d_avail] = g_st[:, :d_avail]
                        st_sq_batch += g_st[:, :d_avail].pow(2).sum(dim=-1)
                    if g_im is not None:
                        vis_sq_batch += g_im.pow(2).sum(dim=(1, 2))

                jac_abs_sum += j_state_batch.abs().sum(dim=0).double().cpu()
                v_norm = float(vis_sq_batch.sqrt().mean().item())
                s_norm = float(st_sq_batch.sqrt().mean().item())
                t_vis_norms.append(v_norm)
                t_state_norms.append(s_norm)
                vis_norms.append(v_norm)
                state_norms.append(s_norm)

                for g_name, g_s, g_e in STATE_GROUPS[:4]:
                    gf = float(j_state_batch[:, :, g_s:g_e].pow(2).sum(dim=(1, 2)).sqrt().mean().item())
                    t_grp_frobs[g_name].append(gf)
                    group_frob_accum[g_name].append(gf)

            tv = float(np.mean(t_vis_norms)) if t_vis_norms else 0.0
            ts = float(np.mean(t_state_norms)) if t_state_norms else 0.0
            per_t[f"t={t_val:.1f}"] = {
                "vis_grad_frob": tv,
                "state_grad_frob": ts,
                "R_vis_vs_state": tv / (ts + 1e-12),
                **{g: float(np.mean(vals)) if vals else 0.0 for g, vals in t_grp_frobs.items()},
            }
    finally:
        if prev_split is None:
            os.environ.pop("LEROBOT_FAST_SPLIT_PREFIX", None)
        else:
            os.environ["LEROBOT_FAST_SPLIT_PREFIX"] = prev_split
        policy.train(prev_training)

    mean_vis = float(np.mean(vis_norms)) if vis_norms else 0.0
    mean_st = float(np.mean(state_norms)) if state_norms else 0.0
    mean_jac = (jac_abs_sum / max(1, n * len(timesteps))).tolist()
    return {
        "n_anchors": n,
        "timesteps": list(timesteps),
        "vis_grad_frob": mean_vis,
        "state_grad_frob": mean_st,
        "R_vis_vs_state": mean_vis / (mean_st + 1e-12),
        "group_frob": {g: float(np.mean(vals)) if vals else 0.0 for g, vals in group_frob_accum.items()},
        "per_timestep": per_t,
        "jacobian_6x24_mean_abs": mean_jac,
    }


@torch.no_grad()
def run_attention_and_layer_health_audit(
    policy: Any,
    img_embs: torch.Tensor,
    states_pad: torch.Tensor,
    lang_tokens_1: torch.Tensor,
    lang_masks_1: torch.Tensor,
    device: torch.device,
    max_anchors: int = 32,
    batch_size: int = 8,
    n_pad_img_tokens: int = 16,
) -> dict[str, Any]:
    """Capture per-expert-layer attention buckets, entropy, max_logit, SwiGLU health, residual growth & RankMe."""
    vwe = policy.model.vlm_with_expert
    num_exp_layers = int(vwe.num_expert_layers)
    n = min(max_anchors, int(img_embs.shape[0]))
    n_img_tokens = int(img_embs.shape[1])
    n_lang_tokens = int(lang_tokens_1.shape[1])
    n_state_tokens = int(policy.model._get_states_seq_len(states_pad[:1]))

    layer_bucket_accum: list[list[dict[str, Any]]] = [[] for _ in range(num_exp_layers)]
    per_sample_heatmaps: list[torch.Tensor] = []

    gate_dead_counts: list[torch.Tensor | None] = [None] * num_exp_layers
    gate_total_tokens: list[int] = [0] * num_exp_layers
    gate_abs_max: list[torch.Tensor | None] = [None] * num_exp_layers
    mlp_abs_max: list[torch.Tensor | None] = [None] * num_exp_layers
    layer_h_samples: list[list[torch.Tensor]] = [[] for _ in range(num_exp_layers + 1)]

    orig_eager = vwe.eager_attention_forward
    capture_state: dict[str, Any] = {"active": False, "layer_cursor": 0, "batch_cross_hm": []}

    def _wrapped_eager_attn(attention_mask, bsize, head_dim, query_states, key_states, value_states):
        if not capture_state["active"]:
            return orig_eager(attention_mask, bsize, head_dim, query_states, key_states, value_states)
        num_att_heads = vwe.num_attention_heads
        num_kv_heads = vwe.num_key_value_heads
        num_groups = num_att_heads // num_kv_heads
        seq_len = key_states.shape[1]

        ks = key_states[:, :, :, None, :].expand(bsize, seq_len, num_kv_heads, num_groups, head_dim)
        ks = ks.reshape(bsize, seq_len, num_kv_heads * num_groups, head_dim)
        vs = value_states[:, :, :, None, :].expand(bsize, seq_len, num_kv_heads, num_groups, head_dim)
        vs = vs.reshape(bsize, seq_len, num_kv_heads * num_groups, head_dim)

        q_f = query_states.float().transpose(1, 2)
        k_f = ks.float().transpose(1, 2)
        att_weights = torch.matmul(q_f, k_f.transpose(2, 3)) * (head_dim**-0.5)
        big_neg = torch.finfo(att_weights.dtype).min
        if attention_mask is not None:
            masked_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)
        else:
            masked_weights = att_weights
        probs = F.softmax(masked_weights, dim=-1)

        l_idx = capture_state["layer_cursor"]
        if l_idx < num_exp_layers:
            stats = compute_attention_buckets(
                probs,
                n_img_tokens=n_img_tokens,
                n_pad_img_tokens=n_pad_img_tokens,
                n_lang_tokens=n_lang_tokens,
                n_state_tokens=n_state_tokens,
                logits=masked_weights,
            )
            layer_bucket_accum[l_idx].append(stats)
            if n_img_tokens - n_pad_img_tokens == 48 and probs.shape[-1] == (
                n_img_tokens + n_lang_tokens + n_state_tokens
            ):
                rgb_p = probs[:, :, :, n_pad_img_tokens:n_img_tokens].mean(dim=(1, 2))
                rgb_p = rgb_p / rgb_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                capture_state["batch_cross_hm"].append(rgb_p.reshape(bsize, 6, 8).cpu())
        capture_state["layer_cursor"] += 1

        att_out = torch.matmul(probs.to(dtype=vs.dtype), vs.permute(0, 2, 1, 3))
        att_out = att_out.permute(0, 2, 1, 3).reshape(bsize, -1, num_kv_heads * num_groups * head_dim)
        return att_out

    hooks = []
    for l_idx, exp_layer in enumerate(vwe.lm_expert.layers):

        def _make_pre_hook(idx: int):
            def _pre(_mod, args):
                if capture_state["active"] and args:
                    layer_h_samples[idx].append(args[0].detach().float().cpu())

            return _pre

        def _make_gate_hook(idx: int):
            def _post(_mod, _inp, out):
                if not capture_state["active"]:
                    return
                act = F.silu(out.detach().float()).abs()
                flat = act.reshape(-1, act.shape[-1])
                dead_c = (flat < 1e-3).sum(dim=0).cpu()
                cur_max = flat.max(dim=0).values.cpu()
                gate_total_tokens[idx] += int(flat.shape[0])
                gate_dead_counts[idx] = (
                    dead_c if gate_dead_counts[idx] is None else (gate_dead_counts[idx] + dead_c)
                )
                gate_abs_max[idx] = (
                    cur_max if gate_abs_max[idx] is None else torch.maximum(gate_abs_max[idx], cur_max)
                )

            return _post

        def _make_mlp_hook(idx: int):
            def _post(_mod, _inp, out):
                if not capture_state["active"]:
                    return
                flat = out.detach().float().abs().reshape(-1, out.shape[-1])
                cur_max = flat.max(dim=0).values.cpu()
                mlp_abs_max[idx] = (
                    cur_max if mlp_abs_max[idx] is None else torch.maximum(mlp_abs_max[idx], cur_max)
                )

            return _post

        hooks.append(exp_layer.input_layernorm.register_forward_pre_hook(_make_pre_hook(l_idx)))
        hooks.append(exp_layer.mlp.gate_proj.register_forward_hook(_make_gate_hook(l_idx)))
        hooks.append(exp_layer.mlp.register_forward_hook(_make_mlp_hook(l_idx)))

    def _final_norm_pre(_mod, args):
        if capture_state["active"] and args:
            layer_h_samples[num_exp_layers].append(args[0].detach().float().cpu())

    hooks.append(vwe.lm_expert.norm.register_forward_pre_hook(_final_norm_pre))

    from lerobot.policies.common.vla_utils import make_att_2d_masks

    gen = torch.Generator(device=device).manual_seed(777)
    with _force_eager_env():
        vwe.eager_attention_forward = _wrapped_eager_attn
        try:
            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                bs = e - s
                im = img_embs[s:e].to(device=device, dtype=torch.float32)
                st = states_pad[s:e].to(device=device, dtype=torch.float32)
                img_m = [torch.ones(bs, dtype=torch.bool, device=device)]
                lt = lang_tokens_1.expand(bs, -1)
                lm = lang_masks_1.expand(bs, -1)

                prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
                    [im], img_m, lt, lm, state=st
                )
                prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                prefix_pos = torch.cumsum(prefix_pad_masks, dim=1) - 1

                capture_state["active"] = False
                _, past_kv = vwe.forward(
                    attention_mask=prefix_att_2d,
                    position_ids=prefix_pos,
                    past_key_values=None,
                    inputs_embeds=[prefix_embs, None],
                    use_cache=True,
                )
                if past_kv is not None and hasattr(past_kv, "layers"):
                    past_kv = tuple((layer.keys, layer.values) for layer in past_kv.layers)

                x_t = torch.randn(
                    (bs, policy.config.chunk_size, policy.config.max_action_dim),
                    device=device,
                    dtype=torch.float32,
                    generator=gen,
                )
                t_mid = torch.full((bs,), 0.5, device=device, dtype=torch.float32)
                capture_state["active"] = True
                capture_state["layer_cursor"] = 0
                capture_state["batch_cross_hm"] = []
                policy.model.denoise_step(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_kv,
                    x_t=x_t,
                    timestep=t_mid,
                    state=st,
                )
                capture_state["active"] = False
                if capture_state["batch_cross_hm"]:
                    per_sample_heatmaps.append(
                        torch.stack(capture_state["batch_cross_hm"], dim=0).mean(dim=0)
                    )
        finally:
            vwe.eager_attention_forward = orig_eager
            for h in hooks:
                h.remove()

    stacked_states = [torch.cat(chunks, dim=0) for chunks in layer_h_samples if chunks]
    res_metrics = compute_residual_stream_metrics(stacked_states)

    layer_health: list[dict[str, Any]] = []
    scalar_keys = (
        "pad_sink_frac",
        "rgb_frac",
        "lang_frac",
        "state_frac",
        "action_self_frac",
        "rgb_focus_gini",
        "rgb_top4_mass",
        "jaw_workspace_mass",
        "norm_entropy",
    )
    for l_idx in range(num_exp_layers):
        entry: dict[str, Any] = {"layer": l_idx}
        recs = layer_bucket_accum[l_idx]
        if recs:
            for k in scalar_keys:
                entry[k] = float(np.mean([r[k] for r in recs]))
            finite_logits = [r["max_logit"] for r in recs if math.isfinite(r["max_logit"])]
            entry["max_logit"] = float(max(finite_logits)) if finite_logits else float("nan")
        if (
            gate_dead_counts[l_idx] is not None
            and gate_abs_max[l_idx] is not None
            and mlp_abs_max[l_idx] is not None
        ):
            dead_frac = gate_dead_counts[l_idx].float() / max(1, gate_total_tokens[l_idx])
            entry.update(compute_swiglu_health(gate_abs_max[l_idx], dead_frac, mlp_abs_max[l_idx]))
        if l_idx < len(res_metrics):
            entry.update(res_metrics[l_idx])
        layer_health.append(entry)

    summary: dict[str, float] = {}
    if layer_health:
        for k in scalar_keys:
            vals = [lh[k] for lh in layer_health if k in lh]
            if vals:
                summary[f"mean_{k}"] = float(np.mean(vals))
        cross_layers = [lh for lh in layer_health if lh.get("action_self_frac", 0.0) == 0.0]
        if cross_layers:
            summary["cross_mean_pad_sink_frac"] = float(np.mean([lh["pad_sink_frac"] for lh in cross_layers]))
            summary["cross_mean_rgb_frac"] = float(np.mean([lh["rgb_frac"] for lh in cross_layers]))
            summary["cross_mean_jaw_workspace_mass"] = float(
                np.mean([lh["jaw_workspace_mass"] for lh in cross_layers])
            )

    heatmaps_tensor = torch.cat(per_sample_heatmaps, dim=0) if per_sample_heatmaps else None
    return {
        "layer_health": layer_health,
        "attention_summary": summary,
        "per_sample_heatmaps_6x8": heatmaps_tensor,
    }


def save_attention_heatmap_sheet(
    imgs: torch.Tensor,
    heatmaps_6x8: torch.Tensor,
    frame_weights: torch.Tensor,
    out_path: Path,
    n_frames: int = 6,
) -> Path:
    """Render a 2x3 PNG contact sheet overlaying 6x8 cross-attention heatmaps onto held-out RGB frames."""
    n_avail = min(int(imgs.shape[0]), int(heatmaps_6x8.shape[0]))
    if n_avail == 0:
        raise ValueError("No frames/heatmaps available to save.")
    k = min(n_frames, n_avail)
    crit = torch.nonzero(frame_weights[:n_avail] >= 2.0, as_tuple=False).reshape(-1)
    if len(crit) >= k:
        sel = crit[torch.linspace(0, len(crit) - 1, k, dtype=torch.long)].tolist()
    else:
        sel = torch.linspace(0, n_avail - 1, k, dtype=torch.long).tolist()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 3
    rows = math.ceil(k / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows), dpi=130)
    axes_flat = np.atleast_1d(axes).reshape(-1)
    for ax_i, ax in enumerate(axes_flat):
        if ax_i >= k:
            ax.axis("off")
            continue
        idx = int(sel[ax_i])
        rgb = imgs[idx].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        hm = heatmaps_6x8[idx].float().cpu().numpy()
        hm_up = F.interpolate(
            torch.from_numpy(hm)[None, None],
            size=(rgb.shape[0], rgb.shape[1]),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        hm_up = hm_up / (hm_up.max() + 1e-12)
        ax.imshow(rgb)
        ax.imshow(hm_up, cmap="inferno", alpha=0.45, vmin=0.0, vmax=1.0)
        ax.set_title(f"anchor #{idx} (w={float(frame_weights[idx]):.1f})", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def format_markdown_summary(report: dict[str, Any]) -> str:
    """Format a crisp console/markdown diagnostic summary."""
    meta = report.get("meta", {})
    lines = [
        f"# SmolVLA Network-Health Report: `{meta.get('checkpoint', '?')}`",
        f"- Dataset: `{meta.get('dataset_repo_id', '?')}` @ `{meta.get('dataset_revision', '?')[:10]}` "
        f"| Val episodes: `{meta.get('val_episodes', '?')}` | Anchors: `{meta.get('n_anchors', '?')}` "
        f"| State groups: `{meta.get('state_feature_groups', 'pos')}` | Elapsed: `{meta.get('elapsed_s', 0.0):.1f}s`",
        "",
        "## Red Flags",
    ]
    flags = report.get("red_flags", [])
    if flags:
        for fl in flags:
            lines.append(f"- **[FLAG]** {fl}")
    else:
        lines.append("- None detected.")

    lines.extend(
        [
            "",
            "## 1. `state_proj` Weight Slice Audit",
            "| Group | `||W_g||_F` | Mean Col Norm | eRank | Norm Frac |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for g_name, g_vals in report.get("state_proj_audit", {}).items():
        lines.append(
            f"| `{g_name}` | {g_vals['frob_norm']:.4f} | {g_vals['mean_col_norm']:.4f} | "
            f"{g_vals['erank']:.2f} | {g_vals['norm_frac']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Attribution (All Frames)",
            "| Group | `d_zero_arm` | `d_zero_grip` | `d_perm_arm` | `d_perm_grip` | `d_rmse_f5` |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    attr_all = report.get("attribution", {}).get("all", {})
    for g_name, g_vals in attr_all.items():
        if g_name.startswith("_"):
            continue
        lines.append(
            f"| `{g_name}` | {g_vals.get('delta_zero_arm', 0.0):.3f} | {g_vals.get('delta_zero_grip', 0.0):.3f} | "
            f"{g_vals.get('delta_perm_arm', 0.0):.3f} | {g_vals.get('delta_perm_grip', 0.0):.3f} | "
            f"{g_vals.get('delta_rmse_f5', 0.0):+.3f} |"
        )

    jac = report.get("jacobian", {})
    lines.extend(
        [
            "",
            "## 3. Flow-Velocity Jacobian",
            f"- `R_vis_vs_state`: **{jac.get('R_vis_vs_state', 0.0):.4f}** "
            f"(vis={jac.get('vis_grad_frob', 0.0):.4f}, state={jac.get('state_grad_frob', 0.0):.4f})",
            "- Group `||dv/dx_g||_F`: "
            + ", ".join(f"`{k}`={v:.4f}" for k, v in jac.get("group_frob", {}).items()),
        ]
    )

    asum = report.get("attention_summary", {})
    lines.extend(
        [
            "",
            "## 4. Spatial Attention Summary",
            f"- Mean buckets: `pad_sink`={asum.get('mean_pad_sink_frac', 0.0):.3f}, "
            f"`rgb`={asum.get('mean_rgb_frac', 0.0):.3f}, "
            f"`lang`={asum.get('mean_lang_frac', 0.0):.3f}, "
            f"`state`={asum.get('mean_state_frac', 0.0):.3f}, "
            f"`action_self`={asum.get('mean_action_self_frac', 0.0):.3f}",
            f"- RGB Focus Gini={asum.get('mean_rgb_focus_gini', 0.0):.3f} | "
            f"Top-4 mass={asum.get('mean_rgb_top4_mass', 0.0):.3f} | "
            f"Jaw 3x4 mass={asum.get('mean_jaw_workspace_mass', 0.0):.3f}",
        ]
    )

    lh = report.get("layer_health", [])
    if lh:
        lines.extend(
            [
                "",
                "## 5. Layer-Wise Health",
                "| L | pad_sink | rgb | ent | max_lg | dead% | max_gate | RankMe | `||h||/||h0||` | `||f||/||h||` |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in lh:
            lines.append(
                f"| {row['layer']} | {row.get('pad_sink_frac', 0.0):.3f} | {row.get('rgb_frac', 0.0):.3f} | "
                f"{row.get('norm_entropy', 0.0):.3f} | {row.get('max_logit', float('nan')):.1f} | "
                f"{row.get('dead_swiglu_pct', 0.0):.1f} | {row.get('max_gate_silu', 0.0):.1f} | "
                f"{row.get('rankme', 0.0):.1f} | {row.get('growth_vs_h0', 0.0):.2f} | "
                f"{row.get('update_ratio', 0.0):.2f} |"
            )

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=str, required=True, help="Local path or HF repo ID of SmolVLA checkpoint."
    )
    p.add_argument(
        "--base-checkpoint",
        type=str,
        default=None,
        help="Optional base checkpoint (e.g. lerobot/smolvla_base) for weight delta audit.",
    )
    p.add_argument("--dataset-repo-id", type=str, default="Orellius/so101_stack_cubes_full_telemetry")
    p.add_argument("--dataset-revision", type=str, default="d7fc3c81f124886f9a1ec4840891660d60691424")
    p.add_argument("--val-episodes", type=str, default="52:60")
    p.add_argument("--n-anchors", type=int, default=128)
    p.add_argument("--jacobian-anchors", type=int, default=64)
    p.add_argument("--attn-anchors", type=int, default=32)
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--save-heatmaps", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    t0 = time.perf_counter()
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print(f"[health] Loading checkpoint {args.checkpoint} on {device} ...", flush=True)
    policy = SmolVLAPolicy.from_pretrained(args.checkpoint).to(device)
    policy.eval()
    preprocessor, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.checkpoint)
    st_mean, st_std, act_mean, act_std = _extract_norm_stats(preprocessor, device)

    # 1. state_proj weight slice audit
    base_weight: torch.Tensor | None = None
    if args.base_checkpoint:
        base_pol = SmolVLAPolicy.from_pretrained(args.base_checkpoint)
        base_weight = base_pol.model.state_proj.weight.detach().cpu()
        del base_pol
    state_proj_audit = audit_state_proj_weights(policy.model.state_proj.weight, base_weight=base_weight)

    # Load held-out anchors & tokenize task
    val_eps = _parse_episode_range(args.val_episodes)
    anchors = _load_anchors(args.dataset_repo_id, args.dataset_revision, val_eps, n_anchors=args.n_anchors)
    img_embs = _encode_images_once(policy, anchors["imgs"], device=device)
    eff_state_dim = int(st_mean.shape[0])
    state_groups_cfg = (
        "pos_vel_load_curr" if eff_state_dim >= 24 else ("pos" if eff_state_dim <= 6 else "all")
    )
    states_pad = _prepare_normalized_states(
        anchors["states"], st_mean, st_std, state_groups_cfg, int(policy.config.max_state_dim)
    )

    dummy_lang_batch = preprocessor(
        {
            OBS_STATE: anchors["states"][:1, :eff_state_dim].to(device),
            "observation.images.front": anchors["imgs"][:1].to(device),
            "task": [args.task],
        }
    )
    lang_tokens_1 = dummy_lang_batch[OBS_LANGUAGE_TOKENS].to(device)
    lang_masks_1 = dummy_lang_batch[OBS_LANGUAGE_ATTENTION_MASK].to(device)

    # 2. Per-group zeroing & permutation attribution
    print(f"[health] Running zeroing & permutation attribution over {len(img_embs)} anchors ...", flush=True)
    preds_clean = _sample_physical_chunks(
        policy,
        img_embs,
        states_pad,
        lang_tokens_1,
        lang_masks_1,
        act_mean,
        act_std,
        device=device,
        seed=args.seed,
    )
    rng = torch.Generator().manual_seed(args.seed + 99)
    perm_idx = torch.randperm(len(img_embs), generator=rng)
    same = perm_idx == torch.arange(len(img_embs))
    if same.any() and len(img_embs) > 1:
        perm_idx = torch.roll(perm_idx, shifts=1)

    preds_zero: dict[str, torch.Tensor] = {}
    preds_perm: dict[str, torch.Tensor] = {}
    for grp_name, g_s, g_e in STATE_GROUPS[:4]:
        st_z = states_pad.clone()
        st_z[:, g_s:g_e] = 0.0
        preds_zero[grp_name] = _sample_physical_chunks(
            policy,
            img_embs,
            st_z,
            lang_tokens_1,
            lang_masks_1,
            act_mean,
            act_std,
            device=device,
            seed=args.seed,
        )
        st_p = states_pad.clone()
        st_p[:, g_s:g_e] = states_pad[perm_idx, g_s:g_e]
        preds_perm[grp_name] = _sample_physical_chunks(
            policy,
            img_embs,
            st_p,
            lang_tokens_1,
            lang_masks_1,
            act_mean,
            act_std,
            device=device,
            seed=args.seed,
        )
    preds_zero["img"] = _sample_physical_chunks(
        policy,
        torch.zeros_like(img_embs),
        states_pad,
        lang_tokens_1,
        lang_masks_1,
        act_mean,
        act_std,
        device=device,
        seed=args.seed,
    )
    preds_perm["img"] = _sample_physical_chunks(
        policy,
        img_embs[perm_idx],
        states_pad,
        lang_tokens_1,
        lang_masks_1,
        act_mean,
        act_std,
        device=device,
        seed=args.seed,
    )
    attribution = compute_group_attribution_metrics(
        preds_clean, preds_zero, preds_perm, anchors["actions"], anchors["frame_weights"]
    )

    # 3. Exact 6x24 Flow-Velocity Jacobian
    print(
        f"[health] Computing exact 6x24 flow-velocity Jacobian ({args.jacobian_anchors} anchors) ...",
        flush=True,
    )
    jacobian = run_jacobian_audit(
        policy,
        img_embs,
        states_pad,
        lang_tokens_1,
        lang_masks_1,
        device=device,
        max_anchors=args.jacobian_anchors,
    )

    # 4 & 5. 5-Bucket Spatial Attention + Layer-Wise Network Health
    print(
        f"[health] Capturing eager spatial attention & layer health ({args.attn_anchors} anchors) ...",
        flush=True,
    )
    attn_health = run_attention_and_layer_health_audit(
        policy,
        img_embs,
        states_pad,
        lang_tokens_1,
        lang_masks_1,
        device=device,
        max_anchors=args.attn_anchors,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path: str | None = None
    if args.save_heatmaps and attn_health["per_sample_heatmaps_6x8"] is not None:
        hm_file = save_attention_heatmap_sheet(
            anchors["imgs"],
            attn_health["per_sample_heatmaps_6x8"],
            anchors["frame_weights"],
            args.output_dir / "attention_heatmaps.png",
        )
        heatmap_path = str(hm_file)

    elapsed_s = time.perf_counter() - t0
    report: dict[str, Any] = {
        "meta": {
            "checkpoint": args.checkpoint,
            "base_checkpoint": args.base_checkpoint,
            "dataset_repo_id": args.dataset_repo_id,
            "dataset_revision": args.dataset_revision,
            "val_episodes": args.val_episodes,
            "n_anchors": int(len(img_embs)),
            "state_feature_groups": state_groups_cfg,
            "device": str(device),
            "elapsed_s": elapsed_s,
            "heatmap_path": heatmap_path,
        },
        "state_proj_audit": state_proj_audit,
        "attribution": attribution,
        "jacobian": jacobian,
        "attention_summary": attn_health["attention_summary"],
        "layer_health": attn_health["layer_health"],
    }
    report["red_flags"] = detect_red_flags(report)

    out_json = args.output_dir / "health_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    md_summary = format_markdown_summary(report)
    (args.output_dir / "health_summary.md").write_text(md_summary + "\n")
    print("\n" + md_summary + "\n", flush=True)
    print(f"[health] Saved report to {out_json} in {elapsed_s:.1f}s", flush=True)
    return report


if __name__ == "__main__":
    main()
