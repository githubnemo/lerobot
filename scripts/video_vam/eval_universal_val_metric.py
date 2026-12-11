#!/usr/bin/env python3
"""First-Principles Universal Offline Validation Evaluator (Policy-Agnostic).

Evaluates ANY supported policy (`smolvla`, `video_vam` / Cosmos 3 Edge/Nano/Super, `xvla`, `evo1`)
through `UniversalPolicyWrapper`'s pure black-box `predict_chunk_batch` interface on identical
held-out validation & train-probe anchors, without relying on any model-internal architecture.

All trajectory distances are grounded in phase-invariant lag-tolerant RMSE:
    d_lag(pred, tgt_window) = min_{delta in [-6, +6]} RMSE(pred[0:30], tgt_window[6+delta : 36+delta])
weighted by critical grasp/lift/release/contact `frame_weight` from `compute_episode_frame_weights`.

Metric Families:
  1. Causal Visual Utility: `cvu_deg`, `cvs_skill`, `cvu_f5_deg`, `cvs_skill_f5`, `cvu_crit_deg`
  2. Strictly Proper Phase-Invariant Energy Score (Multivariate CRPS) & Direction Fidelity:
     `es_lag`, `es_lag_crit`, `dir_cos`, `vel_ratio_moving`, `grip_event_recall`, `grip_dir_acc`
  3. Closed-Loop State-Drift Recovery (+5 deg arm shift): `drift_err`, `drift_delta`
  4. Overfitting / Generalization-Gap Suite (Val vs Train-Probe):
     `nuisance_val`, `nuisance_train`, `nor`, `v_snr`, `cvu_train`, `cvs_skill_train`,
     `cvu_gap`, `es_lag_train`, `es_gap`
  5. Classic Baselines:
     `single_f5`, `single_full30`, `best_of_k_f5`, `lag_tol_full30`, `k_spread_std`,
     `vis_resp_deg`, `st_resp_deg`, `cvs`, `chunk_consistency`
  6. Composite Closed-Loop Predictor `cl_pred` (dimensionless, higher is better):
       cl_pred = 0.35 * clip(cvs_skill, -0.5, 1.0)
               + 0.25 * clip(dir_cos, -1.0, 1.0)
               + 0.25 / (1.0 + max(0.0, es_lag) / 10.0)
               + 0.15 / (1.0 + max(0.0, drift_err) / 5.0)
               - 0.25 * max(0.0, nor - 1.25)
               - 0.50 * max(0.0, cvu_gap - 0.15)

Optionally correlates all offline metrics against saved `eval_sim_stack_cubes.py` closed-loop
rollout summaries via `--correlate-with-sim`, computing Spearman rho and Kendall tau-b against
`lift_rate`, `grasp_rate`, `stack_success_rate`, and `mean_max_dense_reward`.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torchvision.transforms import v2 as T  # noqa: N812

# Ensure sibling import of UniversalPolicyWrapper works regardless of invocation CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eval_sim_stack_cubes import UniversalPolicyWrapper  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.vam.robustness import compute_episode_frame_weights  # noqa: E402

CL_PRED_FORMULA = (
    "cl_pred = 0.35*clip(cvs_skill,-0.5,1) + 0.25*clip(dir_cos,-1,1) "
    "+ 0.25/(1+max(0,es_lag)/10) + 0.15/(1+max(0,drift_err)/5) "
    "- 0.25*max(0,nor-1.25) - 0.50*max(0,cvu_gap-0.15)"
)

SIM_TARGETS = ("lift_rate", "grasp_rate", "stack_success_rate", "mean_max_dense_reward")

LAG_PAD = 6
HORIZON = 30

_NON_METRIC_KEYS = {
    "label",
    "policy_type",
    "checkpoint",
    "eff_state_dim",
    "delta_actions",
    "history_size",
    "history_stride",
    "anchors_val",
    "anchors_train",
    "k_samples",
    "elapsed_s",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--checkpoints",
        nargs="*",
        default=[],
        help="One or more `label=path` (or plain `path`) checkpoints to evaluate.",
    )
    p.add_argument("--dataset-repo-id", type=str, default="Orellius/so101_stack_cubes_full_telemetry")
    p.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional local LeRobot dataset directory (e.g. outputs/datasets/so101_stack_cubes_real2sim).",
    )
    p.add_argument("--dataset-revision", type=str, default="d7fc3c81f124886f9a1ec4840891660d60691424")
    p.add_argument("--val-episodes", type=str, default="44:52")
    p.add_argument("--train-episodes", type=str, default="0:8")
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--max-anchors", type=int, default=128)
    p.add_argument("--k-samples", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument(
        "--correlate-with-sim",
        nargs="+",
        default=None,
        help=(
            "Optional JSON file path(s) or directory(ies) containing saved eval_sim_stack_cubes.py "
            "and/or eval_universal_val_metric.py JSON summaries to join on `label` and compute "
            "Spearman rho & Kendall tau-b correlations."
        ),
    )
    return p.parse_args(argv)


def _parse_episode_range(spec: str) -> list[int]:
    if ":" in spec:
        s, e = (int(x) for x in spec.split(":", 1))
        return list(range(s, e))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _safe_float(v: float, ndigits: int = 4) -> float | None:
    if not math.isfinite(v):
        return None
    return round(float(v), ndigits)


def _wmean(vals: torch.Tensor, weights: torch.Tensor) -> float:
    w = weights.to(device=vals.device, dtype=torch.float32)
    denom = float(w.sum().item())
    if denom <= 1e-12:
        return float(vals.float().mean().item())
    return float((vals.float() * w).sum().item() / denom)


def make_derangement(n: int) -> torch.Tensor:
    """Deterministic derangement `perm[i] != i` for all `i` (half-shift crosses episodes)."""
    if n <= 1:
        return torch.zeros(n, dtype=torch.long)
    return torch.roll(torch.arange(n, dtype=torch.long), shifts=max(1, n // 2))


def make_nuisance_jitter(imgs: torch.Tensor, seed: int = 123) -> torch.Tensor:
    """Apply realistic lighting (+12% brightness/contrast/sat) + ~4 px translation jitter.

    Works identically on `[N, 3, H, W]` single frames and `[N, T, 3, H, W]` temporal windows
    (applying the same random transform across all `T` frames of each window).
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


def compute_d_lag(
    preds: torch.Tensor,
    tgt_window: torch.Tensor,
    *,
    lag_pad: int = LAG_PAD,
    horizon: int | None = None,
) -> torch.Tensor:
    """Compute phase-invariant lag-tolerant RMSE over `delta in [-lag_pad, +lag_pad]`.

    Args:
        preds: `[N, H, A]` or `[N, K, H, A]` predicted physical-degree trajectories.
        tgt_window: `[N, H_full + 2*lag_pad, A]` ground-truth window centered at `lag_pad`.
        lag_pad: maximum lag shift in frames (default 6 = +/-0.2s at 30 Hz).
        horizon: number of leading prediction steps to compare (default `preds.shape[-2]`).

    Returns:
        `[N]` (if 3-D `preds`) or `[N, K]` (if 4-D `preds`) minimum lag-shifted RMSE per anchor.
    """
    h = int(preds.shape[-2]) if horizon is None else min(int(horizon), int(preds.shape[-2]))
    p = preds[..., :h, :].float()
    tw = tgt_window.float()
    errs: list[torch.Tensor] = []
    if p.ndim == 3:
        for delta in range(-lag_pad, lag_pad + 1):
            t_shift = tw[:, lag_pad + delta : lag_pad + delta + h, :]
            errs.append((p - t_shift).square().mean(dim=(1, 2)).sqrt())
        return torch.stack(errs, dim=1).min(dim=1).values
    if p.ndim == 4:
        for delta in range(-lag_pad, lag_pad + 1):
            t_shift = tw[:, lag_pad + delta : lag_pad + delta + h, :]
            errs.append((p - t_shift[:, None]).square().mean(dim=(2, 3)).sqrt())
        return torch.stack(errs, dim=2).min(dim=2).values
    raise ValueError(f"preds must be 3D or 4D, got shape {tuple(preds.shape)}")


def compute_energy_score_lag(
    preds_k: torch.Tensor,
    tgt_window: torch.Tensor,
    *,
    lag_pad: int = LAG_PAD,
) -> torch.Tensor:
    """Compute per-anchor Strictly Proper Phase-Invariant Energy Score (Multivariate CRPS).

        ES_lag(i) = mean_k d_lag(a_i^(k), a_i*) - 0.5 * mean_{j != k} ||a_i^(j) - a_i^(k)||_rmse

    Args:
        preds_k: `[N, K, 30, 6]` stochastic trajectory draws.
        tgt_window: `[N, 42, 6]` ground-truth lag window.

    Returns:
        `[N]` energy score per anchor (lower is better).
    """
    k = int(preds_k.shape[1])
    d_k = compute_d_lag(preds_k, tgt_window, lag_pad=lag_pad)  # [N, K]
    fit = d_k.mean(dim=1)  # [N]
    if k <= 1:
        return fit
    p = preds_k.float()
    diff_jk = (p[:, :, None] - p[:, None, :]).square().mean(dim=(3, 4)).sqrt()  # [N, K, K]
    eye = torch.eye(k, dtype=torch.bool, device=p.device).unsqueeze(0)
    spread = diff_jk.masked_fill(eye, 0.0).sum(dim=(1, 2)) / float(k * (k - 1))
    return fit - 0.5 * spread


def compute_cl_pred(
    *,
    cvs_skill: float,
    dir_cos: float,
    es_lag: float,
    drift_err: float,
    nor: float,
    cvu_gap: float,
) -> float:
    """Compute dimensionless composite closed-loop predictor `cl_pred` (higher is better).

    Formula:
        cl_pred = 0.35 * clip(cvs_skill, -0.5, 1.0)
                + 0.25 * clip(dir_cos, -1.0, 1.0)
                + 0.25 / (1.0 + max(0.0, es_lag) / 10.0)
                + 0.15 / (1.0 + max(0.0, drift_err) / 5.0)
                - 0.25 * max(0.0, nor - 1.25)
                - 0.50 * max(0.0, cvu_gap - 0.15)
    """
    s_vis = max(-0.5, min(1.0, cvs_skill)) if math.isfinite(cvs_skill) else 0.0
    s_dir = max(-1.0, min(1.0, dir_cos)) if math.isfinite(dir_cos) else 0.0
    s_acc = 1.0 / (1.0 + max(0.0, es_lag) / 10.0) if math.isfinite(es_lag) else 0.0
    s_drift = 1.0 / (1.0 + max(0.0, drift_err) / 5.0) if math.isfinite(drift_err) else 0.0
    pen_nor = max(0.0, nor - 1.25) if math.isfinite(nor) else 0.0
    pen_gap = max(0.0, cvu_gap - 0.15) if math.isfinite(cvu_gap) else 0.0
    return 0.35 * s_vis + 0.25 * s_dir + 0.25 * s_acc + 0.15 * s_drift - 0.25 * pen_nor - 0.50 * pen_gap


def compute_universal_metrics_from_predictions(
    *,
    preds_val_k: torch.Tensor,
    pred_val_perm: torch.Tensor,
    pred_val_swap_st: torch.Tensor,
    pred_val_jit: torch.Tensor,
    pred_val_pert: torch.Tensor,
    pred_val_next: torch.Tensor,
    tgt_val: torch.Tensor,
    tgt_win_val: torch.Tensor,
    weights_val: torch.Tensor,
    preds_tr_k: torch.Tensor | None = None,
    pred_tr_perm: torch.Tensor | None = None,
    pred_tr_jit: torch.Tensor | None = None,
    tgt_win_tr: torch.Tensor | None = None,
    weights_tr: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute all first-principles universal validation metrics from black-box prediction tensors.

    All predictions are physical degrees:
      - `preds_val_k`: `[N, K, 30, 6]`
      - single-sample probes: `[N, 30, 6]`
      - `tgt_val`: `[N, 30, 6]`, `tgt_win_val`: `[N, 42, 6]`, `weights_val`: `[N]`
    """
    pred0 = preds_val_k[:, 0].float()  # [N, 30, 6]
    tgt = tgt_val.float()
    tgt_win = tgt_win_val.float()
    w = weights_val.float()
    crit_mask = w >= 2.0

    # --- 1. Causal Visual Utility (CVU & CVS_skill) ---
    d_true = compute_d_lag(pred0, tgt_win)
    d_perm = compute_d_lag(pred_val_perm.float(), tgt_win)
    err_true = _wmean(d_true, w)
    err_perm = _wmean(d_perm, w)
    cvu_deg = err_perm - err_true
    cvs_skill = cvu_deg / (err_perm + 1e-6)

    d_true_f5 = compute_d_lag(pred0, tgt_win, horizon=5)
    d_perm_f5 = compute_d_lag(pred_val_perm.float(), tgt_win, horizon=5)
    err_true_f5 = _wmean(d_true_f5, w)
    err_perm_f5 = _wmean(d_perm_f5, w)
    cvu_f5_deg = err_perm_f5 - err_true_f5
    cvs_skill_f5 = cvu_f5_deg / (err_perm_f5 + 1e-6)

    if crit_mask.any():
        err_true_crit = float(d_true[crit_mask].mean().item())
        err_perm_crit = float(d_perm[crit_mask].mean().item())
        cvu_crit_deg = err_perm_crit - err_true_crit
        cvs_skill_crit = cvu_crit_deg / (err_perm_crit + 1e-6)
    else:
        cvu_crit_deg = float("nan")
        cvs_skill_crit = float("nan")

    # --- 2. Strictly Proper Phase-Invariant Energy Score (ES_lag) & Direction Fidelity ---
    es_vec = compute_energy_score_lag(preds_val_k, tgt_win)  # [N]
    es_lag = _wmean(es_vec, w)
    es_lag_crit = float(es_vec[crit_mask].mean().item()) if crit_mask.any() else float("nan")

    # Direction cosine similarity on 10-step (0.33s) 5-D arm displacement for moving anchors
    gt_disp10 = tgt[:, 10, :5] - tgt[:, 0, :5]
    pred_disp10 = pred0[:, 10, :5] - pred0[:, 0, :5]
    gt_disp10_norm = gt_disp10.norm(dim=-1)
    moving10 = gt_disp10_norm > 5.0
    if not moving10.any():
        moving10 = gt_disp10_norm > 2.0
    if moving10.any():
        dir_cos = float(
            F.cosine_similarity(pred_disp10[moving10], gt_disp10[moving10], dim=-1, eps=1e-6).mean().item()
        )
    else:
        dir_cos = float("nan")

    gt_disp30 = (tgt[:, -1, :5] - tgt[:, 0, :5]).norm(dim=-1)
    pred_disp30 = (pred0[:, -1, :5] - pred0[:, 0, :5]).norm(dim=-1)
    moving30 = gt_disp30 > 5.0
    vel_ratio_moving = (
        float((pred_disp30[moving30] / gt_disp30[moving30]).mean().item()) if moving30.any() else float("nan")
    )

    gt_g_delta = tgt[:, :, 5].max(dim=1).values - tgt[:, :, 5].min(dim=1).values
    pred_g_delta = pred0[:, :, 5].max(dim=1).values - pred0[:, :, 5].min(dim=1).values
    g_events = gt_g_delta > 10.0
    if g_events.any():
        grip_event_recall = float((pred_g_delta[g_events] > 10.0).float().mean().item())
        gt_g_sign = (tgt[g_events, -1, 5] - tgt[g_events, 0, 5]).sign()
        pred_g_sign = (pred0[g_events, -1, 5] - pred0[g_events, 0, 5]).sign()
        grip_dir_acc = float((gt_g_sign == pred_g_sign).float().mean().item())
    else:
        grip_event_recall = float("nan")
        grip_dir_acc = float("nan")

    # --- 3. Closed-Loop State-Drift Recovery (+5 deg arm perturbation) ---
    d_pert = compute_d_lag(pred_val_pert.float(), tgt_win)
    drift_err = _wmean(d_pert, w) - err_true
    drift_delta = float((pred_val_pert[:, :5].float() - pred0[:, :5]).abs().mean().item())

    # --- 4. Explicit Overfitting / Generalization-Gap Suite & Classic Baselines ---
    vis_resp_deg = float((pred0[:, :5] - pred_val_perm[:, :5].float()).abs().mean().item())
    st_resp_deg = float((pred0[:, :5] - pred_val_swap_st[:, :5].float()).abs().mean().item())
    cvs = vis_resp_deg / (st_resp_deg + 1e-6)
    nuisance_val = float((pred0[:, :5] - pred_val_jit[:, :5].float()).abs().mean().item())
    v_snr = vis_resp_deg / (nuisance_val + 1e-6)

    if (
        preds_tr_k is not None
        and pred_tr_perm is not None
        and pred_tr_jit is not None
        and tgt_win_tr is not None
        and weights_tr is not None
    ):
        pred_tr0 = preds_tr_k[:, 0].float()
        w_tr = weights_tr.float()
        nuisance_train = float((pred_tr0[:, :5] - pred_tr_jit[:, :5].float()).abs().mean().item())
        nor = nuisance_val / (nuisance_train + 1e-6)

        err_true_tr = _wmean(compute_d_lag(pred_tr0, tgt_win_tr), w_tr)
        err_perm_tr = _wmean(compute_d_lag(pred_tr_perm.float(), tgt_win_tr), w_tr)
        cvu_train = err_perm_tr - err_true_tr
        cvs_skill_train = cvu_train / (err_perm_tr + 1e-6)
        cvu_gap = cvs_skill_train - cvs_skill

        es_lag_train = _wmean(compute_energy_score_lag(preds_tr_k, tgt_win_tr), w_tr)
        es_gap = es_lag - es_lag_train
    else:
        nuisance_train = nor = cvu_train = cvs_skill_train = cvu_gap = es_lag_train = es_gap = float("nan")

    # --- 5. Classic Baselines for Reference ---
    single_f5 = math.sqrt(float((pred0[:, :5] - tgt[:, :5]).square().mean().item()))
    single_full30 = math.sqrt(float((pred0 - tgt).square().mean().item()))
    err_f5_k = (preds_val_k[:, :, :5].float() - tgt[:, None, :5]).square().mean(dim=(2, 3)).sqrt()
    best_of_k_f5 = float(err_f5_k.min(dim=1).values.mean().item())
    lag_tol_full30 = float(d_true.mean().item())
    k_spread_std = float(preds_val_k.float().std(dim=1).mean().item()) if preds_val_k.shape[1] > 1 else 0.0
    chunk_consistency = float((pred0[:, 1:16] - pred_val_next[:, :15].float()).abs().mean().item())

    # --- 6. Composite Closed-Loop Predictor ---
    cl_pred = compute_cl_pred(
        cvs_skill=cvs_skill,
        dir_cos=dir_cos,
        es_lag=es_lag,
        drift_err=drift_err,
        nor=nor,
        cvu_gap=cvu_gap,
    )

    return {
        # Family 1: Causal Visual Utility
        "err_true_lag": _safe_float(err_true),
        "err_perm_lag": _safe_float(err_perm),
        "cvu_deg": _safe_float(cvu_deg),
        "cvs_skill": _safe_float(cvs_skill),
        "cvu_f5_deg": _safe_float(cvu_f5_deg),
        "cvs_skill_f5": _safe_float(cvs_skill_f5),
        "cvu_crit_deg": _safe_float(cvu_crit_deg),
        "cvs_skill_crit": _safe_float(cvs_skill_crit),
        # Family 2: Energy Score & Direction Fidelity
        "es_lag": _safe_float(es_lag),
        "es_lag_crit": _safe_float(es_lag_crit),
        "dir_cos": _safe_float(dir_cos),
        "vel_ratio_moving": _safe_float(vel_ratio_moving),
        "grip_event_recall": _safe_float(grip_event_recall),
        "grip_dir_acc": _safe_float(grip_dir_acc),
        # Family 3: State-Drift Recovery
        "drift_err": _safe_float(drift_err),
        "drift_delta": _safe_float(drift_delta),
        # Family 4: Overfitting / Generalization-Gap Suite
        "nuisance_val": _safe_float(nuisance_val),
        "nuisance_train": _safe_float(nuisance_train),
        "nor": _safe_float(nor),
        "v_snr": _safe_float(v_snr),
        "cvu_train": _safe_float(cvu_train),
        "cvs_skill_train": _safe_float(cvs_skill_train),
        "cvu_gap": _safe_float(cvu_gap),
        "es_lag_train": _safe_float(es_lag_train),
        "es_gap": _safe_float(es_gap),
        # Family 5: Classic Baselines
        "single_f5": _safe_float(single_f5),
        "single_full30": _safe_float(single_full30),
        "best_of_k_f5": _safe_float(best_of_k_f5),
        "lag_tol_full30": _safe_float(lag_tol_full30),
        "k_spread_std": _safe_float(k_spread_std),
        "vis_resp_deg": _safe_float(vis_resp_deg),
        "st_resp_deg": _safe_float(st_resp_deg),
        "cvs": _safe_float(cvs),
        "chunk_consistency": _safe_float(chunk_consistency),
        # Family 6: Composite Predictor
        "cl_pred": _safe_float(cl_pred),
    }


class SplitAnchorBank:
    """Decodes an episode split once via PyAV and serves exact anchor tensors for any `(history_size, history_stride)`."""

    def __init__(
        self,
        *,
        repo_id: str,
        root: Path | None,
        revision: str | None,
        episodes: list[int],
        stride: int,
        max_anchors: int,
        camera_key: str = "observation.images.front",
        jitter_seed: int = 123,
    ) -> None:
        import av

        ds_rev = None if root is not None else revision
        ds = LeRobotDataset(
            repo_id,
            root=root,
            revision=ds_rev,
            episodes=episodes,
            video_backend="pyav",
            return_uint8=True,
        )
        meta = ds.meta
        ds_root = ds.root
        hf = ds.hf_dataset
        ep_col = np.asarray(hf["episode_index"])
        ts_col = np.asarray(hf["timestamp"], dtype=np.float64)
        st_col = np.asarray(hf["observation.state"], dtype=np.float32)
        act_col = np.asarray(hf["action"], dtype=np.float32)

        self.camera_key = camera_key
        self.jitter_seed = jitter_seed
        self._decoded: dict[str, tuple[list[np.ndarray], list[float]]] = {}
        self._ep_data: dict[int, tuple[str, np.ndarray]] = {}
        self._window_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for ep_idx in episodes:
            vp = str(ds_root / meta.get_video_file_path(ep_idx, camera_key))
            if vp in self._decoded:
                continue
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
            self._decoded[vp] = (frames, tss)

        anchor_meta: list[tuple[int, int]] = []
        states_l: list[np.ndarray] = []
        states_next_l: list[np.ndarray] = []
        actions_l: list[np.ndarray] = []
        actions_win_l: list[np.ndarray] = []
        weights_l: list[float] = []

        for ep_idx in episodes:
            idxs = np.nonzero(ep_col == ep_idx)[0]
            t_ep = len(idxs)
            if t_ep < HORIZON + 2 * LAG_PAD + 2:
                continue
            from_ts = float(meta.episodes[ep_idx][f"videos/{camera_key}/from_timestamp"])
            vp = str(ds_root / meta.get_video_file_path(ep_idx, camera_key))
            ep_ts = ts_col[idxs] + from_ts
            ep_st = st_col[idxs]
            ep_act = act_col[idxs]
            self._ep_data[ep_idx] = (vp, ep_ts)

            # Build full-episode action chunks to compute identical critical/idle frame weights
            act_chunks = torch.zeros((t_ep, HORIZON, ep_act.shape[-1]), dtype=torch.float32)
            ep_act_t = torch.from_numpy(ep_act)
            for t in range(t_ep):
                end = min(t_ep, t + HORIZON)
                valid = end - t
                act_chunks[t, :valid] = ep_act_t[t:end]
                if valid < HORIZON:
                    act_chunks[t, valid:] = ep_act_t[-1]
            ep_w = compute_episode_frame_weights(
                torch.from_numpy(ep_st),
                act_chunks,
                critical_weight=4.0,
                idle_weight=0.1,
                fps=int(meta.fps),
            ).numpy()

            for t in range(LAG_PAD, t_ep - HORIZON - LAG_PAD - 1, max(1, stride)):
                anchor_meta.append((ep_idx, t))
                states_l.append(ep_st[t])
                states_next_l.append(ep_st[t + 1])
                actions_l.append(ep_act[t : t + HORIZON, :6])
                actions_win_l.append(ep_act[t - LAG_PAD : t + HORIZON + LAG_PAD, :6])
                weights_l.append(float(ep_w[t]))

        if not anchor_meta:
            raise ValueError(f"No valid anchors found in episodes {episodes} with stride={stride}")

        # Deterministic uniform subsampling if anchor count exceeds max_anchors
        if max_anchors > 0 and len(anchor_meta) > max_anchors:
            sel = np.linspace(0, len(anchor_meta) - 1, max_anchors, dtype=int).tolist()
            anchor_meta = [anchor_meta[i] for i in sel]
            states_l = [states_l[i] for i in sel]
            states_next_l = [states_next_l[i] for i in sel]
            actions_l = [actions_l[i] for i in sel]
            actions_win_l = [actions_win_l[i] for i in sel]
            weights_l = [weights_l[i] for i in sel]

        self.anchor_meta = anchor_meta
        self.states = torch.from_numpy(np.stack(states_l, axis=0))
        self.states_next = torch.from_numpy(np.stack(states_next_l, axis=0))
        self.actions = torch.from_numpy(np.stack(actions_l, axis=0))
        self.actions_window = torch.from_numpy(np.stack(actions_win_l, axis=0))
        self.weights = torch.tensor(weights_l, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.anchor_meta)

    def _get_frame(self, vp: str, qt: float) -> np.ndarray:
        frames, tss = self._decoded[vp]
        pos = bisect.bisect_left(tss, qt)
        if pos <= 0:
            fi = 0
        elif pos >= len(frames):
            fi = len(frames) - 1
        else:
            fi = pos if abs(tss[pos] - qt) < abs(qt - tss[pos - 1]) else pos - 1
        return frames[fi]

    def _get_window(self, vp: str, ep_ts: np.ndarray, t_idx: int, h: int, h_stride: int) -> np.ndarray:
        if h <= 1:
            return self._get_frame(vp, float(ep_ts[t_idx]))
        win = [self._get_frame(vp, float(ep_ts[max(0, t_idx - (h - 1 - k) * h_stride)])) for k in range(h)]
        return np.stack(win, axis=0)  # [T, H, W, 3]

    def get_images(
        self, history_size: int = 1, history_stride: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(imgs, imgs_next, imgs_jit)` float32 in `[0, 1]` for the requested history config."""
        key = (max(1, int(history_size)), max(1, int(history_stride)))
        if key not in self._window_cache:
            h, hs = key
            imgs_l: list[np.ndarray] = []
            imgs_next_l: list[np.ndarray] = []
            for ep_idx, t in self.anchor_meta:
                vp, ep_ts = self._ep_data[ep_idx]
                imgs_l.append(self._get_window(vp, ep_ts, t, h, hs))
                imgs_next_l.append(self._get_window(vp, ep_ts, t + 1, h, hs))
            imgs_t = torch.from_numpy(np.stack(imgs_l, axis=0))
            imgs_next_t = torch.from_numpy(np.stack(imgs_next_l, axis=0))
            if h <= 1:
                imgs_t = imgs_t.permute(0, 3, 1, 2).float() / 255.0
                imgs_next_t = imgs_next_t.permute(0, 3, 1, 2).float() / 255.0
            else:
                imgs_t = imgs_t.permute(0, 1, 4, 2, 3).float() / 255.0
                imgs_next_t = imgs_next_t.permute(0, 1, 4, 2, 3).float() / 255.0
            imgs_jit = make_nuisance_jitter(imgs_t, seed=self.jitter_seed)
            self._window_cache[key] = (imgs_t, imgs_next_t, imgs_jit)
        return self._window_cache[key]


def evaluate_checkpoint_universal(
    label: str,
    ckpt_path: str,
    *,
    val_bank: SplitAnchorBank,
    train_bank: SplitAnchorBank | None,
    k_samples: int,
    task: str,
    device: str,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full black-box universal validation suite on one checkpoint."""
    t0 = time.perf_counter()
    wrapper = UniversalPolicyWrapper(ckpt_path, device=device)

    imgs_val, imgs_val_next, imgs_val_jit = val_bank.get_images(wrapper.history_size, wrapper.history_stride)
    n_val = len(val_bank)
    perm_val = make_derangement(n_val)

    # 1. Clean K-sample predictions on val (caches vision encoding for imgs_val!)
    preds_val_k = wrapper.predict_chunk_batch(
        imgs_val, val_bank.states, task, k_samples=k_samples, seed=seed, batch_size=batch_size
    )
    # 2. State-drift (+5 deg arm shift) — reuses cached vision encoding for imgs_val!
    st_pert = val_bank.states.clone()
    st_pert[:, :5] += 5.0
    pred_val_pert = wrapper.predict_chunk_batch(
        imgs_val, st_pert, task, k_samples=1, seed=seed, batch_size=batch_size
    )[:, 0]
    # 3. Swapped state (same true images) — reuses cached vision encoding for imgs_val!
    pred_val_swap_st = wrapper.predict_chunk_batch(
        imgs_val, val_bank.states[perm_val], task, k_samples=1, seed=seed, batch_size=batch_size
    )[:, 0]
    # 4. Permuted images (derangement, same true states)
    pred_val_perm = wrapper.predict_chunk_batch(
        imgs_val[perm_val].contiguous(), val_bank.states, task, k_samples=1, seed=seed, batch_size=batch_size
    )[:, 0]
    # 5. Nuisance jitter on val
    pred_val_jit = wrapper.predict_chunk_batch(
        imgs_val_jit, val_bank.states, task, k_samples=1, seed=seed, batch_size=batch_size
    )[:, 0]
    # 6. Next-frame temporal consistency
    pred_val_next = wrapper.predict_chunk_batch(
        imgs_val_next, val_bank.states_next, task, k_samples=1, seed=seed, batch_size=batch_size
    )[:, 0]

    # 7. Paired train-probe evaluation for overfitting & visual generalization gap
    preds_tr_k = pred_tr_perm = pred_tr_jit = None
    tgt_win_tr = weights_tr = None
    n_tr = 0
    if train_bank is not None and len(train_bank) >= 2:
        n_tr = len(train_bank)
        imgs_tr, _imgs_tr_next, imgs_tr_jit = train_bank.get_images(
            wrapper.history_size, wrapper.history_stride
        )
        perm_tr = make_derangement(n_tr)
        preds_tr_k = wrapper.predict_chunk_batch(
            imgs_tr, train_bank.states, task, k_samples=k_samples, seed=seed, batch_size=batch_size
        )
        pred_tr_perm = wrapper.predict_chunk_batch(
            imgs_tr[perm_tr].contiguous(),
            train_bank.states,
            task,
            k_samples=1,
            seed=seed,
            batch_size=batch_size,
        )[:, 0]
        pred_tr_jit = wrapper.predict_chunk_batch(
            imgs_tr_jit, train_bank.states, task, k_samples=1, seed=seed, batch_size=batch_size
        )[:, 0]
        tgt_win_tr = train_bank.actions_window
        weights_tr = train_bank.weights

    metrics = compute_universal_metrics_from_predictions(
        preds_val_k=preds_val_k,
        pred_val_perm=pred_val_perm,
        pred_val_swap_st=pred_val_swap_st,
        pred_val_jit=pred_val_jit,
        pred_val_pert=pred_val_pert,
        pred_val_next=pred_val_next,
        tgt_val=val_bank.actions,
        tgt_win_val=val_bank.actions_window,
        weights_val=val_bank.weights,
        preds_tr_k=preds_tr_k,
        pred_tr_perm=pred_tr_perm,
        pred_tr_jit=pred_tr_jit,
        tgt_win_tr=tgt_win_tr,
        weights_tr=weights_tr,
    )

    record: dict[str, Any] = {
        "label": label,
        "policy_type": wrapper.policy_type,
        "checkpoint": ckpt_path,
        "eff_state_dim": wrapper.eff_state_dim,
        "delta_actions": wrapper.is_delta,
        "history_size": wrapper.history_size,
        "history_stride": wrapper.history_stride,
        "anchors_val": n_val,
        "anchors_train": n_tr,
        "k_samples": k_samples,
        **metrics,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    # Release VRAM cleanly between checkpoints
    wrapper.reset()
    del wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return record


# ---------------------------------------------------------------------------
# Exact tie-aware Spearman rank correlation (rho) and Kendall tau-b
# ---------------------------------------------------------------------------


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_x = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    """Exact tie-aware Spearman rank correlation rho in [-1, 1] (returns nan if constant or n < 2)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) < 2:
        return float("nan")
    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-15:
        return float("nan")
    return float(max(-1.0, min(1.0, np.dot(rx, ry) / denom)))


def kendall_tau_b(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    """Exact tie-adjusted Kendall tau-b in [-1, 1] (returns nan if constant or n < 2)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = len(xa)
    if n < 2:
        return float("nan")
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xa[j] - xa[i]
            dy = ya[j] - ya[i]
            if dx == 0.0 and dy == 0.0:
                continue
            if dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt(float((concordant + discordant + ties_x) * (concordant + discordant + ties_y)))
    if denom <= 1e-15:
        return float("nan")
    return float(max(-1.0, min(1.0, (concordant - discordant) / denom)))


def _iter_json_records(paths: list[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    json_files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            json_files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            json_files.append(p)
        else:
            raise FileNotFoundError(f"Correlation input path not found: {p}")

    for jf in json_files:
        payload = json.loads(jf.read_text())
        if isinstance(payload, list):
            records.extend(r for r in payload if isinstance(r, dict))
        elif isinstance(payload, dict):
            if "results" in payload and isinstance(payload["results"], list):
                records.extend(r for r in payload["results"] if isinstance(r, dict))
            elif "label" in payload:
                records.append(payload)
    return records


def correlate_offline_with_sim(
    offline_records: list[dict[str, Any]],
    sim_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Join offline & sim summaries on `label` and compute Spearman rho + Kendall tau-b for every metric."""
    off_by_label = {str(r["label"]): r for r in offline_records if "label" in r}
    sim_by_label = {str(r["label"]): r for r in sim_records if "label" in r}
    common_labels = sorted(set(off_by_label) & set(sim_by_label))
    if len(common_labels) < 2:
        return {
            "joined_labels": common_labels,
            "num_joined": len(common_labels),
            "rankings": [],
        }

    # Discover all numeric offline metric keys
    metric_keys: list[str] = []
    seen: set[str] = set()
    for lbl in common_labels:
        for k, v in off_by_label[lbl].items():
            if k in _NON_METRIC_KEYS or k in seen:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                seen.add(k)
                metric_keys.append(k)

    rows: list[dict[str, Any]] = []
    for m_key in metric_keys:
        xs = [
            float(off_by_label[lbl][m_key]) if off_by_label[lbl].get(m_key) is not None else float("nan")
            for lbl in common_labels
        ]
        entry: dict[str, Any] = {"metric": m_key}
        abs_rhos: list[float] = []
        abs_taus: list[float] = []
        for target in SIM_TARGETS:
            ys = [
                float(sim_by_label[lbl][target])
                if sim_by_label[lbl].get(target) is not None
                else float("nan")
                for lbl in common_labels
            ]
            rho = spearman_rank_corr(xs, ys)
            tau = kendall_tau_b(xs, ys)
            entry[f"{target}_rho"] = _safe_float(rho, 4)
            entry[f"{target}_tau"] = _safe_float(tau, 4)
            if math.isfinite(rho):
                abs_rhos.append(abs(rho))
            if math.isfinite(tau):
                abs_taus.append(abs(tau))
        entry["mean_abs_rho"] = _safe_float(float(np.mean(abs_rhos)) if abs_rhos else float("nan"), 4)
        entry["mean_abs_tau"] = _safe_float(float(np.mean(abs_taus)) if abs_taus else float("nan"), 4)
        rows.append(entry)

    rows.sort(
        key=lambda r: (
            -(r["mean_abs_rho"] if r["mean_abs_rho"] is not None else -1.0),
            -(r["mean_abs_tau"] if r["mean_abs_tau"] is not None else -1.0),
            r["metric"],
        )
    )
    return {
        "joined_labels": common_labels,
        "num_joined": len(common_labels),
        "rankings": rows,
    }


def _fmt(v: float | None, width: int = 6, prec: int = 3) -> str:
    if v is None or not math.isfinite(v):
        return f"{'nan':>{width}}"
    return f"{v:{width}.{prec}f}"


def print_offline_table(results: list[dict[str, Any]]) -> None:
    print(f"\nComposite formula: {CL_PRED_FORMULA}")
    print(
        "\n| Policy | Type | cl_pred | CVS_skill | CVU(deg) | ES_lag | dir_cos | DriftErr | NOR | CVU_gap | V-SNR | F5 |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| `{r['label']}` | `{r['policy_type']}` | **{_fmt(r.get('cl_pred'), 6, 3)}** | "
            f"{_fmt(r.get('cvs_skill'), 6, 3)} | {_fmt(r.get('cvu_deg'), 6, 2)} | "
            f"{_fmt(r.get('es_lag'), 6, 2)} | {_fmt(r.get('dir_cos'), 6, 3)} | "
            f"{_fmt(r.get('drift_err'), 6, 2)} | {_fmt(r.get('nor'), 5, 2)} | "
            f"{_fmt(r.get('cvu_gap'), 6, 3)} | {_fmt(r.get('v_snr'), 5, 2)} | "
            f"{_fmt(r.get('single_f5'), 5, 2)} |"
        )


def print_correlation_table(corr: dict[str, Any]) -> None:
    n = corr["num_joined"]
    print(f"\n=== Offline-to-Sim Rank Correlation (N={n} joined checkpoints: {corr['joined_labels']}) ===")
    if n < 2:
        print("Need at least 2 overlapping `label` entries between offline and sim JSON summaries.")
        return
    print(
        "\n| Rank | Offline Metric | Mean |rho| | lift_rate (rho / tau) | grasp_rate (rho / tau) | "
        "stack_success (rho / tau) | dense_rew (rho / tau) |"
    )
    print("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for idx, row in enumerate(corr["rankings"], start=1):
        print(
            f"| {idx:2d} | `{row['metric']}` | **{_fmt(row.get('mean_abs_rho'), 5, 3)}** | "
            f"{_fmt(row.get('lift_rate_rho'), 6, 3)} / {_fmt(row.get('lift_rate_tau'), 6, 3)} | "
            f"{_fmt(row.get('grasp_rate_rho'), 6, 3)} / {_fmt(row.get('grasp_rate_tau'), 6, 3)} | "
            f"{_fmt(row.get('stack_success_rate_rho'), 6, 3)} / {_fmt(row.get('stack_success_rate_tau'), 6, 3)} | "
            f"{_fmt(row.get('mean_max_dense_reward_rho'), 6, 3)} / {_fmt(row.get('mean_max_dense_reward_tau'), 6, 3)} |"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.checkpoints and not args.correlate_with_sim:
        raise SystemExit(
            "Error: pass at least one checkpoint via --checkpoints or JSONs via --correlate-with-sim."
        )

    results: list[dict[str, Any]] = []
    if args.checkpoints:
        val_eps = _parse_episode_range(args.val_episodes)
        tr_eps = _parse_episode_range(args.train_episodes) if args.train_episodes else []
        print(
            f"[universal-val] Decoding val episodes {args.val_episodes} & train-probe {args.train_episodes} "
            f"(stride={args.stride}, max_anchors={args.max_anchors}, k={args.k_samples})...",
            flush=True,
        )
        val_bank = SplitAnchorBank(
            repo_id=args.dataset_repo_id,
            root=args.dataset_root,
            revision=args.dataset_revision,
            episodes=val_eps,
            stride=args.stride,
            max_anchors=args.max_anchors,
            jitter_seed=123,
        )
        train_bank: SplitAnchorBank | None = None
        if tr_eps:
            train_bank = SplitAnchorBank(
                repo_id=args.dataset_repo_id,
                root=args.dataset_root,
                revision=args.dataset_revision,
                episodes=tr_eps,
                stride=args.stride,
                max_anchors=args.max_anchors,
                jitter_seed=456,
            )
        print(
            f"[universal-val] Ready: {len(val_bank)} val anchors, "
            f"{len(train_bank) if train_bank is not None else 0} train-probe anchors.",
            flush=True,
        )

        for spec in args.checkpoints:
            if "=" in spec:
                label, ckpt = spec.split("=", 1)
            else:
                ckpt = spec
                p = Path(ckpt)
                label = p.parent.name if p.name == "pretrained_model" else p.name
            print(f"[universal-val] Evaluating `{label}` ({ckpt})...", flush=True)
            rec = evaluate_checkpoint_universal(
                label=label,
                ckpt_path=ckpt,
                val_bank=val_bank,
                train_bank=train_bank,
                k_samples=args.k_samples,
                task=args.task,
                device=args.device,
                batch_size=args.batch_size,
                seed=args.seed,
            )
            results.append(rec)
            print(json.dumps(rec), flush=True)

        print_offline_table(results)

    corr_report: dict[str, Any] | None = None
    if args.correlate_with_sim:
        loaded = _iter_json_records(args.correlate_with_sim)
        sim_records = [r for r in loaded if any(t in r for t in SIM_TARGETS)]
        off_records = [r for r in loaded if any(k in r for k in ("cvu_deg", "es_lag", "cl_pred"))]
        off_records.extend(results)
        corr_report = correlate_offline_with_sim(off_records, sim_records)
        print_correlation_table(corr_report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        if corr_report is not None and not results:
            payload: Any = corr_report
        elif corr_report is not None:
            payload = {"results": results, "correlation": corr_report}
        else:
            payload = results
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved JSON report -> {args.out_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
