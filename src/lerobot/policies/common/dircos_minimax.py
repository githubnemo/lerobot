"""Shared Active-Motion DirCos + Sun et al. (arXiv:2611.01565) Quantile-Profile Minimax tracker.

Combines:
1. Active-motion step-wise Action Direction Cosine (`DirCos`) on continuous arm joints, and
2. Sun et al. (2026) Eqs. 4.2-4.5 Quantile-Profile Minimax over M stochastic action-chunk samples
   applied to `(1 - DirCos)` (plus companion executed-horizon MSE-10 & speed ratio).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

QUANTILE_GRID: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05 .. 0.95


def compute_dircos_quantile_profile(
    preds_nmk: torch.Tensor,
    gt_nha: torch.Tensor,
    *,
    arm_dim: int = 5,
    min_motion: float = 1.0,
    exec_horizon: int = 10,
) -> dict[str, Any]:
    """Compute 1-sample DirCos, speed ratio, and Sun et al. Eq. 4.2 quantile profiles from M samples.

    Args:
        preds_nmk: `[N, M, H, D]` predicted physical-unit action chunks (e.g., degrees).
        gt_nha: `[N, H, D]` ground-truth physical-unit action chunks.
        arm_dim: Number of leading continuous arm joints (excludes discrete gripper).
        min_motion: Active-motion norm threshold `||v*_t||_2 > min_motion` (degrees/step).
        exec_horizon: Leading executed steps for companion MSE-10 quantile profile.
    """
    preds = preds_nmk.detach().float()
    gt = gt_nha.detach().float()
    if preds.ndim != 4 or gt.ndim != 3:
        raise ValueError(
            f"Expected preds [N,M,H,D] and gt [N,H,D], got {tuple(preds.shape)} and {tuple(gt.shape)}"
        )

    # Step-wise arm velocity
    vp = preds[:, :, 1:, :arm_dim] - preds[:, :, :-1, :arm_dim]  # [N, M, H-1, arm_dim]
    vg = gt[:, 1:, :arm_dim] - gt[:, :-1, :arm_dim]  # [N, H-1, arm_dim]
    vg_norm = vg.norm(dim=-1)  # [N, H-1]
    active_step = vg_norm > float(min_motion)  # [N, H-1]

    cos_step = F.cosine_similarity(vp, vg[:, None, :, :], dim=-1, eps=1e-6)  # [N, M, H-1]

    if bool(active_step.any()):
        val_dir_cos = float(cos_step[:, 0, :][active_step].mean().item())
        vp_norm_0 = vp[:, 0, :, :].norm(dim=-1)
        val_speed_ratio = float((vp_norm_0[active_step] / vg_norm[active_step].clamp_min(1e-6)).mean().item())
    else:
        val_dir_cos = 0.0
        val_speed_ratio = 0.0

    obs_has_active = active_step.any(dim=-1)  # [N]
    w_step = active_step.float()[:, None, :]  # [N, 1, H-1]
    dircos_obs_m = (cos_step * w_step).sum(dim=-1) / w_step.sum(dim=-1).clamp_min(1.0)  # [N, M]

    if bool(obs_has_active.any()):
        dc_active = dircos_obs_m[obs_has_active]  # [N_act, M]
        val_dir_cos_mean_m = float(dc_active.mean().item())
        one_minus_dc = (1.0 - dc_active).clamp(0.01, 2.0)
    else:
        val_dir_cos_mean_m = 0.0
        one_minus_dc = torch.ones((1, preds.shape[1]), dtype=torch.float32)

    h_exec = min(int(exec_horizon), preds.shape[2], gt.shape[1])
    mse_exec = ((preds[:, :, :h_exec, :] - gt[:, None, :h_exec, :]) ** 2).mean(dim=(-2, -1)).clamp_min(1e-6)

    qs = torch.tensor(QUANTILE_GRID, dtype=torch.float32, device=preds.device)

    def _q_profile(mat_nm: torch.Tensor) -> dict[str, float]:
        # Sun et al. Eq. 4.2: average per-observation u-quantile across validation observations
        q_vals = torch.quantile(mat_nm.float(), qs, dim=1).mean(dim=1)
        return {f"{u:.2f}": float(v) for u, v in zip(QUANTILE_GRID, q_vals.tolist(), strict=True)}

    return {
        "val_dir_cos": val_dir_cos,
        "val_dir_cos_mean_m": val_dir_cos_mean_m,
        "val_speed_ratio": val_speed_ratio,
        "m_samples": int(preds.shape[1]),
        "q_1m_dc_step": _q_profile(one_minus_dc),
        "q_mse_exec": _q_profile(mse_exec),
    }


@dataclass
class QuantileMinimaxTracker:
    """Online/retrospective Sun et al. (Eqs. 4.3-4.5) Quantile-Profile Minimax tracker & early stopper."""

    patience: int = 5
    min_steps: int = 0
    minimax_tol: float = 0.02
    history: list[dict[str, Any]] = field(default_factory=list)
    bad_evals: int = 0
    best_minimax_step: int = 0
    best_dircos_step: int = 0
    best_dircos_val: float = float("-inf")
    _furthest_best_step: int = 0

    def record(
        self,
        *,
        step: int,
        q_profile: dict[str, float],
        val_dir_cos: float,
        val_speed_ratio: float = 1.0,
        ckpt_path: str | None = None,
    ) -> dict[str, Any]:
        """Record one evaluation step, recompute Eqs. 4.3-4.5 over all steps <= step, and update patience."""
        self.history.append(
            {
                "step": int(step),
                "q_profile": dict(q_profile),
                "val_dir_cos": float(val_dir_cos),
                "val_speed_ratio": float(val_speed_ratio),
                "ckpt_path": ckpt_path,
            }
        )

        if float(val_dir_cos) > self.best_dircos_val:
            self.best_dircos_val = float(val_dir_cos)
            self.best_dircos_step = int(step)

        scores = self.compute_scores()
        best_idx = self._pick_best_idx(scores)
        best_step = int(self.history[best_idx]["step"])
        self.best_minimax_step = best_step
        cur_sc = scores[-1]
        best_sc = scores[best_idx]

        # Progress check: either the latest checkpoint is (within tol of) the minimax winner,
        # or the minimax winner itself moved forward to a newer checkpoint.
        is_current_best = (best_step == int(step)) or (
            cur_sc["minimax"] <= best_sc["minimax"] + float(self.minimax_tol)
        )
        winner_advanced = best_step > self._furthest_best_step
        if winner_advanced:
            self._furthest_best_step = best_step

        if len(self.history) <= 1 or is_current_best or winner_advanced:
            self.bad_evals = 0
        else:
            self.bad_evals += 1

        should_stop = (
            self.patience > 0 and int(step) >= int(self.min_steps) and self.bad_evals >= int(self.patience)
        )

        return {
            "step": int(step),
            "r_cov": float(cur_sc["r_cov"]),
            "r_rel": float(cur_sc["r_rel"]),
            "minimax": float(cur_sc["minimax"]),
            "best_minimax_step": best_step,
            "best_minimax_score": float(best_sc["minimax"]),
            "best_minimax_ckpt": self.history[best_idx].get("ckpt_path"),
            "is_best_minimax": bool(best_step == int(step)),
            "best_dircos_step": int(self.best_dircos_step),
            "best_dircos_val": float(self.best_dircos_val),
            "bad_evals": int(self.bad_evals),
            "should_stop": bool(should_stop),
        }

    def compute_scores(self) -> list[dict[str, float]]:
        """Recompute exact Sun et al. Eqs. 4.3-4.5 scores across all recorded checkpoints."""
        n = len(self.history)
        if n == 0:
            return []
        if n == 1:
            return [{"r_cov": 0.0, "r_rel": 0.0, "minimax": 0.0}]

        log_q = np.array(
            [
                [np.log(max(1e-12, float(h["q_profile"][f"{u:.2f}"]))) for u in QUANTILE_GRID]
                for h in self.history
            ],
            dtype=np.float64,
        )
        q_min = log_q.min(axis=0, keepdims=True)
        q_max = log_q.max(axis=0, keepdims=True)
        denom = np.where((q_max - q_min) > 1e-12, q_max - q_min, 1.0)
        r = (log_q - q_min) / denom  # Eq. 4.3

        cov_mask = np.array([u < 0.5 for u in QUANTILE_GRID])
        rel_mask = np.array([u >= 0.5 for u in QUANTILE_GRID])
        out: list[dict[str, float]] = []
        for i in range(n):
            r_cov = float(r[i, cov_mask].mean())
            r_rel = float(r[i, rel_mask].mean())
            out.append({"r_cov": r_cov, "r_rel": r_rel, "minimax": max(r_cov, r_rel)})
        return out

    def _pick_best_idx(self, scores: list[dict[str, float]]) -> int:
        # Minimize minimax score; break exact ties by higher val_dir_cos
        best_i = 0
        best_key = (scores[0]["minimax"], -self.history[0]["val_dir_cos"])
        for i in range(1, len(scores)):
            key = (scores[i]["minimax"], -self.history[i]["val_dir_cos"])
            if key < best_key:
                best_key = key
                best_i = i
        return best_i

    def summary(self) -> dict[str, Any]:
        """Return full retrospective ranking table across all recorded checkpoints."""
        scores = self.compute_scores()
        best_idx = self._pick_best_idx(scores) if scores else -1
        rows = []
        for h, sc in zip(self.history, scores, strict=True):
            rows.append(
                {
                    "step": h["step"],
                    "val_dir_cos": h["val_dir_cos"],
                    "val_speed_ratio": h["val_speed_ratio"],
                    "r_cov": round(sc["r_cov"], 4),
                    "r_rel": round(sc["r_rel"], 4),
                    "minimax": round(sc["minimax"], 4),
                    "ckpt_path": h.get("ckpt_path"),
                }
            )
        return {
            "best_minimax_step": int(self.history[best_idx]["step"]) if best_idx >= 0 else 0,
            "best_minimax_ckpt": self.history[best_idx].get("ckpt_path") if best_idx >= 0 else None,
            "best_dircos_step": int(self.best_dircos_step),
            "best_dircos_val": float(self.best_dircos_val),
            "rows": rows,
        }
