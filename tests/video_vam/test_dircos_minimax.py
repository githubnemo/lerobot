"""Unit tests for DirCos + Sun et al. (arXiv:2611.01565) Quantile-Profile Minimax tracker."""

from __future__ import annotations

import torch

from lerobot.policies.common.dircos_minimax import (
    QUANTILE_GRID,
    QuantileMinimaxTracker,
    compute_dircos_quantile_profile,
)


def _make_profile(cov_err: float, rel_err: float) -> dict[str, float]:
    return {f"{u:.2f}": (cov_err if u < 0.5 else rel_err) for u in QUANTILE_GRID}


def test_compute_dircos_quantile_profile_shapes_and_values() -> None:
    torch.manual_seed(0)
    n, m, h = 12, 16, 15
    # Straight-line motion of +2.0 deg/step on joints 0..4
    t = torch.arange(h, dtype=torch.float32)[None, :, None]
    gt = t * torch.tensor([2.0, -1.0, 1.5, 0.5, -0.5, 0.0])[None, None, :]
    gt = gt.expand(n, -1, -1).clone()

    # Predictions perfectly aligned with 1.5x speed -> DirCos == 1.0, speed_ratio == 1.5
    preds = (gt[:, None, :, :] * 1.5).expand(-1, m, -1, -1).clone()
    out = compute_dircos_quantile_profile(preds, gt, arm_dim=5, min_motion=1.0, exec_horizon=10)
    assert abs(out["val_dir_cos"] - 1.0) < 1e-4
    assert abs(out["val_dir_cos_mean_m"] - 1.0) < 1e-4
    assert abs(out["val_speed_ratio"] - 1.5) < 1e-4
    assert len(out["q_1m_dc_step"]) == len(QUANTILE_GRID)
    assert abs(out["q_1m_dc_step"]["0.05"] - 0.01) < 1e-6  # clamped lower bound


def test_quantile_minimax_catches_coverage_collapse_and_early_stops() -> None:
    tracker = QuantileMinimaxTracker(patience=3, min_steps=3000, minimax_tol=0.02)

    # Step 1000: early noisy (great lucky tail, terrible typical tail)
    r1 = tracker.record(step=1000, q_profile=_make_profile(0.20, 0.90), val_dir_cos=0.10, ckpt_path="s1000")
    assert not r1["should_stop"]

    # Step 2000: improving both
    r2 = tracker.record(step=2000, q_profile=_make_profile(0.22, 0.55), val_dir_cos=0.25, ckpt_path="s2000")
    assert r2["best_minimax_step"] == 2000
    assert r2["bad_evals"] == 0

    # Step 3000: coverage-reliability sweet spot!
    r3 = tracker.record(step=3000, q_profile=_make_profile(0.21, 0.35), val_dir_cos=0.35, ckpt_path="s3000")
    assert r3["best_minimax_step"] == 3000
    assert r3["bad_evals"] == 0

    # Steps 4000, 5000, 6000: late over-contraction (typical tail slightly tighter, coverage tail collapses!)
    r4 = tracker.record(step=4000, q_profile=_make_profile(0.32, 0.34), val_dir_cos=0.36, ckpt_path="s4000")
    assert r4["best_minimax_step"] == 3000
    assert r4["bad_evals"] == 1 and not r4["should_stop"]

    r5 = tracker.record(step=5000, q_profile=_make_profile(0.40, 0.33), val_dir_cos=0.365, ckpt_path="s5000")
    assert r5["best_minimax_step"] == 3000
    assert r5["bad_evals"] == 2 and not r5["should_stop"]

    r6 = tracker.record(step=6000, q_profile=_make_profile(0.48, 0.33), val_dir_cos=0.368, ckpt_path="s6000")
    assert r6["best_minimax_step"] == 3000
    assert r6["best_minimax_ckpt"] == "s3000"
    assert r6["bad_evals"] == 3
    assert r6["should_stop"] is True
