#!/usr/bin/env python3
"""Head-to-head benchmark of Sun et al. (arXiv:2611.01565) Quantile-Profile Minimax (Eqs. 4.2-4.5)
vs. Mean L2 vs. 1-sample DirCos vs. Hybrid (1 - DirCos) Quantile-Profile Minimax
across all saved multi-checkpoint SO-101 real2sim runs (SmolVLA & Cosmos 3 Edge).
"""

from __future__ import annotations

import argparse
import bisect
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F  # noqa: N812

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_sim_stack_cubes import UniversalPolicyWrapper  # noqa: E402

QUANTILES = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95 (exact paper grid)

# Exact mapping of multi-checkpoint runs -> (family, sim_eval_json, [(ckpt_label_in_sim_json, ckpt_path), ...])
RUN_SPECS: list[dict[str, Any]] = [
    {
        "run_id": "exp060",
        "family": "smolvla",
        "desc": "SmolVLA h=4 s=25",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp060_smolvla_sim_24d_delta_h4_s25_sim20.json",
        "ckpts": [
            (
                "exp060_smolvla_sim_24d_delta_h4_s25_samples_0050000",
                "outputs/train/exp060_smolvla_sim_24d_delta_h4_s25/checkpoints/samples_0050000/pretrained_model",
            ),
            (
                "exp060_smolvla_sim_24d_delta_h4_s25_samples_0200000",
                "outputs/train/exp060_smolvla_sim_24d_delta_h4_s25/checkpoints/samples_0200000/pretrained_model",
            ),
            (
                "exp060_smolvla_sim_24d_delta_h4_s25_samples_0640000",
                "outputs/train/exp060_smolvla_sim_24d_delta_h4_s25/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp060_smolvla_sim_24d_delta_h4_s25_minutes_15",
                "outputs/train/exp060_smolvla_sim_24d_delta_h4_s25/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp060_smolvla_sim_24d_delta_h4_s25_minutes_30",
                "outputs/train/exp060_smolvla_sim_24d_delta_h4_s25/checkpoints/minutes_30/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp061",
        "family": "smolvla",
        "desc": "SmolVLA h=1 Vis-AttnRes",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp061_smolvla_sim_24d_delta_vis_attnres_h1_sim20.json",
        "ckpts": [
            (
                "exp061_smolvla_sim_24d_delta_vis_attnres_h1_samples_0050000",
                "outputs/train/exp061_smolvla_sim_24d_delta_vis_attnres_h1/checkpoints/samples_0050000/pretrained_model",
            ),
            (
                "exp061_smolvla_sim_24d_delta_vis_attnres_h1_samples_0200000",
                "outputs/train/exp061_smolvla_sim_24d_delta_vis_attnres_h1/checkpoints/samples_0200000/pretrained_model",
            ),
            (
                "exp061_smolvla_sim_24d_delta_vis_attnres_h1_samples_0640000",
                "outputs/train/exp061_smolvla_sim_24d_delta_vis_attnres_h1/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp061_smolvla_sim_24d_delta_vis_attnres_h1_minutes_15",
                "outputs/train/exp061_smolvla_sim_24d_delta_vis_attnres_h1/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp061_smolvla_sim_24d_delta_vis_attnres_h1_minutes_30",
                "outputs/train/exp061_smolvla_sim_24d_delta_vis_attnres_h1/checkpoints/minutes_30/pretrained_model",
            ),
            (
                "exp061_smolvla_sim_24d_delta_vis_attnres_h1_last",
                "outputs/train/exp061_smolvla_sim_24d_delta_vis_attnres_h1/checkpoints/last/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp062",
        "family": "smolvla",
        "desc": "SmolVLA h=4 Vis-AttnRes Stack",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_sim20.json",
        "ckpts": [
            (
                "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_samples_0050000",
                "outputs/train/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack/checkpoints/samples_0050000/pretrained_model",
            ),
            (
                "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_samples_0200000",
                "outputs/train/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack/checkpoints/samples_0200000/pretrained_model",
            ),
            (
                "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_samples_0640000",
                "outputs/train/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_minutes_15",
                "outputs/train/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_minutes_30",
                "outputs/train/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack/checkpoints/minutes_30/pretrained_model",
            ),
            (
                "exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack_last",
                "outputs/train/exp062_smolvla_sim_24d_delta_h4_vis_attnres_stack/checkpoints/last/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp063",
        "family": "cosmos3",
        "desc": "Cosmos 3 Edge h=1 Vis-AttnRes",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m_sim20.json",
        "ckpts": [
            (
                "exp063_c3_edge_sim_256x320_delta_vis_attnres_30m_samples_0050000",
                "outputs/train/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m/samples_0050000",
            ),
            (
                "exp063_c3_edge_sim_256x320_delta_vis_attnres_30m_minutes_15",
                "outputs/train/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m/minutes_15",
            ),
            (
                "exp063_c3_edge_sim_256x320_delta_vis_attnres_30m_samples_0200000",
                "outputs/train/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m/samples_0200000",
            ),
            (
                "exp063_c3_edge_sim_256x320_delta_vis_attnres_30m_minutes_30",
                "outputs/train/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m/minutes_30",
            ),
            (
                "exp063_c3_edge_sim_256x320_delta_vis_attnres_30m_best",
                "outputs/train/exp063_c3_edge_sim_256x320_delta_vis_attnres_30m",
            ),
        ],
    },
    {
        "run_id": "exp064",
        "family": "cosmos3",
        "desc": "Cosmos 3 Edge h=5 s=15",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp064_c3_edge_sim_256x320_delta_h5_s15_30m_sim20.json",
        "ckpts": [
            (
                "exp064_c3_edge_sim_256x320_delta_h5_s15_30m_samples_0050000",
                "outputs/train/exp064_c3_edge_sim_256x320_delta_h5_s15_30m/samples_0050000",
            ),
            (
                "exp064_c3_edge_sim_256x320_delta_h5_s15_30m_minutes_15",
                "outputs/train/exp064_c3_edge_sim_256x320_delta_h5_s15_30m/minutes_15",
            ),
            (
                "exp064_c3_edge_sim_256x320_delta_h5_s15_30m_minutes_30",
                "outputs/train/exp064_c3_edge_sim_256x320_delta_h5_s15_30m/minutes_30",
            ),
            (
                "exp064_c3_edge_sim_256x320_delta_h5_s15_30m_best",
                "outputs/train/exp064_c3_edge_sim_256x320_delta_h5_s15_30m",
            ),
        ],
    },
    {
        "run_id": "exp066",
        "family": "smolvla",
        "desc": "SmolVLA h=1 Vis-AttnRes Stack",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_sim20.json",
        "ckpts": [
            (
                "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_samples_0050000",
                "outputs/train/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack/checkpoints/samples_0050000/pretrained_model",
            ),
            (
                "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_samples_0200000",
                "outputs/train/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack/checkpoints/samples_0200000/pretrained_model",
            ),
            (
                "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_samples_0640000",
                "outputs/train/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_minutes_15",
                "outputs/train/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_minutes_20",
                "outputs/train/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack/checkpoints/minutes_20/pretrained_model",
            ),
            (
                "exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack_last",
                "outputs/train/exp066_smolvla_sim_24d_delta_h1_vis_attnres_stack/checkpoints/last/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp067",
        "family": "smolvla",
        "desc": "SmolVLA h=1 Vis-AttnRes LowNoise",
        "sim_json": "outputs/eval/shootout_v2_2026_12_08/exp067_sim50.json",
        "ckpts": [
            (
                "exp067_samples_0200000",
                "outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/samples_0200000/pretrained_model",
            ),
            (
                "exp067_samples_0640000",
                "outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp067_minutes_15",
                "outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp067_minutes_18",
                "outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/minutes_18/pretrained_model",
            ),
            (
                "exp067_last",
                "outputs/train/exp067_smolvla_sim_24d_delta_h1_vis_attnres_lownoise/checkpoints/last/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp082",
        "family": "smolvla",
        "desc": "SmolVLA h=1 LowNoise Conv",
        "sim_json": "outputs/eval/real2sim_convergence_2026_12_10/exp082_smolvla_real44_h1_vis_attnres_lownoise_conv_sim50.json",
        "ckpts": [
            (
                "exp082_smolvla_real44_h1_vis_attnres_lownoise_conv_samples_0640000",
                "outputs/train/exp082_smolvla_real44_h1_vis_attnres_lownoise_conv/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp082_smolvla_real44_h1_vis_attnres_lownoise_conv_minutes_15",
                "outputs/train/exp082_smolvla_real44_h1_vis_attnres_lownoise_conv/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp082_smolvla_real44_h1_vis_attnres_lownoise_conv_minutes_30",
                "outputs/train/exp082_smolvla_real44_h1_vis_attnres_lownoise_conv/checkpoints/minutes_30/pretrained_model",
            ),
            (
                "exp082_smolvla_real44_h1_vis_attnres_lownoise_conv_last",
                "outputs/train/exp082_smolvla_real44_h1_vis_attnres_lownoise_conv/checkpoints/last/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp083",
        "family": "smolvla",
        "desc": "SmolVLA MultiScale+Pose Conv",
        "sim_json": "outputs/eval/real2sim_convergence_2026_12_10/exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv_sim50.json",
        "ckpts": [
            (
                "exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv_samples_0640000",
                "outputs/train/exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv/checkpoints/samples_0640000/pretrained_model",
            ),
            (
                "exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv_minutes_15",
                "outputs/train/exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv/checkpoints/minutes_15/pretrained_model",
            ),
            (
                "exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv_minutes_30",
                "outputs/train/exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv/checkpoints/minutes_30/pretrained_model",
            ),
            (
                "exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv_last",
                "outputs/train/exp083_smolvla_real44_multiscale_pose_vis_attnres_lownoise_conv/checkpoints/last/pretrained_model",
            ),
        ],
    },
    {
        "run_id": "exp084",
        "family": "cosmos3",
        "desc": "Cosmos 3 Edge S1->S3 Conv",
        "sim_json": "outputs/eval/real2sim_convergence_2026_12_10/exp084_c3_edge_real44_stage1_to_3_videopred_conv_sim50.json",
        "ckpts": [
            (
                "exp084_c3_edge_real44_stage1_to_3_videopred_conv_samples_0050000",
                "outputs/train/exp084_c3_edge_real44_stage1_to_3_videopred_conv/samples_0050000",
            ),
            (
                "exp084_c3_edge_real44_stage1_to_3_videopred_conv_minutes_15",
                "outputs/train/exp084_c3_edge_real44_stage1_to_3_videopred_conv/minutes_15",
            ),
            (
                "exp084_c3_edge_real44_stage1_to_3_videopred_conv_minutes_30",
                "outputs/train/exp084_c3_edge_real44_stage1_to_3_videopred_conv/minutes_30",
            ),
            (
                "exp084_c3_edge_real44_stage1_to_3_videopred_conv_samples_0200000",
                "outputs/train/exp084_c3_edge_real44_stage1_to_3_videopred_conv/samples_0200000",
            ),
            (
                "exp084_c3_edge_real44_stage1_to_3_videopred_conv_best",
                "outputs/train/exp084_c3_edge_real44_stage1_to_3_videopred_conv",
            ),
        ],
    },
]


class ValBank:
    """Held-out validation bank supporting uniform and arbitrary logarithmic history offsets."""

    def __init__(
        self, dataset_root: Path, episodes: list[int], stride: int = 15, chunk_size: int = 30
    ) -> None:
        import av

        self.dataset_root = dataset_root
        ep_parquets = sorted((dataset_root / "meta" / "episodes").glob("**/*.parquet"))
        ep_rows: dict[int, dict[str, Any]] = {}
        for pq_p in ep_parquets:
            tbl = pq.read_table(pq_p)
            cols = tbl.to_pydict()
            for i in range(len(cols["episode_index"])):
                eidx = int(cols["episode_index"][i])
                ep_rows[eidx] = {k: cols[k][i] for k in cols}

        data_parquets = sorted((dataset_root / "data").glob("**/*.parquet"))
        by_ep: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for pq_p in data_parquets:
            tbl = pq.read_table(pq_p, columns=["episode_index", "observation.state", "action", "timestamp"])
            eids = tbl["episode_index"].to_numpy(zero_copy_only=False)
            sts = np.stack(tbl["observation.state"].to_pylist(), axis=0).astype(np.float32)
            acts = np.stack(tbl["action"].to_pylist(), axis=0).astype(np.float32)
            tss = tbl["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64)
            for ep in episodes:
                mask = eids == ep
                if np.any(mask):
                    if ep not in by_ep:
                        by_ep[ep] = (sts[mask], acts[mask], tss[mask])
                    else:
                        s0, a0, t0 = by_ep[ep]
                        by_ep[ep] = (
                            np.concatenate([s0, sts[mask]], axis=0),
                            np.concatenate([a0, acts[mask]], axis=0),
                            np.concatenate([t0, tss[mask]], axis=0),
                        )

        self._ep_states: dict[int, np.ndarray] = {}
        self._ep_ts: dict[int, np.ndarray] = {}
        self._ep_vid: dict[int, str] = {}
        self._decoded: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}

        anchors: list[tuple[int, int]] = []
        states_l: list[np.ndarray] = []
        gt_l: list[np.ndarray] = []

        for ep in episodes:
            if ep not in by_ep or ep not in ep_rows:
                continue
            st_ep, act_ep, ts_ep = by_ep[ep]
            self._ep_states[ep] = st_ep
            er = ep_rows[ep]
            # Locate video path
            c_idx = int(er.get("videos/observation.images.front/chunk_index", 0))
            f_idx = int(er.get("videos/observation.images.front/file_index", 0))
            t_from = float(er.get("videos/observation.images.front/from_timestamp", 0.0))
            vp = str(
                dataset_root
                / "videos"
                / "observation.images.front"
                / f"chunk-{c_idx:03d}"
                / f"file-{f_idx:03d}.mp4"
            )
            self._ep_vid[ep] = vp
            self._ep_ts[ep] = t_from + ts_ep

            if vp not in self._decoded:
                container = av.open(vp)
                stream = container.streams.video[0]
                frames: list[np.ndarray] = []
                ftss: list[float] = []
                for frame in container.decode(stream):
                    frames.append(frame.to_ndarray(format="rgb24"))
                    ftss.append(
                        float(frame.time) if frame.time is not None else float(len(frames) - 1) / 30.0
                    )
                container.close()
                self._decoded[vp] = (frames, np.asarray(ftss, dtype=np.float64))

            ep_len = len(st_ep)
            for t in range(0, max(0, ep_len - chunk_size), stride):
                anchors.append((ep, t))
                states_l.append(st_ep[t])
                gt_l.append(act_ep[t : t + chunk_size, :6])

        self.anchors = anchors
        self.states = torch.from_numpy(np.stack(states_l, axis=0))  # [N, 48]
        self.gt_chunks = torch.from_numpy(np.stack(gt_l, axis=0))  # [N, 30, 6]
        self._cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        print(
            f"[val-bank] Loaded {len(self.anchors)} held-out anchors across {len(episodes)} episodes.",
            flush=True,
        )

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

    def get_inputs(
        self, history_size: int, history_stride: int, history_offsets: list[int] | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if history_offsets is not None and len(history_offsets) > 0:
            offs = tuple(int(o) for o in history_offsets)
        elif history_size > 1:
            offs = tuple(-(history_size - 1 - k) * history_stride for k in range(history_size))
        else:
            offs = (0,)

        if offs not in self._cache:
            imgs_l: list[np.ndarray] = []
            hsts_l: list[np.ndarray] = []
            for ep, t in self.anchors:
                vp = self._ep_vid[ep]
                ts_ep = self._ep_ts[ep]
                st_ep = self._ep_states[ep]
                idxs = [max(0, t + o) for o in offs]
                if len(offs) == 1:
                    imgs_l.append(self._get_frame(vp, float(ts_ep[idxs[0]])))
                else:
                    imgs_l.append(np.stack([self._get_frame(vp, float(ts_ep[i])) for i in idxs], axis=0))
                hsts_l.append(np.stack([st_ep[i, :6] for i in idxs], axis=0))
            imgs_t = torch.from_numpy(np.stack(imgs_l, axis=0))
            if len(offs) == 1:
                imgs_t = imgs_t.permute(0, 3, 1, 2).float() / 255.0
            else:
                imgs_t = imgs_t.permute(0, 1, 4, 2, 3).float() / 255.0
            hsts_t = torch.from_numpy(np.stack(hsts_l, axis=0)).float()  # [N, T, 6]
            self._cache[offs] = (imgs_t, hsts_t)
        return self._cache[offs]


def per_sample_metrics(preds_nmk: torch.Tensor, gt_nha: torch.Tensor) -> dict[str, Any]:
    """Compute per-observation, per-sample [N, M] loss matrices + 1-sample scalar baselines.

    preds_nmk: [N, M, 30, 6] physical degrees
    gt_nha:    [N, 30, 6] physical degrees
    """
    gt = gt_nha[:, None, :, :]  # [N, 1, 30, 6]

    # 1. Action-chunk MSE (Full-30 & First-10 exec horizon) -> [N, M]
    mse30 = ((preds_nmk - gt) ** 2).mean(dim=(-2, -1)).clamp_min(1e-6)
    mse10 = ((preds_nmk[:, :, :10, :] - gt[:, :, :10, :]) ** 2).mean(dim=(-2, -1)).clamp_min(1e-6)

    # 2. Step-wise (1 - DirCos) per observation & sample [N_active, M]
    vp = preds_nmk[:, :, 1:, :5] - preds_nmk[:, :, :-1, :5]  # [N, M, 29, 5]
    vg = gt_nha[:, 1:, :5] - gt_nha[:, :-1, :5]  # [N, 29, 5]
    vg_norm = vg.norm(dim=-1)  # [N, 29]
    active_step = vg_norm > 1.0  # [N, 29]
    cos_step = F.cosine_similarity(vp, vg[:, None, :, :], dim=-1, eps=1e-6)  # [N, M, 29]
    # Per-observation mean over active steps (only obs with >= 1 active step)
    obs_has_active = active_step.any(dim=-1)  # [N]
    w_step = active_step.float()[:, None, :]  # [N, 1, 29]
    dircos_step_nm = (cos_step * w_step).sum(dim=-1) / w_step.sum(dim=-1).clamp_min(1.0)  # [N, M]
    one_minus_dc_step = (1.0 - dircos_step_nm[obs_has_active]).clamp(0.01, 2.0)

    # 3. 10-step displacement (1 - DirCos) [N_active10, M]
    dp10 = preds_nmk[:, :, 9, :5] - preds_nmk[:, :, 0, :5]  # [N, M, 5]
    dg10 = gt_nha[:, 9, :5] - gt_nha[:, 0, :5]  # [N, 5]
    active10 = dg10.norm(dim=-1) > 2.0  # [N]
    cos10 = F.cosine_similarity(dp10[active10], dg10[active10, None, :], dim=-1, eps=1e-6)  # [N_act10, M]
    one_minus_dc10 = (1.0 - cos10).clamp(0.01, 2.0)

    def quantile_profile(mat_nm: torch.Tensor) -> dict[str, float]:
        qs = torch.tensor(QUANTILES, dtype=torch.float32)
        q_vals = torch.quantile(mat_nm.float(), qs, dim=1).mean(dim=1)  # Eq. 4.2: [len(U)]
        return {f"{u:.2f}": float(v) for u, v in zip(QUANTILES, q_vals.tolist(), strict=True)}

    return {
        # 1-sample (k=0) scalar baselines
        "mean_l2_rmse30": float(torch.sqrt(mse30[:, 0].mean())),
        "mean_mse30": float(mse30[:, 0].mean()),
        "mean_mse10": float(mse10[:, 0].mean()),
        "best_of_m_mse30": float(mse30.min(dim=1).values.mean()),
        "dircos_step_1": float(cos_step[:, 0, :][active_step].mean()),
        "dircos_step_meanM": float(dircos_step_nm[obs_has_active].mean()),
        "dircos_10_1": float(cos10[:, 0].mean()),
        "dircos_10_meanM": float(cos10.mean()),
        # Sun et al. Eq. 4.2 quantile profiles
        "q_mse30": quantile_profile(mse30),
        "q_mse10": quantile_profile(mse10),
        "q_1m_dc_step": quantile_profile(one_minus_dc_step),
        "q_1m_dc10": quantile_profile(one_minus_dc10),
    }


def sun_quantile_minimax_scores(ckpts_metrics: list[dict[str, Any]], q_key: str) -> list[dict[str, float]]:
    """Exact implementation of Sun et al. (arXiv:2611.01565) Eqs. 4.3-4.5."""
    log_q = np.array(
        [[np.log(max(1e-12, c[q_key][f"{u:.2f}"])) for u in QUANTILES] for c in ckpts_metrics],
        dtype=np.float64,
    )  # [T_ckpts, len(U)]
    q_min = log_q.min(axis=0, keepdims=True)
    q_max = log_q.max(axis=0, keepdims=True)
    denom = np.where((q_max - q_min) > 1e-12, q_max - q_min, 1.0)
    r = (log_q - q_min) / denom  # Eq. 4.3: [T_ckpts, len(U)]

    cov_mask = np.array([u < 0.5 for u in QUANTILES])
    rel_mask = np.array([u >= 0.5 for u in QUANTILES])
    out = []
    for i in range(len(ckpts_metrics)):
        r_cov = float(r[i, cov_mask].mean())
        r_rel = float(r[i, rel_mask].mean())
        out.append({"r_cov": r_cov, "r_rel": r_rel, "minimax": max(r_cov, r_rel)})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=str, default="outputs/datasets/so101_stack_cubes_real2sim")
    p.add_argument("--m-samples", type=int, default=32)
    p.add_argument("--stride", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-json", type=str, default="outputs/eval/quantile_minimax_2026_12_11/results.json")
    args = p.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    val_bank = ValBank(Path(args.dataset_root), list(range(44, 52)), stride=args.stride)
    task = "Stack the cubes on top of each other"

    all_results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for spec in RUN_SPECS:
        with open(spec["sim_json"], encoding="utf-8") as fh:
            sim_data = json.load(fh)
        sim_map = {r["label"]: r for r in sim_data}

        run_ckpts: list[dict[str, Any]] = []
        print(f"\n=== {spec['run_id']} ({spec['desc']}) ===", flush=True)
        for lbl, cpath in spec["ckpts"]:
            if lbl not in sim_map or not Path(cpath).exists():
                print(f"  SKIP {lbl}: exists={Path(cpath).exists()}, in_sim={lbl in sim_map}", flush=True)
                continue
            t0 = time.perf_counter()
            wrapper = UniversalPolicyWrapper(cpath, device="cuda")
            imgs, hsts = val_bank.get_inputs(
                wrapper.history_size, wrapper.history_stride, wrapper.history_offsets
            )
            preds_nm = wrapper.predict_chunk_batch(
                imgs,
                val_bank.states,
                task,
                k_samples=args.m_samples,
                seed=42,
                batch_size=args.batch_size,
                history_states_in=hsts,
            )
            m = per_sample_metrics(preds_nm, val_bank.gt_chunks)
            sr = sim_map[lbl]
            rec = {
                "label": lbl,
                "short": lbl.split("_")[-1] if not lbl.endswith("000") else "_".join(lbl.split("_")[-2:]),
                "ckpt_path": cpath,
                "grasp_pct": round(float(sr["grasp_rate"]) * 100.0, 1),
                "lift_pct": round(float(sr["lift_rate"]) * 100.0, 1),
                "stack_pct": round(float(sr.get("stack_success_rate", sr.get("stack_rate", 0.0))) * 100.0, 1),
                "mean_rew": round(float(sr.get("mean_max_dense_reward", sr.get("mean_reward", 0.0))), 4),
                "metrics": m,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            run_ckpts.append(rec)
            print(
                f"  {rec['short']:<16} Lift={rec['lift_pct']:5.1f}% Grasp={rec['grasp_pct']:5.1f}% Rew={rec['mean_rew']:.3f} | "
                f"RMSE30={m['mean_l2_rmse30']:.2f} DC_step={m['dircos_step_1']:.3f} DC10={m['dircos_10_1']:.3f} ({rec['elapsed_s']}s)",
                flush=True,
            )
            del wrapper, preds_nm
            gc.collect()
            torch.cuda.empty_cache()

        # Compute Sun et al. Eqs. 4.3-4.5 intra-run quantile minimax across this run's checkpoints
        if len(run_ckpts) >= 2:
            for qk, out_k in [
                ("q_mse30", "sun_mse30"),
                ("q_mse10", "sun_mse10"),
                ("q_1m_dc_step", "sun_dc_step"),
                ("q_1m_dc10", "sun_dc10"),
            ]:
                scores = sun_quantile_minimax_scores([c["metrics"] for c in run_ckpts], qk)
                for c, sc in zip(run_ckpts, scores, strict=True):
                    c[out_k] = sc

        all_results.append(
            {"run_id": spec["run_id"], "family": spec["family"], "desc": spec["desc"], "ckpts": run_ckpts}
        )
        # Save incrementally
        out_path.write_text(json.dumps(all_results, indent=2))

    # Print clean summary table of Top-1 Regret across all 10 runs
    selectors = [
        ("Mean L2 (MSE30)", lambda c: c["metrics"]["mean_mse30"], False),
        ("Best-of-M MSE30", lambda c: c["metrics"]["best_of_m_mse30"], False),
        ("Sun et al. MSE30 Minimax", lambda c: c["sun_mse30"]["minimax"], False),
        ("Sun et al. MSE10 Minimax", lambda c: c["sun_mse10"]["minimax"], False),
        ("DirCos (step, 1-smp)", lambda c: c["metrics"]["dircos_step_1"], True),
        ("DirCos (10-step, 1-smp)", lambda c: c["metrics"]["dircos_10_1"], True),
        ("Hybrid DirCos-step Minimax", lambda c: c["sun_dc_step"]["minimax"], False),
        ("Hybrid DirCos-10 Minimax", lambda c: c["sun_dc10"]["minimax"], False),
    ]

    print(
        f"\n=== HEAD-TO-HEAD INTRA-RUN CHECKPOINT SELECTION ({len(all_results)} runs, M={args.m_samples}, {time.perf_counter() - t_all:.1f}s) ===",
        flush=True,
    )
    for fam_filter, fam_name in [
        (None, "ALL 10 RUNS"),
        ("smolvla", "SmolVLA (7 runs)"),
        ("cosmos3", "Cosmos 3 (3 runs)"),
    ]:
        sub = [r for r in all_results if fam_filter is None or r["family"] == fam_filter]
        print(f"\n--- {fam_name} ---")
        print(
            f"{'Selector':<28} | {'Lift Regret':>11} | {'Grasp Regret':>12} | {'Rew Regret':>10} | {'Exact Best Lift':>15}"
        )
        print("-" * 88)
        for s_name, fn, hi in selectors:
            l_regs, g_regs, r_regs, hits = [], [], [], 0
            for run in sub:
                ck = run["ckpts"]
                if len(ck) < 2:
                    continue
                vals = [fn(c) for c in ck]
                idx = int(np.argmax(vals) if hi else np.argmin(vals))
                best_l = max(c["lift_pct"] for c in ck)
                best_g = max(c["grasp_pct"] for c in ck)
                best_r = max(c["mean_rew"] for c in ck)
                l_regs.append(best_l - ck[idx]["lift_pct"])
                g_regs.append(best_g - ck[idx]["grasp_pct"])
                r_regs.append(best_r - ck[idx]["mean_rew"])
                if ck[idx]["lift_pct"] >= best_l - 1e-6:
                    hits += 1
            print(
                f"{s_name:<28} | {np.mean(l_regs):9.2f} pp | {np.mean(g_regs):10.2f} pp | {np.mean(r_regs):10.4f} | {hits:>7}/{len(l_regs)}"
            )

    print("\n--- Per-Run Picks (Lift % / Grasp %) ---")
    for run in all_results:
        ck = run["ckpts"]
        best_l = max(c["lift_pct"] for c in ck)
        best_g = max(c["grasp_pct"] for c in ck)
        picks = []
        for tag, fn, hi in [
            ("L2", lambda c: c["metrics"]["mean_mse30"], False),
            ("SunMSE", lambda c: c["sun_mse30"]["minimax"], False),
            ("DC_s", lambda c: c["metrics"]["dircos_step_1"], True),
            ("HybDC", lambda c: c["sun_dc_step"]["minimax"], False),
        ]:
            idx = int(np.argmax([fn(c) for c in ck]) if hi else np.argmin([fn(c) for c in ck]))
            picks.append(f"{tag}={ck[idx]['short']}({ck[idx]['lift_pct']:.0f}/{ck[idx]['grasp_pct']:.0f}%)")
        print(f"  {run['run_id']} (oracle {best_l:.0f}/{best_g:.0f}%): " + " | ".join(picks))


if __name__ == "__main__":
    main()
