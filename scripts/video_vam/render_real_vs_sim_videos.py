#!/usr/bin/env python3
"""Render side-by-side Real vs. Sim rollout comparison MP4 videos for SO-101.

Produces crisp H.264/mp4v side-by-side videos showing:
  [ REAL wrist_cam (640x480) ] | [ SIM wrist_cam (640x480) ] | [ SIM overview_cam (480x480) ]
for exact matched timestamps of replayed episodes from:
  - ``Orellius/so101_stack_cubes_full_telemetry`` (``stack_cubes``)
  - ``Orellius/so101_sort_cubes_no_top`` (``cube_box``)
and optionally a ``domain_rand`` showcase video with randomized cube colors & backgrounds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from real_to_sim_replay import (
    _build_env,
    _build_replay_commands,
    compute_fk_jaw_pose,
    detect_grasp_release_window,
    load_real_episodes_from_parquet,
    replay_single_episode,
)


def _render_side_by_side_episode(
    *,
    repo_id: str,
    revision: str,
    env_name: str,
    realism: str,
    episodes: list[dict[str, Any]],
    ep_idx: int,
    out_mp4: Path,
    fps: int = 30,
) -> dict[str, Any]:
    """Render one matched Real | Sim Wrist | Sim Overview comparison MP4."""
    offset = sum(len(episodes[i]["actions"]) for i in range(ep_idx))
    ep = episodes[ep_idx]
    n_frames = len(ep["actions"])

    # Step 1: find best FK placement using physics-only replay
    phys_env = _build_env(
        env_name,
        obs_type="agent_pos",
        width=640,
        height=480,
        realism=realism,
        record_all_telemetry=False,
        max_steps=n_frames + 32,
    )
    res, _ = replay_single_episode(phys_env, None, env_name, ep, align_search=True, seed=0)

    # Reconstruct the chosen best options from EpisodeReplayResult
    states, actions = ep["states"], ep["actions"]
    t_grasp, t_release, _ = detect_grasp_release_window(states, actions)
    _, pick_yaw = compute_fk_jaw_pose(phys_env, states[t_grasp])
    phys_env.close()

    if env_name == "stack_cubes":
        from lerobot.envs.so101_stack_cubes import CUBE_REST_Z

        opts: dict[str, Any] = {
            "start_pose_deg": states[0, :6],
            "cube_top_pos": [res.pick_xy[0], res.pick_xy[1], CUBE_REST_Z],
            "cube_top_yaw": pick_yaw,
            "cube_base_pos": [res.place_xy[0], res.place_xy[1], CUBE_REST_Z],
            "cube_base_yaw": 0.0,
        }
    else:
        from lerobot.envs.so101_cube_box import CUBE_REST_Z as BOX_CUBE_REST_Z

        opts = {
            "start_pose_deg": states[0, :6],
            "cube_pos": [res.pick_xy[0], res.pick_xy[1], BOX_CUBE_REST_Z],
            "cube_yaw": pick_yaw,
            "box_xy": [res.place_xy[0], res.place_xy[1]],
        }

    # Step 2: render synchronized Real + Sim Wrist + Sim Overview
    sim_env = _build_env(
        env_name,
        obs_type="pixels_agent_pos",
        width=640,
        height=480,
        realism=realism,
        record_all_telemetry=False,
        max_steps=n_frames + 32,
    )
    cmds = _build_replay_commands(states, actions, sim_env.realism.gravity_droop_deg)

    vp = hf_hub_download(
        repo_id,
        "videos/observation.images.front/chunk-000/file-000.mp4",
        repo_type="dataset",
        revision=revision,
    )
    cap = cv2.VideoCapture(vp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, offset)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # 480x360 x 3 panels = 1440x360
    pw, ph = 480, 360
    writer = cv2.VideoWriter(
        str(out_mp4),
        cv2.VideoWriter_fourcc(*"avc1"),
        float(fps),
        (pw * 3, ph),
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(out_mp4),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (pw * 3, ph),
        )

    try:
        obs, info = sim_env.reset(seed=ep_idx, options=opts)
        for t in range(n_frames):
            ok_vid, real_bgr = cap.read()
            if not ok_vid:
                real_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            sim_wrist_bgr = cv2.cvtColor(obs["pixels"]["front"], cv2.COLOR_RGB2BGR)
            sim_ov_rgb = sim_env.render_camera("overview_cam", width=640, height=480, apply_brightness=False)
            sim_ov_bgr = cv2.cvtColor(sim_ov_rgb, cv2.COLOR_RGB2BGR)

            p1 = cv2.resize(real_bgr, (pw, ph))
            p2 = cv2.resize(sim_wrist_bgr, (pw, ph))
            p3 = cv2.resize(sim_ov_bgr, (pw, ph))

            status = (
                "SUCCESS" if info.get("is_success") else ("LIFTED" if info.get("is_lifted") else "ACTIVE")
            )
            cv2.putText(
                p1,
                f"REAL {env_name} ep{ep_idx:02d} f={t:03d}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                p2,
                f"SIM ({realism}) wrist_cam | {status}",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 220, 255),
                2,
            )
            cv2.putText(
                p3,
                "SIM overview_cam (3rd-person)",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 220, 120),
                2,
            )

            writer.write(np.concatenate([p1, p2, p3], axis=1))
            obs, _r, _term, _trunc, info = sim_env.step(cmds[t])
    finally:
        cap.release()
        writer.release()
        sim_env.close()

    return {
        "video": str(out_mp4),
        "env": env_name,
        "realism": realism,
        "episode_index": ep_idx,
        "frames": n_frames,
        "is_success": res.is_success,
        "max_cube_z": res.max_cube_z,
        "final_xy_err_m": res.final_xy_err_m,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render side-by-side Real vs. Sim comparison MP4 videos.")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/sim_comparisons"))
    p.add_argument("--stack-episodes", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--box-episodes", type=int, nargs="+", default=[0, 1, 3])
    p.add_argument("--include-domain-rand", action="store_true", default=True)
    args = p.parse_args(argv)

    stack_repo = "Orellius/so101_stack_cubes_full_telemetry"
    stack_rev = "d7fc3c81f124886f9a1ec4840891660d60691424"
    box_repo = "Orellius/so101_sort_cubes_no_top"
    box_rev = "a7c156de0e84a81e19457e6d783e4316e9f901e1"

    stack_eps = load_real_episodes_from_parquet(
        stack_repo, revision=stack_rev, max_episodes=max(args.stack_episodes) + 1
    )
    box_eps = load_real_episodes_from_parquet(
        box_repo, revision=box_rev, max_episodes=max(args.box_episodes) + 1
    )

    for ep_i in args.stack_episodes:
        meta = _render_side_by_side_episode(
            repo_id=stack_repo,
            revision=stack_rev,
            env_name="stack_cubes",
            realism="training_nominal",
            episodes=stack_eps,
            ep_idx=ep_i,
            out_mp4=args.out_dir / f"stack_cubes_real_vs_sim_ep{ep_i:02d}.mp4",
        )
        print("Rendered:", meta)

    if args.include_domain_rand:
        meta = _render_side_by_side_episode(
            repo_id=stack_repo,
            revision=stack_rev,
            env_name="stack_cubes",
            realism="domain_rand",
            episodes=stack_eps,
            ep_idx=args.stack_episodes[1] if len(args.stack_episodes) > 1 else args.stack_episodes[0],
            out_mp4=args.out_dir / "stack_cubes_real_vs_sim_domain_rand.mp4",
        )
        print("Rendered:", meta)

    for ep_i in args.box_episodes:
        meta = _render_side_by_side_episode(
            repo_id=box_repo,
            revision=box_rev,
            env_name="cube_box",
            realism="training_nominal",
            episodes=box_eps,
            ep_idx=ep_i,
            out_mp4=args.out_dir / f"cube_box_real_vs_sim_ep{ep_i:02d}.mp4",
        )
        print("Rendered:", meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
