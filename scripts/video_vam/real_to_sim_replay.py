#!/usr/bin/env python3
"""Real-to-Sim Trajectory Replay Pipeline for SO-101 MuJoCo Sim Bench.

Pulls real human demonstrations from any recorded SO-101 LeRobot dataset (local or HF Hub,
downloading only the lightweight parquet files — no video download required), estimates exact
cube/box placement on the table via MuJoCo forward kinematics at detected grasp/release frames,
replays the *exact* human joint-angle actions through MuJoCo physics, verifies physical task
completion, and exports a clean LeRobot dataset with rendered wrist-camera frames and full
48-D simulated STS3215 telemetry.

Why this beats synthetic scripted generators:
  - Preserves authentic human kinematics, natural velocity curves, pauses/idle lead-ins,
    multimodal approaches, and realistic failure-prone timing from ``shabby``.
  - Lets us train and benchmark Cosmos 3, SmolVLA, and EXPO-FT in a 20-minute sim loop that
    faithfully reproduces real-world validation-loss vs closed-loop mismatches.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pyarrow.parquet as pq

from lerobot.envs.so101_base import (
    SO101_JOINT_NAMES,
    SO101_TELEMETRY_FEATURE_NAMES,
    SO101BaseMuJoCoEnv,
    lerobot_to_mujoco_qpos,
)
from lerobot.envs.so101_cube_box import (
    BOX_CENTER_XY,
    CUBE_REST_Z as BOX_CUBE_REST_Z,
    DEFAULT_TASK_INSTRUCTION,
    SO101CubeBoxEnv,
)
from lerobot.envs.so101_stack_cubes import (
    CUBE_REST_Z,
    DEFAULT_STACK_TASK_INSTRUCTION,
    SO101StackCubesEnv,
)


@dataclass
class EpisodeReplayResult:
    source_episode_index: int
    num_frames: int
    t_grasp: int
    t_release: int
    pick_xy: list[float]
    place_xy: list[float]
    align_offset_xy: list[float]
    was_lifted: bool
    is_success: bool
    max_cube_z: float
    final_xy_err_m: float
    detection_mode: str


def load_real_episodes_from_parquet(
    source_repo_or_dir: str,
    *,
    revision: str | None = None,
    max_episodes: int | None = None,
    episode_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Load real episode trajectories (actions, states, timestamps) from local dir or HF Hub parquets."""
    src_path = Path(source_repo_or_dir)
    parquet_paths: list[Path] = []
    if src_path.exists():
        if src_path.is_file() and src_path.suffix == ".parquet":
            parquet_paths = [src_path]
        else:
            parquet_paths = sorted((src_path / "data").rglob("*.parquet"))
            if not parquet_paths:
                parquet_paths = sorted(src_path.rglob("*.parquet"))
                parquet_paths = [p for p in parquet_paths if "meta" not in p.parts]
    else:
        from huggingface_hub import hf_hub_download, list_repo_files

        repo_files = list_repo_files(source_repo_or_dir, repo_type="dataset", revision=revision)
        data_files = sorted(f for f in repo_files if f.startswith("data/") and f.endswith(".parquet"))
        for rel in data_files:
            local = hf_hub_download(source_repo_or_dir, rel, repo_type="dataset", revision=revision)
            parquet_paths.append(Path(local))

    if not parquet_paths:
        raise FileNotFoundError(f"No data parquet files found for {source_repo_or_dir!r}")

    by_ep: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    target_set = set(episode_indices) if episode_indices is not None else None

    for p in parquet_paths:
        tbl = pq.read_table(p, columns=["episode_index", "action", "observation.state", "timestamp"])
        ep_col = tbl["episode_index"].to_numpy()
        act_col = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
        obs_col = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
        ts_col = tbl["timestamp"].to_numpy().astype(np.float64)
        for ep_id in np.unique(ep_col):
            ep_int = int(ep_id)
            if target_set is not None and ep_int not in target_set:
                continue
            mask = ep_col == ep_id
            by_ep.setdefault(ep_int, []).append((act_col[mask], obs_col[mask], ts_col[mask]))

    episodes: list[dict[str, Any]] = []
    for ep_int in sorted(by_ep.keys()):
        chunks = by_ep[ep_int]
        actions = np.concatenate([c[0] for c in chunks], axis=0)
        states = np.concatenate([c[1] for c in chunks], axis=0)
        timestamps = np.concatenate([c[2] for c in chunks], axis=0)
        episodes.append(
            {
                "episode_index": ep_int,
                "actions": actions,
                "states": states,
                "timestamps": timestamps,
            }
        )
        if max_episodes is not None and len(episodes) >= max_episodes:
            break
    return episodes


def detect_grasp_release_window(
    states: np.ndarray,
    actions: np.ndarray,
    *,
    pinch_threshold: float = 3.5,
    smooth_window: int = 11,
    min_hold_frames: int = 15,
) -> tuple[int, int, str]:
    """Detect ``(t_grasp, t_release, mode)`` from gripper pinch delta or close/open transitions."""
    n = len(actions)
    if n < 20:
        return 0, max(0, n - 1), "short_fallback"

    # Primary: physical pinch error (obs_gripper - action_gripper) stays positive while holding a cube.
    pinch = states[:, 5].astype(np.float64) - actions[:, 5].astype(np.float64)
    w = min(smooth_window, max(3, n // 4))
    kernel = np.ones(w, dtype=np.float64) / float(w)
    pinch_s = np.convolve(pinch, kernel, mode="same")

    holding = pinch_s > pinch_threshold
    # Find longest contiguous True run
    best_start, best_end = -1, -1
    cur_start = -1
    for i, flag in enumerate(holding):
        if flag and cur_start < 0:
            cur_start = i
        elif not flag and cur_start >= 0:
            if (i - 1 - cur_start) > (best_end - best_start):
                best_start, best_end = cur_start, i - 1
            cur_start = -1
    if cur_start >= 0 and (n - 1 - cur_start) > (best_end - best_start):
        best_start, best_end = cur_start, n - 1

    if best_start >= 0 and (best_end - best_start) >= min_hold_frames:
        return int(best_start), int(best_end), "pinch_delta"

    # Fallback: smoothed gripper close slope followed by open slope
    g = np.convolve(actions[:, 5].astype(np.float64), kernel, mode="same")
    win_step = min(15, max(3, n // 10))
    dg = g[win_step:] - g[:-win_step]
    t_grasp = int(np.argmin(dg)) + win_step // 2
    search_start = min(n - 1, t_grasp + min_hold_frames)
    if search_start < len(dg):
        t_release = search_start + int(np.argmax(dg[search_start:])) + win_step // 2
    else:
        t_release = n - 1
    t_release = min(n - 1, max(t_grasp + 1, t_release))
    return int(t_grasp), int(t_release), "gripper_slope"


def compute_fk_jaw_pose(env: SO101BaseMuJoCoEnv, q_deg: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(jaw_midpoint_xyz, jaw_yaw_rad)`` via MuJoCo forward kinematics."""
    env.data.qpos[:6] = lerobot_to_mujoco_qpos(q_deg[:6], env.model.jnt_range)
    mujoco.mj_forward(env.model, env.data)
    p1 = env.data.geom_xpos[env._fixed_pad_id]
    p2 = env.data.geom_xpos[env._moving_pad_id]
    mid = (0.5 * (p1 + p2)).copy()
    axis = p2 - p1
    yaw = float(math.atan2(axis[1], axis[0])) if float(np.linalg.norm(axis[:2])) > 1e-6 else 0.0
    return mid, yaw


def _build_env(
    env_name: str,
    *,
    obs_type: str,
    width: int,
    height: int,
    realism: str,
    record_all_telemetry: bool,
    max_steps: int,
) -> SO101BaseMuJoCoEnv:
    if env_name == "stack_cubes":
        return SO101StackCubesEnv(
            obs_type=obs_type,
            observation_width=width,
            observation_height=height,
            max_episode_steps=max_steps,
            randomize=False,
            reward_mode="sparse",
            realism=realism,
            record_all_telemetry=record_all_telemetry,
            settle_steps_required=2,
        )
    if env_name == "cube_box":
        return SO101CubeBoxEnv(
            obs_type=obs_type,
            observation_width=width,
            observation_height=height,
            max_episode_steps=max_steps,
            randomize=False,
            reward_mode="sparse",
            realism=realism,
            record_all_telemetry=record_all_telemetry,
        )
    raise ValueError(f"Unsupported env_name={env_name!r}; expected 'stack_cubes' or 'cube_box'.")


def _build_replay_commands(
    states: np.ndarray,
    actions: np.ndarray,
    gravity_droop_deg: tuple[float, ...],
) -> np.ndarray:
    """Build physics-faithful replay commands: achieved physical arm path + real gripper pinch.

    On physical ``shabby``, gravity droop causes ``state[:5]`` to sag ~2-3 deg below ``action[:5]``
    while the gripper ``action[5]`` commands the pinch force against the cube. Compensating by the
    sim's configured ``gravity_droop_deg`` lets the simulated arm track the exact physical trajectory
    ``states[:, :5]`` while preserving the real leader's gripper open/close commands.
    """
    droop = np.asarray(gravity_droop_deg[:6], dtype=np.float32)
    cmds = np.empty((len(actions), 6), dtype=np.float32)
    cmds[:, :5] = states[:, :5].astype(np.float32) - droop[:5]
    cmds[:, 5] = actions[:, 5].astype(np.float32)
    return cmds


def _run_physics_replay(
    env: SO101BaseMuJoCoEnv,
    env_name: str,
    actions: np.ndarray,
    options: dict[str, Any],
    *,
    t_release: int,
    seed: int,
    render_frames: bool = False,
    frame_callback: Any | None = None,
) -> tuple[bool, bool, float, float, np.ndarray | None, list[dict[str, Any]]]:
    """Replay ``actions`` open-loop in MuJoCo; return outcome metrics & optional recorded frames."""
    obs, _ = env.reset(seed=seed, options=options)
    was_lifted = False
    is_success = False
    end_stacked = False
    max_cube_z = 0.0
    final_xy_err = 9.9
    cube_pos_at_release: np.ndarray | None = None
    recorded: list[dict[str, Any]] = []

    for t in range(len(actions)):
        cmd = actions[t, :6].astype(np.float32)
        if render_frames:
            fr = {
                "state": np.asarray(obs["agent_pos"], dtype=np.float32).copy(),
                "action": cmd.copy(),
                "image": obs["pixels"]["front"].copy(),
            }
            if frame_callback is not None:
                frame_callback(fr)
            else:
                recorded.append(fr)
        obs, _r, _term, _trunc, info = env.step(cmd)
        if env_name == "stack_cubes":
            cpos = info["cube_top_pos"]
            final_xy_err = float(info["xy_align_m"])
            end_stacked = bool(info.get("is_stacked_now", False))
        else:
            cpos = info["cube_pos"]
            final_xy_err = float(np.linalg.norm(cpos[:2] - env._box_center_xy))  # type: ignore[attr-defined]
            end_stacked = bool(info.get("is_success", False))
        max_cube_z = max(max_cube_z, float(cpos[2]))
        if info.get("is_lifted", False):
            was_lifted = True
        if info.get("is_success", False):
            is_success = True
        if t == t_release:
            cube_pos_at_release = cpos.copy()

    # Let the cube settle for 10 idle frames at the final action if not yet settled
    if len(actions) > 0:
        last_cmd = actions[-1, :6].astype(np.float32)
        for _ in range(10):
            _, _, _, _, info = env.step(last_cmd)
            if env_name == "stack_cubes":
                final_xy_err = float(info["xy_align_m"])
                end_stacked = bool(info.get("is_stacked_now", False))
            else:
                final_xy_err = float(np.linalg.norm(info["cube_pos"][:2] - env._box_center_xy))  # type: ignore[attr-defined]
                end_stacked = bool(info.get("is_success", False))
            if info.get("is_success", False):
                is_success = True

    # For stack_cubes, require that the top cube remains stably stacked at the end of the episode
    # rather than falling off right after release.
    if env_name == "stack_cubes":
        is_success = bool(is_success and end_stacked)

    return is_success, was_lifted, max_cube_z, final_xy_err, cube_pos_at_release, recorded


def replay_single_episode(
    physics_env: SO101BaseMuJoCoEnv,
    render_env: SO101BaseMuJoCoEnv | None,
    env_name: str,
    episode: dict[str, Any],
    *,
    align_search: bool = True,
    seed: int = 0,
    render_only_if_success: bool = False,
    frame_callback: Any | None = None,
) -> tuple[EpisodeReplayResult, list[dict[str, Any]]]:
    """Infer object poses via FK, optionally micro-align pickup XY, and replay in MuJoCo."""
    actions = episode["actions"]
    states = episode["states"]
    ep_id = int(episode["episode_index"])
    t_grasp, t_release, mode = detect_grasp_release_window(states, actions)
    replay_cmds = _build_replay_commands(states, actions, physics_env.realism.gravity_droop_deg)

    # Estimate pick & place positions via FK on real observed joint positions
    pick_pts = [
        compute_fk_jaw_pose(physics_env, states[t]) for t in range(t_grasp, min(len(states), t_grasp + 5))
    ]
    pick_mid = np.mean([p[0] for p in pick_pts], axis=0)
    pick_yaw = float(pick_pts[0][1])

    rel_start = max(t_grasp, t_release - 3)
    place_pts = [
        compute_fk_jaw_pose(physics_env, states[t]) for t in range(rel_start, min(len(states), t_release + 2))
    ]
    place_mid = np.mean([p[0] for p in place_pts], axis=0)

    # Ensure base cube does not overlap top cube at spawn
    if env_name == "stack_cubes" and float(np.linalg.norm(place_mid[:2] - pick_mid[:2])) < 0.055:
        direction = place_mid[:2] - pick_mid[:2]
        norm = float(np.linalg.norm(direction))
        direction = direction / norm if norm > 1e-4 else np.array([0.0, 1.0])
        place_mid[:2] = pick_mid[:2] + direction * 0.065

    def make_options(dx: float, dy: float, base_xy_override: np.ndarray | None = None) -> dict[str, Any]:
        px, py = float(pick_mid[0] + dx), float(pick_mid[1] + dy)
        bxy = place_mid[:2] if base_xy_override is None else base_xy_override
        if env_name == "stack_cubes":
            return {
                "start_pose_deg": states[0, :6],
                "cube_top_pos": [px, py, CUBE_REST_Z],
                "cube_top_yaw": pick_yaw,
                "cube_base_pos": [float(bxy[0]), float(bxy[1]), CUBE_REST_Z],
                "cube_base_yaw": 0.0,
            }
        # For cube_box: keep the cardboard box inside the real drop-off region (y < -0.16)
        # so failed/re-grasp episodes cannot falsely succeed by teleporting the box onto the desk.
        box_xy = (
            [float(bxy[0]), float(bxy[1])]
            if float(bxy[1]) < -0.16
            else [float(BOX_CENTER_XY[0]), float(BOX_CENTER_XY[1])]
        )
        return {
            "start_pose_deg": states[0, :6],
            "cube_pos": [px, py, BOX_CUBE_REST_Z],
            "cube_yaw": pick_yaw,
            "box_xy": box_xy,
        }

    # Candidate small XY alignment offsets to absorb real-vs-CAD ~5-15mm FK bias
    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    if align_search:
        for r_off in (0.008, 0.016):
            for dx, dy in (
                (r_off, 0.0),
                (-r_off, 0.0),
                (0.0, r_off),
                (0.0, -r_off),
                (r_off, r_off),
                (-r_off, -r_off),
            ):
                offsets.append((dx, dy))

    best_score = -1e9
    best_tuple: tuple[bool, bool, float, float, tuple[float, float], dict[str, Any]] | None = None

    for dx, dy in offsets:
        opts = make_options(dx, dy)
        ok, lifted, max_z, xy_err, rel_cpos, _ = _run_physics_replay(
            physics_env,
            env_name,
            replay_cmds,
            opts,
            t_release=t_release,
            seed=seed + ep_id,
            render_frames=False,
        )
        # If lifted but missed the base cube / box center by a couple cm due to slight slip/rotation,
        # refine placement XY once to sit directly under where the carried cube was actually released
        # (for cube_box, strictly constrained inside the real box region y < -0.16).
        can_refine_stack = (
            env_name == "stack_cubes"
            and rel_cpos is not None
            and float(np.linalg.norm(rel_cpos[:2] - np.array([pick_mid[0] + dx, pick_mid[1] + dy]))) >= 0.055
        )
        can_refine_box = env_name == "cube_box" and rel_cpos is not None and float(rel_cpos[1]) < -0.16
        if not ok and lifted and (can_refine_stack or can_refine_box):
            refined_opts = make_options(dx, dy, base_xy_override=rel_cpos[:2])
            ok2, lifted2, max_z2, xy_err2, _, _ = _run_physics_replay(
                physics_env,
                env_name,
                replay_cmds,
                refined_opts,
                t_release=t_release,
                seed=seed + ep_id,
                render_frames=False,
            )
            if ok2 or (xy_err2 < xy_err):
                ok, lifted, max_z, xy_err, opts = ok2, lifted2, max_z2, xy_err2, refined_opts

        score = (100.0 if ok else 0.0) + (20.0 if lifted else 0.0) + 10.0 * max_z - 5.0 * xy_err
        if score > best_score:
            best_score = score
            best_tuple = (ok, lifted, max_z, xy_err, (dx, dy), opts)
        if ok:
            break

    assert best_tuple is not None
    ok, lifted, max_z, xy_err, (best_dx, best_dy), best_opts = best_tuple

    frames: list[dict[str, Any]] = []
    if render_env is not None and (ok or not render_only_if_success):
        render_cmds = _build_replay_commands(states, actions, render_env.realism.gravity_droop_deg)
        ok, lifted, max_z, xy_err, _, frames = _run_physics_replay(
            render_env,
            env_name,
            render_cmds,
            best_opts,
            t_release=t_release,
            seed=seed + ep_id,
            render_frames=True,
            frame_callback=frame_callback,
        )

    final_pick_xy = (
        list(map(float, best_opts["cube_top_pos"][:2]))
        if env_name == "stack_cubes"
        else list(map(float, best_opts["cube_pos"][:2]))
    )
    final_place_xy = (
        list(map(float, best_opts["cube_base_pos"][:2]))
        if env_name == "stack_cubes"
        else list(map(float, best_opts["box_xy"][:2]))
    )
    result = EpisodeReplayResult(
        source_episode_index=ep_id,
        num_frames=len(actions),
        t_grasp=t_grasp,
        t_release=t_release,
        pick_xy=[round(v, 4) for v in final_pick_xy],
        place_xy=[round(v, 4) for v in final_place_xy],
        align_offset_xy=[round(best_dx, 4), round(best_dy, 4)],
        was_lifted=lifted,
        is_success=ok,
        max_cube_z=round(max_z, 4),
        final_xy_err_m=round(xy_err, 4),
        detection_mode=mode,
    )
    return result, frames


def create_lerobot_dataset(
    output_dir: Path,
    repo_id: str,
    *,
    fps: int,
    width: int,
    height: int,
    record_all_telemetry: bool,
    use_videos: bool = True,
    vcodec: str = "auto",
) -> Any:
    """Create a fresh LeRobot v3 dataset on disk ready for fast hardware-encoded streaming."""
    from lerobot.configs import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    state_names = (
        list(SO101_TELEMETRY_FEATURE_NAMES)
        if record_all_telemetry
        else [f"{j}.pos" for j in SO101_JOINT_NAMES]
    )
    action_names = [f"{j}.pos" for j in SO101_JOINT_NAMES]
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_names),),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": action_names,
        },
        "observation.images.front": {
            "dtype": "video" if use_videos else "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
    }
    rgb_encoder = RGBEncoderConfig(vcodec=vcodec) if use_videos else None
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=output_dir,
        robot_type="so101_follower",
        features=features,
        use_videos=use_videos,
        rgb_encoder=rgb_encoder,
        streaming_encoding=use_videos,
        encoder_queue_maxsize=2048,
    )


def export_lerobot_dataset(
    output_dir: Path,
    repo_id: str,
    episodes_frames: list[list[dict[str, Any]]],
    *,
    fps: int,
    width: int,
    height: int,
    record_all_telemetry: bool,
    task_instruction: str,
    use_videos: bool = True,
) -> Path:
    """Write replayed episodes to a standard LeRobot v3 dataset on disk."""
    ds = create_lerobot_dataset(
        output_dir,
        repo_id,
        fps=fps,
        width=width,
        height=height,
        record_all_telemetry=record_all_telemetry,
        use_videos=use_videos,
    )
    for ep_frames in episodes_frames:
        for fr in ep_frames:
            ds.add_frame(
                {
                    "observation.state": fr["state"],
                    "action": fr["action"],
                    "observation.images.front": fr["image"],
                    "task": task_instruction,
                }
            )
        ds.save_episode()
    ds.finalize()
    return output_dir


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-to-Sim SO-101 trajectory replay into MuJoCo.")
    p.add_argument(
        "--source",
        type=str,
        default="Orellius/so101_stack_cubes_full_telemetry",
        help="HF dataset repo ID or local LeRobot dataset directory.",
    )
    p.add_argument(
        "--revision",
        type=str,
        default="d7fc3c81f124886f9a1ec4840891660d60691424",
        help="HF dataset revision SHA (ignored for local directories).",
    )
    p.add_argument("--env", choices=("stack_cubes", "cube_box"), default="stack_cubes")
    p.add_argument(
        "--realism",
        choices=("clean", "training_nominal", "realistic_bench", "domain_rand"),
        default="training_nominal",
    )
    p.add_argument("--record-all-telemetry", action="store_true", default=True)
    p.add_argument("--state-pos-only", action="store_true", help="Export 6-D pos state instead of 48-D.")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument(
        "--no-align-search", action="store_true", help="Disable +/-1.6cm XY micro-alignment search."
    )
    p.add_argument(
        "--keep-failed", action="store_true", help="Include failed physics replays in exported dataset."
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Physics-only verification without rendering/export."
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/datasets/so101_sim_replayed"))
    p.add_argument("--repo-id", type=str, default="local/so101_stack_cubes_real2sim")
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    record_all = not args.state_pos_only
    t0 = time.perf_counter()

    episodes = load_real_episodes_from_parquet(
        args.source, revision=args.revision, max_episodes=args.max_episodes
    )
    max_len = max(len(ep["actions"]) for ep in episodes) + 32

    physics_env = _build_env(
        args.env,
        obs_type="agent_pos",
        width=args.width,
        height=args.height,
        realism=args.realism,
        record_all_telemetry=record_all,
        max_steps=max_len,
    )
    render_env = (
        None
        if args.dry_run
        else _build_env(
            args.env,
            obs_type="pixels_agent_pos",
            width=args.width,
            height=args.height,
            realism=args.realism,
            record_all_telemetry=record_all,
            max_steps=max_len,
        )
    )

    results: list[EpisodeReplayResult] = []
    episodes_exported = 0
    task_str = DEFAULT_STACK_TASK_INSTRUCTION if args.env == "stack_cubes" else DEFAULT_TASK_INSTRUCTION
    ds = (
        None
        if args.dry_run
        else create_lerobot_dataset(
            args.output_dir,
            args.repo_id,
            fps=args.fps,
            width=args.width,
            height=args.height,
            record_all_telemetry=record_all,
            use_videos=True,
        )
    )
    try:
        for ep in episodes:
            streamed_count = 0

            def _stream_frame(fr: dict[str, Any]) -> None:
                nonlocal streamed_count
                assert ds is not None
                ds.add_frame(
                    {
                        "observation.state": fr["state"],
                        "action": fr["action"],
                        "observation.images.front": fr["image"],
                        "task": task_str,
                    }
                )
                streamed_count += 1

            res, _frames = replay_single_episode(
                physics_env,
                render_env,
                args.env,
                ep,
                align_search=not args.no_align_search,
                seed=args.seed,
                render_only_if_success=not args.keep_failed,
                frame_callback=_stream_frame if ds is not None else None,
            )
            results.append(res)
            status = "SUCCESS" if res.is_success else ("LIFTED " if res.was_lifted else "FAILED ")
            print(
                f"[ep {res.source_episode_index:02d}] {status} | frames={res.num_frames:3d} "
                f"hold=[{res.t_grasp:3d}..{res.t_release:3d}] max_z={res.max_cube_z:.3f}m "
                f"xy_err={res.final_xy_err_m * 100:.1f}cm off={res.align_offset_xy}",
                flush=True,
            )
            if ds is not None and streamed_count > 0:
                ds.save_episode()
                episodes_exported += 1
    finally:
        physics_env.close()
        if render_env is not None:
            render_env.close()
        if ds is not None:
            ds.finalize()

    n_total = len(results)
    n_lifted = sum(1 for r in results if r.was_lifted)
    n_success = sum(1 for r in results if r.is_success)
    elapsed = time.perf_counter() - t0
    summary = {
        "source": args.source,
        "revision": args.revision,
        "env": args.env,
        "realism": args.realism,
        "episodes_evaluated": n_total,
        "episodes_lifted": n_lifted,
        "episodes_succeeded": n_success,
        "lift_rate": round(n_lifted / max(1, n_total), 4),
        "success_rate": round(n_success / max(1, n_total), 4),
        "episodes_exported": episodes_exported,
        "elapsed_s": round(elapsed, 2),
        "per_episode": [asdict(r) for r in results],
    }
    if not args.dry_run and episodes_exported > 0:
        summary["output_dir"] = str(args.output_dir)

    print(
        f"\nSummary: {n_success}/{n_total} succeeded ({summary['success_rate'] * 100:.1f}%), "
        f"{n_lifted}/{n_total} lifted ({summary['lift_rate'] * 100:.1f}%) in {elapsed:.1f}s"
    )
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
