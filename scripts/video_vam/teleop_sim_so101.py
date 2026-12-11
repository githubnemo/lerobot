#!/usr/bin/env python3
"""Interactive Raw-Joint-Angle Keyboard & Mouse Teleop Collector for SO-101 MuJoCo Sim.

Designed for collecting clean 30 fps SO-101 demonstrations in raw joint angles (NO inverse
kinematics / NO 3-D EE abstraction) directly on macOS or Linux using a fast OpenCV split-screen
viewer (wrist camera + third-person overview + live 6-DOF joint HUD).

Controls (100% raw joint angles in LeRobot SO-101 deg + [0..100] gripper units):
  Keyboard:
    A / D        : shoulder_pan (- / +)
    W / S        : shoulder_lift (- / +)
    I / K        : elbow_flex (- / +)
    J / L        : wrist_flex (- / +)
    U / O        : wrist_roll (- / +)
    Space        : toggle gripper open (36) <-> closed (6)
    Z / X        : fine gripper close / open (- / +)
    1 / 2 / 3    : speed preset (Fine 1.5 deg, Normal 3.5 deg, Fast 7.0 deg)
    P            : pause / resume frame recording
    Enter / N    : save current episode & reset next
    R / Backspace: discard current episode & reset
    Q / Esc      : finish session & export LeRobot dataset

  Mouse (direct raw joint-angle drag — zero IK):
    Left-drag X/Y        : shoulder_pan (X) & shoulder_lift (Y)
    Right-drag / Shift+L : wrist_roll (X) & elbow_flex (Y)
    Mouse wheel          : wrist_flex
    Middle-click / Dbl-L : toggle gripper open <-> closed
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.envs.so101_base import SO101_JOINT_NAMES, SO101BaseMuJoCoEnv
from lerobot.envs.so101_cube_box import DEFAULT_TASK_INSTRUCTION, SO101CubeBoxEnv
from lerobot.envs.so101_stack_cubes import DEFAULT_STACK_TASK_INSTRUCTION, SO101StackCubesEnv

# Joint limits in LeRobot SO-101 units (deg for joints 0..4, [0..100] for gripper)
JOINT_LOW = np.array([-108.0, -98.0, -96.0, -93.0, -155.0, 0.0], dtype=np.float32)
JOINT_HIGH = np.array([108.0, 98.0, 96.0, 93.0, 155.0, 100.0], dtype=np.float32)
SPEED_PRESETS = {1: ("FINE", 1.5), 2: ("NORMAL", 3.5), 3: ("FAST", 7.0)}


@dataclass
class RawJointTeleopController:
    """Stateful raw-joint-angle keyboard + mouse controller (GUI-independent for CPU unit testing)."""

    target_deg: np.ndarray = field(
        default_factory=lambda: np.array([-0.3, -86.7, 88.2, 71.1, -53.4, 36.0], dtype=np.float32)
    )
    speed_level: int = 2
    gripper_open_val: float = 36.0
    gripper_closed_val: float = 6.0
    mouse_deg_per_px: float = 0.25
    wheel_step_deg: float = 3.0
    paused: bool = False
    _drag_mode: str | None = None
    _last_mouse_xy: tuple[int, int] | None = None

    def reset_target(self, pose_deg: np.ndarray) -> None:
        self.target_deg = np.clip(np.asarray(pose_deg[:6], dtype=np.float32).copy(), JOINT_LOW, JOINT_HIGH)
        self._drag_mode = None
        self._last_mouse_xy = None

    @property
    def step_deg(self) -> float:
        return SPEED_PRESETS[self.speed_level][1]

    @property
    def speed_label(self) -> str:
        return SPEED_PRESETS[self.speed_level][0]

    def toggle_gripper(self) -> None:
        mid = 0.5 * (self.gripper_open_val + self.gripper_closed_val)
        self.target_deg[5] = self.gripper_closed_val if self.target_deg[5] >= mid else self.gripper_open_val

    def apply_delta(self, joint_idx: int, delta: float) -> None:
        self.target_deg[joint_idx] = float(
            np.clip(self.target_deg[joint_idx] + delta, JOINT_LOW[joint_idx], JOINT_HIGH[joint_idx])
        )

    def handle_key(self, key: int) -> str | None:
        """Process a keycode; return session command ('save', 'discard', 'quit') or None."""
        if key < 0:
            return None
        ch = chr(key & 0xFF).lower() if 0 <= (key & 0xFF) < 128 else ""
        step = self.step_deg

        # Session controls
        if key in (27,) or ch == "q":
            return "quit"
        if key in (10, 13) or ch == "n":
            return "save"
        if key in (8, 127) or ch == "r":
            return "discard"
        if ch == "p":
            self.paused = not self.paused
            return None

        # Speed presets
        if ch in ("1", "2", "3"):
            self.speed_level = int(ch)
            return None

        # Raw joint-angle controls
        if ch == "a":
            self.apply_delta(0, -step)
        elif ch == "d":
            self.apply_delta(0, +step)
        elif ch == "w":
            self.apply_delta(1, +step)
        elif ch == "s":
            self.apply_delta(1, -step)
        elif ch == "i":
            self.apply_delta(2, -step)
        elif ch == "k":
            self.apply_delta(2, +step)
        elif ch == "j":
            self.apply_delta(3, -step)
        elif ch == "l":
            self.apply_delta(3, +step)
        elif ch == "u":
            self.apply_delta(4, -step)
        elif ch == "o":
            self.apply_delta(4, +step)
        elif ch == " ":
            self.toggle_gripper()
        elif ch == "z":
            self.apply_delta(5, -3.0)
        elif ch == "x":
            self.apply_delta(5, +3.0)
        return None

    def handle_mouse_drag(self, mode: str, dx_px: float, dy_px: float) -> None:
        """Map raw mouse drag pixels directly to raw joint angles (no IK)."""
        scale = self.mouse_deg_per_px * (self.step_deg / 3.5)
        if mode == "primary":
            # Left-drag: X -> shoulder_pan, Y -> shoulder_lift
            self.apply_delta(0, dx_px * scale)
            self.apply_delta(1, -dy_px * scale)
        elif mode == "secondary":
            # Right-drag / Shift+Left-drag: X -> wrist_roll, Y -> elbow_flex
            self.apply_delta(4, dx_px * scale)
            self.apply_delta(2, dy_px * scale)

    def handle_mouse_wheel(self, delta_notches: float) -> None:
        self.apply_delta(3, delta_notches * self.wheel_step_deg)


def _render_hud_frame(
    wrist_rgb: np.ndarray,
    overview_rgb: np.ndarray,
    controller: RawJointTeleopController,
    *,
    ep_saved: int,
    ep_target: int,
    ep_frames: int,
    info: dict[str, Any],
    fps_actual: float,
) -> np.ndarray:
    """Compose split-screen BGR frame with raw joint-angle bars and status banner."""
    import cv2

    h, w = 360, 480
    left = cv2.resize(wrist_rgb, (w, h))
    right = cv2.resize(overview_rgb, (w, h))
    top = np.concatenate([left, right], axis=1)
    top_bgr = cv2.cvtColor(top, cv2.COLOR_RGB2BGR)

    hud_h = 135
    hud = np.full((hud_h, w * 2, 3), 26, dtype=np.uint8)

    # Labels on views
    cv2.putText(
        top_bgr, "WRIST CAM (policy input)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1
    )
    cv2.putText(
        top_bgr,
        "OVERVIEW CAM (teleop guide)",
        (w + 10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 220, 120),
        1,
    )

    status_parts = []
    if info.get("is_success"):
        status_parts.append("SUCCESS!")
    elif info.get("is_lifted"):
        status_parts.append("LIFTED")
    elif info.get("is_grasped"):
        status_parts.append("GRASPED")
    else:
        status_parts.append("ACTIVE")
    if controller.paused:
        status_parts.append("PAUSED")
    status_str = " | ".join(status_parts)
    status_col = (80, 255, 80) if info.get("is_success") else (0, 215, 255)

    header = (
        f"Episodes: {ep_saved}/{ep_target}   Frames: {ep_frames:4d}   "
        f"Speed[{controller.speed_level}]: {controller.speed_label} ({controller.step_deg:.1f} deg)   "
        f"FPS: {fps_actual:4.1f}   Status: {status_str}"
    )
    cv2.putText(hud, header, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_col, 1)

    # 6 raw joint readouts
    y_bar = 54
    col_w = (w * 2 - 24) // 6
    keys_hint = ("A/D", "W/S", "I/K", "J/L", "U/O", "Spc/Z/X")
    for idx, name in enumerate(SO101_JOINT_NAMES):
        x0 = 12 + idx * col_w
        val = float(controller.target_deg[idx])
        frac = float((val - JOINT_LOW[idx]) / max(1e-6, JOINT_HIGH[idx] - JOINT_LOW[idx]))
        short = name.replace("shoulder_", "sh_").replace("wrist_", "wr_").replace("elbow_", "el_")
        cv2.putText(
            hud,
            f"{short} [{keys_hint[idx]}]",
            (x0, y_bar),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (200, 200, 200),
            1,
        )
        cv2.rectangle(hud, (x0, y_bar + 8), (x0 + col_w - 14, y_bar + 20), (70, 70, 70), -1)
        fill_w = int((col_w - 14) * np.clip(frac, 0.0, 1.0))
        bar_col = (80, 220, 120) if idx == 5 else (240, 170, 60)
        cv2.rectangle(hud, (x0, y_bar + 8), (x0 + fill_w, y_bar + 20), bar_col, -1)
        cv2.putText(
            hud,
            f"{val:6.1f}",
            (x0, y_bar + 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
        )

    footer = (
        "Mouse: L-drag=pan/lift | R-drag or Shift+L=roll/elbow | Wheel=wrist_flex | Dbl-click=grip   "
        "| Enter/N=Save  R=Retry  P=Pause  Q/Esc=Finish"
    )
    cv2.putText(hud, footer, (12, hud_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 195, 220), 1)
    return np.concatenate([top_bgr, hud], axis=0)


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive raw-joint SO-101 MuJoCo teleop collector.")
    p.add_argument("--env", choices=("stack_cubes", "cube_box"), default="stack_cubes")
    p.add_argument(
        "--realism",
        choices=("clean", "training_nominal", "realistic_bench", "domain_rand"),
        default="training_nominal",
    )
    p.add_argument("--num-episodes", type=int, default=50, help="Target number of demos to collect.")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--state-pos-only", action="store_true", help="Record 6-D pos instead of 48-D telemetry.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/datasets/so101_sim_teleop"))
    p.add_argument("--repo-id", type=str, default="local/so101_stack_cubes_sim_teleop")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    import cv2

    # Reuse the shared LeRobot dataset exporter from real_to_sim_replay.py (zero duplication)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from real_to_sim_replay import export_lerobot_dataset

    record_all = not args.state_pos_only
    if args.env == "stack_cubes":
        env: SO101BaseMuJoCoEnv = SO101StackCubesEnv(
            obs_type="pixels_agent_pos",
            observation_width=args.width,
            observation_height=args.height,
            max_episode_steps=1800,
            randomize=True,
            reward_mode="sparse",
            realism=args.realism,
            record_all_telemetry=record_all,
        )
        task_str = DEFAULT_STACK_TASK_INSTRUCTION
    else:
        env = SO101CubeBoxEnv(
            obs_type="pixels_agent_pos",
            observation_width=args.width,
            observation_height=args.height,
            max_episode_steps=1800,
            randomize=True,
            reward_mode="sparse",
            realism=args.realism,
            record_all_telemetry=record_all,
        )
        task_str = DEFAULT_TASK_INSTRUCTION

    controller = RawJointTeleopController()
    win_name = f"SO-101 Raw-Joint Teleop ({args.env} | {args.realism})"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    def on_mouse(event: int, x: int, y: int, flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            shift_held = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
            controller._drag_mode = "secondary" if shift_held else "primary"
            controller._last_mouse_xy = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            controller._drag_mode = "secondary"
            controller._last_mouse_xy = (x, y)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            controller._drag_mode = None
            controller._last_mouse_xy = None
        elif event == cv2.EVENT_MOUSEMOVE and controller._drag_mode is not None and controller._last_mouse_xy:
            lx, ly = controller._last_mouse_xy
            controller.handle_mouse_drag(controller._drag_mode, float(x - lx), float(y - ly))
            controller._last_mouse_xy = (x, y)
        elif event in (cv2.EVENT_MBUTTONDOWN, cv2.EVENT_LBUTTONDBLCLK):
            controller.toggle_gripper()
        elif event == cv2.EVENT_MOUSEWHEEL:
            delta = 1.0 if flags > 0 else -1.0
            controller.handle_mouse_wheel(delta)

    cv2.setMouseCallback(win_name, on_mouse)

    saved_episodes: list[list[dict[str, Any]]] = []
    ep_seed = args.seed
    target_dt = 1.0 / max(1, args.fps)

    try:
        while len(saved_episodes) < args.num_episodes:
            obs, info = env.reset(seed=ep_seed)
            ep_seed += 1
            controller.reset_target(obs["agent_pos"][:6])
            ep_frames: list[dict[str, Any]] = []
            fps_smooth = float(args.fps)

            while True:
                t_loop = time.perf_counter()
                key = cv2.waitKey(1)
                cmd_action = controller.handle_key(key)
                if cmd_action == "quit":
                    if ep_frames:
                        print(f"Discarding unfinished episode ({len(ep_frames)} frames) on quit.")
                    raise StopIteration
                if cmd_action == "discard":
                    print(f"Discarded episode ({len(ep_frames)} frames). Retrying...")
                    break
                if cmd_action == "save":
                    if ep_frames:
                        saved_episodes.append(ep_frames)
                        print(
                            f"Saved episode {len(saved_episodes)}/{args.num_episodes} "
                            f"({len(ep_frames)} frames, success={info.get('is_success', False)})"
                        )
                    break

                if not controller.paused:
                    act = controller.target_deg.copy()
                    ep_frames.append(
                        {
                            "state": np.asarray(obs["agent_pos"], dtype=np.float32).copy(),
                            "action": act.copy(),
                            "image": obs["pixels"]["front"].copy(),
                        }
                    )
                    obs, _r, _term, _trunc, info = env.step(act)

                overview = env.render_camera("overview_cam", width=480, height=360, apply_brightness=False)
                hud_bgr = _render_hud_frame(
                    obs["pixels"]["front"],
                    overview,
                    controller,
                    ep_saved=len(saved_episodes),
                    ep_target=args.num_episodes,
                    ep_frames=len(ep_frames),
                    info=info,
                    fps_actual=fps_smooth,
                )
                cv2.imshow(win_name, hud_bgr)

                dt = time.perf_counter() - t_loop
                if dt < target_dt:
                    time.sleep(target_dt - dt)
                    dt = time.perf_counter() - t_loop
                fps_smooth = 0.85 * fps_smooth + 0.15 * (1.0 / max(1e-4, dt))
    except StopIteration:
        pass
    finally:
        cv2.destroyAllWindows()
        env.close()

    if saved_episodes:
        out_path = export_lerobot_dataset(
            args.output_dir,
            args.repo_id,
            saved_episodes,
            fps=args.fps,
            width=args.width,
            height=args.height,
            record_all_telemetry=record_all,
            task_instruction=task_str,
        )
        print(f"Exported {len(saved_episodes)} teleop episodes to {out_path}")
    else:
        print("No episodes saved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
