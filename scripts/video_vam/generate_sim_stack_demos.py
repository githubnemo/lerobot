#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Scripted MuJoCo Damped-Least-Squares IK cube-stacking demo generator for SO101StackCubesEnv.

Generates verified, smooth, human-like wrist-camera stacking demonstrations under
``realism="training_nominal"`` (servo lag 0.60, gravity droop, deadband 0.35 deg, friction
jitter, randomized cube spawns and yaws) across diverse starting poses (high vantage,
curled home, off-center mid-height, and low near-cube) with 50/50 symmetric cube selection.

Exports strictly verified ``is_success == True`` episodes in the exact LeRobot v3 schema used
by ``scripts/video_vam/real_to_sim_replay.py``:
  - ``observation.images.front``: 640x480 RGB ``wrist_cam`` @ 30 fps (H.264 MP4)
  - ``observation.state``: 48-D full STS3215 telemetry (``record_all_telemetry=True``)
  - ``action``: 6-D physical joint command degrees sent to ``env.step(cmd)``
  - ``task``: ``"Stack the cubes on top of each other"``
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np

from lerobot.envs.so101_base import (
    SO101_JOINT_NAMES,
    SO101_TELEMETRY_FEATURE_NAMES,
    lerobot_to_mujoco_qpos,
    mujoco_to_lerobot_qpos,
)
from lerobot.envs.so101_stack_cubes import (
    CUBE_HALF_SIZE,
    STACK_START_POSES_DEG,
    SO101StackCubesEnv,
)

DEFAULT_STACK_DEMO_TASK = "Stack the cubes on top of each other"
DEFAULT_SEED_START = 5000

StartPoseCategory = Literal["high_vantage", "home_curled", "off_center", "low_near_cube"]

START_POSE_CATEGORIES: tuple[StartPoseCategory, ...] = (
    "high_vantage",
    "home_curled",
    "off_center",
    "low_near_cube",
)
START_POSE_PROBS: tuple[float, ...] = (0.30, 0.25, 0.25, 0.20)

# Gripper angle (LeRobot [0..100]) where jaw pad gap matches a 38 mm cube (~44 mm center-to-center)
_GRASP_REF_GRIPPER_DEG = 20.5


@dataclass
class DemoEpisodeResult:
    """Summary metrics for a single scripted stacking attempt."""

    seed: int
    episode_index: int
    is_success: bool
    num_frames: int
    start_category: str
    picked_cube: str
    xy_align_m: float
    dz_m: float
    is_lifted: bool
    elapsed_s: float


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _yaw_from_quat(quat: np.ndarray) -> float:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _best_jaw_axis_xy(target_pos: np.ndarray, cube_yaw: float, yaw_jitter_rad: float = 0.0) -> np.ndarray:
    """Select the cube face normal closest to the natural ``wrist_roll=-90 deg`` jaw closing axis.

    Keeping the jaw closing axis within +/-45 deg of the natural tangential direction preserves
    a right-side-up ``wrist_cam`` orientation (``wrist_roll`` near -90 deg) while aligning both
    flat jaw pads flush against two opposite flat faces of the cube.
    """
    pan = math.atan2(float(target_pos[1]), float(target_pos[0]))
    default_ang = pan - 0.5 * math.pi
    best_ang = default_ang
    best_diff = 1e9
    for k in range(4):
        cand = cube_yaw + k * (0.5 * math.pi)
        diff = abs(math.atan2(math.sin(cand - default_ang), math.cos(cand - default_ang)))
        if diff < best_diff:
            best_diff = diff
            best_ang = cand
    best_ang += yaw_jitter_rad
    return np.array([math.cos(best_ang), math.sin(best_ang), 0.0], dtype=np.float64)


class SO101StackIKController:
    """Damped-least-squares Jacobian IK controller for smooth SO-101 cube stacking."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.ik_data = mujoco.MjData(model)
        self.gripper_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper"))
        self.fixed_pad_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad"))
        self.moving_pad_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad"))
        self.wrist_cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"))
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._g_ref_rad = float(
            lerobot_to_mujoco_qpos(
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, _GRASP_REF_GRIPPER_DEG], dtype=np.float32),
                model.jnt_range,
            )[5]
        )

        # Precompute exact jaw midpoint in gripper body frame at cube-contact width (g=20.5)
        q_ref = np.array([0.0, 20.0, 40.0, 30.0, -90.0, _GRASP_REF_GRIPPER_DEG], dtype=np.float32)
        self.ik_data.qpos[:6] = lerobot_to_mujoco_qpos(q_ref, model.jnt_range)
        mujoco.mj_forward(model, self.ik_data)
        g_pos = self.ik_data.xpos[self.gripper_body_id]
        g_mat = self.ik_data.xmat[self.gripper_body_id].reshape(3, 3)
        jaw_mid = 0.5 * (
            self.ik_data.geom_xpos[self.fixed_pad_id] + self.ik_data.geom_xpos[self.moving_pad_id]
        )
        self.local_mid: np.ndarray = (g_mat.T @ (jaw_mid - g_pos)).copy()
        # Shifted +8.5 mm toward moving jaw so fixed_jaw_pad clears the cube face cleanly during descent/release
        self.local_descent: np.ndarray = self.local_mid + np.array([0.0085, 0.0, 0.0], dtype=np.float64)

    def _fk_point(self, data: mujoco.MjData, local_pt: np.ndarray) -> np.ndarray:
        g_pos = data.xpos[self.gripper_body_id]
        g_mat = data.xmat[self.gripper_body_id].reshape(3, 3)
        return (g_pos + g_mat @ local_pt).copy()

    def solve_ik(
        self,
        target_pos: np.ndarray,
        des_jaw_xy: np.ndarray,
        *,
        local_pt: np.ndarray | None = None,
        q_seed_rad: np.ndarray | None = None,
        pitch_override_deg: float | None = None,
    ) -> np.ndarray:
        """Solve 5-DOF arm IK (radians) placing ``local_pt`` at ``target_pos`` with downward pitch & yaw."""
        pt = self.local_mid if local_pt is None else local_pt
        tpos = np.asarray(target_pos, dtype=np.float64)
        r_xy = math.hypot(float(tpos[0]), float(tpos[1]))
        radial = np.array([float(tpos[0]) / max(r_xy, 1e-6), float(tpos[1]) / max(r_xy, 1e-6), 0.0])

        if pitch_override_deg is None:
            pitch_deg = float(
                np.clip(
                    8.0 + 130.0 * max(0.0, r_xy - 0.22) + 170.0 * max(0.0, float(tpos[2]) - 0.08),
                    8.0,
                    38.0,
                )
            )
        else:
            pitch_deg = float(pitch_override_deg)
        prad = math.radians(pitch_deg)
        des_gz = math.cos(prad) * np.array([0.0, 0.0, 1.0]) - math.sin(prad) * radial
        des_gz /= float(np.linalg.norm(des_gz))

        des_gx = np.asarray(des_jaw_xy, dtype=np.float64)
        des_gx = des_gx - float(np.dot(des_gx, des_gz)) * des_gz
        des_gx /= max(float(np.linalg.norm(des_gx)), 1e-6)
        des_gy = np.cross(des_gz, des_gx)
        des_rot = np.column_stack([des_gx, des_gy, des_gz])

        pan_deg = -math.degrees(math.atan2(float(tpos[1]), float(tpos[0])))
        seeds: list[np.ndarray] = []
        if q_seed_rad is not None:
            seeds.append(np.asarray(q_seed_rad[:5], dtype=np.float64).copy())
        seeds.append(
            lerobot_to_mujoco_qpos(
                np.array([pan_deg, -20.0, 45.0, 50.0, -90.0, _GRASP_REF_GRIPPER_DEG], dtype=np.float32),
                self.model.jnt_range,
            )[:5]
        )
        seeds.append(
            lerobot_to_mujoco_qpos(
                np.array([pan_deg, 25.0, -25.0, 75.0, -90.0, _GRASP_REF_GRIPPER_DEG], dtype=np.float32),
                self.model.jnt_range,
            )[:5]
        )

        w_rot = 0.035
        damping_eye = (0.015**2) * np.eye(5, dtype=np.float64)
        jnt_lo = self.model.jnt_range[:5, 0]
        jnt_hi = self.model.jnt_range[:5, 1]

        best_cost = float("inf")
        best_q: np.ndarray | None = None

        for s_idx, q0 in enumerate(seeds):
            self.ik_data.qpos[:5] = q0
            self.ik_data.qpos[5] = self._g_ref_rad
            max_iters = 20 if (s_idx == 0 and q_seed_rad is not None) else 45
            for _ in range(max_iters):
                mujoco.mj_forward(self.model, self.ik_data)
                g_pos = self.ik_data.xpos[self.gripper_body_id]
                g_mat = self.ik_data.xmat[self.gripper_body_id].reshape(3, 3)
                cur_pt = g_pos + g_mat @ pt
                err_p = tpos - cur_pt
                err_r = 0.5 * (
                    np.cross(g_mat[:, 0], des_rot[:, 0])
                    + np.cross(g_mat[:, 1], des_rot[:, 1])
                    + np.cross(g_mat[:, 2], des_rot[:, 2])
                )
                if float(np.linalg.norm(err_p)) < 3e-4 and float(np.linalg.norm(err_r)) < 0.02:
                    break
                mujoco.mj_jac(self.model, self.ik_data, self._jacp, self._jacr, cur_pt, self.gripper_body_id)
                jp = self._jacp[:, :5]
                jr = self._jacr[:, :5]
                j_mat = np.vstack([jp, w_rot * jr])
                err = np.concatenate([err_p, w_rot * err_r])
                dq = np.linalg.solve(j_mat.T @ j_mat + damping_eye, j_mat.T @ err)
                nrm = float(np.linalg.norm(dq))
                if nrm > 0.25:
                    dq *= 0.25 / nrm
                self.ik_data.qpos[:5] = np.clip(self.ik_data.qpos[:5] + dq, jnt_lo, jnt_hi)

            mujoco.mj_forward(self.model, self.ik_data)
            g_pos = self.ik_data.xpos[self.gripper_body_id]
            g_mat = self.ik_data.xmat[self.gripper_body_id].reshape(3, 3)
            perr = float(np.linalg.norm(tpos - (g_pos + g_mat @ pt)))
            zerr = 1.0 - float(np.dot(g_mat[:, 2], des_gz))
            xerr = 1.0 - float(np.dot(g_mat[:, 0], des_gx))
            cost = perr * 1000.0 + zerr * 8.0 + xerr * 4.0 + (0.0 if s_idx == 0 else 0.5)
            if cost < best_cost:
                best_cost = cost
                best_q = self.ik_data.qpos[:5].copy()
            if s_idx == 0 and perr < 0.0018 and zerr < 0.06 and xerr < 0.06:
                break

        assert best_q is not None
        return best_q

    def _q5_rad_to_deg(self, q5_rad: np.ndarray) -> np.ndarray:
        q6 = np.zeros(6, dtype=np.float64)
        q6[:5] = q5_rad
        return mujoco_to_lerobot_qpos(q6)[:5]

    def _is_start_pose_clear(
        self,
        q_deg: np.ndarray,
        cube_top_pos: np.ndarray,
        cube_base_pos: np.ndarray,
        *,
        min_dist: float = 0.058,
    ) -> bool:
        self.ik_data.qpos[:6] = lerobot_to_mujoco_qpos(q_deg, self.model.jnt_range)
        mujoco.mj_forward(self.model, self.ik_data)
        p1 = self.ik_data.geom_xpos[self.fixed_pad_id]
        p2 = self.ik_data.geom_xpos[self.moving_pad_id]
        mid = 0.5 * (p1 + p2)
        cam_z = float(self.ik_data.cam_xpos[self.wrist_cam_id][2]) if self.wrist_cam_id >= 0 else 0.1
        if cam_z < 0.045:
            return False
        for cpos in (cube_top_pos, cube_base_pos):
            for pt in (p1, p2, mid):
                if float(np.linalg.norm(pt - cpos)) < min_dist:
                    return False
        return True

    def sample_start_pose(
        self,
        cube_top_pos: np.ndarray,
        cube_base_pos: np.ndarray,
        rng: np.random.Generator,
        category: StartPoseCategory | None = None,
    ) -> tuple[np.ndarray, StartPoseCategory]:
        """Sample a collision-free start pose covering high vantage, home, off-center, and low near-cube."""
        chosen: StartPoseCategory = (
            category
            if category is not None
            else START_POSE_CATEGORIES[int(rng.choice(len(START_POSE_CATEGORIES), p=START_POSE_PROBS))]
        )
        lo_deg = mujoco_to_lerobot_qpos(self.model.jnt_range[:6, 0])
        hi_deg = mujoco_to_lerobot_qpos(self.model.jnt_range[:6, 1])

        for _ in range(30):
            if chosen == "high_vantage":
                q_deg = np.array(
                    [
                        rng.uniform(-28.0, 28.0),
                        rng.uniform(-65.0, -28.0),
                        rng.uniform(25.0, 62.0),
                        rng.uniform(35.0, 74.0),
                        rng.uniform(-106.0, -74.0),
                        rng.uniform(8.0, 28.0),
                    ],
                    dtype=np.float32,
                )
            elif chosen == "home_curled":
                base = STACK_START_POSES_DEG[int(rng.integers(0, len(STACK_START_POSES_DEG)))].copy()
                base[0] += float(rng.uniform(-22.0, 22.0))
                base[1:4] += rng.uniform(-6.0, 6.0, size=3).astype(np.float32)
                base[4] += float(rng.uniform(-12.0, 12.0))
                base[5] = float(rng.uniform(7.5, 26.0))
                q_deg = np.clip(base, lo_deg, hi_deg)
            elif chosen == "off_center":
                tx = float(rng.uniform(0.16, 0.30))
                side = -1.0 if bool(rng.integers(0, 2)) else 1.0
                ty = side * float(rng.uniform(0.05, 0.145))
                tz = float(rng.uniform(0.060, 0.132))
                des_jaw = _best_jaw_axis_xy(np.array([tx, ty, tz]), float(rng.uniform(-0.35, 0.35)))
                q5 = self.solve_ik(
                    np.array([tx, ty, tz]),
                    des_jaw,
                    local_pt=self.local_mid,
                    pitch_override_deg=float(rng.uniform(12.0, 34.0)),
                )
                q_deg = np.zeros(6, dtype=np.float32)
                q_deg[:5] = self._q5_rad_to_deg(q5)
                q_deg[4] = float(np.clip(q_deg[4] + rng.uniform(-12.0, 12.0), lo_deg[4], hi_deg[4]))
                q_deg[5] = float(rng.uniform(8.0, 36.0))
            else:  # "low_near_cube"
                anchor = cube_top_pos if bool(rng.integers(0, 2)) else cube_base_pos
                ang = float(rng.uniform(-math.pi, math.pi))
                rad = float(rng.uniform(0.068, 0.115))
                tx = float(np.clip(anchor[0] + rad * math.cos(ang), 0.145, 0.345))
                ty = float(np.clip(anchor[1] + rad * math.sin(ang), -0.155, 0.155))
                tz = float(rng.uniform(0.044, 0.076))
                des_jaw = _best_jaw_axis_xy(np.array([tx, ty, tz]), float(rng.uniform(-0.35, 0.35)))
                q5 = self.solve_ik(
                    np.array([tx, ty, tz]),
                    des_jaw,
                    local_pt=self.local_mid,
                    pitch_override_deg=float(rng.uniform(10.0, 28.0)),
                )
                q_deg = np.zeros(6, dtype=np.float32)
                q_deg[:5] = self._q5_rad_to_deg(q5)
                q_deg[5] = float(rng.uniform(8.0, 34.0))

            q_deg = np.clip(q_deg, lo_deg, hi_deg).astype(np.float32)
            if self._is_start_pose_clear(q_deg, cube_top_pos, cube_base_pos):
                return q_deg, chosen

        # Guaranteed-safe fallback: high vantage center pose
        fallback = np.array([0.0, -45.0, 42.0, 68.0, -90.0, 16.0], dtype=np.float32)
        return fallback, chosen

    def rollout_episode(
        self,
        env: SO101StackCubesEnv,
        *,
        seed: int,
        start_pose_deg: np.ndarray | None = None,
        start_category: StartPoseCategory | None = None,
        pick_cube: Literal["cube_top", "cube_base"] | None = None,
        record_frames: bool = False,
        frame_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[DemoEpisodeResult, np.ndarray, list[np.ndarray], list[dict[str, Any]]]:
        """Execute one smooth IK stacking episode in ``env`` and return outcome + action trace."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed * 1000003 + 17)

        # Peek randomized cube spawns for this seed so start-pose sampling avoids collisions
        if start_pose_deg is None:
            env.reset(seed=seed)
            top0 = env.data.xpos[env._cube_top_body_id].copy()
            base0 = env.data.xpos[env._cube_base_body_id].copy()
            start_pose_deg, resolved_cat = self.sample_start_pose(top0, base0, rng, category=start_category)
        else:
            start_pose_deg = np.asarray(start_pose_deg[:6], dtype=np.float32).copy()
            resolved_cat = start_category or "home_curled"

        obs, info = env.reset(seed=seed, options={"start_pose_deg": start_pose_deg})
        droop = np.asarray(env.realism.gravity_droop_deg[:6], dtype=np.float32)

        if pick_cube is None:
            pick_top = bool(rng.integers(0, 2))
            picked_name = "cube_top" if pick_top else "cube_base"
        else:
            pick_top = pick_cube == "cube_top"
            picked_name = pick_cube

        src_body = env._cube_top_body_id if pick_top else env._cube_base_body_id
        dst_body = env._cube_base_body_id if pick_top else env._cube_top_body_id
        src_qadr = env._cube_top_qadr if pick_top else env._cube_base_qadr
        dst_qadr = env._cube_base_qadr if pick_top else env._cube_top_qadr

        # Mild per-episode motion randomization for diverse trajectories
        g_open = float(rng.uniform(35.0, 42.0))
        g_close = float(rng.uniform(7.5, 12.0))
        z_app = float(rng.uniform(0.102, 0.128))
        z_lift = float(max(z_app + 0.008, rng.uniform(0.116, 0.140)))
        speed_scale = float(rng.uniform(0.85, 1.25))
        grasp_z_off = float(rng.uniform(-0.003, 0.0005))
        yaw_jitter = math.radians(float(rng.uniform(-3.0, 3.0)))

        def n_steps(base: int) -> int:
            jitter = float(rng.uniform(0.90, 1.12))
            return max(4, int(round(base * speed_scale * jitter)))

        actions: list[np.ndarray] = []
        frames: list[dict[str, Any]] = []
        cur_obs = obs
        last_info = info
        was_lifted = False

        def step_to(q_des_deg: np.ndarray, g_des: float) -> bool:
            nonlocal cur_obs, last_info, was_lifted
            q_cur = mujoco_to_lerobot_qpos(env.data.qpos[:6])[:5]
            q_cmd = q_des_deg - droop[:5] + 0.35 * (q_des_deg - q_cur)
            cmd = np.array(
                [q_cmd[0], q_cmd[1], q_cmd[2], q_cmd[3], q_cmd[4], float(np.clip(g_des, 0.0, 100.0))],
                dtype=np.float32,
            )
            if record_frames:
                fr: dict[str, Any] = {
                    "state": np.asarray(cur_obs["agent_pos"], dtype=np.float32).copy(),
                    "action": cmd.copy(),
                    "image": cur_obs["pixels"]["front"].copy(),
                }
                if frame_callback is not None:
                    frame_callback(fr)
                else:
                    frames.append(fr)
            actions.append(cmd)
            cur_obs, _r, term, trunc, last_info = env.step(cmd)
            if last_info.get("is_lifted", False):
                was_lifted = True
            return bool(term or trunc)

        def exec_joint(q_target_deg: np.ndarray, ns: int, gs: float, ge: float) -> bool:
            q_start = mujoco_to_lerobot_qpos(env.data.qpos[:6])[:5]
            for k in range(1, ns + 1):
                a = _smoothstep(k / ns)
                if step_to((1.0 - a) * q_start + a * q_target_deg, (1.0 - a) * gs + a * ge):
                    return True
            return False

        def exec_cartesian(
            p_start: np.ndarray,
            p_end: np.ndarray,
            jaw_start: np.ndarray,
            jaw_end: np.ndarray,
            ns: int,
            gs: float,
            ge: float,
            *,
            local_start: np.ndarray | None = None,
            local_end: np.ndarray | None = None,
            arc_vec: np.ndarray | None = None,
        ) -> bool:
            ls = self.local_mid if local_start is None else local_start
            le = self.local_mid if local_end is None else local_end
            q_seed = env.data.qpos[:5].copy()
            for k in range(1, ns + 1):
                a = _smoothstep(k / ns)
                p = (1.0 - a) * p_start + a * p_end
                if arc_vec is not None:
                    p = p + math.sin(math.pi * a) * arc_vec
                jxy = (1.0 - a) * jaw_start + a * jaw_end
                jxy /= max(float(np.linalg.norm(jxy)), 1e-6)
                lpt = (1.0 - a) * ls + a * le
                q5 = self.solve_ik(p, jxy, local_pt=lpt, q_seed_rad=q_seed)
                q_seed = q5
                if step_to(self._q5_rad_to_deg(q5), (1.0 - a) * gs + a * ge):
                    return True
            return False

        done = False

        # Phase 0a: brief natural human lead-in settle at start pose (2..7 frames)
        g_cur = float(mujoco_to_lerobot_qpos(env.data.qpos[:6])[5])
        q_init_deg = mujoco_to_lerobot_qpos(env.data.qpos[:6])[:5]
        done = exec_joint(q_init_deg, int(rng.integers(2, 8)), g_cur, g_cur)

        if not done:
            src_pos = env.data.xpos[src_body].copy()
            src_yaw = _yaw_from_quat(env.data.qpos[src_qadr + 3 : src_qadr + 7])
            src_jaw = _best_jaw_axis_xy(src_pos, src_yaw, yaw_jitter_rad=yaw_jitter)

            # Phase 0b: if starting low, lift cleanly above tabletop before traversing over cubes
            cur_pt = self._fk_point(env.data, self.local_descent)
            if cur_pt[2] < 0.090:
                safe_z = max(0.112, z_app)
                safe_xy = np.array([max(0.165, float(cur_pt[0])), float(cur_pt[1]), safe_z], dtype=np.float64)
                q_safe = self._q5_rad_to_deg(
                    self.solve_ik(safe_xy, src_jaw, local_pt=self.local_descent, q_seed_rad=env.data.qpos[:5])
                )
                done = exec_joint(q_safe, n_steps(18), g_cur, g_open)
                g_cur = g_open

        if not done:
            # Phase 1: move smoothly above source cube (with gentle lateral + vertical arc)
            src_pos = env.data.xpos[src_body].copy()
            src_yaw = _yaw_from_quat(env.data.qpos[src_qadr + 3 : src_qadr + 7])
            src_jaw = _best_jaw_axis_xy(src_pos, src_yaw, yaw_jitter_rad=yaw_jitter)
            cur_pt = self._fk_point(env.data, self.local_descent)
            cur_gmat = env.data.xmat[self.gripper_body_id].reshape(3, 3)
            cur_jaw_xy = np.array([float(cur_gmat[0, 0]), float(cur_gmat[1, 0]), 0.0], dtype=np.float64)
            if float(np.linalg.norm(cur_jaw_xy)) < 1e-4 or float(np.dot(cur_jaw_xy, src_jaw)) < 0.0:
                cur_jaw_xy = src_jaw.copy()
            else:
                cur_jaw_xy /= float(np.linalg.norm(cur_jaw_xy))
            p_above_src = np.array([float(src_pos[0]), float(src_pos[1]), z_app], dtype=np.float64)
            dvec = p_above_src[:2] - cur_pt[:2]
            dn = max(float(np.linalg.norm(dvec)), 1e-4)
            app_arc = np.array(
                [
                    -dvec[1] / dn * float(rng.uniform(-0.014, 0.014)),
                    dvec[0] / dn * float(rng.uniform(-0.014, 0.014)),
                    float(rng.uniform(0.0, 0.012)),
                ],
                dtype=np.float64,
            )
            done = exec_cartesian(
                cur_pt,
                p_above_src,
                cur_jaw_xy,
                src_jaw,
                n_steps(28),
                g_cur,
                g_open,
                local_start=self.local_descent,
                local_end=self.local_descent,
                arc_vec=app_arc,
            )

        if not done:
            # Phase 2: straight vertical descent around source cube (8.5 mm fixed-jaw clearance!)
            src_pos = env.data.xpos[src_body].copy()
            src_yaw = _yaw_from_quat(env.data.qpos[src_qadr + 3 : src_qadr + 7])
            src_jaw = _best_jaw_axis_xy(src_pos, src_yaw, yaw_jitter_rad=yaw_jitter)
            cur_pt = self._fk_point(env.data, self.local_descent)
            p_grasp = np.array(
                [float(src_pos[0]), float(src_pos[1]), float(src_pos[2]) + grasp_z_off],
                dtype=np.float64,
            )
            done = exec_cartesian(
                cur_pt,
                p_grasp,
                src_jaw,
                src_jaw,
                n_steps(22),
                g_open,
                g_open,
                local_start=self.local_descent,
                local_end=self.local_descent,
            )

        if not done:
            # Phase 3: close gripper while shifting local_descent -> local_mid so both pads converge symmetrically
            done = exec_cartesian(
                p_grasp,
                p_grasp,
                src_jaw,
                src_jaw,
                n_steps(18),
                g_open,
                g_close,
                local_start=self.local_descent,
                local_end=self.local_mid,
            )

        if not done:
            # Brief grasp pinch settle
            q_hold = mujoco_to_lerobot_qpos(env.data.qpos[:6])[:5]
            done = exec_joint(q_hold, n_steps(5), g_close, g_close)

        if not done:
            # Phase 4: lift straight up
            cur_pt = self._fk_point(env.data, self.local_mid)
            p_lift = np.array([float(cur_pt[0]), float(cur_pt[1]), z_lift], dtype=np.float64)
            done = exec_cartesian(
                cur_pt,
                p_lift,
                src_jaw,
                src_jaw,
                n_steps(22),
                g_close,
                g_close,
                local_start=self.local_mid,
                local_end=self.local_mid,
            )

        if not done:
            # Phase 5: transit along gentle curved arc to above destination cube
            jaw_now = self._fk_point(env.data, self.local_mid)
            held_off = np.clip(env.data.xpos[src_body].copy() - jaw_now, -0.016, 0.016)
            dst_pos = env.data.xpos[dst_body].copy()
            dst_yaw = _yaw_from_quat(env.data.qpos[dst_qadr + 3 : dst_qadr + 7])
            dst_jaw = _best_jaw_axis_xy(dst_pos, dst_yaw, yaw_jitter_rad=0.5 * yaw_jitter)
            p_above_dst = np.array(
                [float(dst_pos[0]) - float(held_off[0]), float(dst_pos[1]) - float(held_off[1]), z_lift],
                dtype=np.float64,
            )
            dvec = p_above_dst[:2] - jaw_now[:2]
            dn = max(float(np.linalg.norm(dvec)), 1e-4)
            transit_arc = np.array(
                [
                    -dvec[1] / dn * float(rng.uniform(-0.016, 0.016)),
                    dvec[0] / dn * float(rng.uniform(-0.016, 0.016)),
                    float(rng.uniform(0.0, 0.010)),
                ],
                dtype=np.float64,
            )
            done = exec_cartesian(
                jaw_now,
                p_above_dst,
                src_jaw,
                dst_jaw,
                n_steps(30),
                g_close,
                g_close,
                local_start=self.local_mid,
                local_end=self.local_mid,
                arc_vec=transit_arc,
            )

        if not done:
            # Phase 6: gently lower held cube onto destination cube using live held-cube offset
            jaw_now = self._fk_point(env.data, self.local_mid)
            held_off = np.clip(env.data.xpos[src_body].copy() - jaw_now, -0.018, 0.018)
            dst_pos = env.data.xpos[dst_body].copy()
            place_clearance = float(rng.uniform(0.0015, 0.0030))
            p_place = (
                np.array(
                    [
                        float(dst_pos[0]),
                        float(dst_pos[1]),
                        float(dst_pos[2]) + 2.0 * CUBE_HALF_SIZE + place_clearance,
                    ],
                    dtype=np.float64,
                )
                - held_off
            )
            done = exec_cartesian(
                jaw_now,
                p_place,
                dst_jaw,
                dst_jaw,
                n_steps(26),
                g_close,
                g_close,
                local_start=self.local_mid,
                local_end=self.local_mid,
            )

        if not done:
            # Brief damp settle before releasing
            q_place_hold = mujoco_to_lerobot_qpos(env.data.qpos[:6])[:5]
            done = exec_joint(q_place_hold, n_steps(5), g_close, g_close)

        if not done:
            # Phase 7: open gripper while shifting local_mid -> local_descent so fixed jaw pulls cleanly away
            p_cube_placed = env.data.xpos[src_body].copy()
            done = exec_cartesian(
                p_cube_placed,
                p_cube_placed,
                dst_jaw,
                dst_jaw,
                n_steps(16),
                g_close,
                g_open,
                local_start=self.local_mid,
                local_end=self.local_descent,
            )

        if not done:
            # Phase 8: retract straight upward to clear the stacked tower and allow settle_steps_required
            cur_pt = self._fk_point(env.data, self.local_descent)
            retract_z = float(min(0.155, z_lift + rng.uniform(0.010, 0.025)))
            p_retract = np.array(
                [
                    float(cur_pt[0]) + float(rng.uniform(-0.006, 0.006)),
                    float(cur_pt[1]) + float(rng.uniform(-0.006, 0.006)),
                    retract_z,
                ],
                dtype=np.float64,
            )
            done = exec_cartesian(
                cur_pt,
                p_retract,
                dst_jaw,
                dst_jaw,
                n_steps(20),
                g_open,
                g_open,
                local_start=self.local_descent,
                local_end=self.local_descent,
            )

        if not done:
            # Hold briefly at retract pose if settle counter is still counting up
            q_end = mujoco_to_lerobot_qpos(env.data.qpos[:6])[:5]
            exec_joint(q_end, 15, g_open, g_open)

        elapsed = time.perf_counter() - t0
        result = DemoEpisodeResult(
            seed=seed,
            episode_index=-1,
            is_success=bool(last_info.get("is_success", False)),
            num_frames=len(actions),
            start_category=resolved_cat,
            picked_cube=picked_name,
            xy_align_m=round(float(last_info.get("xy_align_m", -1.0)), 4),
            dz_m=round(float(last_info.get("dz_m", -1.0)), 4),
            is_lifted=was_lifted,
            elapsed_s=round(elapsed, 3),
        )
        return result, start_pose_deg, actions, frames


def create_stack_demo_dataset(
    output_dir: Path,
    repo_id: str,
    *,
    fps: int = 30,
    width: int = 640,
    height: int = 480,
    record_all_telemetry: bool = True,
    use_videos: bool = True,
    vcodec: str = "auto",
) -> Any:
    """Create a LeRobot v3 dataset matching the exact ``real_to_sim_replay.py`` schema."""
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


def replay_actions_and_record(
    render_env: SO101StackCubesEnv,
    actions: list[np.ndarray],
    *,
    seed: int,
    start_pose_deg: np.ndarray,
    frame_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Deterministically replay verified actions in ``render_env`` and stream rendered frames."""
    obs, info = render_env.reset(seed=seed, options={"start_pose_deg": start_pose_deg})
    recorded: list[dict[str, Any]] = []
    last_info = info
    for cmd in actions:
        fr: dict[str, Any] = {
            "state": np.asarray(obs["agent_pos"], dtype=np.float32).copy(),
            "action": np.asarray(cmd, dtype=np.float32).copy(),
            "image": obs["pixels"]["front"].copy(),
        }
        if frame_callback is not None:
            frame_callback(fr)
        else:
            recorded.append(fr)
        obs, _r, term, trunc, last_info = render_env.step(cmd)
        if term or trunc:
            break
    return bool(last_info.get("is_success", False)), recorded


def generate_demos(
    *,
    num_episodes: int = 280,
    seed_start: int = DEFAULT_SEED_START,
    realism: str = "training_nominal",
    max_steps: int = 500,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    record_all_telemetry: bool = True,
    task: str = DEFAULT_STACK_DEMO_TASK,
    output_dir: Path | None = None,
    repo_id: str = "local/so101_stack_cubes_sim_ik",
    use_videos: bool = True,
    vcodec: str = "auto",
    dry_run: bool = False,
    max_attempts: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generate ``num_episodes`` verified stacking demos and optionally export to LeRobot v3."""
    t0 = time.perf_counter()
    if max_attempts is None:
        max_attempts = max(num_episodes * 3, num_episodes + 50)

    physics_env = SO101StackCubesEnv(
        obs_type="agent_pos",
        observation_width=width,
        observation_height=height,
        max_episode_steps=max_steps,
        randomize=True,
        reward_mode="sparse",
        realism=realism,
        record_all_telemetry=record_all_telemetry,
    )
    render_env = (
        None
        if dry_run
        else SO101StackCubesEnv(
            obs_type="pixels_agent_pos",
            observation_width=width,
            observation_height=height,
            max_episode_steps=max_steps,
            randomize=True,
            reward_mode="sparse",
            realism=realism,
            record_all_telemetry=record_all_telemetry,
        )
    )
    controller = SO101StackIKController(physics_env.model)

    ds = None
    if not dry_run:
        assert output_dir is not None, "output_dir is required when dry_run=False"
        ds = create_stack_demo_dataset(
            output_dir,
            repo_id,
            fps=fps,
            width=width,
            height=height,
            record_all_telemetry=record_all_telemetry,
            use_videos=use_videos,
            vcodec=vcodec,
        )

    results: list[DemoEpisodeResult] = []
    exported_lengths: list[int] = []
    succeeded = 0
    attempts = 0
    seed = int(seed_start)

    try:
        while succeeded < num_episodes and attempts < max_attempts:
            res, start_pose_deg, actions, _ = controller.rollout_episode(
                physics_env,
                seed=seed,
                record_frames=False,
            )
            attempts += 1

            if res.is_success:
                if ds is not None and render_env is not None:
                    ep_frames: list[dict[str, Any]] = []
                    render_ok, ep_frames = replay_actions_and_record(
                        render_env,
                        actions,
                        seed=seed,
                        start_pose_deg=start_pose_deg,
                        frame_callback=None,
                    )
                    if not render_ok:
                        # Defensive guard: never export an unverified episode
                        res.is_success = False
                    else:
                        for fr in ep_frames:
                            ds.add_frame(
                                {
                                    "observation.state": fr["state"],
                                    "action": fr["action"],
                                    "observation.images.front": fr["image"],
                                    "task": task,
                                }
                            )
                        ds.save_episode()
                        res.episode_index = succeeded
                        res.num_frames = len(ep_frames)
                        succeeded += 1
                        exported_lengths.append(res.num_frames)
                else:
                    res.episode_index = succeeded
                    succeeded += 1
                    exported_lengths.append(res.num_frames)

            results.append(res)
            if verbose:
                status = "SUCCESS" if res.is_success else "RETRY  "
                print(
                    f"[seed {seed:5d} | {succeeded:3d}/{num_episodes:3d}] {status} | "
                    f"frames={res.num_frames:3d} cat={res.start_category:13s} "
                    f"pick={res.picked_cube:9s} xy={res.xy_align_m * 100:.1f}cm "
                    f"dz={res.dz_m * 100:.1f}cm ({res.elapsed_s:.2f}s)",
                    flush=True,
                )
            seed += 1
    finally:
        physics_env.close()
        if render_env is not None:
            render_env.close()
        if ds is not None:
            ds.finalize()

    elapsed = time.perf_counter() - t0
    success_rate = succeeded / max(1, attempts)
    cat_counts: dict[str, int] = dict.fromkeys(START_POSE_CATEGORIES, 0)
    pick_counts: dict[str, int] = {"cube_top": 0, "cube_base": 0}
    for r in results:
        if r.is_success:
            cat_counts[r.start_category] = cat_counts.get(r.start_category, 0) + 1
            pick_counts[r.picked_cube] = pick_counts.get(r.picked_cube, 0) + 1

    summary: dict[str, Any] = {
        "realism": realism,
        "seed_start": seed_start,
        "seed_end_exclusive": seed,
        "target_episodes": num_episodes,
        "episodes_succeeded": succeeded,
        "episodes_attempted": attempts,
        "success_rate": round(success_rate, 4),
        "median_episode_length": float(np.median(exported_lengths)) if exported_lengths else 0.0,
        "min_episode_length": int(min(exported_lengths)) if exported_lengths else 0,
        "max_episode_length": int(max(exported_lengths)) if exported_lengths else 0,
        "start_category_counts": cat_counts,
        "picked_cube_counts": pick_counts,
        "dry_run": dry_run,
        "task": task,
        "elapsed_s": round(elapsed, 2),
        "per_episode": [asdict(r) for r in results],
    }
    if not dry_run and output_dir is not None:
        summary["output_dir"] = str(output_dir)
        summary["repo_id"] = repo_id

    if verbose:
        print(
            f"\nSummary: {succeeded}/{attempts} succeeded ({success_rate * 100:.1f}%), "
            f"len min/med/max={summary['min_episode_length']}/"
            f"{summary['median_episode_length']:.1f}/{summary['max_episode_length']}, "
            f"picks={pick_counts}, cats={cat_counts} in {elapsed:.1f}s",
            flush=True,
        )
    return summary


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate verified SO-101 MuJoCo IK cube-stacking demonstrations in LeRobot v3 format."
    )
    p.add_argument(
        "--num-episodes", type=int, default=280, help="Number of verified successful demos to collect."
    )
    p.add_argument(
        "--seed-start",
        type=int,
        default=DEFAULT_SEED_START,
        help="Starting seed (default 5000, disjoint from eval 0..49 and RL 1000..1999).",
    )
    p.add_argument(
        "--realism",
        choices=("clean", "training_nominal", "realistic_bench", "domain_rand"),
        default="training_nominal",
    )
    p.add_argument("--max-steps", type=int, default=500, help="Max physics steps per attempt.")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--task", type=str, default=DEFAULT_STACK_DEMO_TASK)
    p.add_argument(
        "--state-pos-only", action="store_true", help="Export 6-D pos state instead of 48-D telemetry."
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/datasets/so101_stack_cubes_sim_ik"))
    p.add_argument("--repo-id", type=str, default="local/so101_stack_cubes_sim_ik")
    p.add_argument(
        "--vcodec", type=str, default="auto", help="Video codec for LeRobotDataset RGBEncoderConfig."
    )
    p.add_argument("--no-videos", action="store_true", help="Store raw PNG images instead of MP4 videos.")
    p.add_argument(
        "--dry-run",
        "--physics-only",
        dest="dry_run",
        action="store_true",
        help="Run physics-only verification without rendering images or writing dataset.",
    )
    p.add_argument("--max-attempts", type=int, default=None, help="Maximum seed attempts before stopping.")
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    summary = generate_demos(
        num_episodes=args.num_episodes,
        seed_start=args.seed_start,
        realism=args.realism,
        max_steps=args.max_steps,
        width=args.width,
        height=args.height,
        fps=args.fps,
        record_all_telemetry=not args.state_pos_only,
        task=args.task,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        use_videos=not args.no_videos,
        vcodec=args.vcodec,
        dry_run=args.dry_run,
        max_attempts=args.max_attempts,
        verbose=not args.quiet,
    )
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["episodes_succeeded"] >= args.num_episodes else 1


if __name__ == "__main__":
    raise SystemExit(main())
