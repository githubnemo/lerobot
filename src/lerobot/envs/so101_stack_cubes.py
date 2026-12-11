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

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.envs.registration import registry as gym_registry

from .so101_base import SO101BaseMuJoCoEnv, SO101RealismConfig, lerobot_to_mujoco_qpos

STACK_SCENE_XML_PATH = Path(__file__).resolve().parent / "so101_assets" / "so101_stack_cubes_scene.xml"

DEFAULT_STACK_TASK_INSTRUCTION = "Pick up the purple cube and stack it on top of the other purple cube"

# Workspace mat top surface is at z=0.025; cube half-size is 0.019 m (3.8 cm cubes -> center z=0.044)
TABLE_Z = 0.025
CUBE_HALF_SIZE = 0.019
CUBE_REST_Z = TABLE_Z + CUBE_HALF_SIZE

# Representative start poses from Orellius/so101_stack_cubes_full_telemetry (deg + [0..100] gripper)
STACK_START_POSES_DEG = np.array(
    [
        [3.7, -22.7, 83.3, 4.3, -102.5, 1.4],
        [-0.3, -86.7, 88.2, 71.1, -53.4, 17.7],
        [5.4, -95.0, 94.0, 72.0, -88.0, 2.0],
        [-15.0, -60.0, 88.0, 35.0, -90.0, 10.0],
    ],
    dtype=np.float32,
)

# Deterministic evaluation layouts: (cube_top_xy, cube_base_xy) in robot base frame (meters)
STACK_EVAL_LAYOUTS: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (
    ((0.320, -0.095), (0.195, 0.075)),
    ((0.320, -0.020), (0.190, 0.110)),
    ((0.285, -0.075), (0.235, 0.085)),
    ((0.330, 0.070), (0.310, -0.105)),
    ((0.290, -0.030), (0.180, -0.085)),
    ((0.270, 0.065), (0.295, -0.065)),
)


class SO101StackCubesEnv(SO101BaseMuJoCoEnv):
    """MuJoCo environment for the SO-101 wrist-camera Two-Cube Stacking task.

    Mirrors ``Orellius/so101_stack_cubes_full_telemetry``: pick ``cube_top`` (red) and stack it
    stably on top of ``cube_base`` (blue). Supports clean, training_nominal, and realistic_bench
    presets plus explicit cube/pose overrides for real-to-sim trajectory replay.
    """

    def __init__(
        self,
        obs_type: str = "pixels_agent_pos",
        render_mode: str = "rgb_array",
        observation_width: int = 640,
        observation_height: int = 480,
        visualization_width: int = 640,
        visualization_height: int = 480,
        max_episode_steps: int = 600,
        n_substeps: int = 16,
        randomize: bool = False,
        reward_mode: str = "sparse",
        task_instruction: str = DEFAULT_STACK_TASK_INSTRUCTION,
        realism: SO101RealismConfig | str | None = None,
        record_all_telemetry: bool = False,
        settle_steps_required: int = 5,
    ):
        super().__init__(
            STACK_SCENE_XML_PATH,
            obs_type=obs_type,
            render_mode=render_mode,
            observation_width=observation_width,
            observation_height=observation_height,
            visualization_width=visualization_width,
            visualization_height=visualization_height,
            max_episode_steps=max_episode_steps,
            n_substeps=n_substeps,
            randomize=randomize,
            reward_mode=reward_mode,
            task_instruction=task_instruction,
            realism=realism,
            record_all_telemetry=record_all_telemetry,
            friction_geom_names=("cube_top_geom", "cube_base_geom"),
            cube_geom_names=("cube_top_geom", "cube_base_geom"),
        )
        self._cube_top_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_top")
        self._cube_base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_base")
        self._cube_top_qadr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_top_joint")]
        )
        self._cube_base_qadr = int(
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_base_joint")
            ]
        )
        self._cube_top_vadr = int(
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_top_joint")]
        )
        self._cube_base_vadr = int(
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_base_joint")]
        )
        self._settle_steps_required = max(1, int(settle_steps_required))
        self._stable_stack_steps = 0

    def _sample_non_overlapping_cubes(self) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(50):
            top_xy = self.np_random.uniform(low=[0.20, -0.12], high=[0.34, 0.11])
            base_xy = self.np_random.uniform(low=[0.18, -0.12], high=[0.33, 0.12])
            if float(np.linalg.norm(top_xy - base_xy)) >= 0.085:
                return (
                    np.array([top_xy[0], top_xy[1], CUBE_REST_Z], dtype=np.float64),
                    np.array([base_xy[0], base_xy[1], CUBE_REST_Z], dtype=np.float64),
                )
        top_xy, base_xy = STACK_EVAL_LAYOUTS[0]
        return (
            np.array([top_xy[0], top_xy[1], CUBE_REST_Z], dtype=np.float64),
            np.array([base_xy[0], base_xy[1], CUBE_REST_Z], dtype=np.float64),
        )

    def _reset_scene(self, options: dict[str, Any] | None) -> None:
        opts = options or {}
        self._stable_stack_steps = 0

        if "start_pose_deg" in opts:
            start_deg = np.asarray(opts["start_pose_deg"][:6], dtype=np.float32).copy()
        elif self.randomize:
            pose_idx = int(self.np_random.integers(0, len(STACK_START_POSES_DEG)))
            start_deg = STACK_START_POSES_DEG[pose_idx].copy()
            start_deg[:5] += self.np_random.uniform(-3.0, 3.0, size=5).astype(np.float32)
        else:
            start_deg = STACK_START_POSES_DEG[self._episode_idx % len(STACK_START_POSES_DEG)].copy()

        if "cube_top_pos" in opts and "cube_base_pos" in opts:
            top_pos = np.asarray(opts["cube_top_pos"], dtype=np.float64).copy()
            base_pos = np.asarray(opts["cube_base_pos"], dtype=np.float64).copy()
            top_yaw = float(opts.get("cube_top_yaw", 0.0))
            base_yaw = float(opts.get("cube_base_yaw", 0.0))
        elif self.randomize:
            top_pos, base_pos = self._sample_non_overlapping_cubes()
            top_yaw = float(self.np_random.uniform(-np.pi / 4, np.pi / 4))
            base_yaw = float(self.np_random.uniform(-np.pi / 4, np.pi / 4))
        else:
            top_xy, base_xy = STACK_EVAL_LAYOUTS[self._episode_idx % len(STACK_EVAL_LAYOUTS)]
            top_pos = np.array([top_xy[0], top_xy[1], CUBE_REST_Z], dtype=np.float64)
            base_pos = np.array([base_xy[0], base_xy[1], CUBE_REST_Z], dtype=np.float64)
            top_yaw = 0.0
            base_yaw = 0.0

        q_init = lerobot_to_mujoco_qpos(start_deg, self.model.jnt_range)
        self.data.qpos[:6] = q_init
        self.data.ctrl[:6] = q_init

        self.data.qpos[self._cube_top_qadr : self._cube_top_qadr + 3] = top_pos
        self.data.qpos[self._cube_top_qadr + 3 : self._cube_top_qadr + 7] = [
            np.cos(0.5 * top_yaw),
            0.0,
            0.0,
            np.sin(0.5 * top_yaw),
        ]
        self.data.qpos[self._cube_base_qadr : self._cube_base_qadr + 3] = base_pos
        self.data.qpos[self._cube_base_qadr + 3 : self._cube_base_qadr + 7] = [
            np.cos(0.5 * base_yaw),
            0.0,
            0.0,
            np.sin(0.5 * base_yaw),
        ]

    def _compute_reward_and_success(self) -> tuple[float, bool, dict[str, Any]]:
        top_pos = self.data.xpos[self._cube_top_body_id].copy()
        base_pos = self.data.xpos[self._cube_base_body_id].copy()
        jaw_mid = self.compute_jaw_midpoint()
        jaw_gap = self.compute_jaw_gap()

        # Both cubes are visually identical matte purple, so grasp, lift, alignment,
        # and stacking are evaluated symmetrically (either cube on top of the other).
        dist_to_top = float(np.linalg.norm(jaw_mid - top_pos))
        dist_to_base = float(np.linalg.norm(jaw_mid - base_pos))
        dist_to_nearest = min(dist_to_top, dist_to_base)
        xy_align = float(np.linalg.norm(top_pos[:2] - base_pos[:2]))

        if top_pos[2] >= base_pos[2]:
            hi_pos, lo_pos = top_pos, base_pos
            dist_to_hi = dist_to_top
            hi_vadr = self._cube_top_vadr
        else:
            hi_pos, lo_pos = base_pos, top_pos
            dist_to_hi = dist_to_base
            hi_vadr = self._cube_base_vadr

        dz = float(hi_pos[2] - lo_pos[2])
        hi_speed = float(np.linalg.norm(self.data.qvel[hi_vadr : hi_vadr + 3]))

        is_grasped = bool(dist_to_nearest < 0.036 and jaw_gap < 0.056)
        is_lifted = bool(
            (top_pos[2] > (CUBE_REST_Z + 0.018) and dist_to_top < 0.050)
            or (base_pos[2] > (CUBE_REST_Z + 0.018) and dist_to_base < 0.050)
        )
        # Released / resting stably on top of the other cube:
        # expected dz == 2 * CUBE_HALF_SIZE == 0.038 m; allow small tilt/settling tolerance
        gripper_clear = bool(dist_to_hi > 0.042 or jaw_gap > 0.050)
        stacked_now = bool(
            xy_align <= 0.028
            and (2.0 * CUBE_HALF_SIZE - 0.008) <= dz <= (2.0 * CUBE_HALF_SIZE + 0.012)
            and lo_pos[2] <= (CUBE_REST_Z + 0.012)
            and hi_speed < 0.12
            and gripper_clear
        )
        if stacked_now:
            self._stable_stack_steps += 1
        else:
            self._stable_stack_steps = 0

        is_success = bool(self._stable_stack_steps >= self._settle_steps_required)

        reach_r = 0.20 * float(np.clip(1.0 - dist_to_nearest / 0.35, 0.0, 1.0))
        lift_r = 0.25 if is_lifted else 0.0
        align_r = (
            0.35 * float(np.clip(1.0 - xy_align / 0.30, 0.0, 1.0))
            if hi_pos[2] > (CUBE_REST_Z + 0.012)
            else 0.0
        )
        place_r = 0.20 if stacked_now else 0.0
        dense_reward = 1.0 if is_success else min(0.95, reach_r + lift_r + align_r + place_r)
        reward = (1.0 if is_success else 0.0) if self.reward_mode == "sparse" else dense_reward

        info = {
            "is_success": is_success,
            "is_stacked_now": stacked_now,
            "stable_stack_steps": self._stable_stack_steps,
            "cube_top_pos": top_pos,
            "cube_base_pos": base_pos,
            "dist_to_cube": dist_to_nearest,
            "xy_align_m": xy_align,
            "dz_m": dz,
            "is_grasped": is_grasped,
            "is_lifted": is_lifted,
            "dense_reward": dense_reward,
            "sparse_reward": 1.0 if is_success else 0.0,
            "metrics": {
                "dense_reward": float(dense_reward),
                "sparse_reward": 1.0 if is_success else 0.0,
            },
        }
        return reward, is_success, info


if "lerobot/SO101StackCubes-v0" not in gym_registry:
    gym.register(
        id="lerobot/SO101StackCubes-v0",
        entry_point="lerobot.envs.so101_stack_cubes:SO101StackCubesEnv",
        kwargs={"reward_mode": "dense"},
    )

if "lerobot/SO101StackCubesSparse-v0" not in gym_registry:
    gym.register(
        id="lerobot/SO101StackCubesSparse-v0",
        entry_point="lerobot.envs.so101_stack_cubes:SO101StackCubesEnv",
        kwargs={"reward_mode": "sparse"},
    )
