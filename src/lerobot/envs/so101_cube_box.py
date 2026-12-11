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

from .so101_base import (
    SO101BaseMuJoCoEnv,
    SO101RealismConfig,
    lerobot_to_mujoco_qpos,
    mujoco_to_lerobot_qpos,
)

SCENE_XML_PATH = Path(__file__).resolve().parent / "so101_assets" / "so101_cube_box_scene.xml"

DEFAULT_TASK_INSTRUCTION = "Grab the purple cube and put it into the cardboard box, ignore the other objects"

# Initial joint states (in LeRobot SO-101 degrees + [0..100] gripper units) representative of Orellius/so101_sort_cubes_no_top
START_POSES_DEG = np.array(
    [
        [-0.1, -22.2, 30.0, 52.1, -99.2, 3.1],
        [-1.5, -83.6, 93.6, 74.1, -55.0, 4.0],
        [1.1, -75.2, 80.5, 65.5, -53.8, 8.0],
        [-3.1, -86.8, 90.7, 76.6, -53.9, 10.3],
    ],
    dtype=np.float32,
)

# Representative cube spawn positions on the desk (in meters, robot base frame; 3.8 cm cube on z=0.010 desk -> z=0.029)
CUBE_REST_Z = 0.029
CUBE_SPAWN_POSITIONS = np.array(
    [
        [0.312, -0.057, CUBE_REST_Z],
        [0.275, -0.020, CUBE_REST_Z],
        [0.255, 0.035, CUBE_REST_Z],
        [0.300, 0.015, CUBE_REST_Z],
    ],
    dtype=np.float64,
)

BOX_CENTER_XY = np.array([0.185, -0.320], dtype=np.float64)
BOX_HALF_SIZE_XY = 0.095

__all__ = [
    "BOX_CENTER_XY",
    "BOX_HALF_SIZE_XY",
    "CUBE_SPAWN_POSITIONS",
    "DEFAULT_TASK_INSTRUCTION",
    "SCENE_XML_PATH",
    "SO101CubeBoxEnv",
    "START_POSES_DEG",
    "lerobot_to_mujoco_qpos",
    "mujoco_to_lerobot_qpos",
]


class SO101CubeBoxEnv(SO101BaseMuJoCoEnv):
    """MuJoCo digital-twin environment for the SO-101 wrist-camera 'Cube to Cardboard Box' task."""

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
        reward_mode: str = "dense",
        task_instruction: str = DEFAULT_TASK_INSTRUCTION,
        realism: SO101RealismConfig | str | None = None,
        record_all_telemetry: bool = False,
    ):
        super().__init__(
            SCENE_XML_PATH,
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
            friction_geom_names=("cube_geom",),
            cube_geom_names=("cube_geom", "bg_dist_cube1", "bg_dist_cube2"),
        )
        self._cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
        self._box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cardboard_box")
        self._base_box_pos = self.model.body_pos[self._box_body_id].copy()
        self._box_center_xy = BOX_CENTER_XY.copy()

    def _reset_scene(self, options: dict[str, Any] | None) -> None:
        opts = options or {}

        if "start_pose_deg" in opts:
            start_deg = np.asarray(opts["start_pose_deg"][:6], dtype=np.float32).copy()
        elif self.randomize:
            pose_idx = int(self.np_random.integers(0, len(START_POSES_DEG)))
            start_deg = START_POSES_DEG[pose_idx].copy()
            start_deg[:5] += self.np_random.uniform(-2.0, 2.0, size=5).astype(np.float32)
        else:
            idx = self._episode_idx % len(CUBE_SPAWN_POSITIONS)
            start_deg = START_POSES_DEG[0 if idx == 0 else (idx % len(START_POSES_DEG))].copy()

        if "cube_pos" in opts:
            cube_pos = np.asarray(opts["cube_pos"], dtype=np.float64).copy()
            cube_yaw = float(opts.get("cube_yaw", 0.0))
        elif self.randomize:
            cube_xy = self.np_random.uniform(low=[0.24, -0.06], high=[0.335, 0.04])
            cube_pos = np.array([cube_xy[0], cube_xy[1], CUBE_REST_Z], dtype=np.float64)
            cube_yaw = float(self.np_random.uniform(-np.pi / 4, np.pi / 4))
        else:
            idx = self._episode_idx % len(CUBE_SPAWN_POSITIONS)
            cube_pos = CUBE_SPAWN_POSITIONS[idx].copy()
            cube_yaw = 0.0

        if "box_xy" in opts:
            bxy = np.asarray(opts["box_xy"], dtype=np.float64)
            self.model.body_pos[self._box_body_id] = np.array([bxy[0], bxy[1], self._base_box_pos[2]])
            self._box_center_xy = bxy[:2].copy()
        else:
            self.model.body_pos[self._box_body_id] = self._base_box_pos.copy()
            self._box_center_xy = BOX_CENTER_XY.copy()

        q_init = lerobot_to_mujoco_qpos(start_deg, self.model.jnt_range)
        self.data.qpos[:6] = q_init
        self.data.ctrl[:6] = q_init

        # Freejoint for target_cube is at qpos[6:13] = [x, y, z, qw, qx, qy, qz]
        self.data.qpos[6:9] = cube_pos
        self.data.qpos[9:13] = [np.cos(0.5 * cube_yaw), 0.0, 0.0, np.sin(0.5 * cube_yaw)]

    def _compute_reward_and_success(self) -> tuple[float, bool, dict[str, Any]]:
        cube_pos = self.data.xpos[self._cube_body_id].copy()
        jaw_mid = self.compute_jaw_midpoint()

        dist_to_cube = float(np.linalg.norm(jaw_mid - cube_pos))
        reach_reward = 0.25 * float(np.clip(1.0 - dist_to_cube / 0.35, 0.0, 1.0))

        is_lifted = bool(cube_pos[2] > 0.042 and dist_to_cube < 0.045)
        lift_reward = 0.25 if is_lifted else 0.0

        dist_to_box_xy = float(np.linalg.norm(cube_pos[:2] - self._box_center_xy))
        transport_reward = (
            0.25 * float(np.clip(1.0 - dist_to_box_xy / 0.40, 0.0, 1.0)) if cube_pos[2] > 0.038 else 0.0
        )

        in_box_x = abs(cube_pos[0] - self._box_center_xy[0]) <= BOX_HALF_SIZE_XY
        in_box_y = abs(cube_pos[1] - self._box_center_xy[1]) <= BOX_HALF_SIZE_XY
        in_box_z = 0.015 <= cube_pos[2] <= 0.135
        is_success = bool(in_box_x and in_box_y and in_box_z)

        dense_reward = 1.0 if is_success else (reach_reward + lift_reward + transport_reward)
        reward = (1.0 if is_success else 0.0) if self.reward_mode == "sparse" else dense_reward
        info = {
            "is_success": is_success,
            "cube_pos": cube_pos,
            "dist_to_cube": dist_to_cube,
            "is_lifted": is_lifted,
            "dense_reward": dense_reward,
            "sparse_reward": 1.0 if is_success else 0.0,
            "metrics": {
                "dense_reward": float(dense_reward),
                "sparse_reward": 1.0 if is_success else 0.0,
            },
        }
        return reward, is_success, info


if "lerobot/SO101CubeBox-v0" not in gym_registry:
    gym.register(
        id="lerobot/SO101CubeBox-v0",
        entry_point="lerobot.envs.so101_cube_box:SO101CubeBoxEnv",
    )

if "lerobot/SO101CubeBoxSparse-v0" not in gym_registry:
    gym.register(
        id="lerobot/SO101CubeBoxSparse-v0",
        entry_point="lerobot.envs.so101_cube_box:SO101CubeBoxEnv",
        kwargs={"reward_mode": "sparse"},
    )
