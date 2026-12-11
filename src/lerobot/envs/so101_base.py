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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

SO101_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

SO101_TELEMETRY_GROUPS: tuple[str, ...] = (
    "pos",
    "vel",
    "load",
    "current",
    "voltage",
    "temperature",
    "moving",
    "status",
)

SO101_TELEMETRY_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{joint}.{group}" for group in SO101_TELEMETRY_GROUPS for joint in SO101_JOINT_NAMES
)


def lerobot_to_mujoco_qpos(q_deg: np.ndarray, jnt_range: np.ndarray | None = None) -> np.ndarray:
    """Convert 6-D LeRobot SO-101 state/action (5 arm angles in deg + gripper in [0..100]) to MuJoCo radians."""
    q_rad = np.deg2rad(np.asarray(q_deg[:6], dtype=np.float64).copy())
    q_rad[5] = np.deg2rad((float(q_deg[5]) - 12.0) * 2.2)
    if jnt_range is not None:
        q_rad = np.clip(q_rad, jnt_range[:6, 0], jnt_range[:6, 1])
    return q_rad


def mujoco_to_lerobot_qpos(q_rad: np.ndarray) -> np.ndarray:
    """Convert 6-D MuJoCo joint positions in radians to LeRobot SO-101 state (deg + [0..100] gripper)."""
    q_deg = np.rad2deg(np.asarray(q_rad[:6], dtype=np.float64).copy())
    q_deg[5] = q_deg[5] / 2.2 + 12.0
    return q_deg.astype(np.float32)


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Return unit quaternion [w, x, y, z] for small intrinsic XYZ Euler perturbation (radians)."""
    cx, sx = np.cos(0.5 * rx), np.sin(0.5 * rx)
    cy, sy = np.cos(0.5 * ry), np.sin(0.5 * ry)
    cz, sz = np.cos(0.5 * rz), np.sin(0.5 * rz)
    return np.array(
        [
            cx * cy * cz + sx * sy * sz,
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
        ],
        dtype=np.float64,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    out = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class SO101RealismConfig:
    """Configurable actuator physics, bench deployment mismatch, and visual domain randomization.

    Presets:
      - ``clean()``: Zero perturbations, ideal position servo (default baseline).
      - ``training_nominal()``: Realistic STS3215 lag, empirically measured ``shabby`` gravity
        droop, deadband, and sensor noise without unseen test-day calibration/lighting drift.
      - ``realistic_bench()``: Full deployment mismatch observed on physical ``shabby`` and in
        Cowling (arXiv:2611.00283v1): calibration offset (+/-5 deg), dimmer/shifted lighting,
        subtle white-balance/cube shade jitter, wrist-cam mount wobble, friction jitter, and lag.
      - ``domain_randomized()`` (``"domain_rand"``): ``realistic_bench()`` plus full visual domain
        randomization of cube colors, tabletop/cardboard surface tints, barriers, background props,
        and lighting color/direction.
    """

    servo_lag_alpha: float = 1.0
    gravity_droop_deg: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    deadband_deg: float = 0.0
    action_noise_std_deg: float = 0.0
    state_noise_std_deg: float = 0.0
    cal_offset_range_deg: float = 0.0
    brightness_range: tuple[float, float] = (1.0, 1.0)
    camera_pos_jitter_m: float = 0.0
    camera_quat_jitter_deg: float = 0.0
    cube_friction_range: tuple[float, float] | None = None
    # Visual domain randomization controls
    randomize_cube_colors: bool = False
    same_cube_color_when_randomized: bool = True
    cube_color_jitter: float = 0.0
    randomize_background: bool = False

    @classmethod
    def clean(cls) -> SO101RealismConfig:
        return cls()

    @classmethod
    def training_nominal(cls) -> SO101RealismConfig:
        return cls(
            servo_lag_alpha=0.60,
            # Empirically measured on physical shabby across 30 real episodes (state - action):
            # shoulder_lift +2.4 deg, elbow_flex +3.1 deg, wrist_flex +0.5 deg
            gravity_droop_deg=(0.0, 2.0, 2.5, 0.4, 0.0, 0.0),
            deadband_deg=0.35,
            action_noise_std_deg=0.12,
            state_noise_std_deg=0.12,
            cal_offset_range_deg=0.0,
            brightness_range=(0.95, 1.05),
            camera_pos_jitter_m=0.002,
            camera_quat_jitter_deg=0.5,
            cube_friction_range=(2.5, 3.2),
            cube_color_jitter=0.015,
        )

    @classmethod
    def realistic_bench(cls) -> SO101RealismConfig:
        return cls(
            servo_lag_alpha=0.55,
            gravity_droop_deg=(0.0, 2.4, 3.1, 0.5, 0.0, 0.0),
            deadband_deg=0.40,
            action_noise_std_deg=0.15,
            state_noise_std_deg=0.15,
            cal_offset_range_deg=5.0,
            brightness_range=(0.68, 1.15),
            camera_pos_jitter_m=0.006,
            camera_quat_jitter_deg=2.0,
            cube_friction_range=(1.8, 3.5),
            cube_color_jitter=0.04,
        )

    @classmethod
    def domain_randomized(cls) -> SO101RealismConfig:
        return cls(
            servo_lag_alpha=0.55,
            gravity_droop_deg=(0.0, 2.4, 3.1, 0.5, 0.0, 0.0),
            deadband_deg=0.40,
            action_noise_std_deg=0.15,
            state_noise_std_deg=0.15,
            cal_offset_range_deg=5.0,
            brightness_range=(0.68, 1.18),
            camera_pos_jitter_m=0.007,
            camera_quat_jitter_deg=2.5,
            cube_friction_range=(1.8, 3.5),
            randomize_cube_colors=True,
            same_cube_color_when_randomized=True,
            cube_color_jitter=0.05,
            randomize_background=True,
        )

    @classmethod
    def from_preset(cls, preset: str | SO101RealismConfig | None) -> SO101RealismConfig:
        if preset is None or preset == "clean":
            return cls.clean()
        if isinstance(preset, SO101RealismConfig):
            return preset
        if preset == "training_nominal":
            return cls.training_nominal()
        if preset == "realistic_bench":
            return cls.realistic_bench()
        if preset in ("domain_rand", "domain_randomized"):
            return cls.domain_randomized()
        raise ValueError(
            f"Unknown realism_preset={preset!r}; expected 'clean', 'training_nominal', "
            f"'realistic_bench', or 'domain_rand'."
        )


class SO101BaseMuJoCoEnv(gym.Env, ABC):
    """Shared MuJoCo base class for SO-101 wrist-camera tabletop manipulation tasks.

    Owns:
      - MJCF loading, cached multi-camera offscreen rendering, and jaw-pad/tip geometry handles.
      - STS3215 actuator realism (lag, gravity droop, deadband, noise) & episode-level domain
        mismatch (calibration drift, lighting/brightness shift, wrist-cam mount wobble, friction).
      - Optional 48-D simulated STS3215 telemetry matching ``--robot.record_all_telemetry=true``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        scene_xml_path: Path,
        *,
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
        task_instruction: str = "",
        realism: SO101RealismConfig | str | None = None,
        record_all_telemetry: bool = False,
        friction_geom_names: tuple[str, ...] = (),
        cube_geom_names: tuple[str, ...] = (),
        background_geom_prefixes: tuple[str, ...] = ("bg_", "barrier_", "stack_mat", "table", "box_"),
    ):
        super().__init__()
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"Unsupported reward_mode={reward_mode!r}; expected 'dense' or 'sparse'.")
        if not scene_xml_path.exists():
            raise FileNotFoundError(f"SO-101 MuJoCo scene XML not found at {scene_xml_path}")

        self.scene_xml_path = Path(scene_xml_path)
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.observation_width = int(observation_width)
        self.observation_height = int(observation_height)
        self.visualization_width = int(visualization_width)
        self.visualization_height = int(visualization_height)
        self.max_episode_steps = int(max_episode_steps)
        self.n_substeps = int(n_substeps)
        self.randomize = bool(randomize)
        self.reward_mode = reward_mode
        self.task = task_instruction
        self.task_description = task_instruction
        self.realism = SO101RealismConfig.from_preset(realism)
        self.record_all_telemetry = bool(record_all_telemetry)

        self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml_path))
        self.data = mujoco.MjData(self.model)
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        # Common robot handles
        self._fixed_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad")
        self._moving_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad")
        self._tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self._light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "overhead_light")

        # Save nominal model parameters for clean per-episode perturbation reset
        self._base_cam_pos = (
            self.model.cam_pos[self._wrist_cam_id].copy() if self._wrist_cam_id >= 0 else None
        )
        self._base_cam_quat = (
            self.model.cam_quat[self._wrist_cam_id].copy() if self._wrist_cam_id >= 0 else None
        )
        self._base_light_diffuse = (
            self.model.light_diffuse[self._light_id].copy() if self._light_id >= 0 else None
        )
        self._base_light_pos = self.model.light_pos[self._light_id].copy() if self._light_id >= 0 else None
        self._friction_geom_ids = [
            gid
            for name in friction_geom_names
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        ]
        self._base_geom_friction = {
            gid: self.model.geom_friction[gid].copy() for gid in self._friction_geom_ids
        }
        self._cube_geom_ids = [
            gid
            for name in (cube_geom_names or friction_geom_names)
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        ]
        self._bg_geom_ids: list[int] = []
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if any(gname.startswith(pref) for pref in background_geom_prefixes):
                self._bg_geom_ids.append(gid)
        self._base_geom_rgba = self.model.geom_rgba.copy()
        self._base_geom_matid = self.model.geom_matid.copy()
        self._base_mat_rgba = self.model.mat_rgba.copy()
        self._purple_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "purple_cube_mat")
        self._bg_mat_ids = [
            mid
            for mname in ("desk_surface_mat", "cardboard_floor_mat", "cardboard_wall_mat")
            if (mid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, mname)) >= 0
        ]

        # Per-episode realism state
        self._episode_cal_offset = np.zeros(5, dtype=np.float32)
        self._episode_brightness = 1.0
        self._filtered_ctrl_deg: np.ndarray | None = None

        self.action_space = gym.spaces.Box(
            low=np.array([-110.0, -100.0, -100.0, -95.0, -160.0, 0.0], dtype=np.float32),
            high=np.array([110.0, 100.0, 100.0, 95.0, 160.0, 100.0], dtype=np.float32),
            shape=(6,),
            dtype=np.float32,
        )

        state_dim = 48 if self.record_all_telemetry else 6
        if self.record_all_telemetry:
            low = np.full((state_dim,), -1e4, dtype=np.float32)
            high = np.full((state_dim,), 1e4, dtype=np.float32)
        else:
            low = np.array([-180.0, -180.0, -180.0, -180.0, -180.0, -20.0], dtype=np.float32)
            high = np.array([180.0, 180.0, 180.0, 180.0, 180.0, 120.0], dtype=np.float32)

        obs_spaces: dict[str, gym.Space] = {
            "agent_pos": gym.spaces.Box(low=low, high=high, shape=(state_dim,), dtype=np.float32),
        }
        if "pixels" in self.obs_type:
            obs_spaces["pixels"] = gym.spaces.Dict(
                {
                    "front": gym.spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height, self.observation_width, 3),
                        dtype=np.uint8,
                    )
                }
            )
        self.observation_space = gym.spaces.Dict(obs_spaces)
        self._step_count = 0
        self._episode_idx = 0

    def _ensure_renderer(self, width: int | None = None, height: int | None = None) -> mujoco.Renderer:
        w = int(width or self.observation_width)
        h = int(height or self.observation_height)
        key = (h, w)
        renderer = self._renderers.get(key)
        if renderer is None:
            renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._renderers[key] = renderer
        return renderer

    def render_camera(
        self,
        camera_name: str = "wrist_cam",
        *,
        width: int | None = None,
        height: int | None = None,
        apply_brightness: bool | None = None,
    ) -> np.ndarray:
        """Render any named camera in the scene (e.g. 'wrist_cam', 'overview_cam', 'top_cam')."""
        renderer = self._ensure_renderer(width=width, height=height)
        renderer.update_scene(self.data, camera=camera_name)
        img = renderer.render().copy()
        use_bright = (camera_name == "wrist_cam") if apply_brightness is None else apply_brightness
        if use_bright and self._episode_brightness != 1.0:
            img = np.clip(img.astype(np.float32) * self._episode_brightness, 0.0, 255.0).astype(np.uint8)
        return img

    def _render_camera(self, camera_name: str = "wrist_cam") -> np.ndarray:
        return self.render_camera(camera_name=camera_name)

    def compute_jaw_midpoint(self) -> np.ndarray:
        """Return 3-D world midpoint between fixed and moving gripper jaw pads."""
        p1 = self.data.geom_xpos[self._fixed_pad_id]
        p2 = self.data.geom_xpos[self._moving_pad_id]
        return (0.5 * (p1 + p2)).copy()

    def compute_jaw_gap(self) -> float:
        """Return Euclidean center-to-center distance (m) between jaw pads."""
        p1 = self.data.geom_xpos[self._fixed_pad_id]
        p2 = self.data.geom_xpos[self._moving_pad_id]
        return float(np.linalg.norm(p1 - p2))

    def _observed_pos_deg(self) -> np.ndarray:
        pos = mujoco_to_lerobot_qpos(self.data.qpos[:6])
        if np.any(self._episode_cal_offset != 0.0):
            pos[:5] = pos[:5] + self._episode_cal_offset
        if self.realism.state_noise_std_deg > 0.0:
            pos = pos + self.np_random.normal(0.0, self.realism.state_noise_std_deg, size=6).astype(
                np.float32
            )
        return pos.astype(np.float32)

    def get_full_telemetry(self) -> np.ndarray:
        """Synthesize 48-D STS3215 telemetry matching physical ``--robot.record_all_telemetry=true``.

        Layout (6 joints each): [pos, vel, load, current, voltage, temperature, moving, status].
        """
        pos = self._observed_pos_deg()
        vel_deg_s = np.rad2deg(self.data.qvel[:6]).astype(np.float32)
        vel_deg_s[5] = vel_deg_s[5] / 2.2
        forces = np.asarray(self.data.actuator_force[:6], dtype=np.float32)
        load_pct = np.clip((forces / 3.35) * 100.0, -100.0, 100.0).astype(np.float32)
        current_ma = (np.abs(forces) * 450.0 + 35.0).astype(np.float32)
        voltage_v = np.clip(12.0 - 0.0008 * current_ma, 10.5, 12.6).astype(np.float32)
        temp_c = np.full(6, 36.0, dtype=np.float32)
        moving = (np.abs(vel_deg_s) > 2.0).astype(np.float32)
        status = np.zeros(6, dtype=np.float32)
        return np.concatenate([pos, vel_deg_s, load_pct, current_ma, voltage_v, temp_c, moving, status])

    def _get_obs(self) -> dict[str, Any]:
        agent_pos = self.get_full_telemetry() if self.record_all_telemetry else self._observed_pos_deg()
        obs: dict[str, Any] = {"agent_pos": agent_pos}
        if "pixels" in self.obs_type:
            obs["pixels"] = {"front": self.render_camera("wrist_cam")}
        return obs

    def _apply_episode_realism(self, options: dict[str, Any] | None) -> None:
        opts = options or {}
        r = self.realism

        # Calibration offset on arm joints 0..4 (obs += cal, cmd -= cal)
        if "cal_offset_deg" in opts:
            co = np.asarray(opts["cal_offset_deg"], dtype=np.float32).reshape(-1)
            self._episode_cal_offset = (
                np.full(5, float(co[0]), dtype=np.float32) if co.size == 1 else co[:5].copy()
            )
        elif r.cal_offset_range_deg > 0.0:
            self._episode_cal_offset = self.np_random.uniform(
                -r.cal_offset_range_deg, r.cal_offset_range_deg, size=5
            ).astype(np.float32)
        else:
            self._episode_cal_offset = np.zeros(5, dtype=np.float32)

        # Brightness / lighting perturbation
        if "brightness_scale" in opts:
            self._episode_brightness = float(opts["brightness_scale"])
        elif r.brightness_range[0] != r.brightness_range[1]:
            self._episode_brightness = float(
                self.np_random.uniform(r.brightness_range[0], r.brightness_range[1])
            )
        else:
            self._episode_brightness = float(r.brightness_range[0])

        if self._light_id >= 0 and self._base_light_diffuse is not None:
            light_scale = float(np.clip(self._episode_brightness, 0.4, 1.5))
            tint = (
                self.np_random.uniform(0.88, 1.12, size=3)
                if r.randomize_background
                else np.ones(3, dtype=np.float64)
            )
            self.model.light_diffuse[self._light_id] = np.clip(
                self._base_light_diffuse * light_scale * tint, 0.05, 1.0
            )
            if self._base_light_pos is not None:
                lpos = self._base_light_pos.copy()
                if r.randomize_background:
                    lpos[:2] += self.np_random.uniform(-0.20, 0.20, size=2)
                self.model.light_pos[self._light_id] = lpos

        # Restore base visual materials/colors before applying optional visual domain randomization
        self.model.geom_rgba[:] = self._base_geom_rgba
        self.model.geom_matid[:] = self._base_geom_matid
        self.model.mat_rgba[:] = self._base_mat_rgba

        # Cube color randomization or subtle white-balance shade jitter
        if r.randomize_cube_colors and self._cube_geom_ids:
            shared_rgb = self.np_random.uniform(0.15, 0.88, size=3)
            for gid in self._cube_geom_ids:
                rgb = (
                    shared_rgb
                    if r.same_cube_color_when_randomized
                    else self.np_random.uniform(0.15, 0.88, size=3)
                )
                self.model.geom_matid[gid] = -1
                self.model.geom_rgba[gid, :3] = rgb
                self.model.geom_rgba[gid, 3] = 1.0
        elif r.cube_color_jitter > 0.0 and self._purple_mat_id >= 0:
            jitter = self.np_random.uniform(-r.cube_color_jitter, r.cube_color_jitter, size=3)
            self.model.mat_rgba[self._purple_mat_id, :3] = np.clip(
                self._base_mat_rgba[self._purple_mat_id, :3] + jitter, 0.15, 1.0
            )

        # Background / tabletop / barrier / clutter visual domain randomization
        if r.randomize_background:
            for mid in self._bg_mat_ids:
                tint = self.np_random.uniform(0.65, 1.25, size=3)
                self.model.mat_rgba[mid, :3] = np.clip(self._base_mat_rgba[mid, :3] * tint, 0.10, 1.0)
            for gid in self._bg_geom_ids:
                if self.model.geom_matid[gid] < 0:
                    shift = self.np_random.uniform(-0.22, 0.22, size=3)
                    self.model.geom_rgba[gid, :3] = np.clip(self._base_geom_rgba[gid, :3] + shift, 0.04, 0.96)

        # Wrist-camera mount pose jitter
        if self._wrist_cam_id >= 0 and self._base_cam_pos is not None and self._base_cam_quat is not None:
            pos = self._base_cam_pos.copy()
            quat = self._base_cam_quat.copy()
            if r.camera_pos_jitter_m > 0.0:
                pos += self.np_random.uniform(-r.camera_pos_jitter_m, r.camera_pos_jitter_m, size=3)
            if r.camera_quat_jitter_deg > 0.0:
                ang = np.deg2rad(
                    self.np_random.uniform(-r.camera_quat_jitter_deg, r.camera_quat_jitter_deg, size=3)
                )
                quat = _quat_mul(quat, _euler_xyz_to_quat(float(ang[0]), float(ang[1]), float(ang[2])))
            self.model.cam_pos[self._wrist_cam_id] = pos
            self.model.cam_quat[self._wrist_cam_id] = quat

        # Cube / object friction jitter
        for gid, base_fric in self._base_geom_friction.items():
            fric = base_fric.copy()
            if r.cube_friction_range is not None:
                fric[0] = float(self.np_random.uniform(r.cube_friction_range[0], r.cube_friction_range[1]))
            self.model.geom_friction[gid] = fric

    def _transform_action_for_physics(self, action_deg: np.ndarray) -> np.ndarray:
        """Apply calibration inverse, gravity droop, deadband, noise, and first-order STS3215 lag."""
        r = self.realism
        cmd = np.asarray(action_deg[:6], dtype=np.float32).copy()

        # Convert commanded calibrated target back to physical joint frame
        if np.any(self._episode_cal_offset != 0.0):
            cmd[:5] = cmd[:5] - self._episode_cal_offset

        # Static gravity droop bias under arm load
        droop = np.asarray(r.gravity_droop_deg, dtype=np.float32)
        if np.any(droop != 0.0):
            cmd = cmd + droop

        # Execution noise
        if r.action_noise_std_deg > 0.0:
            cmd = cmd + self.np_random.normal(0.0, r.action_noise_std_deg, size=6).astype(np.float32)

        # STS3215 deadband relative to current physical joint position
        if r.deadband_deg > 0.0:
            cur_deg = mujoco_to_lerobot_qpos(self.data.qpos[:6])
            delta = cmd - cur_deg
            mask = np.abs(delta) < r.deadband_deg
            cmd = np.where(mask, cur_deg, cmd)

        # First-order servo lag filter
        alpha = float(np.clip(r.servo_lag_alpha, 0.05, 1.0))
        if self._filtered_ctrl_deg is None or alpha >= 0.999:
            self._filtered_ctrl_deg = cmd.copy()
        else:
            self._filtered_ctrl_deg = (1.0 - alpha) * self._filtered_ctrl_deg + alpha * cmd
        return self._filtered_ctrl_deg

    @abstractmethod
    def _reset_scene(self, options: dict[str, Any] | None) -> None:
        """Populate ``self.data.qpos`` / ``self.data.ctrl`` for the robot and task objects."""

    @abstractmethod
    def _compute_reward_and_success(self) -> tuple[float, bool, dict[str, Any]]:
        """Compute ``(reward, is_success, info)`` for the current MuJoCo state."""

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        if self._step_count > 0:
            self._episode_idx += 1
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0
        self._filtered_ctrl_deg = None

        self._apply_episode_realism(options)
        self._reset_scene(options)
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self._filtered_ctrl_deg = mujoco_to_lerobot_qpos(self.data.qpos[:6])
        _, is_success, info = self._compute_reward_and_success()
        info["is_success"] = is_success
        info["episode_cal_offset_deg"] = self._episode_cal_offset.copy()
        info["episode_brightness_scale"] = self._episode_brightness
        return self._get_obs(), info

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_arr.shape[0] != 6:
            raise ValueError(f"Expected 6-D action for SO-101, got shape {action_arr.shape}")

        phys_cmd_deg = self._transform_action_for_physics(action_arr)
        self.data.ctrl[:6] = lerobot_to_mujoco_qpos(phys_cmd_deg, self.model.jnt_range)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        reward, is_success, info = self._compute_reward_and_success()
        terminated = bool(is_success)
        truncated = bool(self._step_count >= self.max_episode_steps)
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self) -> np.ndarray:
        return self.render_camera("wrist_cam")

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
