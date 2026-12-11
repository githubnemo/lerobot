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

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

mujoco = pytest.importorskip("mujoco")

from lerobot.envs.factory import make_env_config
from lerobot.envs.so101_base import (
    SO101_TELEMETRY_FEATURE_NAMES,
    SO101RealismConfig,
)
from lerobot.envs.so101_cube_box import SO101CubeBoxEnv
from lerobot.envs.so101_stack_cubes import CUBE_HALF_SIZE, CUBE_REST_Z, SO101StackCubesEnv
from lerobot.policies.vam.robustness import slice_state_features

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "video_vam"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_mujoco_mismatch import MismatchConfig, run_mismatch_eval
from real_to_sim_replay import detect_grasp_release_window
from teleop_sim_so101 import RawJointTeleopController


def test_so101_env_configs_and_gym_registration():
    cfg_box = make_env_config("so101_cube_box", realism="realistic_bench", record_all_telemetry=False)
    cfg_stack = make_env_config("so101_stack_cubes", realism="realistic_bench", record_all_telemetry=True)

    assert cfg_box.gym_id == "lerobot/SO101CubeBox-v0"
    assert cfg_box.features["agent_pos"].shape == (6,)
    assert cfg_stack.gym_id == "lerobot/SO101StackCubesSparse-v0"
    assert cfg_stack.features["agent_pos"].shape == (48,)
    assert len(SO101_TELEMETRY_FEATURE_NAMES) == 48

    env = gym.make(
        "lerobot/SO101StackCubesSparse-v0",
        observation_width=160,
        observation_height=120,
        realism="training_nominal",
    )
    obs, info = env.reset(seed=0)
    assert obs["agent_pos"].shape == (6,)
    assert obs["pixels"]["front"].shape == (120, 160, 3)
    assert "is_success" in info
    env.close()


def test_realism_perturbations_and_48d_telemetry_slicing():
    env = SO101StackCubesEnv(
        observation_width=160,
        observation_height=120,
        randomize=True,
        realism=SO101RealismConfig.realistic_bench(),
        record_all_telemetry=True,
    )
    try:
        obs, info = env.reset(seed=123)
        assert obs["agent_pos"].shape == (48,)
        assert np.any(info["episode_cal_offset_deg"] != 0.0)
        assert 0.65 <= info["episode_brightness_scale"] <= 1.20

        # Verify 48-D simulated telemetry slices cleanly with our shared robustness module
        st = torch.from_numpy(obs["agent_pos"]).unsqueeze(0)
        assert slice_state_features(st, "pos").shape == (1, 6)
        assert slice_state_features(st, "pos_vel_load_curr").shape == (1, 24)
        assert slice_state_features(st, "all").shape == (1, 48)

        # Verify both wrist_cam and world-fixed overview_cam render cleanly
        overview = env.render_camera("overview_cam", width=160, height=120)
        assert overview.shape == (120, 160, 3)
        assert overview.dtype == np.uint8

        obs2, reward, term, trunc, info2 = env.step(obs["agent_pos"][:6])
        assert obs2["agent_pos"].shape == (48,)
        assert not term and not trunc
        assert reward == 0.0
    finally:
        env.close()


def test_domain_rand_randomizes_cubes_and_background_and_restores_cleanly():
    dr_env = SO101StackCubesEnv(
        observation_width=160,
        observation_height=120,
        randomize=False,
        realism="domain_rand",
    )
    try:
        obs1, _ = dr_env.reset(seed=10)
        rgba1 = dr_env.model.geom_rgba[dr_env._cube_geom_ids[0], :3].copy()
        mat1 = dr_env.model.mat_rgba[dr_env._bg_mat_ids[0], :3].copy()
        obs2, _ = dr_env.reset(seed=99)
        rgba2 = dr_env.model.geom_rgba[dr_env._cube_geom_ids[0], :3].copy()
        mat2 = dr_env.model.mat_rgba[dr_env._bg_mat_ids[0], :3].copy()
        assert not np.allclose(rgba1, rgba2), "domain_rand should randomize cube colors across episodes"
        assert not np.allclose(mat1, mat2), "domain_rand should randomize background/cardboard tints"
        assert not np.array_equal(obs1["pixels"]["front"], obs2["pixels"]["front"])
    finally:
        dr_env.close()


def test_stack_cubes_sparse_reward_triggers_when_stably_stacked():
    env = SO101StackCubesEnv(
        obs_type="agent_pos",
        reward_mode="sparse",
        realism="clean",
        settle_steps_required=2,
    )
    try:
        base_xy = (0.24, 0.06)
        # Spawn cube_top directly on top of cube_base with the arm parked away
        obs, info = env.reset(
            seed=0,
            options={
                "start_pose_deg": np.array([-30.0, -70.0, 80.0, 50.0, -90.0, 40.0], dtype=np.float32),
                "cube_base_pos": [base_xy[0], base_xy[1], CUBE_REST_Z],
                "cube_top_pos": [base_xy[0], base_xy[1], CUBE_REST_Z + 2.0 * CUBE_HALF_SIZE + 0.001],
            },
        )
        assert not info["is_success"]
        # Step 3 times so cube_top settles stably on cube_base
        succeeded = False
        for _ in range(5):
            obs, reward, terminated, _trunc, info = env.step(obs["agent_pos"][:6])
            if terminated and reward == 1.0:
                succeeded = True
                break
        assert succeeded, f"Expected sparse stack success, last info={info}"

        # Reverse order: cube_base stacked symmetrically on top of cube_top -> MUST also succeed!
        obs, info = env.reset(
            seed=2,
            options={
                "start_pose_deg": np.array([-30.0, -70.0, 80.0, 50.0, -90.0, 40.0], dtype=np.float32),
                "cube_top_pos": [base_xy[0], base_xy[1], CUBE_REST_Z],
                "cube_base_pos": [base_xy[0], base_xy[1], CUBE_REST_Z + 2.0 * CUBE_HALF_SIZE + 0.001],
            },
        )
        succeeded_rev = False
        for _ in range(5):
            obs, reward, terminated, _trunc, info = env.step(obs["agent_pos"][:6])
            if terminated and reward == 1.0:
                succeeded_rev = True
                break
        assert succeeded_rev, f"Expected symmetric reverse sparse stack success, last info={info}"

        # Spawn cubes apart -> must NOT succeed
        obs, info = env.reset(
            seed=1,
            options={
                "cube_base_pos": [0.20, 0.08, CUBE_REST_Z],
                "cube_top_pos": [0.32, -0.08, CUBE_REST_Z],
            },
        )
        _, reward, terminated, _, info = env.step(obs["agent_pos"][:6])
        assert not terminated and reward == 0.0 and not info["is_success"]
    finally:
        env.close()


def test_cube_box_env_backwards_compatibility():
    env = SO101CubeBoxEnv(
        observation_width=160,
        observation_height=120,
        randomize=False,
        reward_mode="dense",
    )
    try:
        obs, info = env.reset(seed=0)
        assert obs["agent_pos"].shape == (6,)
        assert obs["pixels"]["front"].shape == (120, 160, 3)
        obs2, reward, term, trunc, info2 = env.step(obs["agent_pos"])
        assert 0.0 <= reward <= 1.0
        assert not term and not trunc
        assert "dist_to_cube" in info2
    finally:
        env.close()


def test_real_to_sim_grasp_release_detection_both_modes():
    n = 120
    # Mode 1: pinch_delta (obs_grip stays ~23 while action_grip drops to ~8)
    states = np.zeros((n, 6), dtype=np.float32)
    actions = np.zeros((n, 6), dtype=np.float32)
    states[:, 5] = 35.0
    actions[:, 5] = 35.0
    states[30:90, 5] = 23.0
    actions[30:90, 5] = 8.0
    tg, tr, mode = detect_grasp_release_window(states, actions)
    assert mode == "pinch_delta"
    assert 25 <= tg <= 35
    assert 85 <= tr <= 95

    # Mode 2: gripper_slope fallback (no pinch error, just open -> close -> open)
    states2 = actions.copy()
    tg2, tr2, mode2 = detect_grasp_release_window(states2, actions)
    assert mode2 == "gripper_slope"
    assert 20 <= tg2 <= 40
    assert 80 <= tr2 <= 100


def test_raw_joint_teleop_controller_keyboard_and_mouse():
    ctrl = RawJointTeleopController()
    ctrl.reset_target(np.array([0.0, -30.0, 45.0, 20.0, -50.0, 36.0], dtype=np.float32))

    # Speed preset + keyboard raw joint deltas
    assert ctrl.handle_key(ord("3")) is None
    assert ctrl.step_deg == 7.0
    ctrl.handle_key(ord("d"))
    assert ctrl.target_deg[0] == pytest.approx(7.0)
    ctrl.handle_key(ord("w"))
    assert ctrl.target_deg[1] == pytest.approx(-23.0)
    ctrl.handle_key(ord(" "))
    assert ctrl.target_deg[5] == pytest.approx(ctrl.gripper_closed_val)
    ctrl.handle_key(ord(" "))
    assert ctrl.target_deg[5] == pytest.approx(ctrl.gripper_open_val)

    # Raw mouse drags (zero IK)
    prev_pan, prev_lift = float(ctrl.target_deg[0]), float(ctrl.target_deg[1])
    ctrl.handle_mouse_drag("primary", dx_px=20.0, dy_px=-10.0)
    assert ctrl.target_deg[0] > prev_pan
    assert ctrl.target_deg[1] > prev_lift

    prev_roll, prev_elbow = float(ctrl.target_deg[4]), float(ctrl.target_deg[2])
    ctrl.handle_mouse_drag("secondary", dx_px=-20.0, dy_px=15.0)
    assert ctrl.target_deg[4] < prev_roll
    assert ctrl.target_deg[2] > prev_elbow

    prev_wf = float(ctrl.target_deg[3])
    ctrl.handle_mouse_wheel(2.0)
    assert ctrl.target_deg[3] == pytest.approx(prev_wf + 6.0)

    # Session controls
    assert ctrl.handle_key(ord("p")) is None and ctrl.paused is True
    assert ctrl.handle_key(ord("n")) == "save"
    assert ctrl.handle_key(ord("r")) == "discard"
    assert ctrl.handle_key(ord("q")) == "quit"


def test_eval_mujoco_mismatch_runs_on_real_stack_cubes_env():
    def dummy_policy(rgb_win: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # Hold pose with slight pan movement to test initiation + dict pixel handling
        b = state.shape[0]
        target = state[:, :6].clone()
        target[:, 0] = target[:, 0] + 10.0
        return target.unsqueeze(1).repeat(1, 8, 1)

    report = run_mismatch_eval(
        dummy_policy,
        lambda: SO101StackCubesEnv(
            obs_type="pixels_agent_pos",
            observation_width=160,
            observation_height=120,
            randomize=True,
            reward_mode="sparse",
            realism="realistic_bench",
        ),
        num_episodes=2,
        cfg=MismatchConfig(
            cal_offset_deg=5.0,
            brightness_scale=0.7,
            eval_fps=10,
            sim_latency_ms=200.0,
            execution_horizon=4,
            history_size=3,
            max_steps=8,
            seed=7,
        ),
    )
    assert report.num_episodes == 2
    assert report.mean_steps == 8.0
    assert report.initiation_rate == 1.0
