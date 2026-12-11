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

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

mujoco = pytest.importorskip("mujoco")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.envs.so101_base import SO101_JOINT_NAMES, SO101_TELEMETRY_FEATURE_NAMES  # noqa: E402
from lerobot.envs.so101_stack_cubes import SO101StackCubesEnv  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "video_vam"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_sim_stack_demos import (  # noqa: E402
    DEFAULT_SEED_START,
    DEFAULT_STACK_DEMO_TASK,
    SO101StackIKController,
    _build_cli,
    generate_demos,
    main,
)


def test_scripted_ik_physics_success_across_12_training_nominal_seeds():
    """Verify >= 80% physics stack success across 12 randomized training_nominal seeds (5000..5011)."""
    env = SO101StackCubesEnv(
        obs_type="agent_pos",
        max_episode_steps=500,
        randomize=True,
        reward_mode="sparse",
        realism="training_nominal",
        record_all_telemetry=True,
    )
    controller = SO101StackIKController(env.model)
    results = []
    try:
        for seed in range(5000, 5012):
            res, _start_pose, actions, _frames = controller.rollout_episode(
                env,
                seed=seed,
                record_frames=False,
            )
            results.append(res)
            assert len(actions) == res.num_frames
            assert 0 < res.num_frames <= 500
    finally:
        env.close()

    n_success = sum(1 for r in results if r.is_success)
    success_rate = n_success / len(results)
    assert success_rate >= 0.80, (
        f"Expected >= 80% stack success on seeds 5000..5011, got {n_success}/{len(results)} "
        f"({success_rate * 100:.1f}%): {results}"
    )

    # Verify both cubes are selected symmetrically and diverse start pose categories are exercised
    picked_cubes = {r.picked_cube for r in results}
    start_categories = {r.start_category for r in results}
    assert picked_cubes == {"cube_top", "cube_base"}
    assert len(start_categories) >= 3


def test_cli_defaults_and_physics_only_flag(tmp_path: Path):
    """Verify CLI defaults (seed_start=5000, training_nominal, task) and --physics-only dry run."""
    args = _build_cli().parse_args([])
    assert args.seed_start == DEFAULT_SEED_START == 5000
    assert args.num_episodes == 280
    assert args.realism == "training_nominal"
    assert args.task == DEFAULT_STACK_DEMO_TASK == "Stack the cubes on top of each other"
    assert not args.state_pos_only
    assert not args.dry_run

    summary_path = tmp_path / "summary.json"
    rc = main(
        [
            "--physics-only",
            "--num-episodes",
            "3",
            "--seed-start",
            "5050",
            "--summary-json",
            str(summary_path),
            "--quiet",
        ]
    )
    assert rc == 0
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["dry_run"] is True
    assert summary["episodes_succeeded"] == 3
    assert summary["seed_start"] == 5050
    assert summary["median_episode_length"] > 0


def test_export_lerobot_v3_dataset_schema(tmp_path: Path):
    """Export 2 verified episodes to tmp_path and validate exact LeRobot v3 schema."""
    out_dir = tmp_path / "so101_stack_cubes_sim_ik_test"
    repo_id = "local/so101_stack_cubes_sim_ik_test"

    summary = generate_demos(
        num_episodes=2,
        seed_start=5000,
        realism="training_nominal",
        max_steps=500,
        width=640,
        height=480,
        fps=30,
        record_all_telemetry=True,
        task=DEFAULT_STACK_DEMO_TASK,
        output_dir=out_dir,
        repo_id=repo_id,
        use_videos=False,
        dry_run=False,
        verbose=False,
    )
    assert summary["episodes_succeeded"] == 2
    assert summary["success_rate"] >= 0.5

    info = json.loads((out_dir / "meta" / "info.json").read_text())
    assert info["fps"] == 30
    assert info["robot_type"] == "so101_follower"
    assert info["total_episodes"] == 2
    assert info["features"]["observation.state"]["shape"] == [48]
    assert info["features"]["observation.state"]["names"] == list(SO101_TELEMETRY_FEATURE_NAMES)
    assert info["features"]["action"]["shape"] == [6]
    assert info["features"]["action"]["names"] == [f"{j}.pos" for j in SO101_JOINT_NAMES]
    assert info["features"]["observation.images.front"]["shape"] == [480, 640, 3]

    tasks_tbl = pq.read_table(out_dir / "meta" / "tasks.parquet").to_pydict()
    task_vals = tasks_tbl.get("task") or list(tasks_tbl.values())[0]
    assert DEFAULT_STACK_DEMO_TASK in task_vals

    # Load back through LeRobotDataset and inspect actual tensor shapes & finite values
    ds = LeRobotDataset(repo_id=repo_id, root=out_dir)
    assert ds.num_episodes == 2
    assert ds.num_frames == info["total_frames"]
    sample = ds[0]
    assert tuple(sample["observation.state"].shape) == (48,)
    assert tuple(sample["action"].shape) == (6,)
    assert tuple(sample["observation.images.front"].shape) == (3, 480, 640)
    assert np.all(np.isfinite(sample["observation.state"].numpy()))
    assert np.all(np.isfinite(sample["action"].numpy()))
    assert sample["task"] == DEFAULT_STACK_DEMO_TASK
