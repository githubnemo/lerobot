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

"""Fast CPU unit tests for `scripts/video_vam/run_sim_flow_rl.py`."""

from __future__ import annotations

import copy
import importlib.util
import json
import py_compile
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from lerobot.policies.common.flow_rl import (
    FlowKTOConfig,
    FlowLoRALinear,
    FlowRefTrackedLinear,
    attach_flow_expert_lora,
    compute_flow_kto_advantages,
    merge_and_unload,
)
from lerobot.utils.constants import ACTION, OBS_STATE

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "video_vam" / "run_sim_flow_rl.py"


def _load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_sim_flow_rl", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sim_rl = _load_script_module()


def test_script_py_compile() -> None:
    compiled = py_compile.compile(str(SCRIPT_PATH), doraise=True)
    assert compiled is not None


def test_parse_episode_spec() -> None:
    assert sim_rl.parse_episode_spec("0:4") == [0, 1, 2, 3]
    assert sim_rl.parse_episode_spec("0:6:2") == [0, 2, 4]
    assert sim_rl.parse_episode_spec("0,2,5:7") == [0, 2, 5, 6]
    assert sim_rl.parse_episode_spec("") == []


def test_cli_parsing_defaults_and_overrides() -> None:
    args = sim_rl.parse_args(["--dry-run"])
    assert args.dry_run is True
    assert args.policy_path == "synthetic"
    assert args.policy_type == "auto"
    assert args.demo_episodes == "0:44"
    assert args.lora_rank == 8
    assert args.lora_alpha == 16.0
    assert args.lr == pytest.approx(1e-4)
    assert args.beta == pytest.approx(1.5)
    assert args.lambda_neg == pytest.approx(0.20)
    assert args.lambda_demo == pytest.approx(0.50)
    assert args.lambda_kl == pytest.approx(0.15)
    assert args.explore_tau == pytest.approx(1.12)
    assert args.reward_mode == "curriculum"
    assert args.group_size == 4
    assert args.total_groups == 40
    assert args.update_steps_per_group == 20
    assert args.batch_size == 32
    assert args.cache_stride == 3
    assert args.eval_every_groups == 8
    assert args.eval_trials == 20
    assert args.eval_seed_start == 0
    assert args.train_seed_start == 1000

    custom = sim_rl.parse_args(
        [
            "--policy-path",
            "outputs/exp056",
            "--policy-type",
            "smolvla",
            "--demo-dataset-root",
            "outputs/datasets/so101_stack_cubes_real2sim",
            "--demo-episodes",
            "0:20",
            "--reward-mode",
            "dense",
            "--group-size",
            "6",
            "--total-groups",
            "12",
            "--output-dir",
            "outputs/custom_rl",
        ]
    )
    assert custom.policy_path == "outputs/exp056"
    assert custom.policy_type == "smolvla"
    assert custom.demo_dataset_root == Path("outputs/datasets/so101_stack_cubes_real2sim")
    assert custom.demo_episodes == "0:20"
    assert custom.reward_mode == "dense"
    assert custom.group_size == 6
    assert custom.total_groups == 12
    assert custom.output_dir == Path("outputs/custom_rl")


def test_curriculum_zero_variance_failure_group_is_safe() -> None:
    res = sim_rl.compute_group_rewards(
        [False, False, False, False],
        [0.14, 0.15, 0.13, 0.14],
        reward_mode="curriculum",
    )
    assert res.skip_group is True
    assert res.reason == "curriculum_zero_variance_fail"
    assert res.store_mask == [False, False, False, False]
    assert res.roles == ["skip", "skip", "skip", "skip"]
    assert all(a == 0.0 for a in res.advantages)
    assert all(r == 0.0 for r in res.rewards)


def test_curriculum_below_threshold_skips_negative_repulsion() -> None:
    # Spread >= 0.02, but NO episode exceeds 0.35 -> must skip to prevent destructive repulsion
    res = sim_rl.compute_group_rewards(
        [False, False, False, False],
        [0.32, 0.24, 0.15, 0.10],
        reward_mode="curriculum",
    )
    assert res.skip_group is True
    assert res.reason == "curriculum_no_positive_candidate"
    assert res.store_mask == [False, False, False, False]
    assert all(a == 0.0 for a in res.advantages)


def test_curriculum_lift_align_discrimination_and_kto_weights() -> None:
    # Mean = 0.36 -> pos_thresh = max(0.41, 0.35) = 0.41, neg_thresh = 0.34
    # Ep 0 (0.72): pos (+0.36); Ep 1 (0.39): neutral (not stored); Ep 2,3 (0.18, 0.15): neg
    res = sim_rl.compute_group_rewards(
        [False, False, False, False],
        [0.72, 0.39, 0.18, 0.15],
        reward_mode="curriculum",
    )
    assert res.skip_group is False
    assert res.reason == "curriculum_lift_align_discriminated"
    assert res.roles == ["pos", "neutral", "neg", "neg"]
    assert res.store_mask == [True, False, True, True]
    assert res.rewards == [1.0, 0.5, 0.0, 0.0]
    assert res.advantages[0] == pytest.approx(0.72 - 0.36, abs=1e-6)
    assert res.advantages[1] == 0.0
    assert res.advantages[2] < 0.0
    assert res.advantages[3] < 0.0

    # Verify exact Flow-KTO routing when stored buffer_rewards enter compute_flow_kto_advantages
    stored_r = torch.tensor(
        [r for r, keep in zip(res.buffer_rewards, res.store_mask, strict=True) if keep],
        dtype=torch.float32,
    )
    assert float(stored_r.mean().item()) == pytest.approx(0.5, abs=1e-6)
    cfg = FlowKTOConfig(lambda_neg=0.20, min_pos_weight=0.25)
    adv, w_pos, w_neg = compute_flow_kto_advantages(stored_r, group_ids=["g0"] * len(stored_r), config=cfg)
    assert float(adv[0].item()) == pytest.approx(0.36, abs=1e-5)
    assert float(w_pos[0].item()) == pytest.approx(0.36, abs=1e-5)
    assert float(w_neg[0].item()) == 0.0
    assert float(w_pos[1].item()) == 0.0 and float(w_neg[1].item()) > 0.0
    assert float(w_pos[2].item()) == 0.0 and float(w_neg[2].item()) > 0.0
    # Worse failure (0.15 vs 0.18) receives stronger negative repulsion
    assert float(w_neg[2].item()) > float(w_neg[1].item())


def test_curriculum_stack_boosted_group() -> None:
    res = sim_rl.compute_group_rewards(
        [True, False, False, False],
        [1.0, 0.78, 0.25, 0.15],
        reward_mode="curriculum",
    )
    assert res.skip_group is False
    assert res.reason == "curriculum_stack_dominated"
    assert res.scores[0] == pytest.approx(1.5, abs=1e-6)
    assert res.rewards == [1.0, 0.0, 0.0, 0.0]
    assert res.buffer_rewards == [1.0, 0.0, 0.0, 0.0]
    assert res.roles == ["pos", "neg", "neg", "neg"]
    assert res.store_mask == [True, True, True, True]
    assert res.advantages == pytest.approx([0.75, -0.25, -0.25, -0.25], abs=1e-6)

    # All 4 stack -> pure positive reinforcement, zero negative weight
    res_all = sim_rl.compute_group_rewards([True] * 4, [1.0] * 4, reward_mode="curriculum")
    assert res_all.skip_group is False
    assert res_all.rewards == [1.0] * 4
    cfg = FlowKTOConfig(min_pos_weight=0.25)
    _, w_pos, w_neg = compute_flow_kto_advantages(
        torch.tensor(res_all.buffer_rewards), group_ids=["g0"] * 4, config=cfg
    )
    assert torch.allclose(w_pos, torch.full((4,), 0.25))
    assert torch.all(w_neg == 0.0)


def test_dense_and_sparse_reward_modes() -> None:
    # Dense with all raw values < 0.5 still routes above-mean episode to positive Flow-KTO!
    res_d = sim_rl.compute_group_rewards(
        [False, False, False, False],
        [0.42, 0.18, 0.15, 0.17],
        reward_mode="dense",
    )
    assert res_d.skip_group is False
    assert res_d.roles == ["pos", "neg", "neg", "neg"]
    mean_d = (0.42 + 0.18 + 0.15 + 0.17) / 4.0
    stored_r = torch.tensor(res_d.buffer_rewards, dtype=torch.float32)
    adv, w_pos, w_neg = compute_flow_kto_advantages(stored_r, group_ids=["g"] * 4, config=FlowKTOConfig())
    assert float(adv[0].item()) == pytest.approx(0.42 - mean_d, abs=1e-5)
    assert float(w_pos[0].item()) > 0.0 and float(w_neg[0].item()) == 0.0
    assert torch.all(w_pos[1:] == 0.0) and torch.all(w_neg[1:] > 0.0)

    # Dense zero-variance skips
    res_dz = sim_rl.compute_group_rewards([False] * 4, [0.2] * 4, reward_mode="dense")
    assert res_dz.skip_group is True

    # Sparse zero-success skips; partial success keeps binary rewards
    res_s0 = sim_rl.compute_group_rewards([False] * 4, [0.8, 0.6, 0.2, 0.1], reward_mode="sparse")
    assert res_s0.skip_group is True
    res_s1 = sim_rl.compute_group_rewards(
        [False, True, False, False], [0.8, 1.0, 0.2, 0.1], reward_mode="sparse"
    )
    assert res_s1.skip_group is False
    assert res_s1.rewards == [0.0, 1.0, 0.0, 0.0]


def test_prepare_states_and_action_chunks_delta_and_dims() -> None:
    # Mock SmolVLA policy with 24-D state + delta_actions=True
    fake_cfg = SimpleNamespace(
        delta_actions=True,
        delta_action_mean=[1.0, 2.0, 3.0, 4.0, 5.0],
        delta_action_std=[2.0, 2.0, 2.0, 2.0, 2.0],
    )
    fake_policy = SimpleNamespace(config=fake_cfg)
    stats = {
        OBS_STATE: {"mean": torch.zeros(24), "std": torch.full((24,), 10.0)},
        ACTION: {
            "mean": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 50.0]),
            "std": torch.tensor([5.0, 5.0, 5.0, 5.0, 5.0, 25.0]),
        },
    }
    fake_pre = SimpleNamespace(steps=[SimpleNamespace(stats=stats)])
    geom = sim_rl.PolicyGeometry(eff_state_dim=24, horizon=4, is_delta=True, expected_hist=1, hist_stride=1)

    raw_states_sub = torch.full((2, 48), 10.0)
    raw_actions_tape = torch.tensor(
        [
            [13.0, 14.0, 15.0, 16.0, 17.0, 75.0],
            [15.0, 16.0, 17.0, 18.0, 19.0, 100.0],
            [11.0, 12.0, 13.0, 14.0, 15.0, 50.0],
        ],
        dtype=torch.float32,
    )
    st_out, act_out, pad_out = sim_rl.prepare_states_and_action_chunks(
        fake_policy,  # type: ignore[arg-type]
        "smolvla",
        fake_pre,
        raw_states_sub,
        raw_actions_tape,
        frame_indices=[0, 2],
        geom=geom,
    )
    assert st_out.shape == (2, 24)
    assert torch.allclose(st_out, torch.ones((2, 24)), atol=1e-5)
    assert act_out.shape == (2, 4, 6)
    assert pad_out.tolist() == [[False, False, False, True], [False, True, True, True]]
    # Frame 0, step 0: raw_act[:5] = [13..17], state[:5] = [10..10] -> delta = [3,4,5,6,7]
    # normalized with delta_mean=[1..5], delta_std=[2..2] -> (delta - mean)/2 = [1,1,1,1,1]
    assert torch.allclose(act_out[0, 0, :5], torch.ones(5), atol=1e-5)
    # Gripper dim 5 stays absolute: (75 - 50) / 25 = 1.0
    assert float(act_out[0, 0, 5].item()) == pytest.approx(1.0, abs=1e-5)

    # VideoVAM with delta_actions=True keeps physical delta on [:5] and absolute gripper on [5]
    st_v, act_v, _ = sim_rl.prepare_states_and_action_chunks(
        fake_policy,  # type: ignore[arg-type]
        "video_vam",
        None,
        raw_states_sub,
        raw_actions_tape,
        frame_indices=[0, 2],
        geom=geom,
    )
    assert torch.allclose(st_v, torch.full((2, 24), 10.0))
    assert torch.allclose(act_v[0, 0, :5], torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0]))
    assert float(act_v[0, 0, 5].item()) == pytest.approx(75.0)


def test_build_merged_state_dict_is_non_destructive_and_exact() -> None:
    torch.manual_seed(0)
    pol = sim_rl._SyntheticFlowPolicy(policy_type="smolvla")
    handle = attach_flow_expert_lora(pol, r=4, alpha=8.0, train_action_out=True)
    ptrs_before = handle.param_data_ptrs()

    # Mutate LoRA weights away from zero
    with torch.no_grad():
        for mod in handle.lora_modules.values():
            mod.lora_B.normal_(0.0, 0.1)
        if handle.action_out_module is not None:
            handle.action_out_module[1].linear.weight.add_(0.05)

    merged_sd = sim_rl.build_merged_state_dict(pol)

    # Live policy must still have FlowLoRALinear + FlowRefTrackedLinear with identical storage addresses
    assert any(isinstance(m, FlowLoRALinear) for m in pol.modules())
    assert any(isinstance(m, FlowRefTrackedLinear) for m in pol.modules())
    assert handle.param_data_ptrs() == ptrs_before

    # Compare against destructive merge_and_unload on a deep copy
    pol_copy = copy.deepcopy(pol)
    merge_and_unload(pol_copy)
    ref_sd = pol_copy.state_dict()
    assert set(merged_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert torch.allclose(merged_sd[k], ref_sd[k].cpu(), atol=1e-5), f"Mismatch on key {k}"


@pytest.mark.parametrize("policy_type", ["smolvla", "video_vam"])
def test_dry_run_end_to_end_loop(tmp_path: Path, policy_type: str) -> None:
    out_dir = tmp_path / f"sim_rl_{policy_type}"
    args = sim_rl.parse_args(
        [
            "--dry-run",
            "--policy-type",
            policy_type,
            "--reward-mode",
            "curriculum",
            "--group-size",
            "4",
            "--total-groups",
            "2",
            "--update-steps-per-group",
            "3",
            "--batch-size",
            "8",
            "--cache-stride",
            "3",
            "--eval-every-groups",
            "1",
            "--eval-trials",
            "2",
            "--max-steps",
            "24",
            "--exec-horizon",
            "8",
            "--device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ]
    )
    summary = sim_rl.run_sim_flow_rl(args)

    assert summary["policy_type"] == policy_type
    assert summary["total_groups"] == 2
    assert summary["total_episodes"] == 8
    assert (out_dir / "rl_history.jsonl").is_file()
    assert (out_dir / "best_sim_eval.json").is_file()
    assert (out_dir / "flow_lora_adapter.safetensors").is_file()
    assert (out_dir / "best_merged_checkpoint" / "model.safetensors").is_file()

    # Validate exact eval_sim_stack_cubes.py JSON schema keys
    best_eval = json.loads((out_dir / "best_sim_eval.json").read_text())
    expected_keys = {
        "label",
        "checkpoint",
        "eff_state_dim",
        "delta_actions",
        "realism",
        "randomize",
        "num_trials",
        "exec_horizon",
        "max_steps",
        "grasp_count",
        "grasp_rate",
        "lift_count",
        "lift_rate",
        "stacked_any_count",
        "stack_success_count",
        "stack_success_rate",
        "mean_min_dist_cm",
        "mean_max_lift_cm",
        "mean_max_dense_reward",
        "median_infer_ms",
        "elapsed_s",
        "trials",
    }
    assert expected_keys <= set(best_eval.keys())
    assert best_eval["num_trials"] == 2
    assert len(best_eval["trials"]) == 2

    # Validate rl_history.jsonl contains step-0 eval + 2 groups + 2 periodic evals
    lines = [
        json.loads(line) for line in (out_dir / "rl_history.jsonl").read_text().splitlines() if line.strip()
    ]
    events = [item["event"] for item in lines]
    assert events.count("group") == 2
    assert events.count("eval") == 3
    assert lines[0]["event"] == "eval" and lines[0]["group"] == 0
