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

"""MuJoCo Closed-Loop Direct Flow-Policy RL (``LoRA-Flow-KTO``) for SO-101 Two-Cube Stacking.

Runs grouped closed-loop online rollouts in ``SO101StackCubes-v0`` directly on top of ANY
``SmolVLAPolicy`` (6-D/24-D/48-D, absolute or ``delta_actions``) or ``VideoVAMPolicy``
(Cosmos 3 Edge / Nano / LTX + SmolExpert) base checkpoint with ZERO separate residual network:

1. **Grouped Rollout Collection**: Samples a randomized non-overlapping cube spawn
   ``(cube_top_pos, cube_base_pos, yaws, start_pose_deg)`` disjoint from held-out eval seeds
   ``0..19``, then runs ``G = --group-size`` episodes from the exact same spawn using mild
   manifold exploration temperature ``--explore-tau 1.12``.
2. **On-the-Fly Frozen Visual Caching**: Caches frozen SigLIP (``SmolVLAPolicy``) or Cosmos 3 DiT
   (``VideoVAMPolicy``) embeddings in BF16 at ``--cache-stride 3`` (10 Hz) so each episode takes
   ~18 MB RAM and each 20-step RL update takes ~1.5 s on RTX 4090.
3. **Curriculum / Dense / Sparse Rewards**: Default ``--reward-mode curriculum`` bootstraps cleanly
   from 0% stack success via within-group lift/align discrimination with zero-variance failure
   safety, automatically switching to stack-dominated binary rewards whenever any trial stacks.
4. **50/50 SFT Demo Anchor & Exact Velocity KL**: Anchors updates to SFT demonstrations loaded from
   ``--demo-dataset-root`` or ``--demo-dataset-repo-id`` plus zero-VRAM exact ``v_ref`` trust region.
5. **Periodic Held-Out 20-Trial Eval**: Evaluates deterministically (``tau=1.0``, seeds ``0..19``)
   at step 0 and every ``--eval-every-groups`` groups, saving ``flow_lora_adapter.safetensors``,
   zero-overhead ``best_merged_checkpoint``, ``rl_history.jsonl``, and ``best_sim_eval.json``.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import json
import logging
import math
import os
import shutil
import sys
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from huggingface_hub import save_torch_state_dict
from safetensors.torch import save_file as save_safetensors
from torch import Tensor, nn

from lerobot.policies.common.flow_rl import (
    FlowKTOConfig,
    FlowLoRAHandle,
    FlowLoRALinear,
    FlowRefTrackedLinear,
    FlowRLTrainer,
    OnlineFlowRLBuffer,
    attach_flow_expert_lora,
    reconstruct_executed_action_chunks,
    sample_exploration_noise,
    save_flow_lora_adapter,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

logger = logging.getLogger("run_sim_flow_rl")

CUBE_REST_Z_FALLBACK = 0.044


# ---------------------------------------------------------------------------
# CLI & Parsing Helpers
# ---------------------------------------------------------------------------


def parse_episode_spec(spec: str) -> list[int]:
    """Parse ``'0:44'`` or ``'0,1,4,7'`` into a list of episode indices."""
    spec = spec.strip()
    if not spec:
        return []
    if ":" in spec and "," not in spec:
        parts = [int(x) for x in spec.split(":")]
        if len(parts) == 2:
            return list(range(parts[0], parts[1]))
        if len(parts) == 3:
            return list(range(parts[0], parts[1], parts[2]))
        raise ValueError(f"Invalid episode slice: {spec!r}")
    out: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            out.extend(parse_episode_spec(tok))
        else:
            out.append(int(tok))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--policy-path",
        type=str,
        default=None,
        help="Base checkpoint dir / HF repo ID (or 'synthetic'; defaults to 'synthetic' under --dry-run).",
    )
    p.add_argument(
        "--policy-type",
        type=str,
        choices=("auto", "smolvla", "video_vam"),
        default="auto",
        help="Policy family (auto-detected from checkpoint if 'auto').",
    )

    # SFT demo replay anchor
    p.add_argument(
        "--demo-dataset-root",
        type=Path,
        default=None,
        help="Local LeRobotDataset root directory for 50/50 SFT demo replay (e.g. outputs/datasets/so101_stack_cubes_real2sim).",
    )
    p.add_argument(
        "--demo-dataset-repo-id",
        type=str,
        default=None,
        help="Hugging Face or local LeRobotDataset repo ID for 50/50 SFT demo replay.",
    )
    p.add_argument(
        "--demo-dataset-revision", type=str, default=None, help="Optional pinned dataset revision SHA."
    )
    p.add_argument("--demo-episodes", type=str, default="0:44", help="SFT demo episode slice or comma list.")
    p.add_argument(
        "--demo-cache-path", type=Path, default=None, help="Optional .pt cache file for demo embeddings."
    )
    p.add_argument(
        "--demo-stride", type=int, default=5, help="Frame subsample stride when caching demo episodes."
    )

    # Flow LoRA & LoRA-Flow-KTO hyperparameters
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--train-action-out", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.5, help="Flow-KTO implicit log-ratio temperature.")
    p.add_argument(
        "--lambda-neg", type=float, default=0.20, help="Flow-KTO bounded negative repulsion weight."
    )
    p.add_argument("--lambda-demo", type=float, default=0.50, help="SFT demo replay anchor weight.")
    p.add_argument(
        "--lambda-kl", type=float, default=0.15, help="Exact velocity-space KL trust region weight."
    )
    p.add_argument(
        "--min-pos-weight", type=float, default=0.25, help="Minimum positive Flow-KTO sample weight."
    )
    p.add_argument(
        "--exec-prefix-len", type=int, default=12, help="Executed prefix length (12 = 0.4 s @ 30 Hz)."
    )
    p.add_argument(
        "--tail-weight", type=float, default=0.25, help="Flow error weight beyond exec_prefix_len."
    )
    p.add_argument("--real-action-dim", type=int, default=6)

    # Grouped rollout & curriculum settings
    p.add_argument(
        "--explore-tau", type=float, default=1.12, help="Manifold exploration noise scale tau > 1."
    )
    p.add_argument(
        "--reward-mode",
        type=str,
        choices=("curriculum", "dense", "sparse"),
        default="curriculum",
        help="Episode reward / advantage shaping mode.",
    )
    p.add_argument("--group-size", type=int, default=4, help="Trials rolled out per sampled cube spawn.")
    p.add_argument(
        "--total-groups", type=int, default=40, help="Total spawn groups (total episodes = G * groups)."
    )
    p.add_argument(
        "--update-steps-per-group", type=int, default=20, help="LoRA-Flow-KTO AdamW steps per group."
    )
    p.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (split 50/50 online + demo).")
    p.add_argument(
        "--cache-stride", type=int, default=3, help="On-the-fly visual embedding cache stride (3 = 10 Hz)."
    )
    p.add_argument(
        "--max-buffer-episodes", type=int, default=200, help="Online replay buffer episode capacity."
    )

    # Periodic held-out evaluation & MuJoCo environment settings
    p.add_argument("--eval-every-groups", type=int, default=8, help="Run held-out eval every K spawn groups.")
    p.add_argument(
        "--eval-trials", type=int, default=20, help="Number of deterministic held-out eval trials."
    )
    p.add_argument("--eval-seed-start", type=int, default=0, help="Start seed for held-out eval (0..19).")
    p.add_argument(
        "--train-seed-start",
        type=int,
        default=1000,
        help="Start seed for training spawn groups (disjoint from held-out eval seeds).",
    )
    p.add_argument("--max-steps", type=int, default=600, help="Max 30 Hz steps per episode (600 = 20 s).")
    p.add_argument(
        "--exec-horizon", type=int, default=10, help="Actions executed per replan chunk (10 = 0.33 s)."
    )
    p.add_argument(
        "--realism",
        type=str,
        default="training_nominal",
        choices=("clean", "training_nominal", "realistic_bench", "domain_rand"),
    )
    p.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--camera-key", type=str, default="front")
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/sim_flow_rl"))
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast headless CPU synthetic end-to-end RL loop without MuJoCo rendering or downloads.",
    )

    args = p.parse_args(argv)
    if args.policy_path is None:
        if args.dry_run:
            args.policy_path = "synthetic"
        else:
            p.error("--policy-path is required unless --dry-run is specified.")
    if args.group_size <= 0:
        p.error("--group-size must be positive.")
    if args.total_groups < 0:
        p.error("--total-groups must be non-negative.")
    if args.cache_stride <= 0:
        p.error("--cache-stride must be positive.")
    return args


def detect_policy_type(policy_path: str, requested: str) -> str:
    """Resolve ``'smolvla'`` vs ``'video_vam'`` from checkpoint files when ``requested == 'auto'``."""
    if requested != "auto":
        return requested
    if policy_path == "synthetic":
        return "smolvla"
    p = Path(policy_path)
    if (p / "best.safetensors").is_file() or (p / "best.json").is_file():
        return "video_vam"
    cfg_file = p / "config.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text())
        if cfg.get("type") in ("video_vam", "smolvla"):
            return str(cfg["type"])
    return "smolvla"


# ---------------------------------------------------------------------------
# Grouped Reward, Curriculum Advantage & Evaluation Ranking
# ---------------------------------------------------------------------------


@dataclass
class GroupRewardResult:
    """Per-episode rewards, Dr. GRPO advantages, and Flow-KTO buffer routing for one spawn group."""

    scores: list[float]
    rewards: list[float]
    buffer_rewards: list[float]
    advantages: list[float]
    roles: list[Literal["pos", "neg", "neutral", "skip"]]
    store_mask: list[bool]
    skip_group: bool
    reason: str


def compute_group_rewards(
    is_success_list: Sequence[bool],
    max_dense_rewards: Sequence[float],
    *,
    reward_mode: str = "curriculum",
) -> GroupRewardResult:
    """Compute within-group rewards & Dr. GRPO advantages for ``curriculum|dense|sparse``.

    Designed for exact compatibility with :func:`lerobot.policies.common.flow_rl.compute_flow_kto_advantages`
    (which routes ``r > 0.5`` to positive Flow Matching and ``r <= 0.5`` to bounded Flow-KTO repulsion
    with advantage ``A_i = r_i - mean(r_group)``):

    - ``sparse``: ``R_i = 1.0`` if ``is_success`` else ``0.0``. Zero-success groups are skipped.
    - ``dense``: ``R_i = clip(max_dense_reward_i, 0, 1)``, continuous Dr. GRPO advantage
      ``A_i = R_i - mean(R)``. Mapped to ``buffer_reward_i = 0.5 + A_i`` so ``mean(buffer_reward) == 0.5``
      and ``compute_flow_kto_advantages`` recovers ``A_i`` and ``pos_mask = (A_i > 0)`` exactly.
    - ``curriculum``:
      1. Episode score ``S_i = max_dense_reward_i + (0.5 if is_success_i else 0.0)``.
      2. If ANY episode achieves ``is_success``, use stack-dominated binary reward (``1.0`` vs ``0.0``).
      3. If all episodes failed identically (``std(S) < 0.02`` and ``max(S) < 0.35``), skip group
         (``A_i = 0``, zero destructive updates).
      4. Otherwise, episodes with ``S_i > max(mean(S) + 0.05, 0.35)`` are positive (``R_i = 1.0``,
         weighted by ``S_i - mean(S)``), episodes with ``S_i < mean(S) - 0.02`` are negative
         (``R_i = 0.0``, triggering bounded Flow-KTO repulsion), and middle episodes are neutral
         (``A_i = 0``, not stored). If 0 episodes exceed the positive threshold, skip the group.
    """
    n = len(is_success_list)
    if n == 0 or len(max_dense_rewards) != n:
        raise ValueError(
            f"Mismatched or empty group inputs: len(is_success)={n}, len(max_dense)={len(max_dense_rewards)}"
        )
    if reward_mode not in ("curriculum", "dense", "sparse"):
        raise ValueError(f"Unsupported reward_mode={reward_mode!r}")

    succ = [bool(s) for s in is_success_list]
    dense = [float(np.clip(float(d), 0.0, 1.0)) for d in max_dense_rewards]

    if reward_mode == "sparse":
        scores = [1.0 if s else 0.0 for s in succ]
        mean_r = float(np.mean(scores))
        if not any(succ):
            return GroupRewardResult(
                scores=scores,
                rewards=[0.0] * n,
                buffer_rewards=[0.0] * n,
                advantages=[0.0] * n,
                roles=["skip"] * n,
                store_mask=[False] * n,
                skip_group=True,
                reason="sparse_zero_success",
            )
        advantages = [r - mean_r for r in scores]
        roles: list[Literal["pos", "neg", "neutral", "skip"]] = ["pos" if s else "neg" for s in succ]
        return GroupRewardResult(
            scores=scores,
            rewards=scores,
            buffer_rewards=scores,
            advantages=advantages,
            roles=roles,
            store_mask=[True] * n,
            skip_group=False,
            reason="sparse_success",
        )

    if reward_mode == "dense":
        scores = list(dense)
        mean_s = float(np.mean(scores))
        std_s = float(np.std(scores))
        if std_s < 1e-4:
            return GroupRewardResult(
                scores=scores,
                rewards=scores,
                buffer_rewards=[0.0] * n,
                advantages=[0.0] * n,
                roles=["skip"] * n,
                store_mask=[False] * n,
                skip_group=True,
                reason="dense_zero_variance",
            )
        advantages = [s - mean_s for s in scores]
        # Shift by +0.5 so mean(buffer_rewards) == 0.5 exactly -> Flow-KTO computes r - 0.5 == A_i
        # and routes A_i > 0 to pos_mask (r > 0.5) and A_i <= 0 to neg_mask (r <= 0.5).
        buffer_rewards = [0.5 + a for a in advantages]
        roles = ["pos" if a > 0.0 else "neg" for a in advantages]
        return GroupRewardResult(
            scores=scores,
            rewards=scores,
            buffer_rewards=buffer_rewards,
            advantages=advantages,
            roles=roles,
            store_mask=[True] * n,
            skip_group=False,
            reason="dense_centered",
        )

    # Default: curriculum mode
    scores = [d + (0.5 if s else 0.0) for d, s in zip(dense, succ, strict=True)]
    group_mean = float(np.mean(scores))
    group_std = float(np.std(scores))
    group_max = float(np.max(scores))

    # Branch 1: Any episode achieved stable stack -> stack-dominated binary reward
    if any(succ):
        rewards = [1.0 if s else 0.0 for s in succ]
        mean_r = float(np.mean(rewards))
        advantages = [r - mean_r for r in rewards]
        roles = ["pos" if s else "neg" for s in succ]
        return GroupRewardResult(
            scores=scores,
            rewards=rewards,
            buffer_rewards=rewards,
            advantages=advantages,
            roles=roles,
            store_mask=[True] * n,
            skip_group=False,
            reason="curriculum_stack_dominated",
        )

    # Branch 2: Zero-variance low-score failure group -> skip completely (zero destructive updates)
    if group_std < 0.02 and group_max < 0.35:
        return GroupRewardResult(
            scores=scores,
            rewards=[0.0] * n,
            buffer_rewards=[0.0] * n,
            advantages=[0.0] * n,
            roles=["skip"] * n,
            store_mask=[False] * n,
            skip_group=True,
            reason="curriculum_zero_variance_fail",
        )

    # Branch 3: Relative lift/align curriculum discrimination
    pos_thresh = max(group_mean + 0.05, 0.35)
    neg_thresh = group_mean - 0.02

    pos_indices = [i for i, s in enumerate(scores) if s > pos_thresh]
    neg_indices = [i for i, s in enumerate(scores) if s < neg_thresh]

    if not pos_indices:
        # No episode achieved genuinely better grasp/lift/align -> skip negative repulsion
        return GroupRewardResult(
            scores=scores,
            rewards=[0.0] * n,
            buffer_rewards=[0.0] * n,
            advantages=[0.0] * n,
            roles=["skip"] * n,
            store_mask=[False] * n,
            skip_group=True,
            reason="curriculum_no_positive_candidate",
        )

    rewards = [0.5] * n
    advantages = [0.0] * n
    buffer_rewards = [0.5] * n
    roles = ["neutral"] * n
    store_mask = [False] * n

    pos_weights = {i: scores[i] - group_mean for i in pos_indices}
    neg_weights = {i: group_mean - scores[i] for i in neg_indices}
    sum_pos = sum(pos_weights.values())
    sum_neg = sum(neg_weights.values())

    for i in pos_indices:
        rewards[i] = 1.0
        advantages[i] = pos_weights[i]
        roles[i] = "pos"
        store_mask[i] = True
        # When both pos & neg exist, encode buffer_reward = 0.5 + (S_i - group_mean) so baseline == 0.5
        # and Flow-KTO exact advantage == (S_i - group_mean) > 0.
        buffer_rewards[i] = (0.5 + pos_weights[i]) if neg_indices else 1.0

    if neg_indices:
        # Balance negative buffer_rewards around 0.5 so mean(stored buffer_rewards) == 0.5 exactly,
        # preserving exact positive advantage (S_i - group_mean) and proportional negative repulsion.
        neg_scale = sum_pos / max(sum_neg, 1e-8)
        for i in neg_indices:
            rewards[i] = 0.0
            advantages[i] = -neg_weights[i]
            roles[i] = "neg"
            store_mask[i] = True
            buffer_rewards[i] = 0.5 - neg_weights[i] * neg_scale

    return GroupRewardResult(
        scores=scores,
        rewards=rewards,
        buffer_rewards=buffer_rewards,
        advantages=advantages,
        roles=roles,
        store_mask=store_mask,
        skip_group=False,
        reason="curriculum_lift_align_discriminated",
    )


def eval_ranking_key(summary: Mapping[str, Any]) -> tuple[float, float, float]:
    """Lexicographic best-checkpoint ranking key ``(stack_success_rate, lift_rate, mean_max_dense_reward)``."""
    return (
        float(summary.get("stack_success_rate", 0.0)),
        float(summary.get("lift_rate", 0.0)),
        float(summary.get("mean_max_dense_reward", 0.0)),
    )


# ---------------------------------------------------------------------------
# Synthetic Dry-Run Policy & Environment (Zero MuJoCo / Zero Downloads)
# ---------------------------------------------------------------------------


class _SyntheticSelfAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)


class _SyntheticExpertLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.self_attn = _SyntheticSelfAttn(d_model)
        self.norm = nn.LayerNorm(d_model)


class _SyntheticFlowPolicy(nn.Module):
    """Lightweight SmolVLA/VideoVAM-shaped flow policy for fast headless CPU dry-runs & tests."""

    def __init__(
        self,
        *,
        policy_type: str = "smolvla",
        vis_dim: int = 32,
        state_dim: int = 24,
        d_model: int = 64,
        max_action_dim: int = 32,
        horizon: int = 30,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.policy_type = policy_type
        self.vis_dim = vis_dim
        self.state_dim = state_dim
        self.d_model = d_model
        self.max_action_dim = max_action_dim
        self.horizon = horizon
        self.vis_proj = nn.Linear(vis_dim, d_model)
        self.state_proj = nn.Linear(state_dim, d_model)
        self.action_in_proj = nn.Linear(max_action_dim, d_model)
        self.time_proj = nn.Linear(1, d_model)
        layers = nn.ModuleList([_SyntheticExpertLayer(d_model) for _ in range(num_layers)])
        self.action_out_proj = nn.Linear(d_model, max_action_dim)

        if policy_type == "video_vam":
            self.expert = nn.Module()
            self.expert.layers = layers
        else:
            lm_expert = nn.Module()
            lm_expert.layers = layers
            vwe = nn.Module()
            vwe.lm_expert = lm_expert
            self.vlm_with_expert = vwe

    def _layers(self) -> nn.ModuleList:
        if self.policy_type == "video_vam":
            return self.expert.layers  # type: ignore[return-value]
        return self.vlm_with_expert.lm_expert.layers  # type: ignore[return-value]

    def reset(self) -> None:
        return None

    def predict_flow_velocity(self, vis_emb: Tensor, state: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        orig_act_dim = int(x_t.shape[-1])
        x_in = _fit_last_dim(x_t.float(), self.max_action_dim)
        st_in = _fit_last_dim(state.float(), self.state_dim)
        vis_ctx = self.vis_proj(vis_emb.float()).mean(dim=1, keepdim=True)
        st_ctx = self.state_proj(st_in).unsqueeze(1)
        t_ctx = self.time_proj(t.float().unsqueeze(-1)).unsqueeze(1)
        h = self.action_in_proj(x_in) + vis_ctx + st_ctx + t_ctx
        for layer in self._layers():
            q = layer.self_attn.q_proj(h)
            k = layer.self_attn.k_proj(h)
            v = layer.self_attn.v_proj(h)
            attn = torch.softmax((q @ k.transpose(-2, -1)) * (self.d_model**-0.5), dim=-1) @ v
            h = layer.norm(h + layer.self_attn.o_proj(attn))
        out = self.action_out_proj(h)
        return out[..., :orig_act_dim]

    @torch.no_grad()
    def sample_action_chunk(
        self,
        vis_emb: Tensor,
        state: Tensor,
        *,
        tau: float = 1.0,
        num_steps: int = 2,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        device = state.device
        x = sample_exploration_noise(
            (state.shape[0], self.horizon, self.max_action_dim),
            device,
            tau=tau,
            dtype=torch.float32,
            generator=generator,
        )
        dt = -1.0 / float(num_steps)
        t_val = 1.0
        for _ in range(num_steps):
            t_t = torch.full((state.shape[0],), t_val, device=device, dtype=torch.float32)
            v = self.predict_flow_velocity(vis_emb, state, x, t_t)
            x = x + dt * v
            t_val += dt
        return x[:, :, :6] * 10.0


class _SyntheticStackEnv:
    """Fast headless synthetic twin of ``SO101StackCubesEnv`` for ``--dry-run`` and CPU unit tests."""

    def __init__(self, *, max_episode_steps: int = 60, camera_key: str = "front") -> None:
        self.max_episode_steps = int(max_episode_steps)
        self.camera_key = camera_key
        self.np_random = np.random.default_rng(0)
        self._step = 0
        self._top_pos = np.array([0.28, -0.05, CUBE_REST_Z_FALLBACK], dtype=np.float64)
        self._base_pos = np.array([0.22, 0.08, CUBE_REST_Z_FALLBACK], dtype=np.float64)
        self._agent_pos = np.zeros(48, dtype=np.float32)
        self._progress = 0.0
        self._trial_bias = 0.0

    def _sample_non_overlapping_cubes(self) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(50):
            top_xy = self.np_random.uniform(low=[0.20, -0.12], high=[0.34, 0.11])
            base_xy = self.np_random.uniform(low=[0.18, -0.12], high=[0.33, 0.12])
            if float(np.linalg.norm(top_xy - base_xy)) >= 0.085:
                return (
                    np.array([top_xy[0], top_xy[1], CUBE_REST_Z_FALLBACK], dtype=np.float64),
                    np.array([base_xy[0], base_xy[1], CUBE_REST_Z_FALLBACK], dtype=np.float64),
                )
        return (
            np.array([0.30, -0.08, CUBE_REST_Z_FALLBACK], dtype=np.float64),
            np.array([0.20, 0.08, CUBE_REST_Z_FALLBACK], dtype=np.float64),
        )

    def _make_obs(self) -> dict[str, Any]:
        val = int(np.clip(80 + self._progress * 150, 0, 255))
        img = np.full((32, 32, 3), val, dtype=np.uint8)
        img[:8, :8, 0] = int(np.clip((self._top_pos[0] - 0.15) * 800, 0, 255))
        img[:8, 8:16, 2] = int(np.clip((self._base_pos[1] + 0.15) * 800, 0, 255))
        return {"pixels": {self.camera_key: img}, "agent_pos": self._agent_pos.copy()}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(int(seed))
        opts = options or {}
        if "cube_top_pos" in opts and "cube_base_pos" in opts:
            self._top_pos = np.asarray(opts["cube_top_pos"], dtype=np.float64).copy()
            self._base_pos = np.asarray(opts["cube_base_pos"], dtype=np.float64).copy()
        else:
            self._top_pos, self._base_pos = self._sample_non_overlapping_cubes()
        start_pose = np.asarray(
            opts.get("start_pose_deg", [-0.3, -86.7, 88.2, 71.1, -53.4, 17.7]), dtype=np.float32
        )
        self._agent_pos = np.zeros(48, dtype=np.float32)
        self._agent_pos[:6] = start_pose[:6]
        self._step = 0
        self._progress = 0.0
        self._trial_bias = 0.0
        info = {
            "is_success": False,
            "is_stacked_now": False,
            "cube_top_pos": self._top_pos.copy(),
            "cube_base_pos": self._base_pos.copy(),
            "dist_to_cube": 0.25,
            "xy_align_m": float(np.linalg.norm(self._top_pos[:2] - self._base_pos[:2])),
            "dz_m": 0.0,
            "is_grasped": False,
            "is_lifted": False,
            "dense_reward": 0.08,
            "sparse_reward": 0.0,
        }
        return self._make_obs(), info

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        act = np.asarray(action[:6], dtype=np.float32)
        self._agent_pos[:6] = 0.7 * self._agent_pos[:6] + 0.3 * act
        self._step += 1
        # Smooth progress driven by action energy / direction so exploration creates diverse outcomes
        signal = float(np.tanh(float(np.mean(act[:3])) * 0.08))
        self._progress = float(np.clip(self._progress + 0.015 + 0.03 * max(0.0, signal), 0.0, 1.0))

        dist_to_cube = max(0.01, 0.25 * (1.0 - self._progress))
        lift_m = max(0.0, (self._progress - 0.35) * 0.10)
        top_pos = self._top_pos.copy()
        top_pos[2] = CUBE_REST_Z_FALLBACK + lift_m
        is_grasped = self._progress >= 0.32
        is_lifted = self._progress >= 0.50
        is_stacked = self._progress >= 0.88
        is_success = self._progress >= 0.94
        dense_rew = 1.0 if is_success else min(0.95, float(self._progress * 0.92))
        terminated = bool(is_success)
        truncated = bool(self._step >= self.max_episode_steps)
        info = {
            "is_success": is_success,
            "is_stacked_now": is_stacked,
            "cube_top_pos": top_pos,
            "cube_base_pos": self._base_pos.copy(),
            "dist_to_cube": dist_to_cube,
            "xy_align_m": float(max(0.01, 0.12 * (1.0 - self._progress))),
            "dz_m": float(top_pos[2] - self._base_pos[2]),
            "is_grasped": is_grasped,
            "is_lifted": is_lifted,
            "dense_reward": dense_rew,
            "sparse_reward": 1.0 if is_success else 0.0,
        }
        return self._make_obs(), dense_rew, terminated, truncated, info

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Policy Loading, Normalization, Delta-Actions & Visual Caching
# ---------------------------------------------------------------------------


def _fit_1d(arr: np.ndarray, target_dim: int) -> np.ndarray:
    cur = int(arr.shape[0])
    if cur == target_dim:
        return arr.astype(np.float32, copy=False)
    if cur > target_dim:
        return arr[:target_dim].astype(np.float32, copy=False)
    out = np.zeros((target_dim,), dtype=np.float32)
    out[:cur] = arr
    return out


def _fit_last_dim(t: Tensor, target_dim: int) -> Tensor:
    cur = int(t.shape[-1])
    if cur == target_dim:
        return t
    if cur > target_dim:
        return t[..., :target_dim]
    return F.pad(t, (0, target_dim - cur))


def _tokenize_smolvla_task(
    policy: Any,
    preprocessor: Any,
    task: str,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Extract cached tokenized task prompt for SmolVLA."""
    if preprocessor is not None:
        dummy_obs: dict[str, Any] = {"task": task}
        for key, feat in (policy.config.input_features or {}).items():
            shape = tuple(int(x) for x in feat.shape)
            dummy_obs[key] = torch.zeros(shape, dtype=torch.float32)
        processed = preprocessor(dummy_obs)
        if OBS_LANGUAGE_TOKENS in processed and OBS_LANGUAGE_ATTENTION_MASK in processed:
            tok = processed[OBS_LANGUAGE_TOKENS].to(device=device)
            msk = processed[OBS_LANGUAGE_ATTENTION_MASK].to(device=device)
            if tok.ndim == 1:
                tok = tok.unsqueeze(0)
            if msk.ndim == 1:
                msk = msk.unsqueeze(0)
            return tok, msk

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    enc = tokenizer(
        [task if task.endswith("\n") else f"{task}\n"],
        padding="max_length",
        max_length=int(getattr(policy.config, "tokenizer_max_length", 48)),
        truncation=True,
        return_tensors="pt",
    )
    return enc["input_ids"].to(device=device), enc["attention_mask"].to(device=device, dtype=torch.bool)


def load_policy_and_processors(
    policy_path: str,
    policy_type: str,
    device: torch.device,
    task: str,
) -> tuple[nn.Module, Any, Any, Tensor | None, Tensor | None]:
    """Load SmolVLAPolicy, VideoVAMPolicy, or synthetic dry-run policy."""
    if policy_path == "synthetic":
        policy = _SyntheticFlowPolicy(policy_type=policy_type).to(device).eval()
        return policy, None, None, None, None

    if policy_type == "smolvla":
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        policy = SmolVLAPolicy.from_pretrained(policy_path).to(device).eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=policy_path,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )
        lang_tokens, lang_masks = _tokenize_smolvla_task(policy, preprocessor, task, device)
        return policy, preprocessor, postprocessor, lang_tokens, lang_masks

    if policy_type == "video_vam":
        from lerobot.policies.vam.modeling_video_vam import VideoVAMPolicy

        policy = VideoVAMPolicy.from_pretrained(policy_path).to(device).eval()
        return policy, None, None, None, None

    raise ValueError(f"Unsupported policy_type={policy_type!r}")


@dataclass(frozen=True)
class PolicyGeometry:
    eff_state_dim: int
    horizon: int
    is_delta: bool
    expected_hist: int
    hist_stride: int


def get_policy_geometry(policy: nn.Module, policy_type: str) -> PolicyGeometry:
    if isinstance(policy, _SyntheticFlowPolicy):
        return PolicyGeometry(
            eff_state_dim=policy.state_dim,
            horizon=policy.horizon,
            is_delta=False,
            expected_hist=1,
            hist_stride=1,
        )
    if policy_type == "smolvla":
        cfg = policy.config  # type: ignore[union-attr]
        state_feat = (cfg.input_features or {}).get(OBS_STATE)
        eff_state_dim = int(state_feat.shape[0]) if state_feat is not None else 6
        horizon = int(getattr(cfg, "chunk_size", 50))
        is_delta = bool(getattr(cfg, "delta_actions", False)) and (
            getattr(cfg, "delta_action_mean", None) is not None
        )
        expected_hist = max(1, int(getattr(cfg, "history_size", 1)))
        hist_stride = max(1, int(getattr(cfg, "history_stride", 1)))
        return PolicyGeometry(
            eff_state_dim=eff_state_dim,
            horizon=horizon,
            is_delta=is_delta,
            expected_hist=expected_hist,
            hist_stride=hist_stride,
        )
    # video_vam
    cfg = policy.config  # type: ignore[union-attr]
    dec = getattr(policy, "decoder", None)
    eff_state_dim = int(getattr(dec, "state_dim", getattr(cfg, "state_dim", 6)))
    horizon = int(getattr(cfg, "chunk_size", 30))
    is_delta = bool(getattr(cfg, "delta_actions", False))
    expected_hist = max(1, int(getattr(cfg, "history_size", 5)))
    hist_stride = max(1, int(getattr(cfg, "history_stride", 1)))
    return PolicyGeometry(
        eff_state_dim=eff_state_dim,
        horizon=horizon,
        is_delta=is_delta,
        expected_hist=expected_hist,
        hist_stride=hist_stride,
    )


def _extract_normalizer_stats(
    preprocessor: Any,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    """Read mean/std normalization tensors from a LeRobot preprocessor pipeline if present."""
    if preprocessor is None:
        return None, None, None, None
    for step in getattr(preprocessor, "steps", []):
        stats = getattr(step, "stats", None)
        if isinstance(stats, dict) and (OBS_STATE in stats or ACTION in stats):

            def _get(key: str, stat_name: str, _stats: dict[str, Any] = stats) -> Tensor | None:
                entry = _stats.get(key)
                if not isinstance(entry, dict) or stat_name not in entry:
                    return None
                return torch.as_tensor(entry[stat_name], dtype=torch.float32)

            return (
                _get(OBS_STATE, "mean"),
                _get(OBS_STATE, "std"),
                _get(ACTION, "mean"),
                _get(ACTION, "std"),
            )
    return None, None, None, None


def _normalize_tensor(x: Tensor, mean: Tensor | None, std: Tensor | None) -> Tensor:
    if mean is None or std is None:
        return x
    d = min(int(x.shape[-1]), int(mean.shape[0]))
    out = x.clone()
    out[..., :d] = (x[..., :d] - mean[:d].to(x)) / (std[:d].to(x) + 1e-8)
    return out


def compute_action_std_rms(policy: nn.Module, policy_type: str, preprocessor: Any) -> float:
    """Estimate physical action std RMS (degrees/units) for KL drift telemetry."""
    if isinstance(policy, _SyntheticFlowPolicy):
        return 1.0
    if policy_type == "smolvla":
        cfg = policy.config  # type: ignore[union-attr]
        _, _, _, a_std = _extract_normalizer_stats(preprocessor)
        if bool(getattr(cfg, "delta_actions", False)) and getattr(cfg, "delta_action_std", None) is not None:
            d_std = torch.as_tensor(cfg.delta_action_std, dtype=torch.float32)
            if a_std is not None and a_std.numel() >= 6:
                eff = a_std[:6].clone()
                eff[:5] = d_std[:5]
                return float(eff.square().mean().sqrt().item())
            return float(d_std.square().mean().sqrt().item())
        if a_std is not None and a_std.numel() > 0:
            return float(a_std[:6].square().mean().sqrt().item())
        return 1.0
    if policy_type == "video_vam":
        norm = getattr(getattr(policy, "decoder", None), "normalizer", None)
        if norm is not None and hasattr(norm, "action_std"):
            return float(norm.action_std[:6].float().square().mean().sqrt().item())
    return 1.0


def prepare_states_and_action_chunks(
    policy: nn.Module,
    policy_type: str,
    preprocessor: Any,
    raw_states_sub: Tensor,
    raw_actions_tape: Tensor,
    frame_indices: Sequence[int],
    geom: PolicyGeometry,
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert raw physical episode states + executed action tape into buffer-ready tensors.

    Handles 6-D/24-D/48-D ``eff_state_dim``, ``delta_actions`` (converting ``[:5]`` to physical
    deltas relative to each frame's own physical state ``raw_states_sub[:, None, :5]`` while
    preserving absolute gripper on dim 5), and policy-specific normalization:
    - ``SmolVLAPolicy``: returns normalized ``states`` and normalized ``action_chunks``.
    - ``VideoVAMPolicy``: returns physical (or physical-delta) tensors because
      ``FlowRLTrainer._smol_expert_velocities`` normalizes internally via ``decoder.normalizer``.
    """
    raw_chunks, action_is_pad = reconstruct_executed_action_chunks(
        raw_actions_tape.float(), geom.horizon, frame_indices=frame_indices
    )
    st_phys = _fit_last_dim(raw_states_sub.float(), geom.eff_state_dim)

    if isinstance(policy, _SyntheticFlowPolicy):
        return st_phys, raw_chunks, action_is_pad

    if policy_type == "smolvla":
        s_mean, s_std, a_mean, a_std = _extract_normalizer_stats(preprocessor)
        st_out = _normalize_tensor(st_phys, s_mean, s_std)
        if geom.is_delta:
            cfg = policy.config  # type: ignore[union-attr]
            chunks_in = raw_chunks.clone()
            chunks_in[:, :, :5] = chunks_in[:, :, :5] - st_phys[:, None, :5]
            act_dim = int(chunks_in.shape[-1])
            eff_a_mean = (
                a_mean[:act_dim].clone() if a_mean is not None else torch.zeros(act_dim, dtype=torch.float32)
            )
            eff_a_std = (
                a_std[:act_dim].clone() if a_std is not None else torch.ones(act_dim, dtype=torch.float32)
            )
            eff_a_mean[:5] = torch.as_tensor(cfg.delta_action_mean, dtype=torch.float32)[:5]
            eff_a_std[:5] = torch.as_tensor(cfg.delta_action_std, dtype=torch.float32)[:5]
            act_out = _normalize_tensor(chunks_in, eff_a_mean, eff_a_std)
        else:
            act_out = _normalize_tensor(raw_chunks, a_mean, a_std)
        return st_out, act_out, action_is_pad

    # video_vam: keep physical units (converted to delta on [:5] if delta_actions=True)
    if geom.is_delta:
        act_out = raw_chunks.clone()
        act_out[:, :, :5] = act_out[:, :, :5] - st_phys[:, None, :5]
        return st_phys, act_out, action_is_pad
    return st_phys, raw_chunks, action_is_pad


@contextlib.contextmanager
def exploration_noise_context(policy: nn.Module, tau: float) -> Iterator[None]:
    """Temporarily scale SmolVLA initial flow noise by ``tau`` during online RL rollout."""
    if abs(tau - 1.0) < 1e-6:
        yield
        return

    vla_model = getattr(policy, "model", None)
    if vla_model is not None and hasattr(vla_model, "sample_noise"):
        orig_fn = vla_model.sample_noise

        def _scaled_noise(shape: Any, device: Any) -> Tensor:
            return sample_exploration_noise(shape, device, tau=tau)

        vla_model.sample_noise = _scaled_noise
        try:
            yield
        finally:
            vla_model.sample_noise = orig_fn
        return

    yield


def _gather_history_from_ring(
    ring: deque[np.ndarray],
    expected_hist: int,
    hist_stride: int,
) -> np.ndarray:
    """Build ``[expected_hist, H, W, 3]`` uint8 history from the simulation rolling frame buffer."""
    frames = list(ring)
    n = len(frames)
    if n == 0:
        raise ValueError("Cannot gather history from an empty frame ring")
    selected: list[np.ndarray] = []
    for k in range(expected_hist):
        offset = (expected_hist - 1 - k) * hist_stride
        idx = max(0, n - 1 - offset)
        selected.append(frames[idx])
    return np.stack(selected, axis=0)


def _encode_synthetic_frames(policy: _SyntheticFlowPolicy, frames_rgb: Sequence[np.ndarray]) -> Tensor:
    arr = np.stack(frames_rgb, axis=0).astype(np.float32) / 255.0
    pooled = torch.from_numpy(arr.mean(axis=(1, 2)))  # [N, 3]
    proj = torch.zeros((len(frames_rgb), 4, policy.vis_dim), dtype=torch.bfloat16)
    proj[:, :, :3] = pooled[:, None, :].to(torch.bfloat16)
    return proj


@torch.no_grad()
def encode_smolvla_batch(
    policy: nn.Module,
    frame_items: Sequence[np.ndarray],
    device: torch.device,
    *,
    cam_key: str = "observation.images.front",
    expected_hist: int = 1,
) -> Tensor:
    """Encode a micro-batch of RGB frames (or ``[T, H, W, 3]`` histories) with frozen SigLIP."""
    if not frame_items:
        raise ValueError("Cannot encode an empty frame batch")
    use_amp = device.type == "cuda"
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    batch_np = np.stack(frame_items, axis=0)
    if expected_hist > 1 and batch_np.ndim == 5:
        # [B, T, H, W, 3] -> [B, T, 3, H, W]
        imgs = (
            torch.from_numpy(batch_np).permute(0, 1, 4, 2, 3).to(device=device, dtype=torch.float32) / 255.0
        )
        prep_imgs, _ = policy.prepare_images({f"{cam_key}.history": imgs, cam_key: imgs[:, -1]})  # type: ignore[operator]
    else:
        imgs = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
        prep_imgs, _ = policy.prepare_images({cam_key: imgs})  # type: ignore[operator]
    with ctx:
        if len(prep_imgs) == 1:
            emb = policy.model.vlm_with_expert.embed_image(prep_imgs[0]).to(torch.bfloat16)  # type: ignore[union-attr]
        else:
            parts = [
                policy.model.vlm_with_expert.embed_image(im).to(torch.bfloat16)  # type: ignore[union-attr]
                for im in prep_imgs
            ]
            emb = torch.stack(parts, dim=1)
    return emb.cpu()


@torch.no_grad()
def encode_video_vam_history(
    policy: nn.Module,
    hist_np: np.ndarray,
) -> Tensor:
    """Encode a single ``[T, H, W, 3]`` uint8 history clip through frozen Cosmos 3 / LTX backbone."""
    from lerobot.policies.vam.modeling_video_vam import restore_uint8_history

    expected_hist = max(1, int(getattr(policy.config, "history_size", 5)))  # type: ignore[union-attr]
    tgt_h = int(getattr(policy.config, "cosmos3_image_height", 480))  # type: ignore[union-attr]
    tgt_w = int(getattr(policy.config, "cosmos3_image_width", 640))  # type: ignore[union-attr]
    hist_t = torch.from_numpy(hist_np).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, T, H, W]
    uint8_hist = restore_uint8_history(hist_t, expected_frames=expected_hist, target_size=(tgt_h, tgt_w))
    ctx_emb = policy._extract_context(uint8_hist, feature_seed=0)  # type: ignore[operator]
    return ctx_emb[0].detach().to(device="cpu", dtype=torch.bfloat16)


def load_demo_episodes_from_dataset(
    *,
    dataset_root: Path | None,
    repo_id: str | None,
    revision: str | None,
    ep_indices: list[int],
    policy: nn.Module,
    policy_type: str,
    preprocessor: Any,
    geom: PolicyGeometry,
    device: torch.device,
    cam_key: str = "observation.images.front",
    stride: int = 5,
    encode_bs: int = 32,
) -> list[dict[str, Any]]:
    """Decode & pre-cache SFT demo episodes from a local or Hub ``LeRobotDataset``."""
    import av

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if dataset_root is None and repo_id is None:
        return []
    resolved_repo = repo_id if repo_id is not None else Path(dataset_root).name  # type: ignore[arg-type]
    ds = LeRobotDataset(repo_id=resolved_repo, root=dataset_root, revision=revision)
    meta = ds.meta
    hf = ds.hf_dataset
    ep_col = np.asarray(hf["episode_index"])
    ts_col = np.asarray(hf["timestamp"], dtype=np.float64)
    st_col = np.asarray(hf["observation.state"], dtype=np.float32)
    act_col = np.asarray(hf["action"], dtype=np.float32)

    def _encode_episode_frames(frames_ep: list[np.ndarray], mapped_fi: list[int]) -> Tensor:
        if isinstance(policy, _SyntheticFlowPolicy):
            return _encode_synthetic_frames(policy, [frames_ep[fi] for fi in mapped_fi])
        if policy_type == "smolvla":
            chunks_emb: list[Tensor] = []
            if geom.expected_hist > 1:
                items = [
                    np.stack(
                        [
                            frames_ep[max(0, fi - (geom.expected_hist - 1 - k) * geom.hist_stride)]
                            for k in range(geom.expected_hist)
                        ],
                        axis=0,
                    )
                    for fi in mapped_fi
                ]
            else:
                items = [frames_ep[fi] for fi in mapped_fi]
            for s in range(0, len(items), encode_bs):
                chunks_emb.append(
                    encode_smolvla_batch(
                        policy,
                        items[s : s + encode_bs],
                        device,
                        cam_key=cam_key,
                        expected_hist=geom.expected_hist,
                    )
                )
            return torch.cat(chunks_emb, dim=0)
        ctx_list: list[Tensor] = []
        for fi in mapped_fi:
            hist_np = np.stack(
                [
                    frames_ep[max(0, fi - (geom.expected_hist - 1 - k) * geom.hist_stride)]
                    for k in range(geom.expected_hist)
                ],
                axis=0,
            )
            ctx_list.append(encode_video_vam_history(policy, hist_np))
        return torch.stack(ctx_list, dim=0)

    # Precompute tabular states/actions and group MP4-backed episodes by file for O(1-episode) streaming RAM
    ep_payloads: dict[int, tuple[np.ndarray, list[int], Tensor, Tensor, Tensor]] = {}
    by_mp4: dict[str, list[tuple[int, float, np.ndarray, float, float]]] = {}
    image_col_eps: list[int] = []
    video_ts_key = f"videos/{cam_key}/from_timestamp"
    for ep_idx in ep_indices:
        idxs = np.nonzero(ep_col == ep_idx)[0]
        if len(idxs) == 0:
            continue
        frame_indices = list(range(0, len(idxs), max(1, stride)))
        raw_states_sub = torch.from_numpy(st_col[idxs[frame_indices]])
        raw_actions_tape = torch.from_numpy(act_col[idxs])
        states_out, action_chunks_out, action_is_pad = prepare_states_and_action_chunks(
            policy, policy_type, preprocessor, raw_states_sub, raw_actions_tape, frame_indices, geom
        )
        ep_payloads[ep_idx] = (idxs, frame_indices, states_out, action_chunks_out, action_is_pad)
        ep_meta = meta.episodes[ep_idx]
        if video_ts_key in ep_meta:
            from_ts = float(ep_meta[video_ts_key])
            vp = str(ds.root / meta.get_video_file_path(ep_idx, cam_key))
            q_abs = ts_col[idxs[frame_indices]] + from_ts
            # Include full episode timestamp bounds so multi-frame history lookback stays inside buffer
            ep_min_ts = float(ts_col[idxs[0]]) + from_ts
            ep_max_ts = float(ts_col[idxs[-1]]) + from_ts
            by_mp4.setdefault(vp, []).append((ep_idx, from_ts, q_abs, ep_min_ts, ep_max_ts))
        else:
            image_col_eps.append(ep_idx)

    by_ep_vis: dict[int, Tensor] = {}
    margin_s = 0.25
    for vp, ep_entries in by_mp4.items():
        ep_entries.sort(key=lambda item: item[3])
        buf_frames: list[np.ndarray] = []
        buf_ts: list[float] = []
        ep_ptr = 0
        frame_idx = 0

        def _flush_mp4_ep(
            entry: tuple[int, float, np.ndarray, float, float],
            frames_buf: list[np.ndarray],
            ts_buf: list[float],
        ) -> None:
            e_idx, _f_ts, q_abs_arr, _mn, _mx = entry
            n_v = len(frames_buf)
            if n_v == 0:
                return
            mapped_fi: list[int] = []
            for qt in q_abs_arr:
                pos = bisect.bisect_left(ts_buf, float(qt))
                if pos <= 0:
                    fi = 0
                elif pos >= n_v:
                    fi = n_v - 1
                else:
                    fi = pos if abs(ts_buf[pos] - qt) < abs(qt - ts_buf[pos - 1]) else pos - 1
                mapped_fi.append(fi)
            by_ep_vis[e_idx] = _encode_episode_frames(frames_buf, mapped_fi)

        with av.open(vp) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            tb = float(stream.time_base) if stream.time_base is not None else 1.0 / float(meta.fps)
            fps_v = float(stream.average_rate) if stream.average_rate is not None else float(meta.fps)
            for fr in container.decode(stream):
                cur_ts = float(fr.pts * tb) if fr.pts is not None else frame_idx / fps_v
                frame_idx += 1
                while ep_ptr < len(ep_entries) and cur_ts > ep_entries[ep_ptr][4] + margin_s:
                    _flush_mp4_ep(ep_entries[ep_ptr], buf_frames, buf_ts)
                    ep_ptr += 1
                    if ep_ptr < len(ep_entries):
                        keep_from = ep_entries[ep_ptr][3] - margin_s
                        drop_n = bisect.bisect_left(buf_ts, keep_from)
                        if drop_n > 0:
                            del buf_frames[:drop_n]
                            del buf_ts[:drop_n]
                    else:
                        buf_frames.clear()
                        buf_ts.clear()
                if ep_ptr >= len(ep_entries):
                    break
                if cur_ts >= ep_entries[ep_ptr][3] - margin_s:
                    buf_frames.append(fr.to_ndarray(format="rgb24"))
                    buf_ts.append(cur_ts)

        while ep_ptr < len(ep_entries):
            _flush_mp4_ep(ep_entries[ep_ptr], buf_frames, buf_ts)
            ep_ptr += 1
        buf_frames.clear()
        buf_ts.clear()

    for ep_idx in image_col_eps:
        idxs, frame_indices, _s, _a, _p = ep_payloads[ep_idx]
        frames_all: list[np.ndarray] = []
        for gi in idxs:
            im = ds[int(gi)][cam_key]
            if isinstance(im, Tensor):
                arr = im.detach().cpu().numpy()
                if arr.ndim == 3 and arr.shape[0] == 3:
                    arr = np.transpose(arr, (1, 2, 0))
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            else:
                arr = np.asarray(im, dtype=np.uint8)
            frames_all.append(arr)
        by_ep_vis[ep_idx] = _encode_episode_frames(frames_all, list(frame_indices))

    results: list[dict[str, Any]] = []
    for ep_idx in ep_indices:
        if ep_idx not in by_ep_vis:
            continue
        _idxs, _fi, states_out, action_chunks_out, action_is_pad = ep_payloads[ep_idx]
        results.append(
            {
                "episode_index": ep_idx,
                "cached_vis_emb": by_ep_vis[ep_idx],
                "states": states_out,
                "action_chunks": action_chunks_out,
                "action_is_pad": action_is_pad,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Non-Destructive Merged Checkpoint Export (Preserves Live LoRA + AdamW!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_merged_state_dict(module: nn.Module) -> dict[str, Tensor]:
    """Construct an exact merged CPU ``state_dict`` without mutating live LoRA modules."""
    lora_mods: dict[str, FlowLoRALinear] = {}
    ref_mods: dict[str, FlowRefTrackedLinear] = {}
    for name, mod in module.named_modules():
        if isinstance(mod, FlowLoRALinear):
            lora_mods[name] = mod
        elif isinstance(mod, FlowRefTrackedLinear):
            ref_mods[name] = mod

    skip_keys: set[str] = set()
    for name in lora_mods:
        skip_keys.update(
            {
                f"{name}.lora_A",
                f"{name}.lora_B",
                f"{name}.base_layer.weight",
                f"{name}.base_layer.bias",
            }
        )
    for name in ref_mods:
        skip_keys.update({f"{name}.linear.weight", f"{name}.linear.bias"})

    merged: dict[str, Tensor] = {}
    for key, tensor in module.state_dict().items():
        if key in skip_keys:
            continue
        merged[key] = tensor.detach().cpu().clone()

    for name, mod in lora_mods.items():
        delta_w = (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
        w_merged = (
            mod.base_layer.weight.detach()
            .float()
            .add(delta_w.to(device=mod.base_layer.weight.device))
            .to(dtype=mod.base_layer.weight.dtype)
            .cpu()
            .contiguous()
        )
        merged[f"{name}.weight"] = w_merged
        if mod.base_layer.bias is not None:
            merged[f"{name}.bias"] = mod.base_layer.bias.detach().cpu().clone().contiguous()

    for name, mod in ref_mods.items():
        merged[f"{name}.weight"] = mod.linear.weight.detach().cpu().clone().contiguous()
        if mod.linear.bias is not None:
            merged[f"{name}.bias"] = mod.linear.bias.detach().cpu().clone().contiguous()

    return merged


@torch.no_grad()
def export_merged_checkpoint_non_destructive(
    policy: nn.Module,
    policy_type: str,
    dest_dir: Path,
    *,
    source_policy_path: str | None = None,
    preprocessor: Any = None,
    postprocessor: Any = None,
) -> Path:
    """Export a zero-overhead merged checkpoint without unwrapping live training LoRA modules."""
    dest_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(policy, _SyntheticFlowPolicy):
        merged_sd = build_merged_state_dict(policy)
        save_safetensors(merged_sd, str(dest_dir / "model.safetensors"))
        return dest_dir

    if policy_type == "smolvla":
        merged_sd = build_merged_state_dict(policy)
        policy.config._save_pretrained(dest_dir)  # type: ignore[union-attr]
        max_shard = getattr(policy, "_max_shard_size", "1TB")
        save_torch_state_dict(merged_sd, str(dest_dir), max_shard_size=max_shard)
        if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
            preprocessor.save_pretrained(dest_dir)
        if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
            postprocessor.save_pretrained(dest_dir)
        return dest_dir

    if policy_type == "video_vam" and hasattr(policy, "decoder"):
        merged_dec_sd = build_merged_state_dict(policy.decoder)  # type: ignore[arg-type]
        save_safetensors(merged_dec_sd, str(dest_dir / "best.safetensors"))
        if hasattr(policy, "config") and hasattr(policy.config, "save_pretrained"):
            policy.config.save_pretrained(dest_dir)  # type: ignore[union-attr]
        if source_policy_path is not None:
            src_dir = Path(source_policy_path)
            if src_dir.is_dir():
                for fname in (
                    "normalizer.safetensors",
                    "normalizer.json",
                    "best.json",
                    "run_manifest.json",
                    "best_backbone_lora.safetensors",
                ):
                    src_file = src_dir / fname
                    if src_file.is_file():
                        shutil.copy2(src_file, dest_dir / fname)
                c3_lora = getattr(policy.config, "cosmos3_lora_weights", None)  # type: ignore[union-attr]
                if c3_lora is not None:
                    cand = src_dir / Path(c3_lora).name
                    if cand.is_file() and not (dest_dir / cand.name).exists():
                        shutil.copy2(cand, dest_dir / cand.name)
        return dest_dir

    merged_sd = build_merged_state_dict(policy)
    save_safetensors(merged_sd, str(dest_dir / "model.safetensors"))
    return dest_dir


# ---------------------------------------------------------------------------
# Sim Spawn Sampling, Episode Rollout & Held-Out Evaluation
# ---------------------------------------------------------------------------


@dataclass
class EpisodeRolloutResult:
    trial: int
    seed: int
    steps: int
    ever_grasped: bool
    ever_lifted: bool
    ever_stacked_now: bool
    is_success: bool
    first_grasp_step: int | None
    first_lift_step: int | None
    success_step: int | None
    min_dist_cm: float
    max_lift_cm: float
    max_dense_reward: float
    infer_times_ms: list[float]
    cached_vis_emb: Tensor | None = None
    raw_states_sub: Tensor | None = None
    raw_actions_tape: Tensor | None = None
    frame_indices: list[int] | None = None

    def to_trial_dict(self) -> dict[str, Any]:
        return {
            "trial": self.trial,
            "seed": self.seed,
            "steps": self.steps,
            "ever_grasped": self.ever_grasped,
            "ever_lifted": self.ever_lifted,
            "ever_stacked_now": self.ever_stacked_now,
            "is_success": self.is_success,
            "first_grasp_step": self.first_grasp_step,
            "first_lift_step": self.first_lift_step,
            "success_step": self.success_step,
            "min_dist_cm": round(self.min_dist_cm, 2),
            "max_lift_cm": round(self.max_lift_cm, 2),
            "max_dense_reward": round(self.max_dense_reward, 4),
        }


def sample_spawn_options(env: Any, spawn_seed: int) -> dict[str, Any]:
    """Sample a reproducible randomized cube spawn + start pose using ``env._sample_non_overlapping_cubes()``."""
    try:
        from lerobot.envs.so101_stack_cubes import STACK_START_POSES_DEG

        start_poses_deg = STACK_START_POSES_DEG
    except Exception:
        start_poses_deg = np.array(
            [
                [3.7, -22.7, 83.3, 4.3, -102.5, 1.4],
                [-0.3, -86.7, 88.2, 71.1, -53.4, 17.7],
                [5.4, -95.0, 94.0, 72.0, -88.0, 2.0],
                [-15.0, -60.0, 88.0, 35.0, -90.0, 10.0],
            ],
            dtype=np.float32,
        )

    env.np_random = np.random.default_rng(int(spawn_seed))
    top_pos, base_pos = env._sample_non_overlapping_cubes()
    top_yaw = float(env.np_random.uniform(-np.pi / 4, np.pi / 4))
    base_yaw = float(env.np_random.uniform(-np.pi / 4, np.pi / 4))
    pose_idx = int(env.np_random.integers(0, len(start_poses_deg)))
    start_deg = start_poses_deg[pose_idx].copy()
    start_deg[:5] += env.np_random.uniform(-3.0, 3.0, size=5).astype(np.float32)
    return {
        "cube_top_pos": top_pos,
        "cube_base_pos": base_pos,
        "cube_top_yaw": top_yaw,
        "cube_base_yaw": base_yaw,
        "start_pose_deg": start_deg,
    }


def _get_cube_rest_z() -> float:
    try:
        from lerobot.envs.so101_stack_cubes import CUBE_REST_Z

        return float(CUBE_REST_Z)
    except Exception:
        return CUBE_REST_Z_FALLBACK


def run_sim_episode(
    env: Any,
    policy: nn.Module,
    policy_type: str,
    geom: PolicyGeometry,
    *,
    preprocessor: Any,
    postprocessor: Any,
    device: torch.device,
    task: str,
    camera_key: str,
    max_steps: int,
    exec_horizon: int,
    trial_idx: int,
    env_seed: int,
    torch_seed: int,
    tau: float = 1.0,
    reset_options: dict[str, Any] | None = None,
    collect_tape: bool = False,
    cache_stride: int = 3,
    encode_flush_bs: int = 16,
) -> EpisodeRolloutResult:
    """Run one closed-loop episode with optional on-the-fly frozen visual embedding caching."""
    cube_rest_z = _get_cube_rest_z()
    cam_full_key = f"observation.images.{camera_key}"

    obs, info = env.reset(seed=env_seed, options=reset_options)
    if hasattr(policy, "reset"):
        policy.reset()  # type: ignore[operator]

    torch.manual_seed(int(torch_seed))
    if device.type == "cuda":
        torch.cuda.manual_seed(int(torch_seed))
    trial_gen = torch.Generator(device=device).manual_seed(int(torch_seed))

    max_hist_needed = max(1, (geom.expected_hist - 1) * geom.hist_stride + 1)
    frame_ring: deque[np.ndarray] = deque(maxlen=max_hist_needed)

    ever_grasped = False
    ever_lifted = False
    ever_stacked_now = False
    is_success = False
    min_dist_m = float(info.get("dist_to_cube", 1.0))
    max_lift_m = 0.0
    max_dense_reward = float(info.get("dense_reward", 0.0))
    first_grasp_step: int | None = None
    first_lift_step: int | None = None
    success_step: int | None = None

    action_queue: list[np.ndarray] = []
    infer_times_ms: list[float] = []

    frame_indices: list[int] = []
    raw_states_sub: list[np.ndarray] = []
    raw_actions_list: list[np.ndarray] = []
    cached_vis_chunks: list[Tensor] = []
    pending_smolvla_frames: list[np.ndarray] = []

    def _flush_smolvla_cache() -> None:
        if not pending_smolvla_frames:
            return
        emb = encode_smolvla_batch(
            policy,
            pending_smolvla_frames,
            device,
            cam_key=cam_full_key,
            expected_hist=geom.expected_hist,
        )
        cached_vis_chunks.append(emb)
        pending_smolvla_frames.clear()

    step = 0
    while step < max_steps:
        img_hwc = np.asarray(obs["pixels"][camera_key], dtype=np.uint8).copy()
        st_full = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
        frame_ring.append(img_hwc)

        just_replanned = False
        replan_vis_emb: Tensor | None = None

        if not action_queue:
            just_replanned = True
            t_inf = time.perf_counter()

            if isinstance(policy, _SyntheticFlowPolicy):
                vis_1 = _encode_synthetic_frames(policy, [img_hwc])
                st_t = torch.from_numpy(_fit_1d(st_full, geom.eff_state_dim)).unsqueeze(0).to(device=device)
                chunk_phys = (
                    policy.sample_action_chunk(vis_1.to(device=device), st_t, tau=tau, generator=trial_gen)[0]
                    .detach()
                    .cpu()
                    .numpy()
                )
                replan_vis_emb = vis_1[0].cpu()
            elif policy_type == "smolvla":
                img_t = (
                    torch.from_numpy(img_hwc)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                    / 255.0
                )
                st_t = torch.from_numpy(_fit_1d(st_full, geom.eff_state_dim)).unsqueeze(0).to(device=device)
                pre_in: dict[str, Any] = {
                    cam_full_key: img_t,
                    OBS_STATE: st_t,
                    "task": task,
                }
                if geom.expected_hist > 1:
                    hist_np = _gather_history_from_ring(frame_ring, geom.expected_hist, geom.hist_stride)
                    hist_t = (
                        torch.from_numpy(hist_np)
                        .permute(0, 3, 1, 2)
                        .unsqueeze(0)
                        .to(device=device, dtype=torch.float32)
                        / 255.0
                    )
                    pre_in[f"{cam_full_key}.history"] = hist_t
                batch = preprocessor(pre_in)
                with torch.no_grad(), exploration_noise_context(policy, tau):
                    chunk_norm = policy.predict_action_chunk(batch)  # type: ignore[operator]
                    chunk_phys = postprocessor(chunk_norm)[0].detach().cpu().numpy()
            else:
                # VideoVAMPolicy (Cosmos 3 Edge/Nano / LTX + SmolExpert)
                hist_np = _gather_history_from_ring(frame_ring, geom.expected_hist, geom.hist_stride)
                hist_t = torch.from_numpy(hist_np).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, T, H, W] uint8
                st_t = torch.from_numpy(_fit_1d(st_full, geom.eff_state_dim)).unsqueeze(0).to(device=device)
                dec = policy.decoder  # type: ignore[union-attr]
                noise_t = sample_exploration_noise(
                    (1, geom.horizon, int(dec.max_action_dim)),
                    device,
                    tau=tau,
                    dtype=dec.action_in_proj.weight.dtype,
                    generator=trial_gen,
                )
                with torch.no_grad():
                    chunk_t = policy.predict_action_chunk(  # type: ignore[operator]
                        {f"{cam_full_key}.history": hist_t, OBS_STATE: st_t},
                        noise=noise_t,
                    )
                    chunk_phys = chunk_t[0].detach().cpu().numpy()
                last_ctx = getattr(policy, "_last_context", None)
                if isinstance(last_ctx, Tensor):
                    replan_vis_emb = last_ctx[0].detach().to(device="cpu", dtype=torch.bfloat16)

            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_times_ms.append((time.perf_counter() - t_inf) * 1000.0)
            k_take = min(exec_horizon, len(chunk_phys))
            action_queue = [chunk_phys[i, :6].astype(np.float32) for i in range(k_take)]

        # On-the-fly visual embedding caching at cache_stride
        if collect_tape and (step % cache_stride == 0):
            frame_indices.append(step)
            raw_states_sub.append(st_full)
            if isinstance(policy, _SyntheticFlowPolicy):
                vis_one = (
                    replan_vis_emb
                    if (just_replanned and replan_vis_emb is not None)
                    else _encode_synthetic_frames(policy, [img_hwc])[0]
                )
                cached_vis_chunks.append(vis_one.unsqueeze(0))
            elif policy_type == "smolvla":
                if geom.expected_hist > 1:
                    pending_smolvla_frames.append(
                        _gather_history_from_ring(frame_ring, geom.expected_hist, geom.hist_stride)
                    )
                else:
                    pending_smolvla_frames.append(img_hwc)
                if len(pending_smolvla_frames) >= encode_flush_bs:
                    _flush_smolvla_cache()
            else:
                if just_replanned and replan_vis_emb is not None:
                    cached_vis_chunks.append(replan_vis_emb.unsqueeze(0))
                else:
                    hist_np = _gather_history_from_ring(frame_ring, geom.expected_hist, geom.hist_stride)
                    cached_vis_chunks.append(encode_video_vam_history(policy, hist_np).unsqueeze(0))

        act = action_queue.pop(0)
        if collect_tape:
            raw_actions_list.append(act.copy())

        obs, _rew, terminated, truncated, info = env.step(act)
        step += 1

        dist = float(info.get("dist_to_cube", 1.0))
        top_z = float(info["cube_top_pos"][2])
        base_z = float(info["cube_base_pos"][2]) if "cube_base_pos" in info else top_z
        lift_m = max(0.0, max(top_z, base_z) - cube_rest_z)
        min_dist_m = min(min_dist_m, dist)
        max_lift_m = max(max_lift_m, lift_m)
        max_dense_reward = max(max_dense_reward, float(info.get("dense_reward", 0.0)))

        if info.get("is_grasped", False):
            if not ever_grasped:
                first_grasp_step = step
            ever_grasped = True
        if info.get("is_lifted", False):
            if not ever_lifted:
                first_lift_step = step
            ever_lifted = True
        if info.get("is_stacked_now", False):
            ever_stacked_now = True
        if info.get("is_success", False):
            is_success = True
            success_step = step
            break
        if terminated or truncated:
            break

    cached_vis_tensor: Tensor | None = None
    raw_states_tensor: Tensor | None = None
    raw_actions_tensor: Tensor | None = None
    if collect_tape and frame_indices and raw_actions_list:
        _flush_smolvla_cache()
        cached_vis_tensor = torch.cat(cached_vis_chunks, dim=0).contiguous()
        raw_states_tensor = torch.from_numpy(np.stack(raw_states_sub, axis=0)).float()
        raw_actions_tensor = torch.from_numpy(np.stack(raw_actions_list, axis=0)).float()

    return EpisodeRolloutResult(
        trial=trial_idx,
        seed=env_seed,
        steps=step,
        ever_grasped=ever_grasped,
        ever_lifted=ever_lifted,
        ever_stacked_now=ever_stacked_now,
        is_success=is_success,
        first_grasp_step=first_grasp_step,
        first_lift_step=first_lift_step,
        success_step=success_step,
        min_dist_cm=min_dist_m * 100.0,
        max_lift_cm=max_lift_m * 100.0,
        max_dense_reward=max_dense_reward,
        infer_times_ms=infer_times_ms,
        cached_vis_emb=cached_vis_tensor,
        raw_states_sub=raw_states_tensor,
        raw_actions_tape=raw_actions_tensor,
        frame_indices=frame_indices if collect_tape else None,
    )


def evaluate_policy_in_sim_rl(
    env: Any,
    policy: nn.Module,
    policy_type: str,
    geom: PolicyGeometry,
    *,
    label: str,
    ckpt_path: str,
    preprocessor: Any,
    postprocessor: Any,
    device: torch.device,
    num_trials: int,
    seed_start: int,
    max_steps: int,
    exec_horizon: int,
    realism: str,
    randomize: bool,
    camera_key: str,
    task: str,
) -> dict[str, Any]:
    """Run deterministic (``tau=1.0``) held-out eval matching ``eval_sim_stack_cubes.py`` schema."""
    t0 = time.perf_counter()
    was_training = policy.training
    policy.eval()

    trials: list[dict[str, Any]] = []
    infer_times_ms: list[float] = []
    try:
        for t_idx in range(num_trials):
            seed = seed_start + t_idx
            res = run_sim_episode(
                env,
                policy,
                policy_type,
                geom,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                device=device,
                task=task,
                camera_key=camera_key,
                max_steps=max_steps,
                exec_horizon=exec_horizon,
                trial_idx=t_idx,
                env_seed=seed,
                torch_seed=1000 + seed,
                tau=1.0,
                reset_options=None,
                collect_tape=False,
            )
            trials.append(res.to_trial_dict())
            infer_times_ms.extend(res.infer_times_ms)
    finally:
        policy.train(was_training)

    n_grasp = sum(int(t["ever_grasped"]) for t in trials)
    n_lift = sum(int(t["ever_lifted"]) for t in trials)
    n_stack_any = sum(int(t["ever_stacked_now"]) for t in trials)
    n_success = sum(int(t["is_success"]) for t in trials)

    summary: dict[str, Any] = {
        "label": label,
        "checkpoint": ckpt_path,
        "eff_state_dim": geom.eff_state_dim,
        "delta_actions": geom.is_delta,
        "realism": realism,
        "randomize": randomize,
        "num_trials": num_trials,
        "exec_horizon": exec_horizon,
        "max_steps": max_steps,
        "grasp_count": n_grasp,
        "grasp_rate": round(n_grasp / max(1, num_trials), 4),
        "lift_count": n_lift,
        "lift_rate": round(n_lift / max(1, num_trials), 4),
        "stacked_any_count": n_stack_any,
        "stack_success_count": n_success,
        "stack_success_rate": round(n_success / max(1, num_trials), 4),
        "mean_min_dist_cm": round(float(np.mean([t["min_dist_cm"] for t in trials])), 2) if trials else 0.0,
        "mean_max_lift_cm": round(float(np.mean([t["max_lift_cm"] for t in trials])), 2) if trials else 0.0,
        "mean_max_dense_reward": (
            round(float(np.mean([t["max_dense_reward"] for t in trials])), 4) if trials else 0.0
        ),
        "median_infer_ms": round(float(np.median(infer_times_ms)) if infer_times_ms else 0.0, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "trials": trials,
    }
    logger.info(
        "=== [%s] EVAL (%d trials, tau=1.0) === Grasp: %d/%d (%.1f%%) | Lift: %d/%d (%.1f%%) | "
        "Stack: %d/%d (%.1f%%) | min_d=%.2f cm | max_lift=%.2f cm | rew=%.3f | infer=%.1f ms | %.1fs",
        label,
        num_trials,
        n_grasp,
        num_trials,
        100.0 * summary["grasp_rate"],
        n_lift,
        num_trials,
        100.0 * summary["lift_rate"],
        n_success,
        num_trials,
        100.0 * summary["stack_success_rate"],
        summary["mean_min_dist_cm"],
        summary["mean_max_lift_cm"],
        summary["mean_max_dense_reward"],
        summary["median_infer_ms"],
        summary["elapsed_s"],
    )
    return summary


# ---------------------------------------------------------------------------
# Main Closed-Loop Direct Flow-Policy RL Runner
# ---------------------------------------------------------------------------


def _build_env(args: argparse.Namespace) -> Any:
    if args.dry_run:
        return _SyntheticStackEnv(max_episode_steps=args.max_steps, camera_key=args.camera_key)
    os.environ.setdefault("MUJOCO_GL", "egl")
    from lerobot.envs.so101_stack_cubes import SO101StackCubesEnv

    return SO101StackCubesEnv(
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=640,
        observation_height=480,
        max_episode_steps=args.max_steps,
        randomize=args.randomize,
        reward_mode="dense",
        task_instruction=args.task,
        realism=args.realism,
        record_all_telemetry=True,
    )


def _seed_synthetic_demo_episodes(
    buf: OnlineFlowRLBuffer,
    policy: _SyntheticFlowPolicy,
    geom: PolicyGeometry,
    *,
    num_episodes: int = 2,
    seed: int = 42,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    for ep_i in range(num_episodes):
        n_sub = 12
        vis_emb = torch.randn((n_sub, 4, policy.vis_dim), generator=gen, dtype=torch.float32).to(
            torch.bfloat16
        )
        states = torch.randn((n_sub, geom.eff_state_dim), generator=gen, dtype=torch.float32) * 0.5
        t_grid = torch.linspace(0.0, 1.0, 36).unsqueeze(-1)
        actions_tape = 0.5 * torch.sin(t_grid * math.pi) + 0.05 * torch.randn(
            (36, 6), generator=gen, dtype=torch.float32
        )
        frame_indices = list(range(0, 36, 3))
        buf.add_demo_episode(
            cached_vis_emb=vis_emb,
            states=states,
            actions_tape=actions_tape,
            frame_indices=frame_indices,
            horizon=geom.horizon,
            metadata={"synthetic_demo": ep_i},
        )


def run_sim_flow_rl(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full MuJoCo closed-loop grouped ``LoRA-Flow-KTO`` RL pipeline."""
    run_t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    policy_type = detect_policy_type(args.policy_path, args.policy_type)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cam_full_key = f"observation.images.{args.camera_key}"

    logger.info(
        "Starting MuJoCo Direct Flow-Policy RL | policy=%s (type=%s) | reward_mode=%s | "
        "G=%d x %d groups | tau=%.2f | device=%s | output=%s",
        args.policy_path,
        policy_type,
        args.reward_mode,
        args.group_size,
        args.total_groups,
        args.explore_tau,
        device,
        args.output_dir,
    )

    policy, preprocessor, postprocessor, lang_tokens, lang_masks = load_policy_and_processors(
        args.policy_path, policy_type, device, args.task
    )
    geom = get_policy_geometry(policy, policy_type)
    action_std_rms = compute_action_std_rms(policy, policy_type, preprocessor)

    # Attach zero-initialized Flow LoRA BEFORE step-0 eval (bit-identical to base checkpoint at step 0!)
    handle: FlowLoRAHandle = attach_flow_expert_lora(
        policy,
        r=args.lora_rank,
        alpha=args.lora_alpha,
        train_action_out=args.train_action_out,
    )
    initial_ptrs = handle.param_data_ptrs()
    logger.info(
        "Attached Flow LoRA (kind=%s, r=%d, alpha=%.1f, trainable=%d / %d params, "
        "eff_state_dim=%d, horizon=%d, delta_actions=%s)",
        handle.policy_kind,
        handle.r,
        handle.alpha,
        handle.num_trainable_params,
        handle.num_total_params,
        geom.eff_state_dim,
        geom.horizon,
        geom.is_delta,
    )

    buf = OnlineFlowRLBuffer(
        max_online_episodes=args.max_buffer_episodes,
        storage_device="cpu",
        vis_dtype=torch.bfloat16,
    )

    # Populate 50/50 SFT Demo Anchor Buffer
    if args.demo_cache_path is not None and args.demo_cache_path.is_file():
        n_loaded = buf.load_demo_cache(args.demo_cache_path)
        logger.info("Loaded %d cached SFT demo episodes from %s", n_loaded, args.demo_cache_path)
    elif (
        args.demo_dataset_root is not None or args.demo_dataset_repo_id is not None
    ) and args.policy_path != "synthetic":
        demo_eps = parse_episode_spec(args.demo_episodes)
        t_demo = time.perf_counter()
        cached_demos = load_demo_episodes_from_dataset(
            dataset_root=args.demo_dataset_root,
            repo_id=args.demo_dataset_repo_id,
            revision=args.demo_dataset_revision,
            ep_indices=demo_eps,
            policy=policy,
            policy_type=policy_type,
            preprocessor=preprocessor,
            geom=geom,
            device=device,
            cam_key=cam_full_key,
            stride=args.demo_stride,
        )
        for item in cached_demos:
            buf.add_demo_episode(
                cached_vis_emb=item["cached_vis_emb"],
                states=item["states"],
                action_chunks=item["action_chunks"],
                action_is_pad=item["action_is_pad"],
                metadata={"episode_index": item["episode_index"]},
            )
        if args.demo_cache_path is not None and buf.num_demo_episodes > 0:
            buf.save_demo_cache(args.demo_cache_path)
        logger.info(
            "Cached %d SFT demo episodes (%d samples) in %.1fs",
            buf.num_demo_episodes,
            buf.num_demo_samples,
            time.perf_counter() - t_demo,
        )
    elif isinstance(policy, _SyntheticFlowPolicy):
        _seed_synthetic_demo_episodes(buf, policy, geom, num_episodes=2, seed=args.seed)
        logger.info("Seeded %d synthetic SFT demo episodes for dry-run", buf.num_demo_episodes)

    kto_cfg = FlowKTOConfig(
        real_action_dim=args.real_action_dim,
        exec_prefix_len=args.exec_prefix_len,
        tail_weight=args.tail_weight,
        beta=args.beta,
        min_pos_weight=args.min_pos_weight,
        lambda_neg=args.lambda_neg,
        lambda_demo=args.lambda_demo,
        lambda_kl=args.lambda_kl,
        action_std_rms=action_std_rms,
    )
    trainer = FlowRLTrainer(
        policy,
        handle,
        buf,
        config=kto_cfg,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        lang_tokens=lang_tokens,
        lang_masks=lang_masks,
        device=device,
        seed=args.seed,
    )

    history_path = args.output_dir / "rl_history.jsonl"
    best_eval_path = args.output_dir / "best_sim_eval.json"
    best_adapter_path = args.output_dir / "flow_lora_adapter.safetensors"
    latest_adapter_path = args.output_dir / "latest_flow_lora_adapter.safetensors"
    best_merged_dir = args.output_dir / "best_merged_checkpoint"

    def _append_history(entry: dict[str, Any]) -> None:
        with history_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    env = _build_env(args)
    best_key: tuple[float, float, float] | None = None
    best_summary: dict[str, Any] | None = None
    has_exported_merged = False
    total_episodes = 0
    total_groups_updated = 0
    total_groups_skipped = 0

    try:
        # Step 0: Held-out baseline evaluation (exact base policy sanity check!)
        if args.eval_trials > 0:
            step0_summary = evaluate_policy_in_sim_rl(
                env,
                policy,
                policy_type,
                geom,
                label="group_000_base",
                ckpt_path=str(args.policy_path),
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                device=device,
                num_trials=args.eval_trials,
                seed_start=args.eval_seed_start,
                max_steps=args.max_steps,
                exec_horizon=args.exec_horizon,
                realism=args.realism,
                randomize=args.randomize,
                camera_key=args.camera_key,
                task=args.task,
            )
            best_key = eval_ranking_key(step0_summary)
            best_summary = step0_summary
            best_eval_path.write_text(json.dumps(step0_summary, indent=2))
            _append_history(
                {
                    "event": "eval",
                    "group": 0,
                    "total_episodes": 0,
                    "total_update_steps": 0,
                    "is_best": True,
                    "ranking_key": list(best_key),
                    "eval_summary": {k: v for k, v in step0_summary.items() if k != "trials"},
                    "elapsed_s": round(time.perf_counter() - run_t0, 1),
                }
            )

        # Grouped closed-loop RL loop
        for g in range(1, args.total_groups + 1):
            t_grp = time.perf_counter()
            spawn_seed = args.train_seed_start + (g - 1)
            spawn_opts = sample_spawn_options(env, spawn_seed)
            group_id = f"spawn_{spawn_seed:05d}"

            group_eps: list[EpisodeRolloutResult] = []
            for k in range(args.group_size):
                trial_torch_seed = args.seed + g * 1000 + k * 17
                ep_res = run_sim_episode(
                    env,
                    policy,
                    policy_type,
                    geom,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    device=device,
                    task=args.task,
                    camera_key=args.camera_key,
                    max_steps=args.max_steps,
                    exec_horizon=args.exec_horizon,
                    trial_idx=k,
                    env_seed=spawn_seed,
                    torch_seed=trial_torch_seed,
                    tau=args.explore_tau,
                    reset_options=spawn_opts,
                    collect_tape=True,
                    cache_stride=args.cache_stride,
                )
                group_eps.append(ep_res)
                total_episodes += 1

            rollout_s = time.perf_counter() - t_grp
            grp_rew = compute_group_rewards(
                [ep.is_success for ep in group_eps],
                [ep.max_dense_reward for ep in group_eps],
                reward_mode=args.reward_mode,
            )

            stored_in_group = 0
            if not grp_rew.skip_group:
                for ep_idx, ep_res in enumerate(group_eps):
                    if not grp_rew.store_mask[ep_idx]:
                        continue
                    if (
                        ep_res.cached_vis_emb is None
                        or ep_res.raw_states_sub is None
                        or ep_res.raw_actions_tape is None
                        or ep_res.frame_indices is None
                    ):
                        continue
                    st_ready, act_chunks_ready, pad_ready = prepare_states_and_action_chunks(
                        policy,
                        policy_type,
                        preprocessor,
                        ep_res.raw_states_sub,
                        ep_res.raw_actions_tape,
                        ep_res.frame_indices,
                        geom,
                    )
                    buf.add_episode(
                        cached_vis_emb=ep_res.cached_vis_emb,
                        states=st_ready,
                        action_chunks=act_chunks_ready,
                        action_is_pad=pad_ready,
                        reward=grp_rew.buffer_rewards[ep_idx],
                        group_id=group_id,
                        metadata={
                            "group": g,
                            "spawn_seed": spawn_seed,
                            "trial": ep_idx,
                            "role": grp_rew.roles[ep_idx],
                            "is_success": ep_res.is_success,
                            "max_dense_reward": ep_res.max_dense_reward,
                        },
                    )
                    stored_in_group += 1

            update_metrics: dict[str, float] | None = None
            if not grp_rew.skip_group and stored_in_group > 0 and buf.num_online_samples > 0:
                update_metrics = trainer.update(
                    num_steps=args.update_steps_per_group,
                    batch_size=args.batch_size,
                )
                total_groups_updated += 1
                if handle.param_data_ptrs() != initial_ptrs:
                    raise AssertionError("Flow LoRA parameter storage addresses changed during AdamW.step()!")
                save_flow_lora_adapter(
                    policy,
                    latest_adapter_path,
                    save_dtype=torch.bfloat16 if device.type == "cuda" else None,
                )
            else:
                total_groups_skipped += 1

            _append_history(
                {
                    "event": "group",
                    "group": g,
                    "spawn_seed": spawn_seed,
                    "total_episodes": total_episodes,
                    "reward_mode": args.reward_mode,
                    "reason": grp_rew.reason,
                    "skip_group": grp_rew.skip_group,
                    "stored_episodes": stored_in_group,
                    "group_scores": [round(s, 4) for s in grp_rew.scores],
                    "group_rewards": [round(r, 4) for r in grp_rew.rewards],
                    "group_advantages": [round(a, 4) for a in grp_rew.advantages],
                    "group_roles": grp_rew.roles,
                    "group_is_success": [ep.is_success for ep in group_eps],
                    "group_ever_lifted": [ep.ever_lifted for ep in group_eps],
                    "group_ever_grasped": [ep.ever_grasped for ep in group_eps],
                    "group_max_dense_reward": [round(ep.max_dense_reward, 4) for ep in group_eps],
                    "buffer_online_episodes": buf.num_online_episodes,
                    "buffer_online_samples": buf.num_online_samples,
                    "buffer_demo_episodes": buf.num_demo_episodes,
                    "update_metrics": update_metrics,
                    "rollout_s": round(rollout_s, 2),
                    "elapsed_s": round(time.perf_counter() - run_t0, 1),
                }
            )

            upd_str = (
                f"loss={update_metrics['loss_total']:.4f} "
                f"(pos={update_metrics['loss_pos']:.4f} neg={update_metrics['loss_neg']:.4f} "
                f"demo={update_metrics['loss_demo']:.4f} kl={update_metrics['loss_kl']:.5f}) "
                f"upd={update_metrics['update_s']:.2f}s"
                if update_metrics is not None
                else f"SKIPPED ({grp_rew.reason})"
            )
            logger.info(
                "[Group %2d/%d | ep=%3d | seed=%d] stack=%d/%d lift=%d/%d dense=%s | roles=%s | %s | rollout=%.1fs",
                g,
                args.total_groups,
                total_episodes,
                spawn_seed,
                sum(int(e.is_success) for e in group_eps),
                args.group_size,
                sum(int(e.ever_lifted) for e in group_eps),
                args.group_size,
                [round(e.max_dense_reward, 2) for e in group_eps],
                grp_rew.roles,
                upd_str,
                rollout_s,
            )

            # Periodic held-out evaluation
            should_eval = args.eval_trials > 0 and (
                (args.eval_every_groups > 0 and g % args.eval_every_groups == 0) or (g == args.total_groups)
            )
            if should_eval:
                eval_summary = evaluate_policy_in_sim_rl(
                    env,
                    policy,
                    policy_type,
                    geom,
                    label=f"group_{g:03d}_rl",
                    ckpt_path=str(best_merged_dir),
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    device=device,
                    num_trials=args.eval_trials,
                    seed_start=args.eval_seed_start,
                    max_steps=args.max_steps,
                    exec_horizon=args.exec_horizon,
                    realism=args.realism,
                    randomize=args.randomize,
                    camera_key=args.camera_key,
                    task=args.task,
                )
                curr_key = eval_ranking_key(eval_summary)
                is_best = best_key is None or curr_key > best_key
                should_export = is_best or (
                    not has_exported_merged and curr_key >= (best_key or (-1.0, -1.0, -1.0))
                )

                if is_best:
                    best_key = curr_key
                    best_summary = eval_summary
                    best_eval_path.write_text(json.dumps(eval_summary, indent=2))
                    save_flow_lora_adapter(
                        policy,
                        best_adapter_path,
                        save_dtype=torch.bfloat16 if device.type == "cuda" else None,
                    )
                    export_merged_checkpoint_non_destructive(
                        policy,
                        policy_type,
                        best_merged_dir,
                        source_policy_path=args.policy_path,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                    )
                    has_exported_merged = True
                    logger.info(
                        "NEW BEST at group %d: key=%s -> saved %s & %s",
                        g,
                        curr_key,
                        best_adapter_path,
                        best_merged_dir,
                    )
                elif should_export:
                    save_flow_lora_adapter(
                        policy,
                        best_adapter_path,
                        save_dtype=torch.bfloat16 if device.type == "cuda" else None,
                    )
                    export_merged_checkpoint_non_destructive(
                        policy,
                        policy_type,
                        best_merged_dir,
                        source_policy_path=args.policy_path,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                    )
                    has_exported_merged = True

                _append_history(
                    {
                        "event": "eval",
                        "group": g,
                        "total_episodes": total_episodes,
                        "total_update_steps": trainer.total_update_steps,
                        "is_best": is_best,
                        "ranking_key": list(curr_key),
                        "eval_summary": {k: v for k, v in eval_summary.items() if k != "trials"},
                        "elapsed_s": round(time.perf_counter() - run_t0, 1),
                    }
                )

        # Ensure adapter & merged checkpoint artifacts always exist on completion
        if not best_adapter_path.is_file():
            save_flow_lora_adapter(
                policy,
                best_adapter_path,
                save_dtype=torch.bfloat16 if device.type == "cuda" else None,
            )
        if not has_exported_merged:
            export_merged_checkpoint_non_destructive(
                policy,
                policy_type,
                best_merged_dir,
                source_policy_path=args.policy_path,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
            )
    finally:
        env.close()

    return {
        "policy_path": str(args.policy_path),
        "policy_type": policy_type,
        "reward_mode": args.reward_mode,
        "total_groups": args.total_groups,
        "total_episodes": total_episodes,
        "total_groups_updated": total_groups_updated,
        "total_groups_skipped": total_groups_skipped,
        "total_update_steps": trainer.total_update_steps,
        "best_ranking_key": list(best_key) if best_key is not None else None,
        "best_sim_eval_path": str(best_eval_path) if best_eval_path.is_file() else None,
        "best_adapter_path": str(best_adapter_path),
        "best_merged_dir": str(best_merged_dir),
        "history_path": str(history_path),
        "best_eval_metrics": (
            {k: v for k, v in best_summary.items() if k != "trials"} if best_summary is not None else None
        ),
        "elapsed_s": round(time.perf_counter() - run_t0, 1),
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    summary = run_sim_flow_rl(args)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
