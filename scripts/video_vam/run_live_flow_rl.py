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

"""Episodic live direct Flow-Policy RL (``LoRA-Flow-KTO``) runner — zero separate residual net.

Supports both ``SmolVLAPolicy`` and ``VideoVAMPolicy`` (Cosmos 3 / LTX + SmolExpert) via:
- Native LeRobot policy + pre/postprocessor loading.
- Native ``lerobot.rollout.context`` hardware / 24-D ``pos_vel_load_curr`` / RTC / CUDA-graph /
  30 Hz LeRobot dataset recording support.
- ``--dry-run-offline --offline-episodes 5`` mode to benchmark the full episodic cache -> buffer ->
  ``LoRA-Flow-KTO`` update -> adapter save/merge loop with zero robot hardware connected.

Examples::

    # 1. Zero-hardware offline benchmark on a real checkpoint + recorded dataset
    uv run python scripts/video_vam/run_live_flow_rl.py \\
        --policy-path outputs/smolvla_stack_24d/best \\
        --policy-type smolvla \\
        --demo-dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \\
        --demo-episodes 0:10 \\
        --dry-run-offline --offline-episodes 5 \\
        --save-dir outputs/live_flow_rl_dryrun --export-merged

    # 2. Fast CPU synthetic end-to-end smoke test (zero downloads, zero hardware)
    uv run python scripts/video_vam/run_live_flow_rl.py \\
        --policy-path synthetic --policy-type smolvla \\
        --dry-run-offline --offline-episodes 5 \\
        --update-steps 5 --batch-size 8 \\
        --save-dir outputs/live_flow_rl_smoke --export-merged

    # 3. Live SO-101 robot session with interactive reward prompt + 30 Hz dataset recording
    uv run python scripts/video_vam/run_live_flow_rl.py \\
        --policy-path Orellius/smolvla_stack_24d \\
        --policy-type smolvla \\
        --demo-dataset-repo-id Orellius/so101_stack_cubes_full_telemetry \\
        --demo-episodes 0:52 \\
        --rollout-dataset-repo-id Orellius/rollout_live_flow_rl \\
        --robot-port /dev/ttyACM0 --robot-id shabby \\
        --explore-tau 1.10 --update-steps 30 --batch-size 16 \\
        --save-dir outputs/live_flow_rl_session --export-merged
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import json
import logging
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors
from torch import Tensor, nn

from lerobot.policies.common.flow_rl import (
    FlowKTOConfig,
    FlowLoRAHandle,
    FlowRLTrainer,
    OnlineFlowRLBuffer,
    attach_flow_expert_lora,
    merge_and_unload,
    sample_exploration_noise,
    save_flow_lora_adapter,
)
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
    OBS_STR,
)

logger = logging.getLogger("run_live_flow_rl")


# ---------------------------------------------------------------------------
# Argument Parsing & Episode Slice Helpers
# ---------------------------------------------------------------------------


def parse_episode_spec(spec: str) -> list[int]:
    """Parse ``'0:52'`` or ``'0,1,4,7'`` into a sorted list of episode indices."""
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
    p.add_argument("--policy-path", type=str, required=True, help="Checkpoint dir/HF repo or 'synthetic'.")
    p.add_argument(
        "--policy-type",
        type=str,
        choices=("auto", "smolvla", "video_vam"),
        default="auto",
        help="Policy family (auto-detected from checkpoint if 'auto').",
    )
    p.add_argument("--demo-dataset-repo-id", type=str, default=None, help="SFT demo LeRobot dataset repo ID.")
    p.add_argument("--demo-dataset-revision", type=str, default=None, help="Pinned dataset revision SHA.")
    p.add_argument("--demo-episodes", type=str, default="0:52", help="SFT demo episode slice or list.")
    p.add_argument(
        "--demo-cache-path", type=Path, default=None, help="Optional .pt cache for SFT demo replay."
    )
    p.add_argument("--demo-stride", type=int, default=5, help="Frame subsample stride for SFT demo cache.")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--train-action-out", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--update-steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument(
        "--explore-tau", type=float, default=1.10, help="Initial flow noise scale during online rollout."
    )
    p.add_argument("--beta", type=float, default=1.5, help="Flow-KTO implicit log-ratio beta.")
    p.add_argument("--lambda-neg", type=float, default=0.20, help="Flow-KTO negative repulsion weight.")
    p.add_argument("--lambda-demo", type=float, default=0.50, help="SFT demo anchor weight.")
    p.add_argument("--lambda-kl", type=float, default=0.15, help="Velocity-space KL trust region weight.")
    p.add_argument(
        "--exec-prefix-len", type=int, default=12, help="Executed prefix horizon (12 = 0.4s @ 30Hz)."
    )
    p.add_argument("--real-action-dim", type=int, default=6)
    p.add_argument("--reward-mode", type=str, choices=("interactive", "detector"), default="interactive")
    p.add_argument(
        "--detector-checkpoint", type=Path, default=None, help="Optional sequence success detector path."
    )
    p.add_argument("--save-dir", type=Path, default=Path("outputs/live_flow_rl"))
    p.add_argument(
        "--export-merged", action="store_true", help="Fold LoRA weights & export 0-overhead checkpoint."
    )
    p.add_argument(
        "--subsample-stride", type=int, default=3, help="Frame stride when caching online episodes."
    )
    p.add_argument("--group-id", type=str, default="default", help="Dr. GRPO task/initial-state group ID.")
    p.add_argument("--task", type=str, default="Stack the cubes on top of each other")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--episode-time-s", type=float, default=25.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    # Hardware / native lerobot.rollout.context flags (live mode)
    p.add_argument("--robot-type", type=str, default="so101_follower")
    p.add_argument("--robot-port", type=str, default="/dev/ttyACM0")
    p.add_argument("--robot-id", type=str, default="shabby")
    p.add_argument("--camera-key", type=str, default="front")
    p.add_argument("--camera-index", type=int, default=0)
    p.add_argument("--camera-width", type=int, default=640)
    p.add_argument("--camera-height", type=int, default=480)
    p.add_argument("--record-all-telemetry", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--rollout-dataset-repo-id", type=str, default=None, help="Repo ID (rollout_*) to record episodes."
    )
    p.add_argument("--use-rtc", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--rtc-execution-horizon", type=int, default=10)
    p.add_argument("--rtc-max-guidance-weight", type=float, default=5.0)

    # Offline dry-run mode (zero hardware)
    p.add_argument(
        "--dry-run-offline",
        action="store_true",
        help="Run the full episodic cache -> buffer -> LoRA-Flow-KTO update -> save/merge loop without hardware.",
    )
    p.add_argument(
        "--offline-episodes", type=int, default=5, help="Number of episodes in --dry-run-offline mode."
    )
    p.add_argument(
        "--offline-dataset-repo-id",
        type=str,
        default=None,
        help="Optional dataset for offline episodes (defaults to --demo-dataset-repo-id).",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Policy Detection, Loading & Exploration Noise Context
# ---------------------------------------------------------------------------


def detect_policy_type(policy_path: str, requested: str) -> str:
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
    """Lightweight SmolVLA/SmolExpert-shaped flow policy for hardware-free CLI dry-runs."""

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

    def predict_flow_velocity(self, vis_emb: Tensor, state: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        vis_ctx = self.vis_proj(vis_emb.float()).mean(dim=1, keepdim=True)
        st_ctx = self.state_proj(state.float()).unsqueeze(1)
        t_ctx = self.time_proj(t.float().unsqueeze(-1)).unsqueeze(1)
        h = self.action_in_proj(x_t.float()) + vis_ctx + st_ctx + t_ctx
        for layer in self._layers():
            q = layer.self_attn.q_proj(h)
            k = layer.self_attn.k_proj(h)
            v = layer.self_attn.v_proj(h)
            attn = torch.softmax((q @ k.transpose(-2, -1)) * (self.d_model**-0.5), dim=-1) @ v
            h = layer.norm(h + layer.self_attn.o_proj(attn))
        return self.action_out_proj(h)


def load_policy_and_processors(
    policy_path: str,
    policy_type: str,
    device: torch.device,
    task: str,
) -> tuple[nn.Module, Any, Any, Tensor | None, Tensor | None]:
    """Load policy + pre/postprocessors + cached language tokens (SmolVLA)."""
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


@contextlib.contextmanager
def exploration_noise_context(policy: nn.Module, tau: float) -> Iterator[None]:
    """Temporarily scale initial flow noise by ``tau`` during online RL rollout."""
    if abs(tau - 1.0) < 1e-6:
        yield
        return

    vla_model = getattr(policy, "model", None)
    decoder = getattr(policy, "decoder", None)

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

    if decoder is not None and hasattr(decoder, "_noise_for_seed"):
        orig_fn = decoder._noise_for_seed

        def _scaled_decoder_noise(batch_size: int, device: torch.device, seed: int) -> Tensor:
            return sample_exploration_noise(
                (batch_size, 30, int(decoder.max_action_dim)),
                device,
                tau=tau,
                dtype=decoder.action_in_proj.weight.dtype,
            )

        decoder._noise_for_seed = _scaled_decoder_noise
        try:
            yield
        finally:
            decoder._noise_for_seed = orig_fn
        return

    yield


# ---------------------------------------------------------------------------
# Feature Caching from LeRobot Datasets & Live Tapes
# ---------------------------------------------------------------------------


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
    d = min(x.shape[-1], mean.shape[0])
    out = x.clone()
    out[..., :d] = (x[..., :d] - mean[:d].to(x)) / (std[:d].to(x) + 1e-8)
    return out


@torch.no_grad()
def encode_frames_for_policy(
    policy: nn.Module,
    policy_type: str,
    frames_rgb: list[np.ndarray],
    device: torch.device,
    *,
    cam_key: str = "observation.images.front",
    encode_bs: int = 32,
) -> Tensor:
    """Encode RGB ``[H, W, 3]`` uint8 frames into frozen visual embeddings for the policy."""
    if not frames_rgb:
        raise ValueError("Cannot encode an empty frame list")

    if isinstance(policy, _SyntheticFlowPolicy):
        n = len(frames_rgb)
        arr = np.stack(frames_rgb, axis=0).astype(np.float32) / 255.0
        pooled = torch.from_numpy(arr.mean(axis=(1, 2)))  # [N, 3]
        proj = torch.zeros((n, 4, policy.vis_dim), dtype=torch.bfloat16)
        proj[:, :, :3] = pooled[:, None, :].to(torch.bfloat16)
        return proj

    if policy_type == "smolvla":
        embs: list[Tensor] = []
        for s in range(0, len(frames_rgb), encode_bs):
            batch_np = np.stack(frames_rgb[s : s + encode_bs], axis=0)
            imgs = (
                torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
            )
            prep_imgs, _ = policy.prepare_images({cam_key: imgs})  # type: ignore[operator]
            use_amp = device.type == "cuda"
            ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
            with ctx:
                if len(prep_imgs) == 1:
                    emb = policy.model.vlm_with_expert.embed_image(prep_imgs[0]).to(torch.bfloat16)  # type: ignore[union-attr]
                else:
                    parts = [
                        policy.model.vlm_with_expert.embed_image(im).to(torch.bfloat16)  # type: ignore[union-attr]
                        for im in prep_imgs
                    ]
                    emb = torch.stack(parts, dim=1)
            embs.append(emb.cpu())
        return torch.cat(embs, dim=0)

    if policy_type == "video_vam":
        from lerobot.policies.vam.modeling_video_vam import restore_uint8_history

        expected_hist = max(1, int(getattr(policy.config, "history_size", 5)))  # type: ignore[union-attr]
        tgt_h = int(getattr(policy.config, "cosmos3_image_height", 480))  # type: ignore[union-attr]
        tgt_w = int(getattr(policy.config, "cosmos3_image_width", 640))  # type: ignore[union-attr]
        contexts: list[Tensor] = []
        n = len(frames_rgb)
        for i in range(n):
            hist_frames = [frames_rgb[max(0, i - (expected_hist - 1 - k))] for k in range(expected_hist)]
            hist_np = np.stack(hist_frames, axis=0)  # [T, H, W, 3]
            hist_t = torch.from_numpy(hist_np).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, T, H, W]
            uint8_hist = restore_uint8_history(
                hist_t, expected_frames=expected_hist, target_size=(tgt_h, tgt_w)
            )
            ctx_emb = policy._extract_context(uint8_hist, feature_seed=0)  # type: ignore[operator]
            contexts.append(ctx_emb[0].detach().to(device="cpu", dtype=torch.bfloat16))
        return torch.stack(contexts, dim=0)

    raise ValueError(f"Unsupported policy_type={policy_type!r}")


def load_episodes_from_dataset(
    repo_id: str,
    ep_indices: list[int],
    policy: nn.Module,
    policy_type: str,
    preprocessor: Any,
    device: torch.device,
    *,
    revision: str | None = None,
    cam_key: str = "observation.images.front",
    stride: int = 5,
    horizon: int = 30,
) -> list[dict[str, Any]]:
    """Decode and cache episodes from a ``LeRobotDataset`` using sequential PyAV decoding."""
    import av

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=repo_id, revision=revision)
    meta = ds.meta
    hf = ds.hf_dataset
    ep_col = np.asarray(hf["episode_index"])
    ts_col = np.asarray(hf["timestamp"], dtype=np.float64)
    st_col = np.asarray(hf["observation.state"], dtype=np.float32)
    act_col = np.asarray(hf["action"], dtype=np.float32)

    s_mean, s_std, a_mean, a_std = _extract_normalizer_stats(preprocessor)
    should_norm = policy_type == "smolvla"

    results: list[dict[str, Any]] = []
    for ep_idx in ep_indices:
        idxs = np.nonzero(ep_col == ep_idx)[0]
        if len(idxs) == 0:
            continue
        ep_meta = meta.episodes[ep_idx]
        from_ts = float(ep_meta[f"videos/{cam_key}/from_timestamp"])
        vp = str(ds.root / meta.get_video_file_path(ep_idx, cam_key))

        ep_states = torch.from_numpy(st_col[idxs])
        ep_actions = torch.from_numpy(act_col[idxs])
        if should_norm:
            ep_states = _normalize_tensor(ep_states, s_mean, s_std)
            ep_actions = _normalize_tensor(ep_actions, a_mean, a_std)

        frame_indices = list(range(0, len(idxs), max(1, stride)))
        query_ts = ts_col[idxs[frame_indices]] + from_ts

        frames_all: list[np.ndarray] = []
        ts_all: list[float] = []
        with av.open(vp) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            tb = float(stream.time_base) if stream.time_base is not None else 1.0 / float(meta.fps)
            fps_v = float(stream.average_rate) if stream.average_rate is not None else float(meta.fps)
            for fr in container.decode(stream):
                frames_all.append(fr.to_ndarray(format="rgb24"))
                ts_all.append(float(fr.pts * tb) if fr.pts is not None else len(ts_all) / fps_v)

        selected_frames: list[np.ndarray] = []
        n_v = len(frames_all)
        for qt in query_ts:
            pos = bisect.bisect_left(ts_all, float(qt))
            if pos <= 0:
                fi = 0
            elif pos >= n_v:
                fi = n_v - 1
            else:
                fi = pos if abs(ts_all[pos] - qt) < abs(qt - ts_all[pos - 1]) else pos - 1
            selected_frames.append(frames_all[fi])

        vis_emb = encode_frames_for_policy(policy, policy_type, selected_frames, device, cam_key=cam_key)
        results.append(
            {
                "episode_index": ep_idx,
                "cached_vis_emb": vis_emb,
                "states": ep_states[frame_indices],
                "actions_tape": ep_actions,
                "frame_indices": frame_indices,
                "horizon": horizon,
            }
        )
    return results


def _resolve_horizon(policy: nn.Module, policy_type: str) -> int:
    if isinstance(policy, _SyntheticFlowPolicy):
        return policy.horizon
    if policy_type == "smolvla":
        return int(getattr(policy.config, "chunk_size", 50))  # type: ignore[union-attr]
    return 30


def _make_synthetic_episode(
    policy: nn.Module,
    policy_type: str,
    *,
    horizon: int,
    num_frames: int = 45,
    subsample_stride: int = 3,
    reward: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Generate a deterministic synthetic 30 Hz episode tape matching the policy's exact dims."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    frame_indices = list(range(0, num_frames, max(1, subsample_stride)))
    n_sub = len(frame_indices)

    if isinstance(policy, _SyntheticFlowPolicy):
        vis_shape = (n_sub, 4, policy.vis_dim)
        state_dim = policy.state_dim
        action_dim = policy.max_action_dim
    elif policy_type == "smolvla":
        cfg = policy.config  # type: ignore[union-attr]
        state_ft = cfg.input_features.get(OBS_STATE)
        state_dim = int(state_ft.shape[0]) if state_ft is not None else 6
        act_ft = cfg.action_feature
        action_dim = int(act_ft.shape[0]) if act_ft is not None else 6
        hidden = int(policy.model.vlm_with_expert.config.text_config.hidden_size)  # type: ignore[union-attr]
        vis_shape = (n_sub, 64, hidden)
    else:
        dec = policy.decoder  # type: ignore[union-attr]
        state_dim = int(getattr(dec, "state_dim", 6))
        action_dim = int(getattr(dec, "action_dim", 6))
        in_ch = int(getattr(dec.context_adapter, "input_channels", 2048))
        vis_shape = (n_sub, 16, in_ch)

    vis_emb = torch.randn(vis_shape, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    states = torch.randn((n_sub, state_dim), generator=gen, dtype=torch.float32) * 0.5
    # Distinct action modes for positive vs negative synthetic episodes
    sign = 1.0 if reward > 0.5 else -1.0
    t_grid = torch.linspace(0.0, 1.0, num_frames).unsqueeze(-1)
    actions_tape = sign * 0.5 * torch.sin(t_grid * 3.14159) + 0.05 * torch.randn(
        (num_frames, action_dim), generator=gen, dtype=torch.float32
    )
    return {
        "cached_vis_emb": vis_emb,
        "states": states,
        "actions_tape": actions_tape,
        "frame_indices": frame_indices,
        "horizon": horizon,
    }


# ---------------------------------------------------------------------------
# Reward Scoring & Checkpoint Export
# ---------------------------------------------------------------------------


def prompt_interactive_reward(ep_idx: int) -> tuple[float | None, bool, bool]:
    """Prompt operator after a live episode.

    Returns ``(reward_or_none_if_discard, is_intervention, should_quit)``.
    """
    while True:
        try:
            ans = (
                input(
                    f"\n[Episode {ep_idx}] Label outcome: [s]uccess / [f]ailure / [i]ntervention / [d]iscard / [q]uit > "
                )
                .strip()
                .lower()
            )
        except EOFError:
            return None, False, True
        if ans in ("s", "success", "1"):
            return 1.0, False, False
        if ans in ("f", "fail", "failure", "0"):
            return 0.0, False, False
        if ans in ("i", "intervene", "intervention"):
            return 1.0, True, False
        if ans in ("d", "discard"):
            return None, False, False
        if ans in ("q", "quit"):
            return None, False, True
        print("Unrecognized choice. Enter one of: s, f, i, d, q.")


def score_episode_with_detector(
    detector_checkpoint: Path | None,
    states: Tensor,
    cached_vis_emb: Tensor,
) -> float:
    """Evaluate a sequence success detector checkpoint on an episode tape."""
    if detector_checkpoint is None or not detector_checkpoint.is_file():
        raise ValueError("--reward-mode=detector requires an existing --detector-checkpoint file.")
    detector = torch.jit.load(str(detector_checkpoint), map_location="cpu")
    detector.eval()
    with torch.no_grad():
        logits = detector(cached_vis_emb.float().unsqueeze(0), states.float().unsqueeze(0))
        prob = float(torch.sigmoid(logits).reshape(-1)[-1].item())
    logger.info("Sequence detector success probability: %.4f", prob)
    return 1.0 if prob >= 0.5 else 0.0


def export_merged_checkpoint(
    policy: nn.Module,
    policy_type: str,
    save_dir: Path,
    *,
    preprocessor: Any = None,
    postprocessor: Any = None,
) -> Path:
    """Merge Flow LoRA weights in-place and export a standard 0.0 ms overhead checkpoint."""
    merged_dir = save_dir / "merged_checkpoint"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merge_and_unload(policy)

    if isinstance(policy, _SyntheticFlowPolicy):
        out_path = merged_dir / "model.safetensors"
        save_safetensors(
            {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}, str(out_path)
        )
        return merged_dir

    if policy_type == "smolvla" and hasattr(policy, "save_pretrained"):
        policy.save_pretrained(merged_dir)  # type: ignore[operator]
        if preprocessor is not None and hasattr(preprocessor, "save_pretrained"):
            preprocessor.save_pretrained(merged_dir)
        if postprocessor is not None and hasattr(postprocessor, "save_pretrained"):
            postprocessor.save_pretrained(merged_dir)
        return merged_dir

    if policy_type == "video_vam" and hasattr(policy, "decoder"):
        dec_sd = {k: v.detach().cpu().contiguous() for k, v in policy.decoder.state_dict().items()}  # type: ignore[union-attr]
        save_safetensors(dec_sd, str(merged_dir / "best.safetensors"))
        if hasattr(policy, "config") and hasattr(policy.config, "save_pretrained"):
            policy.config.save_pretrained(merged_dir)  # type: ignore[union-attr]
        return merged_dir

    out_path = merged_dir / "model.safetensors"
    save_safetensors(
        {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}, str(out_path)
    )
    return merged_dir


# ---------------------------------------------------------------------------
# Offline Dry-Run Mode & Live Robot Mode
# ---------------------------------------------------------------------------


def run_dry_run_offline(args: argparse.Namespace) -> dict[str, Any]:
    """Benchmark the complete episodic cache -> buffer -> LoRA-Flow-KTO -> save/merge loop offline."""
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    policy_type = detect_policy_type(args.policy_path, args.policy_type)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[dry-run-offline] Loading policy=%s (type=%s) on %s", args.policy_path, policy_type, device)
    policy, preprocessor, postprocessor, lang_tokens, lang_masks = load_policy_and_processors(
        args.policy_path, policy_type, device, args.task
    )
    horizon = _resolve_horizon(policy, policy_type)

    handle = attach_flow_expert_lora(
        policy,
        r=args.lora_rank,
        alpha=args.lora_alpha,
        train_action_out=args.train_action_out,
    )
    logger.info(
        "[dry-run-offline] Attached Flow LoRA (kind=%s, r=%d, alpha=%.1f, trainable=%d / %d params)",
        handle.policy_kind,
        handle.r,
        handle.alpha,
        handle.num_trainable_params,
        handle.num_total_params,
    )
    initial_ptrs = handle.param_data_ptrs()

    buf = OnlineFlowRLBuffer(storage_device="cpu", vis_dtype=torch.bfloat16)

    # 1. Populate SFT demo anchor buffer
    if args.demo_cache_path is not None and args.demo_cache_path.is_file():
        n_loaded = buf.load_demo_cache(args.demo_cache_path)
        logger.info(
            "[dry-run-offline] Loaded %d cached SFT demo episodes from %s", n_loaded, args.demo_cache_path
        )
    elif args.demo_dataset_repo_id is not None and args.policy_path != "synthetic":
        demo_eps = parse_episode_spec(args.demo_episodes)
        cached_demos = load_episodes_from_dataset(
            args.demo_dataset_repo_id,
            demo_eps,
            policy,
            policy_type,
            preprocessor,
            device,
            revision=args.demo_dataset_revision,
            cam_key=f"observation.images.{args.camera_key}",
            stride=args.demo_stride,
            horizon=horizon,
        )
        for item in cached_demos:
            buf.add_demo_episode(
                cached_vis_emb=item["cached_vis_emb"],
                states=item["states"],
                actions_tape=item["actions_tape"],
                frame_indices=item["frame_indices"],
                horizon=item["horizon"],
            )
        if args.demo_cache_path is not None:
            buf.save_demo_cache(args.demo_cache_path)
        logger.info(
            "[dry-run-offline] Cached %d SFT demo episodes (%d samples)",
            buf.num_demo_episodes,
            buf.num_demo_samples,
        )
    else:
        for i in range(2):
            ep_data = _make_synthetic_episode(
                policy, policy_type, horizon=horizon, reward=1.0, seed=args.seed + 1000 + i
            )
            buf.add_demo_episode(**ep_data)
        logger.info("[dry-run-offline] Seeded %d synthetic SFT demo episodes", buf.num_demo_episodes)

    kto_cfg = FlowKTOConfig(
        real_action_dim=args.real_action_dim,
        exec_prefix_len=args.exec_prefix_len,
        beta=args.beta,
        lambda_neg=args.lambda_neg,
        lambda_demo=args.lambda_demo,
        lambda_kl=args.lambda_kl,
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

    # 2. Load or synthesize offline episodes
    offline_repo = args.offline_dataset_repo_id or args.demo_dataset_repo_id
    offline_data: list[dict[str, Any]] = []
    if offline_repo is not None and args.policy_path != "synthetic":
        demo_set = set(parse_episode_spec(args.demo_episodes))
        start_ep = (max(demo_set) + 1) if demo_set else 0
        ep_ids = list(range(start_ep, start_ep + args.offline_episodes))
        offline_data = load_episodes_from_dataset(
            offline_repo,
            ep_ids,
            policy,
            policy_type,
            preprocessor,
            device,
            revision=args.demo_dataset_revision,
            cam_key=f"observation.images.{args.camera_key}",
            stride=args.subsample_stride,
            horizon=horizon,
        )
    if not offline_data:
        for i in range(args.offline_episodes):
            # Episode 0 is a failure to verify zero-success safety; subsequent episodes alternate 1/0.
            r_val = 0.0 if i == 0 else (1.0 if i % 2 == 1 else 0.0)
            offline_data.append(
                _make_synthetic_episode(
                    policy,
                    policy_type,
                    horizon=horizon,
                    subsample_stride=args.subsample_stride,
                    reward=r_val,
                    seed=args.seed + i,
                )
            )

    metrics_path = args.save_dir / "metrics.jsonl"
    history: list[dict[str, float]] = []

    for ep_i, ep_data in enumerate(offline_data):
        reward = 0.0 if ep_i == 0 else (1.0 if ep_i % 2 == 1 else 0.0)
        buf.add_episode(
            cached_vis_emb=ep_data["cached_vis_emb"],
            states=ep_data["states"],
            actions_tape=ep_data["actions_tape"],
            frame_indices=ep_data["frame_indices"],
            horizon=ep_data["horizon"],
            reward=reward,
            group_id=args.group_id,
        )
        stats = trainer.update(num_steps=args.update_steps, batch_size=args.batch_size)
        stats["episode"] = float(ep_i)
        stats["episode_reward"] = float(reward)
        history.append(stats)

        with metrics_path.open("a") as f:
            f.write(json.dumps(stats) + "\n")

        logger.info(
            "[ep %d/%d] R=%.0f | loss=%.4f (pos=%.4f neg=%.4f demo=%.4f kl=%.5f) | ell=%.4f ref=%.4f | %.2fs",
            ep_i + 1,
            len(offline_data),
            reward,
            stats["loss_total"],
            stats["loss_pos"],
            stats["loss_neg"],
            stats["loss_demo"],
            stats["loss_kl"],
            stats["mean_ell_theta"],
            stats["mean_ell_ref"],
            stats["update_s"],
        )

        # Verify CUDA-graph parameter storage invariance across AdamW.step()
        if handle.param_data_ptrs() != initial_ptrs:
            raise AssertionError("Flow LoRA parameter storage addresses changed during AdamW update!")

    adapter_path = save_flow_lora_adapter(
        policy,
        args.save_dir / "flow_lora_adapter.safetensors",
        save_dtype=torch.bfloat16 if device.type == "cuda" else None,
    )
    logger.info(
        "[dry-run-offline] Saved Flow LoRA adapter to %s (%.1f KB)",
        adapter_path,
        adapter_path.stat().st_size / 1024.0,
    )

    merged_dir: Path | None = None
    if args.export_merged:
        merged_dir = export_merged_checkpoint(
            policy, policy_type, args.save_dir, preprocessor=preprocessor, postprocessor=postprocessor
        )
        logger.info("[dry-run-offline] Exported merged 0-overhead checkpoint to %s", merged_dir)

    return {
        "episodes_run": len(history),
        "last_metrics": history[-1] if history else {},
        "adapter_path": str(adapter_path),
        "merged_dir": str(merged_dir) if merged_dir is not None else None,
    }


def run_live_robot_session(args: argparse.Namespace) -> None:
    """Run episodic live RL on a physical robot using native ``lerobot.rollout.context``."""
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets import VideoEncodingManager
    from lerobot.inference import RTCInferenceConfig, SyncInferenceConfig
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.processor import transition_to_robot_action
    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.rollout import EpisodicStrategyConfig, RolloutConfig, build_rollout_context
    from lerobot.rollout.strategies.core import send_next_action
    from lerobot.utils.cycle_timer import CycleTimer
    from lerobot.utils.feature_utils import build_dataset_frame

    device = torch.device(args.device)
    policy_type = detect_policy_type(args.policy_path, args.policy_type)
    args.save_dir.mkdir(parents=True, exist_ok=True)

    policy_cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    policy_cfg.pretrained_path = Path(args.policy_path)

    cam_cfg = OpenCVCameraConfig(
        index_or_path=args.camera_index,
        width=args.camera_width,
        height=args.camera_height,
        fps=args.fps,
    )
    robot_cfg = SOFollowerRobotConfig(
        port=args.robot_port,
        id=args.robot_id,
        cameras={args.camera_key: cam_cfg},
        record_all_telemetry=args.record_all_telemetry,
    )

    inference_cfg: RTCInferenceConfig | SyncInferenceConfig
    if args.use_rtc:
        inference_cfg = RTCInferenceConfig(
            rtc=RTCConfig(
                enabled=True,
                execution_horizon=args.rtc_execution_horizon,
                max_guidance_weight=args.rtc_max_guidance_weight,
            )
        )
    else:
        inference_cfg = SyncInferenceConfig()

    dataset_cfg: DatasetRecordConfig | None = None
    if args.rollout_dataset_repo_id is not None:
        dataset_cfg = DatasetRecordConfig(
            repo_id=args.rollout_dataset_repo_id,
            single_task=args.task,
            fps=args.fps,
            episode_time_s=args.episode_time_s,
            num_episodes=args.num_episodes,
            push_to_hub=False,
        )

    rollout_cfg = RolloutConfig(
        robot=robot_cfg,
        policy=policy_cfg,
        inference=inference_cfg,
        strategy=EpisodicStrategyConfig(),
        dataset=dataset_cfg,
        fps=args.fps,
        device=str(device),
        task=args.task,
    )

    shutdown_event = threading.Event()
    ctx = build_rollout_context(rollout_cfg, shutdown_event)
    policy = ctx.policy.policy
    if policy is None:
        raise RuntimeError("Live Flow RL requires a local policy (not remote inference)")

    horizon = _resolve_horizon(policy, policy_type)
    lang_tokens = lang_masks = None
    if policy_type == "smolvla":
        lang_tokens, lang_masks = _tokenize_smolvla_task(policy, ctx.policy.preprocessor, args.task, device)

    # Attach Flow LoRA BEFORE first rollout so inference CUDA graphs capture exact adapter pointers.
    handle: FlowLoRAHandle = attach_flow_expert_lora(
        policy,
        r=args.lora_rank,
        alpha=args.lora_alpha,
        train_action_out=args.train_action_out,
    )
    logger.info(
        "Attached Flow LoRA to live %s policy: %d trainable params",
        handle.policy_kind,
        handle.num_trainable_params,
    )

    buf = OnlineFlowRLBuffer(storage_device="cpu", vis_dtype=torch.bfloat16)
    if args.demo_cache_path is not None and args.demo_cache_path.is_file():
        buf.load_demo_cache(args.demo_cache_path)
    elif args.demo_dataset_repo_id is not None:
        demo_eps = parse_episode_spec(args.demo_episodes)
        for item in load_episodes_from_dataset(
            args.demo_dataset_repo_id,
            demo_eps,
            policy,
            policy_type,
            ctx.policy.preprocessor,
            device,
            revision=args.demo_dataset_revision,
            cam_key=f"observation.images.{args.camera_key}",
            stride=args.demo_stride,
            horizon=horizon,
        ):
            buf.add_demo_episode(
                cached_vis_emb=item["cached_vis_emb"],
                states=item["states"],
                actions_tape=item["actions_tape"],
                frame_indices=item["frame_indices"],
                horizon=item["horizon"],
            )
        if args.demo_cache_path is not None:
            buf.save_demo_cache(args.demo_cache_path)

    kto_cfg = FlowKTOConfig(
        real_action_dim=args.real_action_dim,
        exec_prefix_len=args.exec_prefix_len,
        beta=args.beta,
        lambda_neg=args.lambda_neg,
        lambda_demo=args.lambda_demo,
        lambda_kl=args.lambda_kl,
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

    s_mean, s_std, a_mean, a_std = _extract_normalizer_stats(ctx.policy.preprocessor)
    should_norm = policy_type == "smolvla"
    cam_full_key = f"observation.images.{args.camera_key}"
    metrics_path = args.save_dir / "metrics.jsonl"

    robot = ctx.hardware.robot_wrapper
    dataset = ctx.data.dataset
    features = ctx.data.dataset_features
    engine = ctx.policy.inference
    engine.start()

    from lerobot.rollout.controller import ActionInterpolator

    interpolator = ActionInterpolator(multiplier=1)
    timer = CycleTimer(args.fps, 1)

    video_ctx = VideoEncodingManager(dataset) if dataset is not None else contextlib.nullcontext()
    try:
        with video_ctx:
            for ep_i in range(args.num_episodes):
                if shutdown_event.is_set():
                    break
                engine.reset()
                interpolator.reset()
                timer.start_episode()

                ep_frames: list[np.ndarray] = []
                ep_states: list[np.ndarray] = []
                ep_actions: list[np.ndarray] = []

                logger.info(
                    "=== Live Episode %d/%d (explore_tau=%.2f) ===",
                    ep_i + 1,
                    args.num_episodes,
                    args.explore_tau,
                )
                start_t = time.perf_counter()
                with exploration_noise_context(policy, args.explore_tau):
                    while (time.perf_counter() - start_t) < args.episode_time_s:
                        if shutdown_event.is_set():
                            break
                        timer.tick()
                        obs = robot.get_observation()
                        obs_proc = ctx.processors.robot_observation_processor(obs)
                        step = send_next_action(obs_proc, obs, ctx, interpolator, timer)
                        if step is not None:
                            action_dict = transition_to_robot_action(step)
                            obs_frame = build_dataset_frame(features, obs_proc, prefix=OBS_STR)
                            act_frame = build_dataset_frame(features, action_dict, prefix=ACTION)
                            if dataset is not None:
                                dataset.add_frame({**obs_frame, **act_frame, "task": args.task})
                            if cam_full_key in obs_frame:
                                ep_frames.append(np.asarray(obs_frame[cam_full_key], dtype=np.uint8))
                            if OBS_STATE in obs_frame:
                                ep_states.append(np.asarray(obs_frame[OBS_STATE], dtype=np.float32))
                            if ACTION in act_frame:
                                ep_actions.append(np.asarray(act_frame[ACTION], dtype=np.float32))
                        engine.pump_query(obs_proc)
                        timer.wait()

                if not ep_frames or not ep_actions:
                    logger.warning("Episode %d captured 0 steps; skipping.", ep_i)
                    if dataset is not None:
                        dataset.clear_episode_buffer()
                    continue

                frame_indices = list(range(0, len(ep_frames), max(1, args.subsample_stride)))
                vis_emb = encode_frames_for_policy(
                    policy,
                    policy_type,
                    [ep_frames[i] for i in frame_indices],
                    device,
                    cam_key=cam_full_key,
                )
                st_tensor = torch.from_numpy(np.stack([ep_states[i] for i in frame_indices], axis=0))
                act_tape = torch.from_numpy(np.stack(ep_actions, axis=0))
                if should_norm:
                    st_tensor = _normalize_tensor(st_tensor, s_mean, s_std)
                    act_tape = _normalize_tensor(act_tape, a_mean, a_std)

                if args.reward_mode == "interactive":
                    reward, is_inter, should_quit = prompt_interactive_reward(ep_i)
                    if should_quit:
                        if dataset is not None:
                            dataset.clear_episode_buffer()
                        break
                    if reward is None:
                        if dataset is not None:
                            dataset.clear_episode_buffer()
                        continue
                else:
                    reward = score_episode_with_detector(args.detector_checkpoint, st_tensor, vis_emb)
                    is_inter = False

                if dataset is not None:
                    dataset.save_episode()

                inter_mask = torch.full((len(frame_indices),), is_inter, dtype=torch.bool)
                buf.add_episode(
                    cached_vis_emb=vis_emb,
                    states=st_tensor,
                    actions_tape=act_tape,
                    frame_indices=frame_indices,
                    horizon=horizon,
                    reward=reward,
                    is_intervention=inter_mask,
                    group_id=args.group_id,
                )

                stats = trainer.update(num_steps=args.update_steps, batch_size=args.batch_size)
                stats["episode"] = float(ep_i)
                stats["episode_reward"] = float(reward)
                with metrics_path.open("a") as f:
                    f.write(json.dumps(stats) + "\n")

                save_flow_lora_adapter(
                    policy,
                    args.save_dir / "flow_lora_adapter.safetensors",
                    save_dtype=torch.bfloat16,
                )
                logger.info(
                    "Updated LoRA-Flow-KTO after ep %d (R=%.0f): loss=%.4f kl=%.5f sr=%.1f%% in %.2fs",
                    ep_i,
                    reward,
                    stats["loss_total"],
                    stats["loss_kl"],
                    100.0 * stats["online_success_rate"],
                    stats["update_s"],
                )
    finally:
        engine.stop()
        robot.inner.disconnect()
        if dataset is not None:
            dataset.finalize()
        if args.export_merged:
            merged_dir = export_merged_checkpoint(
                policy,
                policy_type,
                args.save_dir,
                preprocessor=ctx.policy.preprocessor,
                postprocessor=ctx.policy.postprocessor,
            )
            logger.info("Exported merged 0-overhead checkpoint to %s", merged_dir)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if args.dry_run_offline:
        summary = run_dry_run_offline(args)
        print(json.dumps(summary, indent=2))
        return 0
    run_live_robot_session(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
