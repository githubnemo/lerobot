#!/usr/bin/env python

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

"""
SmolVLA:

[Paper](https://huggingface.co/papers/2506.01844)

Designed by Hugging Face.

Install smolvla extra dependencies:
```bash
pip install -e ".[smolvla]"
```

Example of finetuning the smolvla pretrained model (`smolvla_base`):
```bash
lerobot-train \
--policy.path=lerobot/smolvla_base \
--dataset.repo_id=<USER>/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of finetuning a smolVLA. SmolVLA is composed of a pretrained VLM,
and an action expert.
```bash
lerobot-train \
--policy.type=smolvla \
--dataset.repo_id=<USER>/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of using the smolvla pretrained model outside LeRobot training framework:
```python
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
```

"""

import hashlib
import inspect
import logging
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Unpack

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.configs import FeatureType
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.feature_spec import FeatureSpec
from lerobot.utils.import_utils import require_package

from ..common.camera_rays import compute_plucker_ray_grid
from ..common.flow_matching import (
    FlowConvention,
    euler_integrate,
    make_flow_matching_inputs,
    sample_noise,
    sample_time_beta,
)
from ..common.vla_utils import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad,
)
from ..pretrained import PreTrainedPolicy, RTCActionSelectKwargs
from ..rtc.modeling_rtc import RTCProcessor
from ..utils import (
    populate_queues,
)
from .configuration_smolvla import SmolVLAConfig
from .smolvlm_with_expert import SmolVLMWithExpertModel, _reinitialize_module


def normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def safe_arcsin(value):
    # This ensures that the input stays within
    # [−1,1] to avoid invalid values for arcsin
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def aloha_gripper_to_angular(value):
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with smolvla which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return safe_arcsin(value)

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # Normalize to [0, 1].
    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    return normalize(value, min_val=0.4, max_val=1.5)


def aloha_gripper_from_angular(value):
    # Convert from the gripper position used by smolvla to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    value = unnormalize(value, min_val=0.4, max_val=1.5)

    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return normalize(value, min_val=-0.6213, max_val=1.4910)


def aloha_gripper_from_angular_inv(value):
    # Directly inverts the gripper_from_angular function.
    value = unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return normalize(value, min_val=0.4, max_val=1.5)


class SmolVLAPolicy(PreTrainedPolicy):
    """Wrapper class around VLAFlowMatching model to train and run inference within LeRobot."""

    config_class = SmolVLAConfig
    name = "smolvla"

    @staticmethod
    def _state_digest(state: dict[str, Tensor]) -> str:
        digest = hashlib.sha256()
        for name in sorted(state):
            value = state[name].detach().to(device="cpu").contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("utf-8"))
            digest.update(repr(tuple(value.shape)).encode("utf-8"))
            digest.update(value.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def apply_vision_randomization(self, seed: int) -> dict[str, object]:
        """Randomize only the loaded SmolVLM vision tower using a deterministic seed.

        This method is deliberately called by ``lerobot_train`` after ``make_policy``. The
        load-time path stays inert so evaluation/checkpoint loads never mutate weights.
        """
        if not isinstance(seed, int):
            raise TypeError(f"SmolVLA vision randomization seed must be an int, got {seed!r}.")

        vision_model = self.model.vlm_with_expert.get_vlm_model().vision_model
        target_name = next(
            (name for name, module in self.model.named_modules() if module is vision_model),
            None,
        )
        if target_name is None:
            raise RuntimeError("Could not locate SmolVLA vision_model in the policy module tree.")

        before_policy = {
            name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()
        }
        target_keys = {
            name for name in before_policy if name == target_name or name.startswith(f"{target_name}.")
        }
        if not target_keys:
            raise RuntimeError(f"Vision target {target_name!r} has no state tensors.")
        before_target = {name: before_policy[name] for name in sorted(target_keys)}
        before_sha256 = self._state_digest(before_target)

        _reinitialize_module(vision_model, seed)
        # SmolVLA's normal recipe freezes the vision encoder and keeps it in eval mode.
        self.model.vlm_with_expert.set_requires_grad()

        after_policy = {name: value.detach().cpu() for name, value in self.model.state_dict().items()}
        after_target = {name: after_policy[name] for name in sorted(target_keys)}
        after_sha256 = self._state_digest(after_target)
        changed_tensor_count = sum(
            not torch.equal(before_target[name], after_target[name]) for name in target_keys
        )
        if before_sha256 == after_sha256 or changed_tensor_count == 0:
            raise AssertionError(
                "SmolVLA vision randomization did not change any target tensor; refusing to train."
            )

        untouched = [
            name
            for name, value in before_policy.items()
            if name not in target_keys and not torch.equal(value, after_policy[name])
        ]
        if untouched:
            raise AssertionError(
                "SmolVLA vision randomization changed non-vision tensors: " + ", ".join(untouched[:8])
            )

        target_fqn = f"{type(vision_model).__module__}.{type(vision_model).__qualname__}"
        source_file = inspect.getsourcefile(type(self)) or "<unknown>"
        metadata: dict[str, object] = {
            "sys_executable": sys.executable,
            "lerobot_source_file": source_file,
            "target_module_fqn": target_fqn,
            "target_module_path": target_name,
            "seed": seed,
            "before_sha256": before_sha256,
            "after_sha256": after_sha256,
            "changed_tensor_count": changed_tensor_count,
        }
        logging.info(
            "SmolVLA vision randomization provenance: %s",
            " ".join(f"{key}={value}" for key, value in metadata.items()),
        )

        self.config.vision_randomization_applied = True
        self.config.vision_randomization_seed = seed
        self.config.vision_randomization_target_fqn = target_fqn
        self.config.vision_randomization_source_file = source_file
        self.config.vision_randomization_before_sha256 = before_sha256
        self.config.vision_randomization_after_sha256 = after_sha256
        self.config.vision_randomization_changed_tensor_count = changed_tensor_count
        return metadata

    def supports_rtc(self) -> bool:
        return True

    def __init__(
        self,
        config: SmolVLAConfig,
        **kwargs,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
        """

        require_package("transformers", extra="smolvla")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = VLAFlowMatching(config, rtc_processor=self.rtc_processor)
        self._checkpoint_dir: Path | None = None
        self._state_pos6_stats_loaded: bool = False
        self._state_pos6_mean: Tensor | None = None
        self._state_pos6_std: Tensor | None = None
        if torch.cuda.is_available() and os.environ.get("LEROBOT_TRITON_KERNELS", "1") != "0":
            from lerobot.policies.vam.triton_kernels import patch_model_with_triton_kernels

            patch_model_with_triton_kernels(self.model.vlm_with_expert, patch_mlp=False)
        self.reset()

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path: str | Path, *args: Any, **kwargs: Any):
        policy = super().from_pretrained(pretrained_name_or_path, *args, **kwargs)
        p = Path(pretrained_name_or_path)
        if p.is_dir():
            policy._checkpoint_dir = p
        return policy

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }
        self._timed_obs_history: deque[tuple[float, dict[str, Tensor], Tensor | None]] = deque(maxlen=512)

    def _resolve_state_pos6_stats(self) -> tuple[Tensor | None, Tensor | None]:
        """Lazily load 6-D physical state mean/std (for unnormalizing live pose history)."""
        if self._state_pos6_stats_loaded:
            return self._state_pos6_mean, self._state_pos6_std
        self._state_pos6_stats_loaded = True
        if self._checkpoint_dir is not None:
            norm_st = self._checkpoint_dir / "policy_preprocessor_step_5_normalizer_processor.safetensors"
            if norm_st.is_file():
                try:
                    from safetensors.torch import load_file

                    sd = load_file(str(norm_st), device="cpu")
                    m_key = f"{OBS_STATE}.mean"
                    s_key = f"{OBS_STATE}.std"
                    if m_key in sd and s_key in sd and sd[m_key].numel() >= 6:
                        self._state_pos6_mean = sd[m_key].float()[:6].contiguous()
                        self._state_pos6_std = sd[s_key].float()[:6].contiguous()
                        return self._state_pos6_mean, self._state_pos6_std
                except Exception:
                    pass
        if (
            getattr(self.config, "state_pos_mean", None) is not None
            and getattr(self.config, "state_pos_std", None) is not None
        ):
            m5 = torch.tensor(self.config.state_pos_mean, dtype=torch.float32)[:5]
            s5 = torch.tensor(self.config.state_pos_std, dtype=torch.float32)[:5]
            self._state_pos6_mean = torch.cat([m5, torch.zeros(1, dtype=torch.float32)])
            self._state_pos6_std = torch.cat([s5, torch.ones(1, dtype=torch.float32)])
        return self._state_pos6_mean, self._state_pos6_std

    def _effective_history_spec(self) -> tuple[int, list[float]]:
        cfg_offsets = getattr(self.config, "history_offsets", None)
        if cfg_offsets is not None and len(cfg_offsets) > 0:
            return len(cfg_offsets), [float(o) / 30.0 for o in cfg_offsets]
        n_hist = max(1, int(getattr(self.config, "history_size", 1)))
        stride = max(1, int(getattr(self.config, "history_stride", 15)))
        return n_hist, [-float((n_hist - 1 - k) * stride) / 30.0 for k in range(n_hist)]

    def _update_timed_obs_history(
        self, batch: dict[str, Tensor], *, update_only: bool = False, push_current: bool = True
    ) -> dict[str, Tensor]:
        """Maintain a wall-clock frame + physical-pose ring buffer for multi-frame live rollouts."""
        expected_hist, rel_secs = self._effective_history_spec()
        if expected_hist <= 1:
            return batch
        img_keys = [k for k in self.config.image_features if k in batch]
        if not img_keys:
            return batch
        # Respect caller-supplied multi-frame history (e.g. offline eval / batched calls).
        if any(f"{k}.history" in batch or batch[k].ndim == 5 for k in img_keys):
            return batch
        if batch[img_keys[0]].ndim != 4 or int(batch[img_keys[0]].shape[0]) != 1:
            return batch

        now_s = time.monotonic()
        if push_current or not self._timed_obs_history:
            frames_cpu = {k: batch[k].detach().to(device="cpu") for k in img_keys}
            phys_pose6_cpu: Tensor | None = None
            if OBS_STATE in batch and isinstance(batch[OBS_STATE], Tensor):
                st_cur = batch[OBS_STATE].detach().to(device="cpu", dtype=torch.float32)
                if st_cur.ndim == 3:
                    st_cur = st_cur[:, -1, :]
                elif st_cur.ndim == 1:
                    st_cur = st_cur.unsqueeze(0)
                p6 = st_cur[:, :6] if st_cur.shape[-1] >= 6 else F.pad(st_cur, (0, 6 - st_cur.shape[-1]))
                m6, s6 = self._resolve_state_pos6_stats()
                if m6 is not None and s6 is not None:
                    p6 = p6 * (s6.view(1, 6) + 1e-8) + m6.view(1, 6)
                phys_pose6_cpu = p6.contiguous()
            self._timed_obs_history.append((now_s, frames_cpu, phys_pose6_cpu))
            max_span = max((abs(r) for r in rel_secs), default=1.0)
            max_age = max(6.0, max_span * 2.0 + 1.0)
            while len(self._timed_obs_history) > expected_hist and (
                now_s - self._timed_obs_history[0][0] > max_age
            ):
                self._timed_obs_history.popleft()
        if update_only:
            return batch

        buf = list(self._timed_obs_history)
        ref_t = buf[-1][0]
        dev = batch[img_keys[0]].device
        selected_items = [min(buf, key=lambda item: abs(item[0] - (ref_t + rel_s))) for rel_s in rel_secs]
        out_batch = dict(batch)
        for k in img_keys:
            out_batch[f"{k}.history"] = torch.stack([it[1][k] for it in selected_items], dim=1).to(device=dev)
        if f"{OBS_STATE}.history" not in out_batch and all(it[2] is not None for it in selected_items):
            out_batch[f"{OBS_STATE}.history"] = torch.stack(
                [it[2] for it in selected_items], dim=1
            ).to(device=dev)
        if "observation.history_rel_times" not in out_batch:
            out_batch["observation.history_rel_times"] = torch.tensor(
                rel_secs, device=dev, dtype=torch.float32
            )
        return out_batch

    def init_rtc_processor(self):
        """Initialize RTC processor if RTC is enabled in config."""
        self.rtc_processor = None

        # Lets create processor if the config provided
        # If RTC is not enabled - we still can track the denoising data
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

            # In case of calling init_rtc_processor after the model is created
            # We need to set the rtc_processor to the model
            # During the normal initialization process the model is not created yet
            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def get_optim_params(self) -> dict:
        return self.parameters()

    def _get_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        _history_already_pushed: bool = False,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        # TODO: Check if this for loop is needed.
        # Context: In fact, self.queues contains only ACTION field, and in inference, we don't have action in the batch
        # In the case of offline inference, we have the action in the batch
        # that why without the k != ACTION check, it will raise an error because we are trying to stack
        # on an empty container.
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        batch = self._update_timed_obs_history(
            batch, update_only=False, push_current=not _history_already_pushed
        )
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

        use_delta = bool(getattr(self.config, "delta_actions", False)) and (
            getattr(self.config, "delta_action_mean", None) is not None
        )
        if use_delta:
            dev = state.device
            s_mean = torch.tensor(self.config.state_pos_mean, device=dev, dtype=torch.float32)
            s_std = torch.tensor(self.config.state_pos_std, device=dev, dtype=torch.float32)
            d_mean = torch.tensor(self.config.delta_action_mean, device=dev, dtype=torch.float32)
            d_std = torch.tensor(self.config.delta_action_std, device=dev, dtype=torch.float32)
            a_mean = torch.tensor(self.config.abs_action_mean, device=dev, dtype=torch.float32)
            a_std = torch.tensor(self.config.abs_action_std, device=dev, dtype=torch.float32)
            s_phys = state[:, :5].float() * (s_std + 1e-8) + s_mean
            prev_lo = kwargs.get("prev_chunk_left_over")
            if prev_lo is not None:
                prev_lo = prev_lo.clone()
                if prev_lo.ndim == 2:
                    abs_p = prev_lo[:, :5].float() * (a_std + 1e-8) + a_mean
                    prev_lo[:, :5] = ((abs_p - s_phys) - d_mean) / (d_std + 1e-8)
                elif prev_lo.ndim == 3:
                    abs_p = prev_lo[:, :, :5].float() * (a_std + 1e-8) + a_mean
                    prev_lo[:, :, :5] = ((abs_p - s_phys[:, None, :]) - d_mean) / (d_std + 1e-8)
                kwargs = {**kwargs, "prev_chunk_left_over": prev_lo}

        history_states = batch.get(f"{OBS_STATE}.history")
        history_rel_times = batch.get("observation.history_rel_times")
        actions = self.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=noise,
            history_states=history_states,
            history_rel_times=history_rel_times,
            **kwargs,
        )

        # Unpad actions
        action_feature = self.config.action_feature
        if action_feature is None:
            raise ValueError("SmolVLA requires an action output feature.")
        actions = actions[:, :, : action_feature.shape[0]]

        if use_delta:
            actions = actions.clone()
            d_phys = actions[:, :, :5].float() * (d_std + 1e-8) + d_mean
            a_phys = d_phys + s_phys[:, None, :]
            actions[:, :, :5] = ((a_phys - a_mean) / (a_std + 1e-8)).to(actions.dtype)

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        return actions

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        return batch

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        self.eval()

        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        actions = self._get_action_chunk(batch, noise=noise, **kwargs)
        return actions

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """

        assert not self._rtc_enabled(), (
            "RTC is not supported for select_action, use it with predict_action_chunk"
        )

        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        self._update_timed_obs_history(batch, update_only=True, push_current=True)

        if self._check_get_actions_condition():
            actions = self._get_action_chunk(batch, noise=noise, _history_already_pushed=True)

            # `self.predict_action_chunk` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])

        return self._queues[ACTION].popleft()

    def _check_get_actions_condition(self) -> bool:
        return len(self._queues[ACTION]) == 0

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, dict[str, float]]:
        """Do a full training forward pass to compute the loss.

        Args:
            batch: Training batch containing observations and actions.
            noise: Optional noise tensor for flow matching.
            time: Optional time tensor for flow matching.
            reduction: How to reduce the loss. Options:
                - "mean": Return scalar mean loss (default, backward compatible)
                - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
        """
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        if self.training and float(getattr(self.config, "state_dropout_prob", 0.0)) > 0.0:
            drop = torch.rand((state.shape[0], 1), device=state.device) < float(
                self.config.state_dropout_prob
            )
            if drop.any():
                state = state.masked_fill(drop, 0.0)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("action_is_pad")
        history_states = batch.get(f"{OBS_STATE}.history")
        history_rel_times = batch.get("observation.history_rel_times")
        loss_dict: dict[str, float] = {}
        losses = self.model.forward(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            actions,
            noise,
            time,
            history_states=history_states,
            history_rel_times=history_rel_times,
        )
        action_feature = self.config.action_feature
        if action_feature is None:
            raise ValueError("SmolVLA requires an action output feature.")
        losses = losses[:, :, : action_feature.shape[0]]
        loss_dict["losses_after_forward"] = losses.clone().mean().item()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone().mean().item()

        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone().mean().item()

        if reduction == "none":
            # Return per-sample losses (B,) by averaging over valid (time, action) entries
            if actions_is_pad is None:
                per_sample_loss = losses.mean(dim=(1, 2))
            else:
                num_valid = ((~actions_is_pad).sum(dim=1) * losses.shape[-1]).clamp_min(1)
                per_sample_loss = losses.sum(dim=(1, 2)) / num_valid
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            sample_w = batch.get("sample_weight")
            if isinstance(sample_w, Tensor):
                w = sample_w.to(device=losses.device, dtype=losses.dtype).view(-1, 1, 1)
                if actions_is_pad is None:
                    loss = (losses * w).sum() / (w.sum() * losses.shape[1] * losses.shape[2]).clamp_min(1.0)
                else:
                    w_valid = (~actions_is_pad).to(dtype=losses.dtype).unsqueeze(-1) * w
                    loss = (losses * w_valid).sum() / (w_valid.sum() * losses.shape[-1]).clamp_min(1.0)
            elif actions_is_pad is None:
                loss = losses.mean()
            else:
                num_valid = ((~actions_is_pad).sum() * losses.shape[-1]).clamp_min(1)
                loss = losses.sum() / num_valid
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def validate_chunk_input_features(self, features: tuple[FeatureSpec, ...]) -> None:
        """Preserve prepare_images' camera subset, resizing and padding semantics.

        The deployment explicitly selects physical cameras. Missing visual slots
        remain missing; prepare_images applies the checkpoint's empty-camera limit
        and masks exactly as in local inference. Never synthesize unmasked cameras.
        """
        expected = self.config.input_features or {}
        supplied = {feature.name: feature for feature in features}
        required = {name for name, feature in expected.items() if feature.type != FeatureType.VISUAL}
        if not required <= supplied.keys() or not supplied.keys() <= expected.keys():
            raise ValueError("SmolVLA requires all nonvisual inputs and only known camera features.")
        if not any(expected[name].type == FeatureType.VISUAL for name in supplied):
            raise ValueError("SmolVLA requires at least one camera.")
        for name, feature in supplied.items():
            policy_feature = expected[name]
            if policy_feature.type == FeatureType.VISUAL:
                shape = policy_feature.shape
                if len(shape) != 3 or shape[0] != 3 or feature.kind != "rgb":
                    raise ValueError(f"SmolVLA requires RGB camera inputs: {name}.")
                if self.config.resize_imgs_with_padding is None and feature.shape != (
                    shape[1],
                    shape[2],
                    shape[0],
                ):
                    raise ValueError(f"RGB feature shape differs without policy resizing: {name}.")
            elif feature.kind != "tensor" or feature.shape != tuple(policy_feature.shape):
                raise ValueError(f"Tensor feature shape differs from checkpoint: {name}.")

    def prepare_images(self, batch):
        """Apply SmolVLA preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        images = []
        img_masks = []
        cfg_offsets = getattr(self.config, "history_offsets", None)
        expected_hist = (
            len(cfg_offsets)
            if (cfg_offsets is not None and len(cfg_offsets) > 0)
            else max(1, int(getattr(self.config, "history_size", 1)))
        )
        present_img_keys = [
            key
            for key in self.config.image_features
            if key in batch or (expected_hist > 1 and f"{key}.history" in batch)
        ]
        missing_img_keys = [key for key in self.config.image_features if key not in present_img_keys]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. (batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )
        # Preprocess image features present in the batch
        for key in present_img_keys:
            hist_key = f"{key}.history"
            raw_img = batch[hist_key] if (expected_hist > 1 and hist_key in batch) else batch[key]
            if expected_hist > 1 and raw_img.ndim == 5:
                # Prefer [B, T, C, H, W] (avoids T==3 ambiguity with C==3); also support [B, C, T, H, W].
                if raw_img.shape[1] == expected_hist and raw_img.shape[2] == 3:
                    frame_list = [raw_img[:, t, :, :, :] for t in range(raw_img.shape[1])]
                elif raw_img.shape[1] == 3 and raw_img.shape[2] == expected_hist:
                    frame_list = [raw_img[:, :, t, :, :] for t in range(raw_img.shape[2])]
                else:
                    frame_list = [raw_img[:, t, :, :, :] for t in range(raw_img.shape[1])]
            elif expected_hist > 1 and raw_img.ndim == 4:
                frame_list = [raw_img] * expected_hist
            else:
                frame_list = [raw_img[:, -1, :, :, :] if raw_img.ndim == 5 else raw_img]

            for img in frame_list:
                if img.dtype == torch.uint8:
                    img = img.to(torch.float32) / 255.0
                if self.config.resize_imgs_with_padding is not None:
                    # SmolVLA stores the target as (width, height); the shared helper expects (height, width).
                    img = resize_with_pad(
                        img,
                        self.config.resize_imgs_with_padding[1],
                        self.config.resize_imgs_with_padding[0],
                        pad_value=0,
                    )

                # Normalize from range [0,1] to [-1,1] as expected by siglip
                img = img * 2.0 - 1.0

                bsize = img.shape[0]
                device = img.device
                if f"{key}_padding_mask" in batch:
                    mask = batch[f"{key}_padding_mask"].bool()
                else:
                    mask = torch.ones(bsize, dtype=torch.bool, device=device)
                images.append(img)
                img_masks.append(mask)

        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def _pi_aloha_decode_state(self, state):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def prepare_state(self, batch):
        """Slice configured telemetry subset (if wider) and pad state."""
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        groups = str(getattr(self.config, "state_feature_groups", "pos"))
        if groups == "pos" and state.shape[-1] > 6:
            state = state[..., :6]
        elif groups == "pos_vel_load_curr" and state.shape[-1] > 24:
            state = state[..., :24]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """Return default PEFT target modules for SmolVLA fine-tuning."""
        common_projections = (
            "state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out"
        )
        target_modules = rf"(model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj|model\.({common_projections}))"
        return {
            "target_modules": target_modules,
            "modules_to_save": [],
        }

    def _validate_peft_config(self, peft_config) -> None:
        """Validate PEFT configuration for SmolVLA."""
        super()._validate_peft_config(peft_config)
        if not self.config.load_vlm_weights:
            import logging

            logging.warning(
                "Training SmolVLA from scratch using PEFT. This is unlikely to yield good results. "
                "Set `load_vlm_weights=True` to fine-tune the existing policy."
            )


def pad_tensor(tensor, max_len, pad_value=0):
    """
    Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor


class VLAFlowMatching(nn.Module):
    """
    SmolVLA

    [Paper]()

    Designed by Hugging Face.
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─|────┐    │
    │ |         │────► │      │    │
    │ |         │ kv   │      │    │
    │ |         │────► │Action│    │
    │ |   VLM   │cache │Expert│    |
    │ │         │────► |      │    │
    │ │         │      │      │    │
    │ └▲──▲───▲─┘      └───▲──┘    |
    │  │  |   |            │       |
    │  |  |   |          noise     │
    │  │  │ state                  │
    │  │ language tokens           │
    │  image(s)                    │
    └──────────────────────────────┘
    """

    def __init__(self, config: SmolVLAConfig, rtc_processor: RTCProcessor | None = None):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            device=self.config.device if self.config.device is not None else "auto",
            use_gated_attention=self.config.use_gated_attention,
            use_adarms_zero=self.config.use_adarms_zero,
            adarms_bottleneck_dim=self.config.adarms_bottleneck_dim,
            use_value_residuals=self.config.use_value_residuals,
            use_block_attnres=self.config.use_block_attnres,
            attnres_num_blocks=self.config.attnres_num_blocks,
            use_telemetry_adarms_bypass=self.config.use_telemetry_adarms_bypass,
            use_visual_attn_res=self.config.use_visual_attn_res,
            vlm_lora_start_layer=self.config.vlm_lora_start_layer,
            vlm_lora_rank=self.config.vlm_lora_rank,
            vlm_lora_alpha=self.config.vlm_lora_alpha,
        )
        self.state_proj = nn.Linear(
            self.config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size
        )
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )

        self._init_upgrade_modules()
        self.set_requires_grad()
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )

        self.add_image_special_tokens = self.config.add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = self.config.prefix_length
        self.rtc_processor = rtc_processor

        # Patch RMSNorm with native fused CUDA F.rms_norm (toggle via LEROBOT_TRITON_KERNELS=0)
        if os.environ.get("LEROBOT_TRITON_KERNELS", "1") == "1":
            from lerobot.policies.vam.triton_kernels import patch_model_with_triton_kernels

            patch_model_with_triton_kernels(self.vlm_with_expert)

        # Compile model if requested
        if config.compile_model:
            self.sample_actions = torch.compile(self.sample_actions, mode=config.compile_mode)  # type: ignore[method-assign]
            self.forward = torch.compile(self.forward, mode=config.compile_mode)  # type: ignore[method-assign]

    def _init_upgrade_modules(self) -> None:
        """Initialize opt-in zero-init upgrade modules on VLAFlowMatching."""
        vlm_hidden_size = int(self.vlm_with_expert.config.text_config.hidden_size)
        exp_hidden_size = int(self.vlm_with_expert.expert_hidden_size)
        bottleneck = int(getattr(self.config, "adarms_bottleneck_dim", 128))

        if getattr(self.config, "use_adarms_zero", False):
            self.time_adarms_proj: nn.Module | None = nn.Sequential(
                nn.Linear(exp_hidden_size, bottleneck),
                nn.SiLU(),
            )
        else:
            self.time_adarms_proj = None

        if getattr(self.config, "use_telemetry_adarms_bypass", False):
            if getattr(self.config, "use_adarms_zero", False):
                telem_proj = nn.Linear(18, bottleneck, bias=True)
                nn.init.zeros_(telem_proj.weight)
                nn.init.zeros_(telem_proj.bias)
                self.telemetry_adarms_proj: nn.Module | None = telem_proj
            else:
                # Non-zero input projection feeding zero-init expert_adarms_layers avoids (0, 0) saddle point
                self.telemetry_adarms_proj = nn.Sequential(
                    nn.Linear(18, bottleneck),
                    nn.SiLU(),
                )
        else:
            self.telemetry_adarms_proj = None

        if getattr(self.config, "use_factorized_telemetry_tokens", False):
            projs = nn.ModuleList()
            for _ in range(3):
                in_lin = nn.Linear(6, 128)
                out_lin = nn.Linear(128, vlm_hidden_size)
                nn.init.zeros_(out_lin.weight)
                nn.init.zeros_(out_lin.bias)
                projs.append(nn.Sequential(in_lin, nn.SiLU(), out_lin))
            self.telemetry_token_projs: nn.ModuleList | None = projs
        else:
            self.telemetry_token_projs = None

        if getattr(self.config, "use_2d_spatial_bias", False):
            self.visual_2d_spatial_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, 64, vlm_hidden_size)
            )
        else:
            self.visual_2d_spatial_bias = None

        if getattr(self.config, "use_history_pose_cond", False):
            # Input per frame: [sin(q_6), cos(q_6), q_6_rad / pi, rel_t / 5.0] = 19 dims
            pose_in = nn.Linear(19, 64)
            pose_out = nn.Linear(64, vlm_hidden_size)
            nn.init.zeros_(pose_out.weight)
            nn.init.zeros_(pose_out.bias)
            self.history_pose_mlp: nn.Module | None = nn.Sequential(pose_in, nn.SiLU(), pose_out)
        else:
            self.history_pose_mlp = None

        if getattr(self.config, "use_plucker_rays", False):
            ray_in = nn.Linear(6, 64)
            ray_out = nn.Linear(64, vlm_hidden_size)
            nn.init.zeros_(ray_out.weight)
            nn.init.zeros_(ray_out.bias)
            self.plucker_ray_mlp: nn.Module | None = nn.Sequential(ray_in, nn.SiLU(), ray_out)
        else:
            self.plucker_ray_mlp = None

        if getattr(self.config, "use_temporal_attn_res", False):
            d_t = min(128, vlm_hidden_size)
            n_hist_gates = max(1, int(getattr(self.config, "history_size", 1)) - 1)
            self.temporal_q_proj: nn.Linear | None = nn.Linear(vlm_hidden_size, d_t, bias=False)
            self.temporal_k_proj: nn.Linear | None = nn.Linear(vlm_hidden_size, d_t, bias=False)
            self.temporal_v_down: nn.Linear | None = nn.Linear(vlm_hidden_size, d_t, bias=False)
            self.temporal_v_up: nn.Linear | None = nn.Linear(d_t, vlm_hidden_size, bias=False)
            self.temporal_gate_gamma: nn.Parameter | None = nn.Parameter(torch.zeros(n_hist_gates))
        else:
            self.temporal_q_proj = None
            self.temporal_k_proj = None
            self.temporal_v_down = None
            self.temporal_v_up = None
            self.temporal_gate_gamma = None

    @staticmethod
    def _infer_token_grid(num_img_embs: int) -> tuple[int, int]:
        if num_img_embs == 64:
            return (8, 8)
        side = math.isqrt(num_img_embs)
        if side * side == num_img_embs:
            return (side, side)
        return (1, num_img_embs)

    def _resolve_history_states_and_times(
        self,
        n_frames: int,
        bsize: int,
        device: torch.device,
        state: Tensor | None,
        history_states: Tensor | None,
        history_rel_times: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(hist_states_6d [B, T, 6], rel_times_sec [B, T, 1])`` in float32 on ``device``."""
        if history_states is not None:
            hs = history_states.to(device=device, dtype=torch.float32)
            if hs.ndim == 2:
                hs = hs.unsqueeze(1).expand(bsize, n_frames, -1)
            elif hs.shape[1] == 1 and n_frames > 1:
                hs = hs.expand(bsize, n_frames, -1)
            elif hs.shape[1] > n_frames:
                hs = hs[:, -n_frames:, :]
            elif hs.shape[1] < n_frames:
                pad_n = n_frames - hs.shape[1]
                hs = torch.cat([hs[:, :1, :].expand(bsize, pad_n, -1), hs], dim=1)
            hist_st = hs[:, :, :6] if hs.shape[-1] >= 6 else F.pad(hs, (0, 6 - hs.shape[-1]))
        elif state is not None:
            s_cur = state[:, -1, :] if state.ndim > 2 else state
            s_cur = s_cur.to(device=device, dtype=torch.float32)
            s_6 = s_cur[:, :6] if s_cur.shape[-1] >= 6 else F.pad(s_cur, (0, 6 - s_cur.shape[-1]))
            hist_st = s_6.unsqueeze(1).expand(bsize, n_frames, 6)
        else:
            hist_st = torch.zeros((bsize, n_frames, 6), device=device, dtype=torch.float32)

        if history_rel_times is not None:
            rt = history_rel_times.to(device=device, dtype=torch.float32)
            if rt.ndim == 1:
                rel_t = rt.view(1, -1, 1).expand(bsize, -1, 1)
            elif rt.ndim == 2:
                rel_t = rt.unsqueeze(-1)
            else:
                rel_t = rt
            if rel_t.shape[1] > n_frames:
                rel_t = rel_t[:, -n_frames:, :]
            elif rel_t.shape[1] < n_frames:
                pad_n = n_frames - rel_t.shape[1]
                rel_t = torch.cat([rel_t[:, :1, :].expand(bsize, pad_n, -1), rel_t], dim=1)
        else:
            cfg_offsets = getattr(self.config, "history_offsets", None)
            if cfg_offsets is not None and len(cfg_offsets) == n_frames:
                t_vals = [float(o) / 30.0 for o in cfg_offsets]
            else:
                stride = max(1, int(getattr(self.config, "history_stride", 1)))
                t_vals = [float(-(n_frames - 1 - k) * stride) / 30.0 for k in range(n_frames)]
            rel_t = (
                torch.tensor(t_vals, device=device, dtype=torch.float32)
                .view(1, n_frames, 1)
                .expand(bsize, -1, 1)
            )
        return hist_st, rel_t

    def _apply_temporal_attn_res(self, frame_embs: list[Tensor], frame_masks: list[Tensor]) -> Tensor:
        """Zero-init gated cross-frame Temporal AttnRes fusing historical frames ``0..T-2`` onto ``T-1``.

        At step 0 (``temporal_gate_gamma == 0``), ``tanh(0) == 0`` so output equals ``frame_embs[-1]``
        bit-identically (matching ``h=1`` with zero RoPE shift or softmax dilution), while yielding
        exact non-zero gradients to ``temporal_gate_gamma`` on step 0.
        """
        e_curr = frame_embs[-1]
        t_len = len(frame_embs)
        if (
            t_len <= 1
            or self.temporal_gate_gamma is None
            or self.temporal_q_proj is None
            or self.temporal_k_proj is None
            or self.temporal_v_down is None
            or self.temporal_v_up is None
        ):
            return e_curr

        n_h = t_len - 1
        e_hist = torch.stack(frame_embs[:-1], dim=1)  # [B, T-1, N, D]
        curr_f = e_curr.float()
        hist_f = e_hist.float()
        curr_n = curr_f * torch.rsqrt(curr_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        hist_n = hist_f * torch.rsqrt(hist_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        proj_dtype = self.temporal_q_proj.weight.dtype
        q = self.temporal_q_proj(curr_n.to(dtype=proj_dtype)).unsqueeze(1).expand(-1, n_h, -1, -1)
        k = self.temporal_k_proj(hist_n.to(dtype=proj_dtype))
        v = self.temporal_v_down(hist_n.to(dtype=proj_dtype))
        attn = F.scaled_dot_product_attention(q, k, v)  # [B, T-1, N, d_t]
        delta = self.temporal_v_up(attn)  # [B, T-1, N, D]

        m_hist = torch.stack(frame_masks[:-1], dim=1).unsqueeze(-1).to(dtype=delta.dtype)
        delta = delta * m_hist

        if n_h <= self.temporal_gate_gamma.shape[0]:
            gamma = self.temporal_gate_gamma[:n_h]
        else:
            gamma = F.pad(self.temporal_gate_gamma, (0, n_h - self.temporal_gate_gamma.shape[0]))
        gates = torch.tanh(gamma).view(1, n_h, 1, 1).to(dtype=e_curr.dtype)
        return e_curr + (gates * delta.to(dtype=e_curr.dtype)).sum(dim=1)

    def _use_extra_telemetry_tokens(self) -> bool:
        if not getattr(self.config, "use_factorized_telemetry_tokens", False):
            return False
        if str(getattr(self.config, "state_feature_groups", "pos")) != "pos":
            return True
        state_feat = self.config.robot_state_feature
        return bool(state_feat is not None and len(state_feat.shape) > 0 and state_feat.shape[0] > 6)

    def _get_states_seq_len(self, state: Tensor) -> int:
        base_len = 1 if state.ndim == 2 else state.shape[1]
        return base_len + (3 if self._use_extra_telemetry_tokens() else 0)

    def _extract_telemetry_18(self, state: Tensor) -> Tensor:
        s = state[:, -1, :] if state.ndim > 2 else state
        b = s.shape[0]
        if s.shape[-1] >= 24:
            return s[:, 6:24]
        out = torch.zeros((b, 18), dtype=s.dtype, device=s.device)
        avail = max(0, min(18, s.shape[-1] - 6))
        if avail > 0:
            out[:, :avail] = s[:, 6 : 6 + avail]
        return out

    def _compute_adarms_cond(
        self, timestep: Tensor | None, state: Tensor | None, device: torch.device
    ) -> Tensor | None:
        cond: Tensor | None = None
        if (
            getattr(self.config, "use_adarms_zero", False)
            and self.time_adarms_proj is not None
            and timestep is not None
        ):
            time_emb = create_sinusoidal_pos_embedding(
                timestep,
                self.vlm_with_expert.expert_hidden_size,
                self.config.min_period,
                self.config.max_period,
                device=device,
            )
            first_lin = self.time_adarms_proj[0]
            cond = self.time_adarms_proj(time_emb.to(dtype=first_lin.weight.dtype))
        if (
            getattr(self.config, "use_telemetry_adarms_bypass", False)
            and self.telemetry_adarms_proj is not None
            and state is not None
        ):
            telem = self._extract_telemetry_18(state)
            first_lin = (
                self.telemetry_adarms_proj[0]
                if isinstance(self.telemetry_adarms_proj, nn.Sequential)
                else self.telemetry_adarms_proj
            )
            telem_cond = self.telemetry_adarms_proj(telem.to(dtype=first_lin.weight.dtype))
            cond = telem_cond if cond is None else (cond + telem_cond.to(dtype=cond.dtype))
        return cond

    def _rtc_enabled(self):
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        return sample_noise(shape, device)

    def sample_time(self, bsize, device):
        return sample_time_beta(bsize, device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state: torch.Tensor = None,
        history_states: torch.Tensor | None = None,
        history_rel_times: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for SmolVLM transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        use_pose = bool(getattr(self.config, "use_history_pose_cond", False)) and (
            getattr(self, "history_pose_mlp", None) is not None
        )
        use_plucker = bool(getattr(self.config, "use_plucker_rays", False)) and (
            getattr(self, "plucker_ray_mlp", None) is not None
        )
        use_temp_res = bool(getattr(self.config, "use_temporal_attn_res", False)) and (
            getattr(self, "temporal_gate_gamma", None) is not None
        )

        def _embed_single_frame(img: Tensor) -> Tensor:
            img_emb = img if img.ndim == 3 else self.vlm_with_expert.embed_image(img)
            img_emb = img_emb * math.sqrt(img_emb.shape[-1])
            if getattr(self.config, "use_2d_spatial_bias", False) and self.visual_2d_spatial_bias is not None:
                n_img_tok = img_emb.shape[1]
                if n_img_tok <= self.visual_2d_spatial_bias.shape[1]:
                    sp_bias = self.visual_2d_spatial_bias[:, :n_img_tok, :]
                else:
                    sp_bias = F.interpolate(
                        self.visual_2d_spatial_bias.float().transpose(1, 2),
                        size=n_img_tok,
                        mode="linear",
                        align_corners=False,
                    ).transpose(1, 2)
                img_emb = img_emb + sp_bias.to(dtype=img_emb.dtype, device=img_emb.device)
            return img_emb

        def _emit_visual_token_block(img_emb: Tensor, img_mask: Tensor) -> None:
            bsize, num_img_embs = img_emb.shape[:2]
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(bsize, -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks.extend([0] * image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            if img_mask.ndim == 1:
                img_mask = img_mask[:, None].expand(bsize, num_img_embs)
            embs.append(img_emb)
            pad_masks.append(img_mask)
            att_masks.extend([0] * num_img_embs)

            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(bsize, -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks.extend([0] * image_end_mask.shape[1])

        if not (use_pose or use_plucker or use_temp_res):
            for img, img_mask in zip(images, img_masks, strict=False):
                _emit_visual_token_block(_embed_single_frame(img), img_mask)
        else:
            n_hist = max(1, int(getattr(self.config, "history_size", 1)))
            img_pairs = list(zip(images, img_masks, strict=False))
            groups: list[list[tuple[Tensor, Tensor]]] = []
            if n_hist > 1 and len(img_pairs) >= n_hist:
                if len(img_pairs) % n_hist == 0:
                    for g_start in range(0, len(img_pairs), n_hist):
                        groups.append(img_pairs[g_start : g_start + n_hist])
                else:
                    groups.append(img_pairs[:n_hist])
                    for pair in img_pairs[n_hist:]:
                        groups.append([pair])
            else:
                groups = [[pair] for pair in img_pairs]

            for grp in groups:
                t_grp = len(grp)
                grp_embs = [_embed_single_frame(im) for im, _ in grp]
                bsize, num_img_embs = grp_embs[0].shape[:2]
                img_dev = grp_embs[0].device
                grp_masks_2d = [
                    (m[:, None].expand(bsize, num_img_embs) if m.ndim == 1 else m) for _, m in grp
                ]

                if use_pose or use_plucker:
                    hist_st, rel_t = self._resolve_history_states_and_times(
                        t_grp, bsize, img_dev, state, history_states, history_rel_times
                    )
                    if use_pose and self.history_pose_mlp is not None:
                        q_rad = hist_st * (math.pi / 180.0)
                        pose_feat = torch.cat(
                            (torch.sin(q_rad), torch.cos(q_rad), q_rad / math.pi, rel_t / 5.0), dim=-1
                        )
                        pose_dtype = self.history_pose_mlp[0].weight.dtype
                        pose_emb = self.history_pose_mlp(pose_feat.to(dtype=pose_dtype))  # [B, T, D]
                        for k in range(t_grp):
                            grp_embs[k] = grp_embs[k] + pose_emb[:, k : k + 1, :].to(dtype=grp_embs[k].dtype)

                    if use_plucker and self.plucker_ray_mlp is not None:
                        grid_h, grid_w = self._infer_token_grid(num_img_embs)
                        rays = compute_plucker_ray_grid(
                            hist_st[..., :5], grid_h=grid_h, grid_w=grid_w
                        )  # [B, T, N, 6]
                        ray_dtype = self.plucker_ray_mlp[0].weight.dtype
                        ray_emb = self.plucker_ray_mlp(rays.to(dtype=ray_dtype))  # [B, T, N, D]
                        for k in range(t_grp):
                            grp_embs[k] = grp_embs[k] + ray_emb[:, k].to(dtype=grp_embs[k].dtype)

                if use_temp_res and t_grp > 1:
                    fused_emb = self._apply_temporal_attn_res(grp_embs, grp_masks_2d)
                    _emit_visual_token_block(fused_emb, grp_masks_2d[-1])
                else:
                    for frame_emb, frame_mask in zip(grp_embs, grp_masks_2d, strict=True):
                        _emit_visual_token_block(frame_emb, frame_mask)
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        if self._use_extra_telemetry_tokens() and self.telemetry_token_projs is not None:
            pos_only = torch.zeros_like(state)
            pos_dims = min(6, state.shape[-1])
            pos_only[..., :pos_dims] = state[..., :pos_dims]
            state_emb = self.state_proj(pos_only)
            state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
            telem_18 = self._extract_telemetry_18(state)
            extra_toks = []
            for g_idx in range(3):
                g_in = telem_18[:, g_idx * 6 : (g_idx + 1) * 6]
                proj = self.telemetry_token_projs[g_idx]
                g_tok = proj(g_in.to(dtype=proj[0].weight.dtype)).to(dtype=state_emb.dtype)
                extra_toks.append(g_tok[:, None, :])
            state_emb = torch.cat([state_emb, *extra_toks], dim=1)
        else:
            state_emb = self.state_proj(state)
            state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )
        time_emb = time_emb.type(dtype=dtype)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] * self.config.chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def _embed_suffix_only(self, noisy_actions: Tensor, timestep: Tensor) -> Tensor:
        """CUDA-graph-safe suffix embedding without unused CPU mask allocations."""
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=action_emb.device,
        ).to(dtype=action_emb.dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = F.silu(self.action_time_mlp_in(action_time_emb))
        return self.action_time_mlp_out(action_time_emb)

    def _get_or_capture_infer_graphs(
        self,
        prefix_embs: Tensor,
        p_static: int,
        s_len: int,
        noise_template: Tensor,
        state_template: Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Capture lightweight (~1s) CUDA graphs for prefix prefill and single-step denoising."""
        if self.training or getattr(self, "_infer_cg_disabled", False):
            return None
        if os.environ.get("LEROBOT_SMOLVLA_CUDA_GRAPH", "1") == "0":
            return None
        bsize, p_total, _ = prefix_embs.shape
        # Only capture inference CUDA graphs for live B=1 control; batched eval inside
        # torch.compile(reduce-overhead) training collides with CUDAGraphTrees memory pools.
        if bsize != 1:
            return None
        device = prefix_embs.device
        use_state_cg = bool(getattr(self.config, "use_telemetry_adarms_bypass", False)) and (
            state_template is not None
        )
        key = (
            bsize,
            p_total,
            p_static,
            s_len,
            prefix_embs.dtype,
            noise_template.dtype,
            device,
            tuple(state_template.shape) if use_state_cg and state_template is not None else None,
        )
        cache: dict[tuple, dict[str, Any]] = getattr(self, "_infer_cg_cache", None)
        if cache is None:
            cache = {}
            self._infer_cg_cache = cache
        if key in cache:
            return cache[key]
        # Cap cache size to avoid VRAM bloat if prompt length varies wildly
        if len(cache) >= 4:
            cache.clear()
        try:
            pos_v = torch.arange(p_total, device=device, dtype=torch.long).unsqueeze(0).expand(bsize, -1)
            self_pos = (
                torch.arange(p_total, p_total + s_len, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsize, -1)
            )
            cross_pos = torch.arange(0, s_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsize, -1)
            static_pe = prefix_embs.detach().clone()
            static_xt = noise_template.detach().clone()
            static_ts = torch.ones((bsize,), device=device, dtype=torch.float32)
            static_state = (
                state_template.detach().clone() if use_state_cg and state_template is not None else None
            )

            s_cap = torch.cuda.Stream(device=device)
            s_cap.wait_stream(torch.cuda.current_stream(device))
            with torch.no_grad(), torch.cuda.stream(s_cap):
                for _ in range(3):
                    warm_kv = self.vlm_with_expert.fast_prefill_prefix(
                        static_pe, pos_v, static_prefix_len=p_static
                    )
                # Allocate persistent KV buffers outside any graph pool so g_pre and g_den never alias them.
                static_kv = tuple((k.detach().clone(), v.detach().clone()) for k, v in warm_kv)
                g_pre = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_pre):
                    out_kv = self.vlm_with_expert.fast_prefill_prefix(
                        static_pe, pos_v, static_prefix_len=p_static
                    )
                    for (dk, dv), (sk, sv) in zip(static_kv, out_kv, strict=True):
                        dk.copy_(sk)
                        dv.copy_(sv)

                def _den_inner() -> Tensor:
                    se = self._embed_suffix_only(static_xt, static_ts)
                    adarms_cond = self._compute_adarms_cond(static_ts, static_state, device=device)
                    so = self.vlm_with_expert.fast_denoise_step(
                        se, static_kv, self_pos, cross_pos, adarms_cond=adarms_cond
                    )
                    return self.action_out_proj(so[:, -s_len:].to(dtype=torch.float32))

                for _ in range(3):
                    warm_vt = _den_inner()
                static_vt = warm_vt.detach().clone()
                g_den = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_den):
                    static_vt.copy_(_den_inner())

            torch.cuda.current_stream(device).wait_stream(s_cap)
            entry = {
                "g_pre": g_pre,
                "g_den": g_den,
                "static_pe": static_pe,
                "static_kv": static_kv,
                "static_xt": static_xt,
                "static_ts": static_ts,
                "static_vt": static_vt,
                "static_state": static_state,
                "pos_v": pos_v,
                "self_pos": self_pos,
                "cross_pos": cross_pos,
            }
            cache[key] = entry
            return entry
        except Exception:  # noqa: BLE001 - safe fallback to eager fast path
            self._infer_cg_disabled = True
            return None

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
        history_states: Tensor | None = None,
        history_rel_times: Tensor | None = None,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        x_t, u_t, _ = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            history_states=history_states,
            history_rel_times=history_rel_times,
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        states_seq_len = self._get_states_seq_len(state)
        static_prefix_len = (prefix_embs.shape[1] - states_seq_len) if self.prefix_length <= 0 else None
        unpadded_prefix_causal = bool(getattr(self, "_assume_unpadded_inputs", False)) and (
            static_prefix_len is not None
        )
        can_skip_2d_mask = (
            unpadded_prefix_causal
            and self.vlm_with_expert.train_expert_only
            and prefix_embs.is_cuda
            and os.environ.get("LEROBOT_FAST_SPLIT_PREFIX", "1") != "0"
            and os.environ.get("LEROBOT_TRITON_FLASH_ATTN", "1") != "0"
        )
        att_2d_masks = None if can_skip_2d_mask else make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        adarms_cond = self._compute_adarms_cond(time, state, device=suffix_embs.device)
        static_prefix_requires_grad = bool(
            (
                getattr(self.config, "use_2d_spatial_bias", False)
                and self.visual_2d_spatial_bias is not None
                and self.visual_2d_spatial_bias.requires_grad
            )
            or (
                getattr(self.config, "use_history_pose_cond", False)
                and getattr(self, "history_pose_mlp", None) is not None
                and any(p.requires_grad for p in self.history_pose_mlp.parameters())
            )
            or (
                getattr(self.config, "use_plucker_rays", False)
                and getattr(self, "plucker_ray_mlp", None) is not None
                and any(p.requires_grad for p in self.plucker_ray_mlp.parameters())
            )
            or (
                getattr(self.config, "use_temporal_attn_res", False)
                and getattr(self, "temporal_gate_gamma", None) is not None
                and self.temporal_gate_gamma.requires_grad
            )
        )
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            static_prefix_len=static_prefix_len,
            unpadded_prefix_causal=unpadded_prefix_causal,
            return_prefix_output=False,
            adarms_cond=adarms_cond,
            static_prefix_requires_grad=static_prefix_requires_grad,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        history_states: Tensor | None = None,
        history_rel_times: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            history_states=history_states,
            history_rel_times=history_rel_times,
        )

        # Fast exact inference path on CUDA:
        # 1) For B=1 unpadded configs, strip zero-pad tokens (e.g. padded language tokens) — bit-identical
        #    attention & position_ids, cutting prefix length ~34% and enabling unmasked Triton FlashAttention-2.
        # 2) Pre-project cross-attention K/V once across all denoising steps and skip dead final VLM layer.
        use_fast_infer = (
            prefix_embs.is_cuda and self.config.use_cache and os.environ.get("LEROBOT_FAST_INFER", "1") != "0"
        )
        if use_fast_infer:
            if bsize == 1 and not bool(prefix_pad_masks.all().item()):
                valid = prefix_pad_masks[0]
                prefix_embs = prefix_embs[:, valid]
                prefix_pad_masks = prefix_pad_masks[:, valid]
                prefix_att_masks = prefix_att_masks[:, valid]
            states_seq_len = self._get_states_seq_len(state)
            p_total = prefix_embs.shape[1]
            p_static = p_total - states_seq_len
            can_use_fast = (
                p_static > 0
                and bool(prefix_pad_masks.all().item())
                and not bool(prefix_att_masks[:, :p_static].any().item())
                and bool(prefix_att_masks[:, p_static:].all().item())
            )
            if can_use_fast:
                s_len = self.config.chunk_size
                num_steps = self.config.num_steps
                cg = self._get_or_capture_infer_graphs(
                    prefix_embs, p_static, s_len, noise, state_template=state
                )
                if cg is not None:
                    cg["static_pe"].copy_(prefix_embs)
                    if cg.get("static_state") is not None:
                        cg["static_state"].copy_(state)
                    cg["g_pre"].replay()
                    fast_kv = cg["static_kv"]
                    self_pos = cg["self_pos"]
                    cross_pos = cg["cross_pos"]

                    def _fast_denoise(input_x_t, current_timestep):
                        if not torch.is_grad_enabled():
                            cg["static_xt"].copy_(input_x_t)
                            cg["static_ts"].copy_(current_timestep)
                            cg["g_den"].replay()
                            return cg["static_vt"].clone()
                        suffix_embs = self._embed_suffix_only(input_x_t, current_timestep)
                        adarms_cond = self._compute_adarms_cond(current_timestep, state, device=device)
                        suffix_out = self.vlm_with_expert.fast_denoise_step(
                            suffix_embs, fast_kv, self_pos, cross_pos, adarms_cond=adarms_cond
                        )
                        return self.action_out_proj(suffix_out[:, -s_len:].to(dtype=torch.float32))
                else:
                    prefix_position_ids = (
                        torch.arange(p_total, device=device, dtype=torch.long).unsqueeze(0).expand(bsize, -1)
                    )
                    fast_kv = self.vlm_with_expert.fast_prefill_prefix(
                        prefix_embs, prefix_position_ids, static_prefix_len=p_static
                    )
                    self_pos = (
                        torch.arange(p_total, p_total + s_len, device=device, dtype=torch.long)
                        .unsqueeze(0)
                        .expand(bsize, -1)
                    )
                    cross_pos = (
                        torch.arange(0, s_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsize, -1)
                    )

                    def _fast_denoise(input_x_t, current_timestep):
                        suffix_embs = self._embed_suffix_only(input_x_t, current_timestep)
                        adarms_cond = self._compute_adarms_cond(current_timestep, state, device=device)
                        suffix_out = self.vlm_with_expert.fast_denoise_step(
                            suffix_embs, fast_kv, self_pos, cross_pos, adarms_cond=adarms_cond
                        )
                        return self.action_out_proj(suffix_out[:, -s_len:].to(dtype=torch.float32))

                return euler_integrate(
                    _fast_denoise,
                    noise,
                    num_steps,
                    rtc_processor=self.rtc_processor,
                    rtc_enabled=self._rtc_enabled(),
                    inference_delay=kwargs.get("inference_delay"),
                    prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                    execution_horizon=kwargs.get("execution_horizon"),
                )

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        # Compute image and language key value cache
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
        )
        num_steps = self.config.num_steps
        if past_key_values is not None and hasattr(past_key_values, "layers"):
            past_key_values = tuple((layer.keys, layer.values) for layer in past_key_values.layers)

        step_fn = getattr(self, "_compiled_denoise_step", None)
        if step_fn is None:
            if getattr(self.config, "compile", False) or getattr(self, "_enable_compile", False):
                self._compiled_denoise_step = torch.compile(self.denoise_step, mode="max-autotune")
                step_fn = self._compiled_denoise_step
            else:
                step_fn = self.denoise_step

        return euler_integrate(
            lambda input_x_t, current_timestep: step_fn(
                x_t=input_x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=current_timestep,
                state=state,
            ),
            noise,
            num_steps,
            rtc_processor=self.rtc_processor,
            rtc_enabled=self._rtc_enabled(),
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
        )

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        state: Tensor | None = None,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        adarms_cond = self._compute_adarms_cond(timestep, state, device=suffix_embs.device)

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            adarms_cond=adarms_cond,
        )
        if past_key_values is not None and hasattr(past_key_values, "crop"):
            # Self-attention layers append suffix K/V in place; restore the prefix for the next step.
            for layer in past_key_values.layers:
                layer.crop(prefix_len - layer.get_seq_length())
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t
