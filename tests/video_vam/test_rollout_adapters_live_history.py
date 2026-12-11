from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.vam.configuration_video_vam import VideoVAMConfig
from lerobot.policies.vam.modeling_video_vam import VideoVAMPolicy
from lerobot.utils.constants import OBS_STATE


class _FakeCosmos3Extractor:
    def __init__(self, tap_layers: tuple[int, ...], channels: int = 2048) -> None:
        self.tap_layers = tap_layers
        self.channels = channels
        self.last_rgb_shape: tuple[int, ...] | None = None

    def extract(self, *, rgb_frames: torch.Tensor):
        self.last_rgb_shape = tuple(rgb_frames.shape)
        hist_t = int(rgb_frames.shape[2])
        t_lat = 1 if hist_t <= 1 else (1 + (hist_t - 1 + 3) // 4)
        hw = (int(rgb_frames.shape[3]) // 32) * (int(rgb_frames.shape[4]) // 32)
        by_layer = {
            lyr: torch.full((1, t_lat * hw, self.channels), float(lyr), dtype=torch.bfloat16)
            for lyr in self.tap_layers
        }
        return SimpleNamespace(features=by_layer[self.tap_layers[-1]], features_by_layer=by_layer)


class _FakeDecoder(torch.nn.Module):
    def __init__(
        self,
        *,
        state_dim: int = 24,
        use_visual_attn_res: bool = True,
        history_pose_dim: int = 0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.use_visual_attn_res = use_visual_attn_res
        self.history_pose_dim = history_pose_dim
        self.captured: dict[str, object] = {}

    def sample_actions(self, state, context, **kwargs):
        self.captured["state_shape"] = tuple(state.shape)
        self.captured["context_shape"] = tuple(context.shape)
        self.captured["history_poses"] = kwargs.get("history_poses")
        self.captured["history_rel_times"] = kwargs.get("history_rel_times")
        # Return constant +1.0 delta for arm joints 0..4 and 50.0 gripper
        out = torch.ones((1, 30, 6), dtype=torch.float32)
        out[:, :, 5] = 50.0
        return out


def test_video_vam_policy_visual_attnres_h1_and_multiscale_poses() -> None:
    # 1. exp089 path: Cosmos 3 Edge h=1 + Visual AttnRes [10, 15, 20] + 24-D state + Delta actions
    cfg_h1 = VideoVAMConfig(
        backend="cosmos3_edge",
        device="cpu",
        history_size=1,
        history_stride=1,
        cosmos3_image_height=256,
        cosmos3_image_width=320,
        cosmos3_fps=30.0,
        delta_actions=True,
        state_dim=24,
        state_feature_groups="pos_vel_load_curr",
        use_visual_attn_res=True,
        backbone_tap_layers=[10, 15, 20],
    )
    dec_h1 = _FakeDecoder(state_dim=24, use_visual_attn_res=True, history_pose_dim=0)
    ext_h1 = _FakeCosmos3Extractor((10, 15, 20))
    pol_h1 = VideoVAMPolicy(cfg_h1, decoder=dec_h1, extractor=ext_h1, prompt_embedding=torch.zeros(1, 1))
    state_48 = torch.zeros((1, 48), dtype=torch.float32)
    state_48[0, :5] = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    img_frame = torch.zeros((1, 3, 256, 320), dtype=torch.uint8)
    chunk = pol_h1.predict_action_chunk({"observation.images.front": img_frame, OBS_STATE: state_48})
    assert tuple(chunk.shape) == (1, 30, 6)
    assert dec_h1.captured["state_shape"] == (1, 24)
    # 256x320 -> 8x10=80 tokens, 3 tapped layers -> [1, 3, 80, 2048]
    assert dec_h1.captured["context_shape"] == (1, 3, 80, 2048)
    assert dec_h1.captured["history_poses"] is None
    # Delta actions added back to arm joints 0..4 (10+1=11, etc.), gripper stays 50.0
    assert torch.allclose(chunk[0, 0, :5], torch.tensor([11.0, 21.0, 31.0, 41.0, 51.0]))
    assert float(chunk[0, 0, 5]) == pytest.approx(50.0)

    # 2. exp088 path: Multi-scale offsets [-150, -75, -30, -10, 0] + history_poses + Visual AttnRes
    cfg_ms = VideoVAMConfig(
        backend="cosmos3_edge",
        device="cpu",
        history_size=5,
        history_stride=1,
        history_offsets=[-150, -75, -30, -10, 0],
        use_history_poses=True,
        history_pose_dim=6,
        cosmos3_image_height=256,
        cosmos3_image_width=320,
        cosmos3_fps=30.0,
        delta_actions=True,
        state_dim=24,
        state_feature_groups="pos_vel_load_curr",
        use_visual_attn_res=True,
        backbone_tap_layers=[10, 15, 20],
    )
    dec_ms = _FakeDecoder(state_dim=24, use_visual_attn_res=True, history_pose_dim=6)
    ext_ms = _FakeCosmos3Extractor((10, 15, 20))
    pol_ms = VideoVAMPolicy(cfg_ms, decoder=dec_ms, extractor=ext_ms, prompt_embedding=torch.zeros(1, 1))
    pol_ms.predict_action_chunk({"observation.images.front": img_frame, OBS_STATE: state_48})
    assert ext_ms.last_rgb_shape == (1, 3, 5, 256, 320)
    # T=5 frames -> T_lat = 1 + (5-1+3)//4 = 2 -> 2 * 80 = 160 tokens across 3 layers
    assert dec_ms.captured["context_shape"] == (1, 3, 160, 2048)
    hp = dec_ms.captured["history_poses"]
    hrt = dec_ms.captured["history_rel_times"]
    assert isinstance(hp, torch.Tensor) and tuple(hp.shape) == (1, 5, 6)
    assert isinstance(hrt, torch.Tensor) and torch.allclose(
        hrt, torch.tensor([-5.0, -2.5, -1.0, -10.0 / 30.0, 0.0])
    )
    pol_ms.reset()
    assert len(pol_ms._timed_frame_history) == 0
    assert pol_ms._last_history_poses is None

    # 3. validate_rollout_safety must preserve 30 Hz on Cosmos3 (NOT force 10 Hz)
    #    and keep observation_history_size=1 when history_offsets uses the timed ring buffer
    fake_rollout = SimpleNamespace(
        fps=30.0,
        inference=SimpleNamespace(
            type="rtc",
            observation_history_size=1,
            queue_threshold=30,
            rtc=SimpleNamespace(execution_horizon=10, max_guidance_weight=5.0),
        ),
        robot=SimpleNamespace(use_degrees=True, max_relative_target=None),
    )
    cfg_ms.validate_rollout_safety(fake_rollout)
    assert fake_rollout.fps == 30.0
    assert fake_rollout.inference.observation_history_size == 1


def test_smolvla_policy_timed_obs_history_ring_buffer() -> None:
    cfg = SmolVLAConfig(
        input_features={
            "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(24,)),
        },
        history_size=5,
        history_offsets=[-150, -75, -30, -10, 0],
        use_history_pose_cond=True,
        delta_actions=True,
        state_pos_mean=[10.0, 20.0, 30.0, 40.0, 50.0],
        state_pos_std=[2.0, 2.0, 2.0, 2.0, 2.0],
    )
    # Construct minimal policy instance bypassing VLM weight download
    pol = object.__new__(SmolVLAPolicy)
    torch.nn.Module.__init__(pol)
    pol.config = cfg
    pol._checkpoint_dir = None
    pol._state_pos6_stats_loaded = False
    pol._state_pos6_mean = None
    pol._state_pos6_std = None
    pol.reset()

    img1 = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    st1 = torch.zeros((1, 24), dtype=torch.float32)
    st1[0, :5] = 1.0  # physical: mean + 1*std = [12, 22, 32, 42, 52]
    orig_batch = {"observation.images.front": img1, OBS_STATE: st1}

    out = pol._update_timed_obs_history(orig_batch, update_only=False, push_current=True)
    # Caller batch was not mutated
    assert "observation.images.front.history" not in orig_batch
    assert tuple(out["observation.images.front.history"].shape) == (1, 5, 3, 64, 64)
    assert tuple(out[f"{OBS_STATE}.history"].shape) == (1, 5, 6)
    assert torch.allclose(out[f"{OBS_STATE}.history"][0, -1, :5], torch.tensor([12.0, 22.0, 32.0, 42.0, 52.0]))
    assert torch.allclose(
        out["observation.history_rel_times"], torch.tensor([-5.0, -2.5, -1.0, -10.0 / 30.0, 0.0])
    )
    # Explicit 5D history passed by offline eval passes through untouched
    explicit_batch = {
        "observation.images.front": torch.zeros((4, 5, 3, 64, 64), dtype=torch.float32),
        OBS_STATE: torch.zeros((4, 24), dtype=torch.float32),
    }
    assert pol._update_timed_obs_history(explicit_batch) is explicit_batch
