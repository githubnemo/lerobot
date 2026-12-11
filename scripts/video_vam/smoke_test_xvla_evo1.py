#!/usr/bin/env python3
"""Offline-friendly smoke test for Track 2 (`train_xvla_fast.py` & `train_evo1_fast.py`).

Verifies syntax, CLI/preset parsing, config construction, 1-cam 480x640 + 24-D state + 6-D action
processor pipelines, XVLA 20-D -> 24-D proprio extension mathematical equivalence, BF16 save/load +
float32 postprocessor `.numpy()` compatibility, EVO-1 2-stage SFT handoff + EMA shadow preservation,
RTC inference compatibility, and synthetic forward/loss/backward/eval shapes for BOTH policies
without downloading multi-GB model checkpoints.
"""

from __future__ import annotations

import py_compile
import shlex
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "video_vam"
PRESETS_DIR = SCRIPTS_DIR / "presets"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_evo1_fast as evo1_trainer  # noqa: E402
import train_xvla_fast as xvla_trainer  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.configs.types import NormalizationMode  # noqa: E402
from lerobot.policies.evo1.configuration_evo1 import Evo1Config  # noqa: E402
from lerobot.policies.evo1.modeling_evo1 import Evo1Policy  # noqa: E402
from lerobot.policies.evo1.processor_evo1 import (  # noqa: E402
    make_evo1_pre_post_processors,
    make_evo1_pre_post_processors_from_pretrained,
)
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.rtc.configuration_rtc import RTCConfig  # noqa: E402
from lerobot.policies.vam.robustness import PowerLawEMA  # noqa: E402
from lerobot.policies.xvla.configuration_xvla import XVLAConfig  # noqa: E402
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy  # noqa: E402
from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors  # noqa: E402
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_LANGUAGE_TOKENS, OBS_STATE  # noqa: E402


def _load_preset_tokens(preset_path: Path, run_tag: str = "smoke_test") -> list[str]:
    tokens: list[str] = []
    for raw_line in preset_path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        line = line.replace("${RUN_TAG}", run_tag)
        tokens.extend(shlex.split(line))
    return tokens


def _make_tiny_florence_config_dict() -> dict:
    return {
        "vision_config": {
            "model_type": "davit",
            "embed_dim": [32, 64, 128, 256],
            "depths": [1, 1, 1, 1],
            "num_heads": [1, 2, 4, 8],
            "num_groups": [1, 2, 4, 8],
            "patch_size": [7, 3, 3, 3],
            "patch_stride": [4, 2, 2, 2],
            "patch_padding": [3, 1, 1, 1],
            "patch_prenorm": [False, True, True, True],
            "window_size": 7,
            "projection_dim": 64,
        },
        "text_config": {
            "model_type": "bart",
            "d_model": 64,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "encoder_attention_heads": 4,
            "decoder_attention_heads": 4,
            "encoder_ffn_dim": 128,
            "decoder_ffn_dim": 128,
            "vocab_size": 50265,
        },
        "is_encoder_decoder": True,
    }


class _TinyInternVLSubModel(nn.Module):
    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.vision_tower = nn.Sequential(nn.Conv2d(3, embed_dim, kernel_size=16, stride=16))
        self.multi_modal_projector = nn.Linear(embed_dim, embed_dim)
        self.language_model = nn.Linear(embed_dim, embed_dim)
        self.config = type("Cfg", (), {"_attn_implementation": "sdpa"})()
        self._supports_sdpa = True


class _TinyInternVL3Embedder(nn.Module):
    """Lightweight drop-in stand-in for `InternVL3Embedder` matching its exact API for offline smoke tests."""

    def __init__(
        self,
        model_name: str = "tiny-internvl3",
        image_size: int = 64,
        device: str | torch.device | None = None,
        num_language_layers: int | None = 2,
        model_dtype: torch.dtype = torch.float32,
        use_flash_attn: bool = False,
        max_text_length: int = 128,
        enable_gradient_checkpointing: bool = False,
        gradient_checkpointing_use_reentrant: bool = False,
        hub_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        del model_name, num_language_layers, use_flash_attn, max_text_length, hub_kwargs
        self.image_size = int(image_size)
        self.model_dtype = model_dtype
        self.enable_gradient_checkpointing = bool(enable_gradient_checkpointing)
        self.gradient_checkpointing_use_reentrant = bool(gradient_checkpointing_use_reentrant)
        self.embed_dim = 64
        self.model = _TinyInternVLSubModel(self.embed_dim)
        if device is not None:
            self.to(device)

    def _configure_memory_features(self) -> None:
        return None

    def get_fused_image_text_embedding_batched(
        self,
        camera_images: list[torch.Tensor],
        image_masks: torch.Tensor,
        text_prompts: list[str],
        return_cls_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del image_masks, text_prompts
        img = camera_images[0]
        if img.shape[-2:] != (self.image_size, self.image_size):
            img = torch.nn.functional.interpolate(
                img.float(), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
        p_dtype = self.model.vision_tower[0].weight.dtype
        feat = self.model.vision_tower(img.to(dtype=p_dtype))  # (B, E, H', W')
        tokens = feat.flatten(2).transpose(1, 2)  # (B, S, E)
        tokens = self.model.language_model(self.model.multi_modal_projector(tokens))
        if return_cls_only:
            return tokens[:, -1, :].float(), None
        valid_mask = torch.ones((tokens.shape[0], tokens.shape[1]), dtype=torch.bool, device=tokens.device)
        return tokens.float(), valid_mask


def test_syntax_and_presets() -> None:
    print("[1/4] Checking py_compile & preset CLI parsing...")
    for path in (
        SCRIPTS_DIR / "train_xvla_fast.py",
        SCRIPTS_DIR / "train_evo1_fast.py",
        SCRIPTS_DIR / "smoke_test_xvla_evo1.py",
    ):
        py_compile.compile(str(path), doraise=True)

    xvla_preset = PRESETS_DIR / "xvla_stack_24d.args"
    evo1_preset = PRESETS_DIR / "evo1_stack_24d.args"
    assert "/home/anton" not in xvla_preset.read_text(), "Hardcoded /home/anton path in xvla preset!"
    assert "/home/anton" not in evo1_preset.read_text(), "Hardcoded /home/anton path in evo1 preset!"

    xvla_args = xvla_trainer.parse_args(_load_preset_tokens(xvla_preset))
    assert xvla_args.dataset_repo_id == "Orellius/so101_stack_cubes_full_telemetry"
    assert xvla_args.dataset_revision == "d7fc3c81f124886f9a1ec4840891660d60691424"
    assert xvla_args.state_feature_groups == "pos_vel_load_curr"
    assert xvla_args.dtype == "bfloat16"
    assert xvla_args.norm_mode == "MEAN_STD"
    assert xvla_args.use_ema is True

    evo1_args = evo1_trainer.parse_args(_load_preset_tokens(evo1_preset))
    assert evo1_args.dataset_repo_id == "Orellius/so101_stack_cubes_full_telemetry"
    assert evo1_args.dataset_revision == "d7fc3c81f124886f9a1ec4840891660d60691424"
    assert evo1_args.state_feature_groups == "pos_vel_load_curr"
    assert evo1_args.num_inference_steps == 10
    assert evo1_args.stage1_steps == 3000
    assert evo1_args.dtype == "bfloat16"
    assert evo1_args.use_ema is True
    print("  OK: py_compile + both presets parsed cleanly.")


def test_xvla_pipeline() -> None:
    print("[2/4] Testing XVLA (1-cam 480x640, 20-D->24-D proprio extension, 6-D action, BF16 save/load)...")
    torch.manual_seed(0)
    cam_key = "observation.images.front"
    eff_state_dim = 24
    action_dim = 6

    base_cfg = XVLAConfig(
        device="cpu",
        dtype=torch.float32,
        florence_config=_make_tiny_florence_config_dict(),
        hidden_size=64,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        num_domains=4,
        len_soft_prompts=4,
        dim_time=16,
        max_len_seq=256,
        chunk_size=30,
        n_action_steps=30,
        max_state_dim=20,  # mimics lerobot/xvla-base!
        max_action_dim=20,
        action_mode="ee6d",
        tokenizer_max_length=1024,  # mimics xvla-base's overflow quirk!
        resize_imgs_with_padding=(224, 224),
        num_image_views=3,
    )
    adapted_cfg = xvla_trainer.build_xvla_config_from_pretrained(
        base_cfg,
        camera_key=cam_key,
        image_shape_chw=(3, 480, 640),
        eff_state_dim=eff_state_dim,
        action_dim=action_dim,
        norm_mode=NormalizationMode.MEAN_STD,
        action_mode="auto",
        num_denoising_steps=4,
        tokenizer_max_length=64,
        resize_imgs_with_padding=(64, 64),
        device="cpu",
    )
    assert adapted_cfg.tokenizer_max_length == 64
    assert adapted_cfg.num_image_views == 1
    assert adapted_cfg.empty_cameras == 0
    assert adapted_cfg.normalization_mapping["VISUAL"] == NormalizationMode.IDENTITY
    assert adapted_cfg.normalization_mapping["STATE"] == NormalizationMode.MEAN_STD
    assert adapted_cfg.normalization_mapping["ACTION"] == NormalizationMode.MEAN_STD

    policy = XVLAPolicy(adapted_cfg)
    policy.eval()

    # Check mathematical equivalence before vs after 20-D -> 24-D proprio extension!
    act_in = torch.randn(2, 30, 20)
    prop_20 = torch.randn(2, 20)
    time_in = torch.randn(2, 30, 16)
    dom_in = torch.zeros(2, dtype=torch.long)
    tok_before = torch.cat([act_in, prop_20.unsqueeze(1).expand(-1, 30, -1), time_in], dim=-1)
    with torch.no_grad():
        out_before = policy.model.transformer.action_encoder(tok_before, dom_in)

    did_resize = xvla_trainer.resize_xvla_proprio_dim(policy, eff_state_dim)
    assert did_resize is True
    assert policy.model.dim_proprio == 24
    assert policy.config.max_state_dim == 24

    prop_24 = torch.cat([prop_20, torch.randn(2, 4) * 99.0], dim=-1)
    tok_after = torch.cat([act_in, prop_24.unsqueeze(1).expand(-1, 30, -1), time_in], dim=-1)
    with torch.no_grad():
        out_after = policy.model.transformer.action_encoder(tok_after, dom_in)
    max_diff = float((out_before - out_after).abs().max().item())
    assert max_diff < 1e-6, f"Proprio extension broke pretrained weights! max_diff={max_diff}"

    # Processor pipeline with 1-cam 480x640 + 24-D state + 6-D action
    stats = {
        OBS_STATE: {
            "mean": torch.linspace(-1.0, 1.0, eff_state_dim),
            "std": torch.full((eff_state_dim,), 2.0),
            "min": torch.full((eff_state_dim,), -10.0),
            "max": torch.full((eff_state_dim,), 10.0),
        },
        ACTION: {
            "mean": torch.zeros(action_dim),
            "std": torch.full((action_dim,), 10.0),
            "min": torch.full((action_dim,), -50.0),
            "max": torch.full((action_dim,), 50.0),
        },
    }
    pre, post = make_xvla_pre_post_processors(policy.config, dataset_stats=stats)
    sample_obs = {
        cam_key: torch.rand(3, 480, 640),
        OBS_STATE: torch.randn(eff_state_dim),
        "task": "Stack the cubes on top of each other",
    }
    batch_pre = pre(sample_obs)
    assert batch_pre[OBS_STATE].shape == (1, 24)
    assert batch_pre[OBS_LANGUAGE_TOKENS].shape == (1, 64)

    # Synthetic train step + backward + differential-LR optimizer + EMA + eval
    policy.train()
    xvla_trainer._enable_xvla_gradient_checkpointing(policy)
    pgs = xvla_trainer.build_xvla_param_groups(
        policy, lr=1e-4, vlm_lr_scale=0.1, soft_prompt_lr_scale=1.0, weight_decay=1e-4
    )
    assert any(abs(g["lr_scale"] - 0.1) < 1e-9 for g in pgs), "Missing 0.1x VLM LR group!"
    params = [p for g in pgs for p in g["params"]]
    opt = torch.optim.AdamW(pgs, lr=1e-4)
    ema = PowerLawEMA(params, max_decay=0.999)

    bs = 2
    imgs_5d = torch.randn(bs, 1, 3, 64, 64)
    img_mask = torch.ones(bs, 1, dtype=torch.bool)
    lt = batch_pre[OBS_LANGUAGE_TOKENS].expand(bs, -1)
    dom = torch.zeros(bs, dtype=torch.long)
    st = torch.randn(bs, 24)
    act_pad = torch.randn(bs, 30, 20)
    is_pad = torch.zeros(bs, 30, dtype=torch.bool)
    is_pad[:, 25:] = True
    weights = torch.tensor([4.0, 0.1])

    opt.zero_grad()
    loss = xvla_trainer._xvla_weighted_loss_step(
        policy,
        input_ids=lt,
        image_input=imgs_5d,
        image_mask=img_mask,
        domain_id=dom,
        proprio=st,
        target_actions_pad=act_pad,
        is_pad=is_pad,
        action_dim=action_dim,
        sample_weights=weights,
    )
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    ema.update(1)

    # Held-out evaluation
    val_frames = torch.randint(0, 255, (4, 48, 64, 3), dtype=torch.uint8)
    val_st_pad = torch.randn(4, 24)
    val_act_phys = torch.randn(4, 30, 6) * 10.0
    val_pad = torch.zeros(4, 30, dtype=torch.bool)
    im_mean = torch.tensor(IMAGENET_STATS["mean"], dtype=torch.float32).unsqueeze(0)
    im_std = torch.tensor(IMAGENET_STATS["std"], dtype=torch.float32).unsqueeze(0)
    with ema.average_parameters():
        vm = xvla_trainer.evaluate_heldout_xvla(
            policy,
            val_frames,
            val_st_pad,
            val_act_phys,
            val_pad,
            batch_pre[OBS_LANGUAGE_TOKENS],
            0,
            stats[ACTION],
            NormalizationMode.MEAN_STD,
            im_mean,
            im_std,
            eval_bs=2,
            amp_dtype=torch.float32,
        )
    assert all(k in vm for k in ("val_h1", "val_first5", "val_full30", "val_arm_rmse", "val_grip_rmse"))

    # BF16 standard checkpoint export + strict reload + lerobot-rollout inference + float32 numpy()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "xvla_bf16"
        with ema.average_parameters():
            xvla_trainer.save_xvla_standard_checkpoint(
                policy, pre, post, ckpt_dir, export_dtype=torch.bfloat16
            )
        assert policy.config.dtype == torch.float32, "Export mutated live training config.dtype!"
        reloaded_cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
        assert reloaded_cfg.dtype == torch.bfloat16
        assert reloaded_cfg.max_state_dim == 24
        reloaded_policy = XVLAPolicy.from_pretrained(ckpt_dir)
        reloaded_pre, reloaded_post = make_pre_post_processors(reloaded_cfg, pretrained_path=str(ckpt_dir))
        inp = reloaded_pre(sample_obs)
        chunk = reloaded_policy.predict_action_chunk(inp)
        assert chunk.shape == (1, 30, 6), f"Expected (1, 30, 6), got {tuple(chunk.shape)}"
        assert chunk.dtype == torch.float32, f"Expected float32 output from BF16 XVLA, got {chunk.dtype}"
        post_act = reloaded_post(chunk[:, 0])
        arr = post_act.numpy()
        assert arr.shape == (1, 6) and str(arr.dtype) == "float32"

    # Also verify 6-D (`pos`) config requires no proprio resize
    cfg_6d = xvla_trainer.build_xvla_config_from_pretrained(
        XVLAConfig(
            device="cpu",
            florence_config=_make_tiny_florence_config_dict(),
            hidden_size=64,
            depth=1,
            num_heads=4,
            max_state_dim=20,
            max_action_dim=20,
        ),
        camera_key=cam_key,
        image_shape_chw=(3, 480, 640),
        eff_state_dim=6,
        action_dim=6,
        norm_mode=NormalizationMode.MEAN_STD,
        resize_imgs_with_padding=(64, 64),
        device="cpu",
    )
    pol_6d = XVLAPolicy(cfg_6d)
    assert xvla_trainer.resize_xvla_proprio_dim(pol_6d, 6) is False
    print(
        f"  OK: XVLA passed (proprio diff={max_diff:.2e}, eval={vm}, BF16 reload + numpy float32 verified)."
    )


def test_evo1_pipeline() -> None:
    print("[3/4] Testing EVO-1 (1-cam 480x640, native 24-D, 2-stage SFT handoff, RTC, BF16 save)...")
    torch.manual_seed(0)
    cam_key = "observation.images.front"
    eff_state_dim = 24
    action_dim = 6

    cfg = evo1_trainer.build_evo1_so101_config(
        vlm_model_name="tiny-internvl3",
        vlm_num_layers=2,
        image_size=64,
        camera_key=cam_key,
        image_shape_chw=(3, 480, 640),
        eff_state_dim=eff_state_dim,
        action_dim=action_dim,
        max_state_dim=24,
        max_action_dim=24,
        chunk_size=50,
        n_action_steps=50,
        num_inference_timesteps=10,
        norm_mode=NormalizationMode.MIN_MAX,
        training_stage="stage1",
        dtype=torch.float32,
        enable_gradient_checkpointing=False,
        device="cpu",
    )
    # Shrink head dims for fast CPU smoke test
    cfg.embed_dim = 64
    cfg.hidden_dim = 64
    cfg.state_hidden_dim = 64
    cfg.num_heads = 4
    cfg.num_layers = 2
    assert cfg.max_views == 1
    assert cfg.empty_cameras == 0
    assert cfg.num_inference_timesteps == 10
    assert cfg.max_state_dim == 24
    assert cfg.max_action_dim == 24

    with patch("lerobot.policies.evo1.evo1_model.InternVL3Embedder", _TinyInternVL3Embedder):
        policy = Evo1Policy(cfg)
    assert policy.supports_rtc() is True

    # Stage 1 checks: VLM frozen, action_head trainable
    vlm_grad_s1 = [p.requires_grad for p in policy.model.embedder.parameters()]
    head_grad_s1 = [p.requires_grad for p in policy.model.action_head.parameters()]
    assert not any(vlm_grad_s1), "Stage 1 should freeze VLM!"
    assert all(head_grad_s1), "Stage 1 should train action_head!"

    stats = {
        OBS_STATE: {
            "mean": torch.zeros(eff_state_dim),
            "std": torch.ones(eff_state_dim),
            "min": torch.full((eff_state_dim,), -100.0),
            "max": torch.full((eff_state_dim,), 100.0),
        },
        ACTION: {
            "mean": torch.zeros(action_dim),
            "std": torch.full((action_dim,), 10.0),
            "min": torch.full((action_dim,), -90.0),
            "max": torch.full((action_dim,), 90.0),
        },
    }
    pre, post = make_evo1_pre_post_processors(policy.config, dataset_stats=stats)
    sample_obs = {
        cam_key: torch.rand(3, 480, 640),
        OBS_STATE: torch.randn(eff_state_dim),
        "task": "Stack the cubes on top of each other",
    }
    batch_pre = pre(sample_obs)
    assert batch_pre[OBS_STATE].shape == (1, 24)

    # Stage 1 forward/backward + EMA
    pgs1 = evo1_trainer.build_evo1_param_groups(policy, lr=1e-4, vlm_lr_scale=0.1, weight_decay=1e-5)
    params1 = [p for g in pgs1 for p in g["params"]]
    opt1 = torch.optim.AdamW(pgs1, lr=1e-4)
    ema1 = PowerLawEMA(params1, max_decay=0.999)

    bs = 2
    imgs_01 = torch.rand(bs, 3, 64, 64)
    img_mask = torch.ones(bs, 1, dtype=torch.bool)
    prompts = ["Stack the cubes on top of each other"] * bs
    st_pad = torch.randn(bs, 24)
    act_pad = torch.zeros(bs, 50, 24)
    act_pad[:, :, :6] = torch.rand(bs, 50, 6) * 2.0 - 1.0
    act_mask = torch.zeros(bs, 50, 24, dtype=torch.bool)
    act_mask[:, :40, :6] = True
    emb_ids = torch.zeros(bs, dtype=torch.long)
    weights = torch.tensor([4.0, 0.1])

    opt1.zero_grad()
    loss1 = evo1_trainer._evo1_weighted_loss_step(
        policy,
        imgs_01=imgs_01,
        image_mask=img_mask,
        prompts=prompts,
        state_pad=st_pad,
        actions_gt_pad=act_pad,
        action_mask=act_mask,
        embodiment_ids=emb_ids,
        sample_weights=weights,
    )
    assert torch.isfinite(loss1)
    loss1.backward()
    opt1.step()
    ema1.update(1)
    head_shadow_before = ema1.shadow[0].clone()

    # Automatic Stage 1 -> Stage 2 transition!
    opt2, params2, ema2 = evo1_trainer.transition_evo1_to_stage2(
        policy,
        enable_grad_ckpt=False,
        fp32_master_weights=False,
        device=torch.device("cpu"),
        lr=5e-5,
        vlm_lr_scale=0.1,
        weight_decay=1e-5,
        prev_ema=ema1,
        use_ema=True,
        ema_max_decay=0.999,
    )
    assert all(p.requires_grad for p in policy.model.embedder.parameters()), "Stage 2 must unfreeze VLM!"
    assert any(abs(g["lr_scale"] - 0.1) < 1e-9 for g in opt2.param_groups), "Missing 0.1x VLM LR group!"
    assert ema2 is not None
    # Verify Stage 1 head shadow was preserved in ema2!
    matched_shadow = False
    for p, s in zip(ema2.params, ema2.shadow, strict=True):
        if p is ema1.params[0]:
            assert torch.allclose(s, head_shadow_before), "Stage 1 EMA shadow was not preserved!"
            matched_shadow = True
            break
    assert matched_shadow

    opt2.zero_grad()
    loss2 = evo1_trainer._evo1_weighted_loss_step(
        policy,
        imgs_01=imgs_01,
        image_mask=img_mask,
        prompts=prompts,
        state_pad=st_pad,
        actions_gt_pad=act_pad,
        action_mask=act_mask,
        embodiment_ids=emb_ids,
        sample_weights=weights,
    )
    assert torch.isfinite(loss2)
    loss2.backward()
    assert any(p.grad is not None for p in policy.model.embedder.parameters()), (
        "VLM received no gradients in Stage 2!"
    )
    opt2.step()
    ema2.update(2)

    # Held-out evaluation
    val_frames = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8)
    val_st_pad = torch.randn(4, 24)
    val_act_phys = torch.randn(4, 50, 6) * 20.0
    val_pad = torch.zeros(4, 50, dtype=torch.bool)
    with ema2.average_parameters():
        vm = evo1_trainer.evaluate_heldout_evo1(
            policy,
            val_frames,
            val_st_pad,
            val_act_phys,
            val_pad,
            "Stack the cubes on top of each other",
            stats[ACTION],
            NormalizationMode.MIN_MAX,
            eval_bs=2,
        )
    assert all(k in vm for k in ("val_h1", "val_first5", "val_full30", "val_arm_rmse", "val_grip_rmse"))

    # Verify RTC compatibility (`lerobot-rollout --inference.type=rtc`)
    policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=10)
    policy.init_rtc_processor()
    prev_leftover = torch.zeros(1, 50, 24)
    chunk_rtc = policy.predict_action_chunk(
        batch_pre,
        prev_chunk_left_over=prev_leftover,
        inference_delay=2,
        execution_horizon=10,
    )
    assert chunk_rtc.shape == (1, 50, 24)
    post_act = post(chunk_rtc[:, 0])
    arr = post_act.numpy()
    assert arr.shape == (1, 6) and str(arr.dtype) == "float32"

    # Verify BF16 checkpoint export + processor reload round-trip
    policy.config.rtc_config = None
    policy.init_rtc_processor()
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "evo1_bf16"
        with ema2.average_parameters():
            evo1_trainer.save_evo1_standard_checkpoint(
                policy, pre, post, ckpt_dir, export_dtype=torch.bfloat16
            )
        reloaded_cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
        assert isinstance(reloaded_cfg, Evo1Config)
        assert reloaded_cfg.dtype == torch.bfloat16
        assert reloaded_cfg.num_inference_timesteps == 10
        assert reloaded_cfg.max_views == 1
        assert reloaded_cfg.max_state_dim == 24
        reloaded_pre, reloaded_post = make_evo1_pre_post_processors_from_pretrained(
            reloaded_cfg, str(ckpt_dir)
        )
        out_re = reloaded_post(chunk_rtc[:, 0]).numpy()
        assert out_re.shape == (1, 6) and str(out_re.dtype) == "float32"

    print(
        f"  OK: EVO-1 passed (stage1->stage2 handoff, RTC chunk={tuple(chunk_rtc.shape)}, eval={vm}, BF16 export verified)."
    )


def main() -> int:
    test_syntax_and_presets()
    test_xvla_pipeline()
    test_evo1_pipeline()
    print("[4/4] ALL TRACK 2 SMOKE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
