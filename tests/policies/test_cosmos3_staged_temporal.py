"""Unit tests for Cosmos 3 Edge logarithmic multi-scale pose-tagged history & 3-stage temporal pretraining.

Covers:
  1. `SmolExpertActionDecoder` with `history_pose_dim > 0`: exact zero-init step-0 identity (< 1e-5)
     vs `history_pose_dim = 0` on both `flow_matching_loss` (k=1 & k=2) and `sample_actions`, plus
     non-zero gradient flow into `history_pose_proj`.
  2. `SmolExpertActionDecoder` with `enable_state_pred_head=True`: `predict_state` forward/backward
     from visual + past poses only (current state withheld).
  3. `parse_history_offsets("-150,-75,-30,-10,0")`, validation errors, per-episode clamping, and
     shared-constant calibration offset + history dropout (`apply_history_calibration_and_dropout`).
  4. End-to-end 3-stage dry-run pipeline:
       Stage 1 (`pretrain_cosmos3_temporal.py --stage video_pred --dry-run`)
       -> Stage 2 (`pretrain_cosmos3_temporal.py --stage state_pred --init-backbone-lora ... --dry-run`)
       -> Stage 3 (`load_init_backbone_lora` + `load_init_decoder_weights` + CLI flag parsing).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.policies.vam.cosmos3_lora import GEN_TARGET_MODULES, inject_cosmos3_lora, save_cosmos3_lora
from lerobot.policies.vam.smol_expert import ACTION_DIM, ACTION_HORIZON, SmolVLANormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, module_name: str) -> ModuleType:
    if module_name in sys.modules:
        return sys.modules[module_name]
    script_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


train_smol_mod = _load_script_module("scripts/video_vam/train_smolexpert.py", "test_staged_train_smolexpert")
pretrain_mod = _load_script_module(
    "scripts/video_vam/pretrain_cosmos3_temporal.py", "test_staged_pretrain_cosmos3"
)


# ---------------------------------------------------------------------------
# 1. SmolExpertActionDecoder history_pose_proj zero-init identity + gradients
# ---------------------------------------------------------------------------


def test_smolexpert_history_pose_zero_init_identity_and_gradients(tmp_path: Path) -> None:
    torch.manual_seed(17)
    norm = SmolVLANormalizer(
        state_mean=torch.zeros(ACTION_DIM),
        state_std=torch.ones(ACTION_DIM),
        action_mean=torch.zeros(ACTION_DIM),
        action_std=torch.ones(ACTION_DIM),
    )
    offsets = (-150, -75, -30, -10, 0)
    dec_base = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16,
        normalizer=norm,
        history_pose_dim=0,
    )
    dec_pose = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16,
        normalizer=norm,
        history_pose_dim=ACTION_DIM,
        history_offsets=offsets,
        history_fps=30.0,
    )
    missing, unexpected = dec_pose.load_state_dict(dec_base.state_dict(), strict=False)
    assert unexpected == []
    assert all(k.startswith("history_pose_proj.") for k in missing)
    assert dec_pose.history_pose_proj is not None
    assert torch.all(dec_pose.history_pose_proj[-1].weight == 0.0)
    assert torch.all(dec_pose.history_pose_proj[-1].bias == 0.0)

    bs, seq_vis, t_hist, channels = 3, 10, len(offsets), 16
    state = torch.randn(bs, ACTION_DIM) * 20.0
    action = torch.randn(bs, ACTION_HORIZON, ACTION_DIM) * 15.0
    context = torch.randn(bs, seq_vis, channels)
    history_poses = torch.randn(bs, t_hist, ACTION_DIM) * 25.0
    history_rel_times = torch.tensor([o / 30.0 for o in offsets], dtype=torch.float32)
    t_val = torch.full((bs,), 0.45)
    eps = torch.randn(bs, ACTION_HORIZON, dec_base.max_action_dim)

    # Step-0 exact identity on flow_matching_loss (k=1 and k=2)
    loss_base = dec_base.flow_matching_loss(state, action, context, t=t_val, epsilon=eps)
    loss_pose = dec_pose.flow_matching_loss(
        state,
        action,
        context,
        t=t_val,
        epsilon=eps,
        history_poses=history_poses,
        history_rel_times=history_rel_times,
    )
    assert abs(float(loss_base.item()) - float(loss_pose.item())) < 1e-5

    t_k2 = torch.full((bs, 2), 0.35)
    eps_k2 = torch.randn(bs * 2, ACTION_HORIZON, dec_base.max_action_dim)
    loss_base_k2 = dec_base.flow_matching_loss(
        state, action, context, t=t_k2, epsilon=eps_k2, num_flow_timesteps=2
    )
    loss_pose_k2 = dec_pose.flow_matching_loss(
        state,
        action,
        context,
        t=t_k2,
        epsilon=eps_k2,
        num_flow_timesteps=2,
        history_poses=history_poses,
        history_rel_times=history_rel_times,
    )
    assert abs(float(loss_base_k2.item()) - float(loss_pose_k2.item())) < 1e-5

    # Step-0 exact identity on sample_actions
    dec_base.eval()
    dec_pose.eval()
    pred_base = dec_base.sample_actions(state, context, seed=5, use_cuda_graph=False)
    pred_pose = dec_pose.sample_actions(
        state,
        context,
        seed=5,
        use_cuda_graph=False,
        history_poses=history_poses,
        history_rel_times=history_rel_times,
    )
    assert (pred_base - pred_pose).abs().max().item() < 1e-5

    # Non-zero gradient flow into history_pose_proj on step 0 & step 1 (all layers)
    dec_pose.train()
    opt = torch.optim.SGD(dec_pose.history_pose_proj.parameters(), lr=0.2)
    opt.zero_grad()
    l0 = dec_pose.flow_matching_loss(
        state,
        action,
        context,
        t=t_val,
        epsilon=eps,
        history_poses=history_poses,
        history_rel_times=history_rel_times,
    )
    l0.backward()
    assert dec_pose.history_pose_proj[-1].weight.grad is not None
    assert dec_pose.history_pose_proj[-1].weight.grad.abs().sum().item() > 0.0
    opt.step()

    opt.zero_grad()
    l1 = dec_pose.flow_matching_loss(
        state,
        action,
        context,
        t=t_val,
        epsilon=eps,
        history_poses=history_poses,
        history_rel_times=history_rel_times,
    )
    l1.backward()
    assert dec_pose.history_pose_proj[0].weight.grad is not None
    assert dec_pose.history_pose_proj[0].weight.grad.abs().sum().item() > 0.0

    # Metadata & checkpoint round-trip
    meta = dec_pose.get_config_metadata()
    assert meta["history_pose_dim"] == ACTION_DIM
    assert meta["history_offsets"] == list(offsets)
    ckpt_file = tmp_path / "pose_ckpt.safetensors"
    save_file(dec_pose.state_dict(), str(ckpt_file))
    dec_reloaded = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16,
        normalizer=norm,
        history_pose_dim=ACTION_DIM,
        history_offsets=offsets,
    )
    dec_reloaded.load_training_checkpoint(ckpt_file)
    assert dec_reloaded.history_pose_proj is not None
    assert torch.allclose(dec_reloaded.history_pose_proj[-1].weight, dec_pose.history_pose_proj[-1].weight)


def test_smolexpert_state_pred_head_forward_and_gradients() -> None:
    torch.manual_seed(23)
    norm = SmolVLANormalizer(
        state_mean=torch.tensor([1.0, -20.0, 30.0, 10.0, -5.0, 50.0]),
        state_std=torch.tensor([10.0, 15.0, 12.0, 8.0, 9.0, 25.0]),
        action_mean=torch.zeros(ACTION_DIM),
        action_std=torch.ones(ACTION_DIM),
    )
    dec = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16,
        normalizer=norm,
        history_pose_dim=ACTION_DIM,
        history_offsets=(-150, -75, -30, -10, 0),
        enable_state_pred_head=True,
    )
    ctx = torch.randn(4, 10, 16)
    past_poses = torch.randn(4, 4, ACTION_DIM) * 15.0  # strictly k < T-1 (current state withheld!)
    past_rel_t = torch.tensor([-150 / 30.0, -75 / 30.0, -30 / 30.0, -10 / 30.0])
    target_q_t = torch.randn(4, ACTION_DIM) * 15.0

    pred_q_t = dec.predict_state(ctx, history_poses=past_poses, history_rel_times=past_rel_t)
    assert pred_q_t.shape == (4, ACTION_DIM)
    assert torch.isfinite(pred_q_t).all()
    loss = torch.nn.functional.mse_loss(pred_q_t, target_q_t)
    loss.backward()
    assert dec.state_pred_head is not None
    assert dec.history_pose_proj is not None
    assert dec.state_pred_head[-1].weight.grad is not None
    assert dec.state_pred_head[-1].weight.grad.abs().sum().item() > 0.0
    assert dec.history_pose_proj[-1].weight.grad is not None
    assert dec.history_pose_proj[-1].weight.grad.abs().sum().item() > 0.0
    assert dec.context_adapter.projection.weight.grad is not None
    assert dec.context_adapter.projection.weight.grad.abs().sum().item() > 0.0


# ---------------------------------------------------------------------------
# 2. parse_history_offsets, per-episode clamping & consistent calibration aug
# ---------------------------------------------------------------------------


def test_parse_history_offsets_and_per_episode_clamping() -> None:
    offsets = train_smol_mod.parse_history_offsets("-150,-75,-30,-10,0")
    assert offsets == (-150, -75, -30, -10, 0)
    assert train_smol_mod.parse_history_offsets("") is None
    assert train_smol_mod.parse_history_offsets(None) is None

    # Invalid specs must raise
    with pytest.raises(ValueError):
        train_smol_mod.parse_history_offsets("-10,-75,0")  # not non-decreasing
    with pytest.raises(ValueError):
        train_smol_mod.parse_history_offsets("-150,-75,-10")  # does not end at 0
    with pytest.raises(ValueError):
        train_smol_mod.parse_history_offsets("-30,0,15")  # positive future offset not allowed by default

    # allow_future=True accepts future offsets
    assert train_smol_mod.parse_history_offsets("5,10,15", allow_future=True) == (5, 10, 15)

    # Per-episode clamping near start, middle, and end
    assert train_smol_mod.clamp_history_window_indices(0, ep_len=300, offsets=offsets) == [0, 0, 0, 0, 0]
    assert train_smol_mod.clamp_history_window_indices(20, ep_len=300, offsets=offsets) == [0, 0, 0, 10, 20]
    assert train_smol_mod.clamp_history_window_indices(100, ep_len=300, offsets=offsets) == [
        0,
        25,
        70,
        90,
        100,
    ]
    assert train_smol_mod.clamp_history_window_indices(200, ep_len=300, offsets=offsets) == [
        50,
        125,
        170,
        190,
        200,
    ]
    assert train_smol_mod.clamp_history_window_indices(999, ep_len=300, offsets=offsets) == [
        149,
        224,
        269,
        289,
        299,
    ]


def test_history_calibration_offset_shared_and_history_dropout() -> None:
    gen = torch.Generator().manual_seed(101)
    bs, t_len = 4, 5
    states = torch.randn((bs, ACTION_DIM), generator=gen) * 10.0
    history_states = torch.randn((bs, t_len, ACTION_DIM), generator=gen) * 10.0
    history_states[:, -1, :] = states
    actions = torch.randn((bs, ACTION_HORIZON, ACTION_DIM), generator=gen) * 10.0

    # 1. Calibration offset augmentation MUST apply the EXACT SAME constant offset c to state & all T history frames
    s_aug, a_aug, h_aug = train_smol_mod.apply_history_calibration_and_dropout(
        states,
        actions,
        history_states,
        delta_actions=False,
        offset_aug_deg=5.0,
        state_dropout_prob=0.0,
        history_dropout_prob=0.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert a_aug is not None and h_aug is not None
    delta_state = s_aug - states  # [B, 6]
    # Arm joints 0..4 received non-zero offset; gripper 5 untouched
    assert delta_state[:, :5].abs().max().item() > 0.0
    assert delta_state[:, 5].abs().max().item() == 0.0
    # Every frame t in 0..T-1 of history_states received the EXACT SAME offset delta_state!
    delta_hist = h_aug - history_states
    assert torch.allclose(delta_hist, delta_state[:, None, :].expand_as(delta_hist), atol=1e-6)
    # Actions received the exact same offset when delta_actions=False
    delta_act = a_aug - actions
    assert torch.allclose(delta_act, delta_state[:, None, :].expand_as(delta_act), atol=1e-6)

    # 2. history_dropout_prob=1.0 replaces history_states[:, :-1] with history_states[:, -1:]
    _, _, h_drop = train_smol_mod.apply_history_calibration_and_dropout(
        states,
        actions,
        history_states,
        history_dropout_prob=1.0,
        generator=torch.Generator().manual_seed(9),
    )
    assert h_drop is not None
    expected_curr = history_states[:, -1:, :].expand(-1, t_len - 1, -1)
    assert torch.allclose(h_drop[:, :-1, :], expected_curr, atol=1e-6)
    assert torch.allclose(h_drop[:, -1, :], history_states[:, -1, :], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Full 3-Stage dry-run pretraining + Stage-3 init loading + CLI parsing
# ---------------------------------------------------------------------------


def test_staged_temporal_pretrain_dry_run_and_stage3_loading(tmp_path: Path) -> None:
    s1_dir = tmp_path / "stage1"
    s2_dir = tmp_path / "stage2"

    # Stage 1: native video-denoising LoRA dry-run
    rc1 = pretrain_mod.main(
        [
            "--stage",
            "video_pred",
            "--output-dir",
            str(s1_dir),
            "--history-offsets",
            "-150,-75,-30,-10,0",
            "--lora-rank",
            "4",
            "--lora-alpha",
            "8.0",
            "--max-steps",
            "4",
            "--val-every",
            "2",
            "--batch-size",
            "4",
            "--lr",
            "1e-2",
            "--device",
            "cpu",
            "--dry-run",
        ]
    )
    assert rc1 == 0
    s1_lora = s1_dir / "stage1_backbone_lora.safetensors"
    s1_summary_path = s1_dir / "stage1_summary.json"
    assert s1_lora.is_file()
    assert s1_summary_path.is_file()
    s1_summary = json.loads(s1_summary_path.read_text())
    assert s1_summary["stage"] == "video_pred"
    assert s1_summary["history_offsets"] == [-150, -75, -30, -10, 0]
    assert s1_summary["best_val_video_mse"] > 0.0
    s1_sd = load_file(str(s1_lora))
    assert any(k.endswith(".lora_B") and v.abs().max().item() > 0.0 for k, v in s1_sd.items())

    # Stage 2: state_pred dry-run initialized from Stage 1 LoRA (also tests 4-layer -> 2-layer truncation!)
    rc2 = pretrain_mod.main(
        [
            "--stage",
            "state_pred",
            "--output-dir",
            str(s2_dir),
            "--init-backbone-lora",
            str(s1_lora),
            "--history-offsets",
            "-150,-75,-30,-10,0",
            "--lora-rank",
            "4",
            "--lora-alpha",
            "8.0",
            "--max-steps",
            "4",
            "--val-every",
            "2",
            "--batch-size",
            "4",
            "--lr",
            "1e-2",
            "--device",
            "cpu",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    s2_lora = s2_dir / "stage2_backbone_lora.safetensors"
    s2_dec = s2_dir / "stage2_decoder.safetensors"
    s2_summary_path = s2_dir / "stage2_summary.json"
    assert s2_lora.is_file()
    assert s2_dec.is_file()
    assert s2_summary_path.is_file()
    s2_summary = json.loads(s2_summary_path.read_text())
    assert s2_summary["stage"] == "state_pred"
    assert s2_summary["current_state_withheld"] is True
    assert s2_summary["past_pose_offsets"] == [-150, -75, -30, -10]
    assert s2_summary["best_val_state_rmse_deg"] > 0.0
    assert s2_summary["init_backbone_lora"] is not None
    assert s2_summary["init_backbone_lora"]["max_abs_lora_B"] > 0.0

    # Stage 3: verify --init-backbone-lora & --init-decoder-weights load cleanly into Stage-3 models!
    stage3_bb = pretrain_mod.SyntheticTinyCosmos3Transformer(num_layers=2, hidden_dim=16, latent_channels=8)
    inject_cosmos3_lora(
        stage3_bb,
        rank=4,
        alpha=8.0,
        block_indices=range(len(stage3_bb.layers)),
        target_modules=GEN_TARGET_MODULES,
    )
    loaded_lora_info = train_smol_mod.load_init_backbone_lora(
        stage3_bb, s2_lora, rank=4, alpha=8.0, require_nonzero=True
    )
    assert loaded_lora_info["loaded_tensors"] > 0
    assert loaded_lora_info["max_abs_lora_B"] > 0.0

    # Verify zero/untrained LoRA is rejected by require_nonzero=True
    zero_bb = pretrain_mod.SyntheticTinyCosmos3Transformer(num_layers=2, hidden_dim=16, latent_channels=8)
    inject_cosmos3_lora(zero_bb, rank=4, alpha=8.0, block_indices=range(2), target_modules=GEN_TARGET_MODULES)
    zero_lora_path = tmp_path / "zero_lora.safetensors"
    save_cosmos3_lora(zero_bb, zero_lora_path, rank=4, alpha=8.0, target_modules=GEN_TARGET_MODULES)
    with pytest.raises(ValueError, match="zero/untrained"):
        train_smol_mod.load_init_backbone_lora(
            stage3_bb, zero_lora_path, rank=4, alpha=8.0, require_nonzero=True
        )

    # Load Stage-2 decoder weights into Stage-3 decoder (enable_state_pred_head=False -> skips head cleanly!)
    stage3_dec = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16,
        history_pose_dim=ACTION_DIM,
        history_offsets=(-150, -75, -30, -10, 0),
        enable_state_pred_head=False,
    )
    dec_load_report = train_smol_mod.load_init_decoder_weights(stage3_dec, s2_dec)
    assert any(k.startswith("context_adapter.") for k in dec_load_report["matched"])
    assert any(k.startswith("history_pose_proj.") for k in dec_load_report["matched"])
    assert any(k.startswith("state_pred_head.") for k in dec_load_report["skipped_head_or_unexpected"])
    assert dec_load_report["skipped_shape"] == []

    # Verify Stage-3 forward & sampling work cleanly after loading Stage-2 weights
    s2_dec_sd = load_file(str(s2_dec))
    assert stage3_dec.history_pose_proj is not None
    assert torch.allclose(
        stage3_dec.history_pose_proj[-1].weight,
        s2_dec_sd["history_pose_proj.2.weight"],
    )
    loss_s3 = stage3_dec.flow_matching_loss(
        state=torch.randn(2, ACTION_DIM),
        action=torch.randn(2, ACTION_HORIZON, ACTION_DIM),
        context=torch.randn(2, 8, 16),
        history_poses=torch.randn(2, 5, ACTION_DIM),
    )
    assert torch.isfinite(loss_s3)

    # Verify CLI parsing in train_smolexpert.py for all new Stage-3 flags
    args = train_smol_mod.parse_args(
        [
            "--output-dir",
            str(tmp_path / "stage3"),
            "--history-offsets",
            "-150,-75,-30,-10,0",
            "--history-dropout-prob",
            "0.25",
            "--use-history-poses",
            "--init-backbone-lora",
            str(s2_lora),
            "--init-decoder-weights",
            str(s2_dec),
        ]
    )
    assert args.history_offsets == "-150,-75,-30,-10,0"
    assert args.history_size == 5
    assert args.history_dropout_prob == pytest.approx(0.25)
    assert args.use_history_poses is True
    assert args.init_backbone_lora == s2_lora
    assert args.init_decoder_weights == s2_dec
    assert args.backbone_lora_rank == 4
    assert args.backbone_lora_alpha == pytest.approx(8.0)
