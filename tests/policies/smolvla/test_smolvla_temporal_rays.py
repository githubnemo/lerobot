#!/usr/bin/env python
"""Fast CPU unit tests for SO-101 3D FK Plücker rays, logarithmic history offsets,
pose-tagged history conditioning, zero-init Temporal AttnRes, history dropout, and eval parity.
"""

from __future__ import annotations

import importlib.util
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from lerobot.envs.so101_base import lerobot_to_mujoco_qpos
from lerobot.policies.common.camera_rays import (
    compute_plucker_ray_grid,
    compute_so101_wrist_cam_pose,
)
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
from tests.policies.smolvla.test_smolvla_upgrades import (
    _build_tiny_vla,
    _make_cfg,
    _make_dummy_inputs,
)

# ---------------------------------------------------------------------------
# Helpers to load script modules directly by path
# ---------------------------------------------------------------------------


def _load_script_module(module_name: str, rel_path: str):
    script_path = Path(__file__).resolve().parents[3] / rel_path
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_fast_prefill_denoise_hist(
    vla: VLAFlowMatching,
    images: list[torch.Tensor],
    img_masks: list[torch.Tensor],
    lang_tokens: torch.Tensor,
    lang_masks: torch.Tensor,
    state: torch.Tensor,
    noise: torch.Tensor,
    time: torch.Tensor,
    history_states: torch.Tensor | None = None,
    history_rel_times: torch.Tensor | None = None,
) -> torch.Tensor:
    prefix_embs, _, _ = vla.embed_prefix(
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state=state,
        history_states=history_states,
        history_rel_times=history_rel_times,
    )
    b, p_total, _ = prefix_embs.shape
    s_len = vla.config.chunk_size
    p_static = p_total - vla._get_states_seq_len(state)
    pos_v = torch.arange(p_total, dtype=torch.long).unsqueeze(0).expand(b, -1)
    self_pos = torch.arange(p_total, p_total + s_len, dtype=torch.long).unsqueeze(0).expand(b, -1)
    cross_pos = torch.arange(0, s_len, dtype=torch.long).unsqueeze(0).expand(b, -1)
    kv = vla.vlm_with_expert.fast_prefill_prefix(prefix_embs, pos_v, static_prefix_len=p_static)
    se = vla._embed_suffix_only(noise, time)
    adarms_cond = vla._compute_adarms_cond(time, state, device=se.device)
    so = vla.vlm_with_expert.fast_denoise_step(se, kv, self_pos, cross_pos, adarms_cond=adarms_cond)
    return vla.action_out_proj(so[:, -s_len:].float())


# ---------------------------------------------------------------------------
# 1. Analytical SO-101 FK vs MuJoCo Parity + Plücker Ray Geometry
# ---------------------------------------------------------------------------


def test_so101_analytical_fk_matches_mujoco_20_random_poses():
    """Verify `compute_so101_wrist_cam_pose` matches MuJoCo `< 1e-3 m` pos & `< 1e-3` rot across 20 poses."""
    mujoco = pytest.importorskip("mujoco")
    scene_xml = (
        Path(__file__).resolve().parents[3]
        / "src"
        / "lerobot"
        / "envs"
        / "so101_assets"
        / "so101_stack_cubes_scene.xml"
    )
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    assert cam_id >= 0

    rng = np.random.default_rng(2026)
    qs_deg = np.stack(
        [
            rng.uniform(-95.0, 95.0, size=20),
            rng.uniform(-90.0, 90.0, size=20),
            rng.uniform(-85.0, 85.0, size=20),
            rng.uniform(-85.0, 85.0, size=20),
            rng.uniform(-145.0, 145.0, size=20),
            rng.uniform(0.0, 100.0, size=20),
        ],
        axis=-1,
    ).astype(np.float32)

    cam_pos, cam_rot = compute_so101_wrist_cam_pose(torch.from_numpy(qs_deg))
    assert cam_pos.shape == (20, 3)
    assert cam_rot.shape == (20, 3, 3)

    max_pos_err = 0.0
    max_rot_err = 0.0
    for i in range(20):
        data.qpos[:6] = lerobot_to_mujoco_qpos(qs_deg[i], model.jnt_range)
        mujoco.mj_forward(model, data)
        mj_pos = data.cam_xpos[cam_id]
        mj_rot = data.cam_xmat[cam_id].reshape(3, 3)
        max_pos_err = max(max_pos_err, float(np.linalg.norm(cam_pos[i].numpy() - mj_pos)))
        max_rot_err = max(max_rot_err, float(np.max(np.abs(cam_rot[i].numpy() - mj_rot))))

    assert max_pos_err < 1e-3, f"FK position error {max_pos_err:.3e} m >= 1e-3 m"
    assert max_rot_err < 1e-3, f"FK rotation error {max_rot_err:.3e} >= 1e-3"


def test_plucker_ray_grid_geometry_and_shapes():
    """Verify Plücker ray shapes `[B, T, 64, 6]`, unit directions, Klein quadric `d·m=0`, and top-pad masking."""
    g = torch.Generator().manual_seed(7)
    q_bt = torch.randn(3, 5, 6, generator=g) * 30.0
    rays = compute_plucker_ray_grid(q_bt, grid_h=8, grid_w=8)
    assert rays.shape == (3, 5, 64, 6)
    assert torch.isfinite(rays).all()

    # Rows 0..1 (first 16 tokens) are top padding for 640x480 -> 512x512 top-left resize_with_pad
    assert rays[:, :, :16, :].abs().max().item() == 0.0

    # Active RGB rows 2..7 (48 tokens) have unit directions and satisfy Plücker Klein quadric d · m = 0
    d_active = rays[:, :, 16:, :3]
    m_active = rays[:, :, 16:, 3:]
    assert (d_active.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
    assert (d_active * m_active).sum(dim=-1).abs().max().item() < 1e-5

    # Gripper angle (index 5) does not change wrist_cam rays
    q_bt_alt = q_bt.clone()
    q_bt_alt[..., 5] += 55.0
    rays_alt = compute_plucker_ray_grid(q_bt_alt, grid_h=8, grid_w=8)
    assert torch.allclose(rays, rays_alt, atol=1e-6)

    # Unpadded mode gives valid unit rays for all 64 tokens
    rays_unpadded = compute_plucker_ray_grid(q_bt, grid_h=8, grid_w=8, top_left_pad=False)
    assert (rays_unpadded[..., :3].norm(dim=-1) - 1.0).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 2. Config Validation + Logarithmic `build_history_indices` Clamping
# ---------------------------------------------------------------------------


def test_config_history_offsets_validation_and_defaults():
    cfg_default = _make_cfg()
    assert cfg_default.history_offsets is None
    assert cfg_default.use_history_pose_cond is False
    assert cfg_default.use_plucker_rays is False
    assert cfg_default.use_temporal_attn_res is False
    assert cfg_default.history_size == 1

    cfg_log = _make_cfg(history_offsets=[-150, -75, -30, -10, 0])
    assert cfg_log.history_offsets == [-150, -75, -30, -10, 0]
    assert cfg_log.history_size == 5

    with pytest.raises(ValueError, match="non-positive"):
        _make_cfg(history_offsets=[-10, 5])
    with pytest.raises(ValueError, match="sorted ascending"):
        _make_cfg(history_offsets=[-10, -30, 0])
    with pytest.raises(ValueError, match="end with 0"):
        _make_cfg(history_offsets=[-30, -10])


def test_build_history_indices_logarithmic_offsets_and_cli():
    trainer = _load_script_module("train_smolvla_fast", "scripts/video_vam/train_smolvla_fast.py")
    offsets = [-150, -75, -30, -10, 0]

    # Two episodes: ep0 = [0..199] (start=0), ep1 = [200..399] (start=200)
    ep_start_idx = torch.cat([torch.zeros(200, dtype=torch.long), torch.full((200,), 200, dtype=torch.long)])
    query = torch.tensor([0, 20, 100, 180, 200, 215, 360], dtype=torch.long)

    hist = trainer.build_history_indices(query, ep_start_idx, history_offsets=offsets)
    assert len(hist) == 5
    assert torch.equal(hist[0], torch.tensor([0, 0, 0, 30, 200, 200, 210]))  # -150
    assert torch.equal(hist[1], torch.tensor([0, 0, 25, 105, 200, 200, 285]))  # -75
    assert torch.equal(hist[2], torch.tensor([0, 0, 70, 150, 200, 200, 330]))  # -30
    assert torch.equal(hist[3], torch.tensor([0, 10, 90, 170, 200, 205, 350]))  # -10
    assert torch.equal(hist[4], query)  # 0
    # Never leaks across episode boundary from ep1 back into ep0
    for h_idx in hist:
        assert (h_idx[4:] >= 200).all()

    # CLI flags parse cleanly
    args = trainer.parse_args(
        [
            "--output-dir",
            "/tmp/test_smolvla_temporal",
            "--history-offsets",
            "-150,-75,-30,-10,0",
            "--use-history-pose-cond",
            "--use-plucker-rays",
            "--use-temporal-attn-res",
            "--history-dropout-prob",
            "0.35",
        ]
    )
    assert trainer.parse_history_offsets(args.history_offsets) == [-150, -75, -30, -10, 0]
    assert args.use_history_pose_cond is True
    assert args.use_plucker_rays is True
    assert args.use_temporal_attn_res is True
    assert abs(args.history_dropout_prob - 0.35) < 1e-6


# ---------------------------------------------------------------------------
# 3. Zero-Init Step-0 Identity & Gradient Flow Tests
# ---------------------------------------------------------------------------


def test_step0_exact_identity_matches_h1_across_all_paths(monkeypatch: pytest.MonkeyPatch):
    """With zero-init Pose Cond + Plücker Rays + Temporal AttnRes on 5-frame logarithmic history,
    step-0 outputs match `h=1` base model bit-identically across all 4 forward/inference paths."""
    base_cfg = _make_cfg()
    base = _build_tiny_vla(base_cfg, seed=101).eval()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}

    up_cfg = _make_cfg(
        history_offsets=[-150, -75, -30, -10, 0],
        use_history_pose_cond=True,
        use_plucker_rays=True,
        use_temporal_attn_res=True,
    )
    up = _build_tiny_vla(up_cfg, seed=101, base_state_dict=base_sd).eval()

    g = torch.Generator().manual_seed(102)
    bsize = 2
    n_tok = 64
    base_inp = _make_dummy_inputs(batch_size=bsize, n_img_tok=n_tok, seed=103)
    # 4 arbitrary distinct historical frames + current frame identical to base_inp["images"][0]
    hist_imgs = [torch.randn(bsize, n_tok, 32, generator=g) for _ in range(4)] + [base_inp["images"][0]]
    hist_masks = [torch.ones(bsize, dtype=torch.bool) for _ in range(5)]
    hist_states = torch.randn(bsize, 5, 6, generator=g) * 35.0
    rel_times = torch.tensor([-5.0, -2.5, -1.0, -10.0 / 30.0, 0.0], dtype=torch.float32)

    with torch.no_grad():
        # A. Split-prefix training forward
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_base_split = base.forward(
            base_inp["images"],
            base_inp["img_masks"],
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["actions"],
            noise=base_inp["noise"],
            time=base_inp["time"],
        )
        loss_up_split = up.forward(
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["actions"],
            noise=base_inp["noise"],
            time=base_inp["time"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        assert (loss_up_split - loss_base_split).abs().max().item() < 1e-5

        # B. Generic non-split forward
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "0")
        loss_up_gen = up.forward(
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["actions"],
            noise=base_inp["noise"],
            time=base_inp["time"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        assert (loss_up_gen - loss_base_split).abs().max().item() < 1e-5

        # C. sample_actions (cached denoise_step)
        act_base = base.sample_actions(
            base_inp["images"],
            base_inp["img_masks"],
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            noise=base_inp["noise"],
        )
        act_up = up.sample_actions(
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            noise=base_inp["noise"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        assert (act_up - act_base).abs().max().item() < 1e-5

        # D. fast_prefill_prefix + fast_denoise_step
        vt_base = _run_fast_prefill_denoise_hist(
            base,
            base_inp["images"],
            base_inp["img_masks"],
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["noise"],
            base_inp["time"],
        )
        vt_up = _run_fast_prefill_denoise_hist(
            up,
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["noise"],
            base_inp["time"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        assert (vt_up - vt_base).abs().max().item() < 1e-5


def test_gradient_flow_pose_plucker_and_temporal_attn_res(monkeypatch: pytest.MonkeyPatch):
    """Verify exact non-zero finite gradients reach `temporal_gate_gamma`, `history_pose_mlp`,
    `plucker_ray_mlp`, and temporal Q/K/V projections under split-prefix training."""
    monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
    cfg = _make_cfg(
        history_offsets=[-150, -75, -30, -10, 0],
        use_history_pose_cond=True,
        use_plucker_rays=True,
        use_temporal_attn_res=True,
    )
    vla = _build_tiny_vla(cfg, seed=201)
    vla.train()

    g = torch.Generator().manual_seed(202)
    bsize, n_tok = 2, 64
    base_inp = _make_dummy_inputs(batch_size=bsize, n_img_tok=n_tok, seed=203)
    hist_imgs = [torch.randn(bsize, n_tok, 32, generator=g) for _ in range(5)]
    hist_masks = [torch.ones(bsize, dtype=torch.bool) for _ in range(5)]
    hist_states = torch.randn(bsize, 5, 6, generator=g) * 35.0
    rel_times = torch.tensor([-5.0, -2.5, -1.0, -10.0 / 30.0, 0.0], dtype=torch.float32)

    opt = torch.optim.AdamW([p for p in vla.parameters() if p.requires_grad], lr=2e-2)

    # Step 0: temporal_gate_gamma, history_pose_mlp[2], and plucker_ray_mlp[2] must ALL have non-zero grad immediately!
    opt.zero_grad()
    loss0 = vla.forward(
        hist_imgs,
        hist_masks,
        base_inp["lang_tokens"],
        base_inp["lang_masks"],
        base_inp["state"],
        base_inp["actions"],
        noise=base_inp["noise"],
        time=base_inp["time"],
        history_states=hist_states,
        history_rel_times=rel_times,
    ).mean()
    assert torch.isfinite(loss0)
    loss0.backward()

    assert vla.temporal_gate_gamma is not None and vla.temporal_gate_gamma.grad is not None
    assert torch.isfinite(vla.temporal_gate_gamma.grad).all()
    assert (vla.temporal_gate_gamma.grad.abs() > 0).all(), "All 4 historical frame gates must get step-0 grad"

    assert vla.history_pose_mlp is not None and vla.history_pose_mlp[2].weight.grad is not None
    assert vla.history_pose_mlp[2].weight.grad.abs().sum().item() > 0.0

    assert vla.plucker_ray_mlp is not None and vla.plucker_ray_mlp[2].weight.grad is not None
    assert vla.plucker_ray_mlp[2].weight.grad.abs().sum().item() > 0.0

    opt.step()

    # Step 1: input layers of pose MLP, Plücker MLP, and temporal Q/K/V projections must ALL get non-zero grad!
    opt.zero_grad()
    loss1 = vla.forward(
        hist_imgs,
        hist_masks,
        base_inp["lang_tokens"],
        base_inp["lang_masks"],
        base_inp["state"],
        base_inp["actions"],
        noise=base_inp["noise"],
        time=base_inp["time"],
        history_states=hist_states,
        history_rel_times=rel_times,
    ).mean()
    assert torch.isfinite(loss1)
    loss1.backward()

    assert vla.history_pose_mlp[0].weight.grad is not None
    assert vla.history_pose_mlp[0].weight.grad.abs().sum().item() > 0.0
    assert vla.plucker_ray_mlp[0].weight.grad is not None
    assert vla.plucker_ray_mlp[0].weight.grad.abs().sum().item() > 0.0
    for proj_name in ("temporal_q_proj", "temporal_k_proj", "temporal_v_down", "temporal_v_up"):
        proj = getattr(vla, proj_name)
        assert proj is not None and proj.weight.grad is not None
        assert proj.weight.grad.abs().sum().item() > 0.0, f"Zero grad on {proj_name}"

    # Verify non-zero weights still maintain exact parity across split, generic, cached, and fast_prefill paths
    vla.eval()
    with torch.no_grad():
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "1")
        loss_split = vla.forward(
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["actions"],
            noise=base_inp["noise"],
            time=base_inp["time"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        monkeypatch.setenv("LEROBOT_FAST_SPLIT_PREFIX", "0")
        loss_gen = vla.forward(
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["actions"],
            noise=base_inp["noise"],
            time=base_inp["time"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        assert (loss_split - loss_gen).abs().max().item() < 1e-5

        vt_fast = _run_fast_prefill_denoise_hist(
            vla,
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            base_inp["state"],
            base_inp["noise"],
            base_inp["time"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        prefix_embs, prefix_pad, prefix_att = vla.embed_prefix(
            hist_imgs,
            hist_masks,
            base_inp["lang_tokens"],
            base_inp["lang_masks"],
            state=base_inp["state"],
            history_states=hist_states,
            history_rel_times=rel_times,
        )
        _, kv = vla.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(prefix_pad, prefix_att),
            position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        kv_t = tuple((layer.keys, layer.values) for layer in kv.layers)
        vt_cached = vla.denoise_step(
            prefix_pad, kv_t, base_inp["noise"], base_inp["time"], state=base_inp["state"]
        )
        assert (vt_fast - vt_cached).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. Constant Calibration Offset Across History & History Dropout Tests
# ---------------------------------------------------------------------------


def test_constant_cal_offset_across_history_and_history_dropout():
    trainer = _load_script_module("train_smolvla_fast", "scripts/video_vam/train_smolvla_fast.py")

    # 300 frames of distinct states
    raw_states = torch.arange(300 * 6, dtype=torch.float32).reshape(300, 6) * 0.1
    ep_start_idx = torch.zeros(300, dtype=torch.long)
    idx = torch.tensor([160, 200, 250, 290], dtype=torch.long)
    offsets = [-150, -75, -30, -10, 0]
    hist_idxs = trainer.build_history_indices(idx, ep_start_idx, history_offsets=offsets)

    noise_deg = torch.tensor(
        [
            [1.0, -2.0, 3.0, -4.0, 5.0],
            [-1.5, 2.5, -3.5, 4.5, -0.5],
            [0.2, 0.4, 0.6, 0.8, 1.0],
            [-4.0, -3.0, -2.0, -1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    hist_clean = trainer.build_history_states_with_cal_offset(raw_states, hist_idxs, noise_deg=None)
    hist_aug = trainer.build_history_states_with_cal_offset(raw_states, hist_idxs, noise_deg=noise_deg)
    assert hist_aug.shape == (4, 5, 6)

    # Every frame k in 0..4 of sample b gets the EXACT SAME noise_deg[b] on arm joints 0..4, and 0 on gripper dim 5
    diff = hist_aug - hist_clean
    for k in range(5):
        assert torch.allclose(diff[:, k, :5], noise_deg, atol=1e-5)
        assert torch.allclose(diff[:, k, 5], torch.zeros(4), atol=1e-6)

    # History dropout: p=0.0 -> untouched; p=1.0 -> all historical frames & states equal current frame T-1
    embs = [torch.full((4, 8, 16), float(k)) for k in range(5)]
    e0, s0 = trainer.apply_history_dropout(embs, hist_aug, drop_prob=0.0)
    for k in range(5):
        assert torch.equal(e0[k], embs[k])
    assert s0 is not None and torch.equal(s0, hist_aug)

    e1, s1 = trainer.apply_history_dropout(embs, hist_aug, drop_prob=1.0)
    assert s1 is not None
    for k in range(5):
        assert torch.equal(e1[k], embs[-1])
        assert torch.equal(s1[:, k, :], hist_aug[:, -1, :])

    # Partial dropout: dropped items have all frames == T-1; non-dropped items keep original history
    gen = torch.Generator().manual_seed(99)
    ep, sp = trainer.apply_history_dropout(embs, hist_aug, drop_prob=0.5, generator=gen)
    assert sp is not None
    dropped_flags = [torch.equal(ep[0][b], embs[-1][b]) for b in range(4)]
    assert any(dropped_flags) and not all(dropped_flags)
    for b, is_drop in enumerate(dropped_flags):
        for k in range(4):
            if is_drop:
                assert torch.equal(ep[k][b], embs[-1][b])
                assert torch.equal(sp[b, k], hist_aug[b, -1])
            else:
                assert torch.equal(ep[k][b], embs[k][b])
                assert torch.equal(sp[b, k], hist_aug[b, k])


# ---------------------------------------------------------------------------
# 5. End-to-End `evaluate_heldout` + `UniversalPolicyWrapper` Ring Parity
# ---------------------------------------------------------------------------


def test_evaluate_heldout_and_eval_wrapper_history_offsets_parity():
    trainer = _load_script_module("train_smolvla_fast", "scripts/video_vam/train_smolvla_fast.py")
    eval_mod = _load_script_module("eval_sim_stack_cubes", "scripts/video_vam/eval_sim_stack_cubes.py")

    offsets = [-150, -75, -30, -10, 0]
    cfg = _make_cfg(
        chunk_size=30,
        n_action_steps=30,
        history_offsets=offsets,
        use_history_pose_cond=True,
        use_plucker_rays=True,
        use_temporal_attn_res=True,
    )
    vla = _build_tiny_vla(cfg, seed=301)
    policy = object.__new__(SmolVLAPolicy)
    nn.Module.__init__(policy)
    policy.config = cfg
    policy.model = vla
    policy.reset()

    # 1) Fast trainer evaluate_heldout with physical history states
    n_val = 4
    g = torch.Generator().manual_seed(302)
    val_embs = [torch.randn(n_val, 64, 32, generator=g) for _ in range(5)]
    val_states_pad = torch.randn(n_val, cfg.max_state_dim, generator=g)
    val_hist_states = torch.randn(n_val, 5, 6, generator=g) * 30.0
    val_actions_phys = torch.cumsum(torch.randn(n_val, 30, 6, generator=g) * 2.0, dim=1)
    val_is_pad = torch.zeros(n_val, 30, dtype=torch.bool)
    lt1 = torch.randint(0, 64, (1, 5), generator=g)
    lm1 = torch.ones(1, 5, dtype=torch.bool)
    rel_times = torch.tensor([o / 30.0 for o in offsets], dtype=torch.float32)

    vm = trainer.evaluate_heldout(
        policy,
        val_embs,
        val_states_pad,
        val_actions_phys,
        val_is_pad,
        lt1,
        lm1,
        torch.zeros(6),
        torch.ones(6),
        eval_bs=2,
        val_history_states_phys=val_hist_states,
        history_rel_times=rel_times,
    )
    assert vm["val_samples"] == n_val
    assert vm["val_first5"] >= 0.0

    # 2) UniversalPolicyWrapper ring buffer indexing for non-uniform offsets [-150, -75, -30, -10, 0]
    wrapper = object.__new__(eval_mod.UniversalPolicyWrapper)
    wrapper.policy_type = "smolvla"
    wrapper.policy = policy
    wrapper.history_offsets = list(offsets)
    wrapper.history_size = len(offsets)
    wrapper.history_stride = 1
    ring_len = max(abs(o) for o in offsets) + 1
    assert ring_len == 151
    wrapper._frame_ring = deque(maxlen=ring_len)
    wrapper._state_ring = deque(maxlen=ring_len)
    wrapper._observed_this_step = False
    wrapper._observed_state_this_step = False
    wrapper._vis_cache_ref = None
    wrapper._vis_cache_ver = -1
    wrapper._vis_cache_task = ""
    wrapper._vis_cache_payload = None

    # Push 200 distinct frames & states into ring buffers (step 0..199)
    for t in range(200):
        frame = np.full((4, 4, 3), t % 256, dtype=np.uint8)
        st = np.full((48,), float(t), dtype=np.float32)
        wrapper.observe(frame, st)

    # At step 199 (ring holds steps 49..199): offsets [-150, -75, -30, -10, 0] -> steps [49, 124, 169, 189, 199]
    frames_out = wrapper._get_ring_frames_np(np.full((4, 4, 3), 199, dtype=np.uint8))
    states_out = wrapper._get_ring_states_np(np.full((48,), 199.0, dtype=np.float32))
    expected_steps = [49, 124, 169, 189, 199]
    assert frames_out.shape == (5, 4, 4, 3)
    assert states_out.shape == (5, 6)
    assert [int(frames_out[k, 0, 0, 0]) for k in range(5)] == expected_steps
    assert [int(states_out[k, 0]) for k in range(5)] == expected_steps

    # Reset and verify episode-start clamping at step 20 -> [0, 0, 0, 10, 20]
    wrapper.reset()
    for t in range(21):
        wrapper.observe(np.full((4, 4, 3), t, dtype=np.uint8), np.full((6,), float(t), dtype=np.float32))
    frames_early = wrapper._get_ring_frames_np(np.full((4, 4, 3), 20, dtype=np.uint8))
    states_early = wrapper._get_ring_states_np(np.full((6,), 20.0, dtype=np.float32))
    assert [int(frames_early[k, 0, 0, 0]) for k in range(5)] == [0, 0, 0, 10, 20]
    assert [int(states_early[k, 0]) for k in range(5)] == [0, 0, 0, 10, 20]
