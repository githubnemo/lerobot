"""Unit tests for EVO-1 and Cosmos 3 Edge training/inference upgrades.

Covers:
  a) `compute_val_dir_cos` (+1.0 identical, -1.0 reversed, static & padded masking, batch invariance).
  b) `SmolExpertActionDecoder` Cross-Layer Visual AttnRes (exact step-0 identity < 1e-5 vs
     single-layer primary tap, plus nonzero gradients on `visual_attnres_alpha` & `visual_attnres_logits`).
  c) EVO-1 inline VLM LoRA attach + forward + merge/unmerge exact weight preservation (< 1e-5),
     standard merged checkpoint export, and `--delta-actions` round-trip + config serialization.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.evo1.configuration_evo1 import Evo1Config
from lerobot.policies.vam.smol_expert import ACTION_DIM, ACTION_HORIZON, SmolVLANormalizer
from lerobot.utils.constants import ACTION, OBS_STATE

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


train_evo1_mod = _load_script_module("scripts/video_vam/train_evo1_fast.py", "test_mod_train_evo1_fast")
train_smol_mod = _load_script_module("scripts/video_vam/train_smolexpert.py", "test_mod_train_smolexpert")
eval_sim_mod = _load_script_module(
    "scripts/video_vam/eval_sim_stack_cubes.py", "test_mod_eval_sim_stack_cubes"
)


# ---------------------------------------------------------------------------
# (a) val_dir_cos helper tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [train_evo1_mod.compute_val_dir_cos, train_smol_mod.compute_val_dir_cos])
def test_val_dir_cos_identical_and_reversed(fn) -> None:
    torch.manual_seed(0)
    # 4 moving anchors, horizon 30, 6-D action (5 arm + 1 gripper)
    t_steps = torch.arange(30, dtype=torch.float32).view(1, 30, 1)
    vel = torch.tensor(
        [
            [2.0, -1.5, 1.0, 0.5, -0.8, 3.0],
            [-1.2, 2.5, -0.7, 1.1, 0.4, -2.0],
            [0.8, 0.9, -2.2, -1.0, 1.3, 0.0],
            [1.5, 1.5, 1.5, 1.5, 1.5, 5.0],
        ],
        dtype=torch.float32,
    ).unsqueeze(1)
    gt = vel * t_steps
    is_pad = torch.zeros((4, 30), dtype=torch.bool)

    # Identical prediction -> +1.0
    assert fn(gt, gt, is_pad) == pytest.approx(1.0, abs=1e-6)

    # Reversed arm velocity (with arbitrary constant offset & different gripper) -> -1.0
    pred_rev = -gt + 17.5
    pred_rev[:, :, 5] = 99.0  # gripper must not affect 5-D arm direction cosine
    assert fn(pred_rev, gt, is_pad) == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.parametrize("fn", [train_evo1_mod.compute_val_dir_cos, train_smol_mod.compute_val_dir_cos])
def test_val_dir_cos_masks_static_and_padded(fn) -> None:
    # Anchor 0: moving, exact match (+1.0)
    # Anchor 1: static (||gt_vel||_2 < 0.5 deg), huge wrong prediction -> must be excluded
    # Anchor 2: moving, exact match on valid steps 0..5, opposite garbage on padded steps 6..29 -> must still be +1.0
    # Anchor 3: completely padded on steps 1..29 -> must be excluded
    gt = torch.zeros((4, 30, 6), dtype=torch.float32)
    pred = torch.zeros((4, 30, 6), dtype=torch.float32)
    is_pad = torch.zeros((4, 30), dtype=torch.bool)

    steps = torch.arange(30, dtype=torch.float32)
    # Anchor 0: strong motion
    gt[0, :, 0] = 2.0 * steps
    pred[0, :, 0] = 2.0 * steps

    # Anchor 1: static (total 10-step velocity norm ~0.03 < 0.5), opposite prediction
    gt[1, :, 0] = 0.01 * steps
    pred[1, :, 0] = -10.0 * steps

    # Anchor 2: moving on steps 0..5, padded from step 6 onward with adversarial opposite prediction
    gt[2, :, 1] = 1.5 * steps
    pred[2, :, 1] = 1.5 * steps
    is_pad[2, 6:] = True
    pred[2, 6:, :5] = -500.0
    gt[2, 6:, :5] = 500.0

    # Anchor 3: all steps 1..29 padded
    gt[3, :, 2] = 3.0 * steps
    pred[3, :, 2] = -3.0 * steps
    is_pad[3, 1:] = True

    score = fn(pred, gt, is_pad)
    assert score == pytest.approx(1.0, abs=1e-6)

    # All-static batch returns 0.0 cleanly (no NaN)
    assert fn(pred[1:2], gt[1:2], is_pad[1:2]) == 0.0


def test_smolexpert_evaluate_validation_dir_cos_batch_invariance() -> None:
    torch.manual_seed(7)
    decoder = train_smol_mod.build_synthetic_tiny_decoder(input_channels=16)

    class _FakeValDataset:
        dataset_id = "test_ds"

        def __init__(self, n: int = 6) -> None:
            g = torch.Generator().manual_seed(123)
            self.items = []
            for i in range(n):
                t_grid = torch.arange(ACTION_HORIZON, dtype=torch.float32).unsqueeze(-1)
                vel = torch.randn((1, ACTION_DIM), generator=g) * 2.0
                act = t_grid * vel
                pad = torch.zeros(ACTION_HORIZON, dtype=torch.bool)
                if i == n - 1:
                    pad[8:] = True
                self.items.append(
                    train_smol_mod.UnifiedCacheItem(
                        sample_id=f"ep0_f{i}",
                        episode_index=0,
                        frame_index=i,
                        context=torch.randn((8, 16), generator=g),
                        state=torch.randn((ACTION_DIM,), generator=g),
                        action=act,
                        action_is_pad=pad,
                    )
                )

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            return self.items[idx]

    ds = _FakeValDataset(n=6)
    r_bs1 = train_smol_mod.evaluate_validation(
        decoder, ds, device=torch.device("cpu"), batch_size=1, num_steps=2
    )
    r_bs4 = train_smol_mod.evaluate_validation(
        decoder, ds, device=torch.device("cpu"), batch_size=4, num_steps=2
    )
    assert "val_dir_cos" in r_bs1
    assert -1.0 <= r_bs1["val_dir_cos"] <= 1.0
    assert r_bs1["val_dir_cos"] == pytest.approx(r_bs4["val_dir_cos"], abs=1e-5)


# ---------------------------------------------------------------------------
# (b) SmolExpertActionDecoder Cross-Layer Visual AttnRes tests
# ---------------------------------------------------------------------------


def test_smolexpert_visual_attnres_step0_identity_and_gradients(tmp_path: Path) -> None:
    torch.manual_seed(42)
    norm = SmolVLANormalizer(
        state_mean=torch.zeros(ACTION_DIM),
        state_std=torch.ones(ACTION_DIM),
        action_mean=torch.zeros(ACTION_DIM),
        action_std=torch.ones(ACTION_DIM),
    )
    dec_single = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16, normalizer=norm, num_visual_layers=1, use_visual_attn_res=False
    )
    dec_attnres = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16, normalizer=norm, num_visual_layers=3, use_visual_attn_res=True
    )
    # Copy all base weights from dec_single -> dec_attnres (keeping zero-init AttnRes params)
    missing, unexpected = dec_attnres.load_state_dict(dec_single.state_dict(), strict=False)
    assert set(missing) == {"visual_attnres_alpha", "visual_attnres_logits"}
    assert unexpected == []
    assert dec_attnres.visual_attnres_alpha is not None
    assert dec_attnres.visual_attnres_logits is not None
    assert torch.all(dec_attnres.visual_attnres_alpha == 0.0)

    bs, seq_vis, channels = 3, 12, 16
    state = torch.randn(bs, ACTION_DIM)
    action = torch.randn(bs, ACTION_HORIZON, ACTION_DIM)
    ctx_multi = torch.randn(bs, 3, seq_vis, channels)
    ctx_primary = ctx_multi[:, -1]  # Layer 20 primary tap
    t_val = torch.full((bs,), 0.4)
    eps = torch.randn(bs, ACTION_HORIZON, dec_single.max_action_dim)

    # 1. Exact step-0 identity on flow_matching_loss (k=1 and k=2) & sample_actions
    loss_single = dec_single.flow_matching_loss(state, action, ctx_primary, t=t_val, epsilon=eps)
    loss_attnres = dec_attnres.flow_matching_loss(state, action, ctx_multi, t=t_val, epsilon=eps)
    assert abs(float(loss_single.item()) - float(loss_attnres.item())) < 1e-5

    t_k2 = torch.full((bs, 2), 0.35)
    eps_k2 = torch.randn(bs * 2, ACTION_HORIZON, dec_single.max_action_dim)
    loss_s_k2 = dec_single.flow_matching_loss(
        state, action, ctx_primary, t=t_k2, epsilon=eps_k2, num_flow_timesteps=2
    )
    loss_a_k2 = dec_attnres.flow_matching_loss(
        state, action, ctx_multi, t=t_k2, epsilon=eps_k2, num_flow_timesteps=2
    )
    assert abs(float(loss_s_k2.item()) - float(loss_a_k2.item())) < 1e-5

    dec_single.eval()
    dec_attnres.eval()
    pred_single = dec_single.sample_actions(state, ctx_primary, seed=7, use_cuda_graph=False)
    pred_attnres = dec_attnres.sample_actions(state, ctx_multi, seed=7, use_cuda_graph=False)
    assert (pred_single - pred_attnres).abs().max().item() < 1e-5

    # 2. Gradient flow: step 0 produces nonzero grad on alpha; after 1 step, BOTH alpha & logits get nonzero grad
    dec_attnres.train()
    opt = torch.optim.SGD([dec_attnres.visual_attnres_alpha, dec_attnres.visual_attnres_logits], lr=0.5)
    opt.zero_grad()
    loss0 = dec_attnres.flow_matching_loss(state, action, ctx_multi, t=t_val, epsilon=eps)
    loss0.backward()
    assert dec_attnres.visual_attnres_alpha.grad is not None
    assert dec_attnres.visual_attnres_alpha.grad.abs().sum().item() > 0.0
    opt.step()

    # After 1 step alpha != 0, so logits now receive nonzero gradient too!
    assert dec_attnres.visual_attnres_alpha.abs().sum().item() > 0.0
    opt.zero_grad()
    loss1 = dec_attnres.flow_matching_loss(state, action, ctx_multi, t=t_val, epsilon=eps)
    loss1.backward()
    assert dec_attnres.visual_attnres_alpha.grad is not None
    assert dec_attnres.visual_attnres_logits.grad is not None
    assert dec_attnres.visual_attnres_alpha.grad.abs().sum().item() > 0.0
    assert dec_attnres.visual_attnres_logits.grad.abs().sum().item() > 0.0

    # 3. Checkpoint save/load round-trip preserves AttnRes weights
    ckpt_file = tmp_path / "best.safetensors"
    save_file(dec_attnres.state_dict(), str(ckpt_file))
    dec_reloaded = train_smol_mod.build_synthetic_tiny_decoder(
        input_channels=16, normalizer=norm, num_visual_layers=3, use_visual_attn_res=True
    )
    dec_reloaded.load_training_checkpoint(ckpt_file)
    assert dec_reloaded.visual_attnres_alpha is not None
    assert torch.allclose(dec_reloaded.visual_attnres_alpha, dec_attnres.visual_attnres_alpha)


# ---------------------------------------------------------------------------
# (c) EVO-1 inline VLM LoRA + merge/unmerge + delta-actions round-trip tests
# ---------------------------------------------------------------------------


class _TinyVLM(nn.Module):
    """Minimal VLM-like block with InternVL3/Qwen2 target linear names."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d * 2, bias=False)
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)
        self.unrelated = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))
        mlp = self.down_proj(torch.nn.functional.silu(self.gate_proj(h)) * self.up_proj(h))
        return self.unrelated(h + mlp)


def test_evo1_vlm_lora_attach_forward_merge_unmerge_and_export(tmp_path: Path) -> None:
    torch.manual_seed(11)
    vlm = _TinyVLM(d=16).to(dtype=torch.bfloat16)
    x = torch.randn(4, 5, 16, dtype=torch.bfloat16)

    with torch.no_grad():
        y_base = vlm(x).clone()
    orig_q_weight = vlm.q_proj.weight.detach().clone()

    n_attached = train_evo1_mod.attach_evo1_vlm_lora(vlm, rank=4, alpha=16.0)
    assert n_attached == 7  # q/k/v/o/gate/up/down, excluding `unrelated`
    assert isinstance(vlm.q_proj, train_evo1_mod.Evo1LoRALinear)
    assert isinstance(vlm.unrelated, nn.Linear) and not isinstance(
        vlm.unrelated, train_evo1_mod.Evo1LoRALinear
    )

    # Base weights must be frozen; only lora_A / lora_B are trainable in FP32
    for name, p in vlm.named_parameters():
        if name.endswith(("lora_A", "lora_B")):
            assert p.requires_grad
            assert p.dtype == torch.float32
        else:
            assert not p.requires_grad

    # Exact zero-init identity at step 0
    with torch.no_grad():
        y_step0 = vlm(x)
    assert (y_step0.float() - y_base.float()).abs().max().item() < 1e-6

    # Forward + backward updates LoRA weights cleanly
    y = vlm(x)
    y.float().square().mean().backward()
    assert vlm.q_proj.lora_B.grad is not None
    assert vlm.q_proj.lora_B.grad.abs().sum().item() > 0.0

    # Set nontrivial lora_B values and verify merge / unmerge invariance
    with torch.no_grad():
        for mod in vlm.modules():
            if isinstance(mod, train_evo1_mod.Evo1LoRALinear):
                mod.lora_B.normal_(std=0.05)
        y_unmerged = vlm(x).float().clone()

    # Merge into BF16 base weights -> forward closely matches unmerged (within BF16 quantization)
    assert train_evo1_mod.merge_evo1_vlm_lora(vlm) == 7
    with torch.no_grad():
        y_merged = vlm(x).float().clone()
    assert (y_merged - y_unmerged).abs().max().item() < 5e-2

    # Repeat exact merge/unmerge check in float32 for strict < 1e-5 numerical identity
    vlm_fp32 = _TinyVLM(d=16).float()
    x_fp32 = torch.randn(4, 5, 16, dtype=torch.float32)
    orig_w_fp32 = vlm_fp32.q_proj.weight.detach().clone()
    train_evo1_mod.attach_evo1_vlm_lora(vlm_fp32, rank=4, alpha=16.0)
    with torch.no_grad():
        for mod in vlm_fp32.modules():
            if isinstance(mod, train_evo1_mod.Evo1LoRALinear):
                mod.lora_B.normal_(std=0.05)
        y_fp32_before = vlm_fp32(x_fp32).clone()
    train_evo1_mod.merge_evo1_vlm_lora(vlm_fp32)
    with torch.no_grad():
        y_fp32_merged = vlm_fp32(x_fp32).clone()
    assert (y_fp32_merged - y_fp32_before).abs().max().item() < 1e-5
    train_evo1_mod.unmerge_evo1_vlm_lora(vlm_fp32)
    assert (vlm_fp32.q_proj.base.weight - orig_w_fp32).abs().max().item() < 1e-6

    # Unmerge BF16 VLM -> exact original base weights preserved (0.0 diff)
    assert train_evo1_mod.unmerge_evo1_vlm_lora(vlm) == 7
    assert (vlm.q_proj.base.weight.float() - orig_q_weight.float()).abs().max().item() < 1e-6

    # Verify save_evo1_standard_checkpoint exports clean merged standard keys + draccus-valid delta config
    class _FakeEvo1Policy(nn.Module):
        def __init__(self, inner_vlm: nn.Module) -> None:
            super().__init__()
            self.config = Evo1Config(
                device="cpu",
                training_stage="stage2",
                dtype=torch.float32,
                max_views=1,
                empty_cameras=0,
                input_features={
                    "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 448, 448)),
                    OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                },
                output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
            )
            self.model = SimpleNamespace(embedder=SimpleNamespace(model=inner_vlm))
            self.vlm = inner_vlm

    class _NoOpProc:
        def save_pretrained(self, d: Path) -> None:
            (d / "proc_saved.txt").write_text("ok")

    fake_policy = _FakeEvo1Policy(vlm_fp32)
    ckpt_dir = tmp_path / "evo1_ckpt"
    train_evo1_mod.save_evo1_standard_checkpoint(
        fake_policy, _NoOpProc(), _NoOpProc(), ckpt_dir, export_dtype=torch.float32, delta_actions=True
    )
    exported = load_file(str(ckpt_dir / "model.safetensors"))
    assert "vlm.q_proj.weight" in exported
    assert not any("lora_A" in k or "lora_B" in k or ".base." in k for k in exported)
    expected_q = vlm_fp32.q_proj.merged_weight(dtype=torch.float32)
    assert (exported["vlm.q_proj.weight"] - expected_q).abs().max().item() < 1e-5

    # config.json must remain 100% draccus-parseable by PreTrainedConfig.from_pretrained AND preserve delta flag!
    reloaded_cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
    assert isinstance(reloaded_cfg, Evo1Config)
    assert "delta_actions" in (reloaded_cfg.tags or [])
    meta = json.loads((ckpt_dir / "evo1_training_meta.json").read_text())
    assert meta["delta_actions"] is True


def test_evo1_delta_actions_round_trip_and_wrapper_inference() -> None:
    torch.manual_seed(99)
    states = torch.randn(5, 24) * 30.0
    actions = torch.randn(5, 50, 6) * 40.0

    deltas = train_evo1_mod.convert_actions_to_delta(states, actions, arm_dim=5)
    # Gripper index 5 must remain strictly absolute (unchanged)
    assert torch.allclose(deltas[:, :, 5], actions[:, :, 5], atol=1e-6)
    # Arm joints 0..4 equal action - state
    assert torch.allclose(deltas[:, :, :5], actions[:, :, :5] - states[:, None, :5], atol=1e-6)
    # Round-trip back to physical absolute actions
    recovered = train_evo1_mod.convert_delta_to_abs(states, deltas, arm_dim=5)
    assert torch.allclose(recovered, actions, atol=1e-5)

    # Verify UniversalPolicyWrapper predict_chunk & _predict_batch_evo1 add state[:5] back when is_delta=True
    wrapper = object.__new__(eval_sim_mod.UniversalPolicyWrapper)
    wrapper.device = torch.device("cpu")
    wrapper.policy_type = "evo1"
    wrapper.camera_key = "observation.images.front"
    wrapper.eff_state_dim = 6
    wrapper.is_delta = True
    wrapper._st_stats = None
    wrapper._st_mode = NormalizationMode.IDENTITY
    wrapper._act_stats = None
    wrapper._act_mode = NormalizationMode.IDENTITY
    wrapper._vis_cache_ref = None
    wrapper._vis_cache_ver = -1
    wrapper._vis_cache_task = ""
    wrapper._vis_cache_payload = None

    fixed_delta = torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0, 42.0], dtype=torch.float32)

    class _MockEvo1Model:
        def __call__(self, fused_tokens, *, state, action_mask, embodiment_ids, context_mask, noise):
            bs = state.shape[0]
            out = torch.zeros((bs, 50, 24), dtype=torch.float32)
            out[:, :, :6] = fixed_delta.view(1, 1, 6)
            return out.view(bs, -1)

    class _MockEvo1Policy:
        config = SimpleNamespace(chunk_size=50, max_state_dim=24, max_action_dim=24, default_embodiment_id=0)
        _compute_dtype = torch.float32
        _env_action_dim = 6
        model = _MockEvo1Model()

        @staticmethod
        def _maybe_autocast():
            import contextlib

            return contextlib.nullcontext()

        @staticmethod
        def _compute_fused_tokens(prompts, imgs, mask):
            bs = len(prompts)
            return torch.zeros((bs, 4, 8), dtype=torch.float32), None

        @staticmethod
        def predict_action_chunk(batch, noise=None):
            out = torch.zeros((1, 50, 6), dtype=torch.float32)
            out[:, :, :6] = fixed_delta.view(1, 1, 6)
            return out

    wrapper.policy = _MockEvo1Policy()
    wrapper.pre = lambda d: d
    wrapper.post = lambda x: x

    st_np = torch.tensor([10.0, 20.0, -15.0, 5.0, -8.0, 12.0], dtype=torch.float32).numpy()
    img_np = torch.zeros((32, 32, 3), dtype=torch.uint8).numpy()
    pred_single = wrapper.predict_chunk(img_np, st_np, task="stack", seed=0)
    expected_single = fixed_delta.clone()
    expected_single[:5] += torch.from_numpy(st_np[:5])
    assert pred_single.shape == (50, 6)
    assert torch.allclose(torch.from_numpy(pred_single[0]), expected_single, atol=1e-5)

    imgs_b = torch.zeros((2, 3, 32, 32), dtype=torch.float32)
    states_b = torch.tensor(
        [[10.0, 20.0, -15.0, 5.0, -8.0, 12.0], [-5.0, 4.0, 2.0, 1.0, 9.0, 80.0]], dtype=torch.float32
    )
    pred_batch = wrapper.predict_chunk_batch(
        imgs_b, states_b, task="stack", k_samples=1, seed=0, batch_size=2
    )
    assert pred_batch.shape == (2, 1, 30, 6)
    for b_i in range(2):
        exp = fixed_delta.clone()
        exp[:5] += states_b[b_i, :5]
        assert torch.allclose(pred_batch[b_i, 0, 0], exp, atol=1e-5)


def test_cli_flags_parse_cleanly(tmp_path: Path) -> None:
    evo_args = train_evo1_mod.parse_args(
        [
            "--output-dir",
            str(tmp_path / "evo"),
            "--delta-actions",
            "--vlm-lora-rank",
            "16",
            "--vlm-lora-alpha",
            "32.0",
            "--compile-action-head",
            "--save-samples",
            "50000,200000",
            "--save-minutes",
            "15,30",
        ]
    )
    assert evo_args.delta_actions is True
    assert evo_args.vlm_lora_rank == 16
    assert evo_args.vlm_lora_alpha == 32.0
    assert evo_args.compile_action_head is True
    assert train_evo1_mod._parse_sorted_int_list(evo_args.save_samples) == [50000, 200000]
    assert train_evo1_mod._parse_sorted_float_list(evo_args.save_minutes) == [15.0, 30.0]

    smol_args = train_smol_mod.parse_args(
        [
            "--output-dir",
            str(tmp_path / "smol"),
            "--use-visual-attn-res",
            "--backbone-tap-layers",
            "10,15,20",
            "--save-samples",
            "50000,200000",
            "--save-minutes",
            "15,30",
        ]
    )
    assert smol_args.use_visual_attn_res is True
    assert train_smol_mod._resolve_backbone_tap_layers(smol_args) == (10, 15, 20)
    assert train_smol_mod._parse_sorted_int_list(smol_args.save_samples) == [50000, 200000]
    assert train_smol_mod._parse_sorted_float_list(smol_args.save_minutes) == [15.0, 30.0]
