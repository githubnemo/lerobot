"""Shared training/evaluation robustness primitives for Cosmos 3 Video-VAM and SmolVLA.

Implements first-principles fixes for the offline-to-closed-loop gap (arXiv:2611.00283v1):
  1. State feature group slicing (`pos` 6-D vs `pos_vel_load_curr` 24-D on 48-D telemetry datasets).
  2. Randomized variable-FPS history stride, per-frame timing jitter, and static-history rest-start aug.
  3. Critical-phase & contact-weighted loss weighting (upweight grasp/release/load; downweight idle).
  4. Delta arm actions, calibration-offset augmentation (+/-deg), and proprioception dropout.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from torch import Tensor, nn

STATE_FEATURE_GROUP_DIMS: dict[str, int | None] = {
    "pos": 6,
    "pos_vel_load_curr": 24,
    "all": None,
}


def resolve_state_dim(raw_dim: int, groups: str = "pos") -> int:
    if groups not in STATE_FEATURE_GROUP_DIMS:
        raise ValueError(
            f"Unknown state_feature_groups={groups!r}; expected one of {sorted(STATE_FEATURE_GROUP_DIMS)}"
        )
    target = STATE_FEATURE_GROUP_DIMS[groups]
    if target is None:
        return int(raw_dim)
    return min(int(raw_dim), int(target))


def slice_state_features(state: Tensor, groups: str = "pos") -> Tensor:
    """Slice trailing state dimension to the selected STS3215 telemetry subset."""
    if groups not in STATE_FEATURE_GROUP_DIMS:
        raise ValueError(
            f"Unknown state_feature_groups={groups!r}; expected one of {sorted(STATE_FEATURE_GROUP_DIMS)}"
        )
    target = STATE_FEATURE_GROUP_DIMS[groups]
    if target is None or state.shape[-1] <= target:
        return state
    return state[..., :target].contiguous()


def sample_history_window_indices(
    frame: int,
    ep_len: int,
    history_size: int,
    *,
    base_stride: int = 1,
    min_stride: int = 0,
    max_stride: int = 0,
    jitter_frames: int = 0,
    static_prob: float = 0.0,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Sample strictly causal, monotonic frame indices ending at `frame`.

    - Always ends at `curr = clamp(frame, 0, ep_len - 1)` (zero future leakage).
    - If `history_size == 1`, returns `[curr]`.
    - With probability `static_prob` (boosted near episode starts `frame < 15`), returns
      `[curr] * history_size` to train against rest-pose initiation failure.
    - Otherwise draws effective stride `s` in `[min_stride, max_stride]` (or `base_stride`)
      and adds independent `[-jitter_frames, +jitter_frames]` per past frame while enforcing
      monotonicity `w[0] <= w[1] <= ... <= curr`.
    """
    curr = max(0, min(ep_len - 1, int(frame)))
    if history_size <= 1:
        return [curr]

    if static_prob > 0.0:
        eff_prob = min(0.5, static_prob * 3.0) if curr < 15 else static_prob
        u = float(torch.rand(1, generator=generator).item())
        if u < eff_prob:
            return [curr] * history_size

    if min_stride > 0 and max_stride >= min_stride:
        stride = int(torch.randint(min_stride, max_stride + 1, (1,), generator=generator).item())
    else:
        stride = max(1, int(base_stride))

    nominal = [curr - (history_size - 1 - k) * stride for k in range(history_size)]
    if jitter_frames > 0:
        raw = []
        for idx_k in nominal[:-1]:
            j = int(torch.randint(-jitter_frames, jitter_frames + 1, (1,), generator=generator).item())
            raw.append(max(0, min(curr, idx_k + j)))
        raw.append(curr)
    else:
        raw = [max(0, min(curr, idx_k)) for idx_k in nominal]

    # Enforce monotonic causal ordering (past -> present)
    raw.sort()
    raw[-1] = curr
    return raw


def compute_episode_frame_weights(
    ep_states: Tensor,
    ep_actions: Tensor | None = None,
    *,
    critical_weight: float = 1.0,
    idle_weight: float = 1.0,
    fps: int = 30,
) -> Tensor:
    """Compute per-frame training weights for a single episode `[T, D]`.

    - Downweights static/idle frames (`idle_weight`, e.g. 0.1) to prevent idle-copying.
    - Upweights frames within +/-0.5s of gripper open/close transitions and high contact
      load/current spikes (when 24/48-D telemetry is present) to `critical_weight` (e.g. 4.0).
    """
    t_len = int(ep_states.shape[0])
    weights = torch.ones(t_len, dtype=torch.float32)
    if t_len < 3 or (critical_weight == 1.0 and idle_weight == 1.0):
        return weights

    pos = ep_states[:, :6].float()
    # 1. Detect idle frames: arm and gripper move < 0.25 deg over next 5 ticks
    horizon_check = min(5, t_len - 1)
    if ep_actions is not None and ep_actions.ndim == 3 and ep_actions.shape[0] == t_len:
        fut_delta = (ep_actions[:, :horizon_check, :6].float() - pos.unsqueeze(1)).abs().amax(dim=(1, 2))
    else:
        shifted = torch.cat([pos[horizon_check:], pos[-1:].expand(horizon_check, -1)], dim=0)
        fut_delta = (shifted - pos).abs().amax(dim=-1)
    idle_mask = fut_delta < 0.25
    if idle_weight != 1.0:
        weights[idle_mask] = float(idle_weight)

    # 2. Detect critical grasp / release windows (+/- 0.5s around gripper transitions)
    grip = pos[:, 5]
    dg = torch.zeros(t_len, dtype=torch.float32)
    dg[1:] = (grip[1:] - grip[:-1]).abs()
    # Look at cumulative gripper change over 5-frame windows (~0.17s at 30fps)
    win_g = min(5, t_len - 1)
    grip_move = torch.zeros(t_len, dtype=torch.float32)
    grip_move[:-win_g] = (grip[win_g:] - grip[:-win_g]).abs()
    crit_seed = grip_move > 2.5

    # Also mark high contact load/current frames if 24-D/48-D telemetry is present
    if ep_states.shape[-1] >= 24:
        load = ep_states[:, 12:18].float().abs()
        curr = ep_states[:, 18:24].float().abs()
        # Gripper load/current or strong arm contact
        contact_seed = (load[:, 5] > 180.0) | (curr[:, 5] > 45.0) | (load[:, :5].amax(dim=-1) > 450.0)
        crit_seed = crit_seed | contact_seed

    if crit_seed.any() and critical_weight != 1.0:
        radius = max(1, int(round(0.5 * fps)))
        # Dilate critical mask by +/- radius frames
        kernel = torch.ones((1, 1, 2 * radius + 1), dtype=torch.float32)
        dilated = torch.nn.functional.conv1d(crit_seed.float().view(1, 1, -1), kernel, padding=radius).view(
            -1
        )
        weights[dilated > 0.5] = float(critical_weight)

    return weights


def apply_calibration_and_dropout(
    states: Tensor,
    actions: Tensor | None,
    *,
    delta_actions: bool = False,
    offset_aug_deg: float = 0.0,
    state_dropout_prob: float = 0.0,
    arm_dim: int = 5,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Apply delta arm-action conversion, +/-deg calibration offset aug, and state dropout.

    Works identically for both 6-D and 24-D/48-D state vectors (calibration offset applies
    strictly to arm joint positions `0..arm_dim-1`).
    """
    out_states = states
    out_actions = actions

    if delta_actions and out_actions is not None:
        out_actions = out_actions.clone()
        out_actions[..., :arm_dim] = out_actions[..., :arm_dim] - out_states[:, None, :arm_dim]

    if offset_aug_deg > 0.0:
        b = out_states.shape[0]
        cal_off = (
            torch.rand((b, arm_dim), device=out_states.device, dtype=out_states.dtype, generator=generator)
            * 2.0
            - 1.0
        ) * float(offset_aug_deg)
        out_states = out_states.clone()
        out_states[:, :arm_dim] = out_states[:, :arm_dim] + cal_off
        if out_actions is not None and not delta_actions:
            out_actions = out_actions.clone()
            out_actions[..., :arm_dim] = out_actions[..., :arm_dim] + cal_off[:, None, :]

    if state_dropout_prob > 0.0:
        b = out_states.shape[0]
        drop_shape = (b,) + (1,) * (out_states.ndim - 1)
        drop = torch.rand(drop_shape, device=out_states.device, generator=generator) < float(
            state_dropout_prob
        )
        out_states = out_states.masked_fill(drop, 0.0)

    return out_states, out_actions


class PowerLawEMA:
    """Power-law Exponential Moving Average over trainable parameters with FP32 shadow master buffers.

    Always maintains shadow buffers in ``torch.float32`` so ``bfloat16`` model parameters never
    suffer mantissa underflow when ``1 - decay < 2^-8`` (e.g. ``max_decay = 0.999``).
    Uses the power-law warmup decay schedule ``decay(step) = min(max_decay, (1 + step) / (10 + step))``.
    Supports mixed parameter dtypes/devices and safe in-place parameter swapping via
    :meth:`average_parameters` during validation and checkpoint saving.
    """

    def __init__(self, params: Iterable[nn.Parameter], *, max_decay: float = 0.999) -> None:
        if not 0.0 <= float(max_decay) < 1.0:
            raise ValueError(f"max_decay must be in [0, 1), got {max_decay}")
        self.max_decay = float(max_decay)
        self.params: list[nn.Parameter] = [p for p in params if p.requires_grad]
        # Always keep shadow weights in float32 to prevent BF16 lerp underflow!
        self.shadow: list[Tensor] = [p.detach().to(dtype=torch.float32).clone() for p in self.params]
        self._fp32_groups: list[tuple[list[Tensor], list[Tensor]]] = []
        self._lowp_pairs: list[tuple[Tensor, nn.Parameter]] = []
        grouped: dict[torch.device, tuple[list[Tensor], list[Tensor]]] = {}
        for p, s in zip(self.params, self.shadow, strict=True):
            if p.dtype == torch.float32:
                if p.device not in grouped:
                    grouped[p.device] = ([], [])
                grouped[p.device][0].append(s)
                grouped[p.device][1].append(p)
            else:
                self._lowp_pairs.append((s, p))
        self._fp32_groups = list(grouped.values())

    def decay_for_step(self, step: int) -> float:
        step_f = float(max(0, int(step)))
        return min(self.max_decay, (1.0 + step_f) / (10.0 + step_f))

    @torch.no_grad()
    def update(self, step: int) -> float:
        """Update FP32 shadow weights in-place and return decay."""
        decay = self.decay_for_step(step)
        weight = 1.0 - decay
        if weight > 0.0:
            for shadow_grp, param_grp in self._fp32_groups:
                torch._foreach_lerp_(shadow_grp, param_grp, weight)
            if self._lowp_pairs:
                # Batch-convert low-precision params to fp32 per device or lerp individually
                for s, p in self._lowp_pairs:
                    s.lerp_(p.detach().float(), weight)
        return decay

    @contextlib.contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Temporarily swap live parameters with EMA shadow weights (cast to param dtype)."""
        backup: list[Tensor] = []
        with torch.no_grad():
            for p, s in zip(self.params, self.shadow, strict=True):
                backup.append(p.detach().clone())
                p.copy_(s.to(dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backup, strict=True):
                    p.copy_(b)


def zeropower_via_newtonschulz5(g: Tensor, *, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """5-step quintic Newton-Schulz iteration computing the orthogonal polar factor of a 2D matrix.

    Runs in BF16 on CUDA Tensor Cores (or FP32 on CPU) using Keller Jordan's Muon coefficients
    ``(a=3.4445, b=-4.7750, c=2.0315)``.
    """
    if g.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got shape {tuple(g.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


class Muon(torch.optim.Optimizer):
    """Hybrid Muon (5-step BF16 Newton-Schulz) + auxiliary AdamW optimizer in a single Optimizer.

    Param groups with ``use_muon=True`` update 2D matrices via Nesterov momentum + 5-step
    Newton-Schulz orthogonalization with Moonlight RMS-matched scaling ``0.2 * sqrt(max(M, N))``
    (so the same ``lr`` scale transfers directly from AdamW). Param groups with ``use_muon=False``
    run decoupled AdamW.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 1e-10,
        use_muon: bool = True,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "use_muon": use_muon,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group.get("use_muon", True):
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(grad)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(grad)
                    g = grad.add(buf, alpha=momentum) if nesterov else buf
                    if g.ndim == 2:
                        update = zeropower_via_newtonschulz5(g, steps=ns_steps)
                        # Moonlight RMS-matching scale: matches AdamW update RMS (~0.2) at identical LR
                        rms_scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(update.to(dtype=p.dtype), alpha=-lr * rms_scale)
                    else:
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(g.to(dtype=p.dtype), alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    step_t = state["step"]
                    exp_avg: Tensor = state["exp_avg"]
                    exp_avg_sq: Tensor = state["exp_avg_sq"]
                    g_f = grad.float()
                    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_t
                    bc2 = 1.0 - beta2**step_t
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)

        return loss


_MUON_EXCLUDED_SUBSTRINGS = (
    "lora_a",
    "lora_b",
    "dora_magnitude",
    "embed",
    "norm",
    "bias",
    "lm_head",
    "state_proj",
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp",
    "context_adapter",
    "prefix_key_projection",
    "prefix_value_projection",
)


def is_muon_eligible_param(name: str, param: nn.Parameter) -> bool:
    """Return True for 2D interior transformer weight matrices suitable for Muon orthogonalization."""
    if not param.requires_grad or param.ndim != 2:
        return False
    lower = name.lower()
    return not any(tok in lower for tok in _MUON_EXCLUDED_SUBSTRINGS)


def build_muon_adamw_optimizer(
    named_params: Iterable[tuple[str, nn.Parameter]],
    *,
    lr: float = 1e-4,
    muon_lr: float | None = None,
    extra_adamw_groups: list[dict[str, Any]] | None = None,
    weight_decay: float = 1e-10,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    momentum: float = 0.95,
    ns_steps: int = 5,
) -> Muon:
    """Partition trainable parameters into 2D Muon matrices + auxiliary AdamW (1D/proj/embed/LoRA)."""
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if is_muon_eligible_param(name, p):
            muon_params.append(p)
        else:
            adamw_params.append(p)

    eff_muon_lr = float(lr if muon_lr is None else muon_lr)
    param_groups: list[dict[str, Any]] = []
    if muon_params:
        param_groups.append(
            {
                "params": muon_params,
                "lr": eff_muon_lr,
                "base_lr": eff_muon_lr,
                "use_muon": True,
                "momentum": momentum,
                "nesterov": True,
                "ns_steps": ns_steps,
                "weight_decay": weight_decay,
            }
        )
    if adamw_params:
        param_groups.append(
            {
                "params": adamw_params,
                "lr": lr,
                "base_lr": lr,
                "use_muon": False,
                "betas": betas,
                "eps": eps,
                "weight_decay": weight_decay,
            }
        )
    if extra_adamw_groups:
        for grp in extra_adamw_groups:
            if grp.get("params"):
                grp_copy = dict(grp)
                grp_copy.setdefault("lr", lr)
                grp_copy.setdefault("base_lr", grp_copy["lr"])
                grp_copy["use_muon"] = False
                grp_copy.setdefault("betas", betas)
                grp_copy.setdefault("eps", eps)
                grp_copy.setdefault("weight_decay", weight_decay)
                param_groups.append(grp_copy)

    if not param_groups:
        raise ValueError("build_muon_adamw_optimizer received no trainable parameters")
    return Muon(
        param_groups,
        lr=lr,
        momentum=momentum,
        ns_steps=ns_steps,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
