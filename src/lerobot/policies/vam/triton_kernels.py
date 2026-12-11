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
"""Fused Triton forward+backward kernels for SmolVLA and Cosmos-3 SmolExpert training on CUDA.

All kernels are registered as ``@torch.library.custom_op`` ops (with ``register_fake`` and
``register_autograd``) so they compose with ``torch.compile(mode="reduce-overhead")`` CUDA graphs
with **zero Dynamo graph breaks**, while keeping 100% ``state_dict`` compatibility and automatic
PyTorch fallback on CPU/MPS:

  - ``triton_prefix_causal_flash_attn``: FlashAttention-2 (fwd + bwd) with native GQA and exact
    prefix-bidirectional + suffix-causal masking (``kj <= prefix_len + qi``) or full unmasked
    attention (``prefix_len < 0``), eliminating PyTorch SDPA's FP32 Math fallback on bool masks.
  - ``triton_apply_qk_rope``: fused Q+K RoPE (fwd + bwd) computing ``exp/cos/sin`` once per token
    and rotating all ``H_q`` + ``H_kv`` heads in a single vectorized kernel launch.
  - ``triton_apply_rope``: vectorized single-tensor RoPE (fwd + bwd), computing trig once per token.
  - ``triton_fused_add_rms_norm``: fused ``new_res = x + residual; y = rms_norm(new_res) * w`` (fwd + bwd).
  - ``triton_rms_norm``: fused RMSNorm (fwd + bwd).
  - ``triton_swiglu``: fused ``silu(gate) * up`` (fwd + bwd) in a single HBM pass.
  - ``triton_weighted_flow_mse``: fused sample-weighted flow-matching MSE loss (zero GPU-CPU sync).
  - ``patch_model_with_triton_kernels``: swaps LlamaRMSNorm / optional LlamaMLP SwiGLU in-place.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU/macOS fallback
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


_TRITON_RUNTIME_OK: bool | None = None


def triton_available() -> bool:
    """Return True iff Triton + CUDA are available AND Triton's JIT driver can initialize.

    Probes the Triton driver once and caches the result so sandboxed environments (e.g. firejail
    blocking ``/sbin/ldconfig``) cleanly fall back to native PyTorch CUDA ops without crashing.
    """
    global _TRITON_RUNTIME_OK
    if os.environ.get("LEROBOT_TRITON_KERNELS", "1") == "0":
        return False
    if not (_TRITON_AVAILABLE and torch.cuda.is_available()):
        return False
    if _TRITON_RUNTIME_OK is None:
        try:
            from triton.runtime import driver

            driver.active.get_current_device()
            _TRITON_RUNTIME_OK = True
        except Exception as exc:
            logger.warning("Triton CUDA JIT driver unavailable (%s); falling back to PyTorch ops.", exc)
            _TRITON_RUNTIME_OK = False
    return _TRITON_RUNTIME_OK


# ---------------------------------------------------------------------------
# Triton Kernels (Forward + Backward)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _rope_token_kernel(
        x_ptr,
        pos_ptr,
        out_ptr,
        stride_xb,
        stride_xl,
        stride_xh,
        stride_xd,
        stride_pb,
        stride_pl,
        stride_ob,
        stride_ol,
        stride_oh,
        stride_od,
        L,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LOG_MAX_WL: tl.constexpr,
        SIGN: tl.constexpr,
    ):
        """Vectorized per-token RoPE: computes exp/cos/sin ONCE per (b, l) for all H heads."""
        pid = tl.program_id(0)
        b = pid // L
        l = pid % L

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_HALF
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H

        pos = tl.load(pos_ptr + b * stride_pb + l * stride_pl).to(tl.float32)
        inv_freq = tl.exp(-LOG_MAX_WL * (d_offs.to(tl.float32) / float(D_HALF)))
        rad = pos * inv_freq
        cos_v = tl.cos(rad)[None, :]
        sin_v = (tl.sin(rad) * float(SIGN))[None, :]

        mask_2d = h_mask[:, None] & d_mask[None, :]
        base_x = x_ptr + b * stride_xb + l * stride_xl + h_offs[:, None] * stride_xh
        x1 = tl.load(base_x + d_offs[None, :] * stride_xd, mask=mask_2d, other=0.0).to(tl.float32)
        x2 = tl.load(base_x + (d_offs[None, :] + D_HALF) * stride_xd, mask=mask_2d, other=0.0).to(tl.float32)

        y1 = x1 * cos_v - x2 * sin_v
        y2 = x2 * cos_v + x1 * sin_v

        base_o = out_ptr + b * stride_ob + l * stride_ol + h_offs[:, None] * stride_oh
        tl.store(base_o + d_offs[None, :] * stride_od, y1, mask=mask_2d)
        tl.store(base_o + (d_offs[None, :] + D_HALF) * stride_od, y2, mask=mask_2d)

    @triton.jit
    def _fused_qk_rope_kernel(
        q_ptr,
        k_ptr,
        pos_ptr,
        oq_ptr,
        ok_ptr,
        stride_qb,
        stride_ql,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kl,
        stride_kh,
        stride_kd,
        stride_pb,
        stride_pl,
        stride_oqb,
        stride_oql,
        stride_oqh,
        stride_oqd,
        stride_okb,
        stride_okl,
        stride_okh,
        stride_okd,
        L,
        H_Q: tl.constexpr,
        BLOCK_HQ: tl.constexpr,
        H_K: tl.constexpr,
        BLOCK_HK: tl.constexpr,
        D_HALF: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LOG_MAX_WL: tl.constexpr,
        SIGN: tl.constexpr,
    ):
        """Fused Q+K RoPE: computes exp/cos/sin ONCE per (b, l) and rotates all H_Q + H_K heads."""
        pid = tl.program_id(0)
        b = pid // L
        l = pid % L

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_HALF

        pos = tl.load(pos_ptr + b * stride_pb + l * stride_pl).to(tl.float32)
        inv_freq = tl.exp(-LOG_MAX_WL * (d_offs.to(tl.float32) / float(D_HALF)))
        rad = pos * inv_freq
        cos_v = tl.cos(rad)[None, :]
        sin_v = (tl.sin(rad) * float(SIGN))[None, :]

        # Rotate Q [H_Q, D]
        hq_offs = tl.arange(0, BLOCK_HQ)
        mask_q = (hq_offs[:, None] < H_Q) & d_mask[None, :]
        base_q = q_ptr + b * stride_qb + l * stride_ql + hq_offs[:, None] * stride_qh
        q1 = tl.load(base_q + d_offs[None, :] * stride_qd, mask=mask_q, other=0.0).to(tl.float32)
        q2 = tl.load(base_q + (d_offs[None, :] + D_HALF) * stride_qd, mask=mask_q, other=0.0).to(tl.float32)
        base_oq = oq_ptr + b * stride_oqb + l * stride_oql + hq_offs[:, None] * stride_oqh
        tl.store(base_oq + d_offs[None, :] * stride_oqd, q1 * cos_v - q2 * sin_v, mask=mask_q)
        tl.store(base_oq + (d_offs[None, :] + D_HALF) * stride_oqd, q2 * cos_v + q1 * sin_v, mask=mask_q)

        # Rotate K [H_K, D] reusing cos_v, sin_v in registers
        hk_offs = tl.arange(0, BLOCK_HK)
        mask_k = (hk_offs[:, None] < H_K) & d_mask[None, :]
        base_k = k_ptr + b * stride_kb + l * stride_kl + hk_offs[:, None] * stride_kh
        k1 = tl.load(base_k + d_offs[None, :] * stride_kd, mask=mask_k, other=0.0).to(tl.float32)
        k2 = tl.load(base_k + (d_offs[None, :] + D_HALF) * stride_kd, mask=mask_k, other=0.0).to(tl.float32)
        base_ok = ok_ptr + b * stride_okb + l * stride_okl + hk_offs[:, None] * stride_okh
        tl.store(base_ok + d_offs[None, :] * stride_okd, k1 * cos_v - k2 * sin_v, mask=mask_k)
        tl.store(base_ok + (d_offs[None, :] + D_HALF) * stride_okd, k2 * cos_v + k1 * sin_v, mask=mask_k)

    # -----------------------------------------------------------------------
    # Custom FlashAttention-2 (Forward + Backward) with Native GQA & Prefix-Causal
    # -----------------------------------------------------------------------

    @triton.jit
    def _flash_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        lse_ptr,
        stride_qb,
        stride_ql,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kl,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vl,
        stride_vh,
        stride_vd,
        stride_ob,
        stride_ol,
        stride_oh,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ll,
        L_q,
        L_k,
        prefix_len,
        sm_scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_PREFIX_CAUSAL: tl.constexpr,
    ):
        """FlashAttention-2 forward on [B, L, H, D] layout (zero transpose), native GQA, base-2 exp2."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < L_q

        q_base = q_ptr + b * stride_qb + hq * stride_qh
        q = tl.load(
            q_base + offs_m[:, None] * stride_ql + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )

        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh

        qk_scale = sm_scale * 1.4426950408889634  # sm_scale / ln(2)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        if IS_PREFIX_CAUSAL:
            max_q = tl.minimum((pid_m + 1) * BLOCK_M - 1, L_q - 1)
            hi_n = tl.minimum(L_k, prefix_len + max_q + 1)
        else:
            hi_n = L_k

        for start_n in range(0, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L_k

            k = tl.load(
                k_base + offs_n[:, None] * stride_kl + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vl + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )

            qk = tl.dot(q, tl.trans(k)) * qk_scale
            if IS_PREFIX_CAUSAL:
                valid = mask_n[None, :] & (offs_n[None, :] <= prefix_len + offs_m[:, None])
            else:
                valid = mask_n[None, :]
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.exp2(qk - m_ij_safe[:, None])
            alpha = tl.exp2(m_i - m_ij_safe)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij_safe

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        acc = acc * inv_l[:, None]

        o_base = out_ptr + b * stride_ob + hq * stride_oh
        tl.store(
            o_base + offs_m[:, None] * stride_ol + offs_d[None, :] * stride_od,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

        lse = m_i + tl.log2(tl.maximum(l_i, 1e-30))
        tl.store(lse_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ll, lse, mask=mask_m)

    @triton.jit
    def _flash_attn_bwd_preprocess_kernel(
        out_ptr,
        do_ptr,
        delta_ptr,
        stride_ob,
        stride_ol,
        stride_oh,
        stride_od,
        stride_dob,
        stride_dol,
        stride_doh,
        stride_dod,
        stride_db,
        stride_dh,
        stride_dl,
        L_q,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Computes Delta[b, hq, m] = sum_d(O * dO) in fp32."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < L_q

        o = tl.load(
            out_ptr
            + b * stride_ob
            + hq * stride_oh
            + offs_m[:, None] * stride_ol
            + offs_d[None, :] * stride_od,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_ptr
            + b * stride_dob
            + hq * stride_doh
            + offs_m[:, None] * stride_dol
            + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(delta_ptr + b * stride_db + hq * stride_dh + offs_m * stride_dl, delta, mask=mask_m)

    @triton.jit
    def _flash_attn_bwd_dq_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        stride_qb,
        stride_ql,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kl,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vl,
        stride_vh,
        stride_vd,
        stride_dob,
        stride_dol,
        stride_doh,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ll,
        stride_dqb,
        stride_dql,
        stride_dqh,
        stride_dqd,
        L_q,
        L_k,
        prefix_len,
        sm_scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_PREFIX_CAUSAL: tl.constexpr,
    ):
        """FlashAttention-2 backward dQ kernel (parallel over query blocks and query heads, zero atomics)."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        hq = pid_bh % H_Q
        hkv = hq // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < L_q

        q = tl.load(
            q_ptr
            + b * stride_qb
            + hq * stride_qh
            + offs_m[:, None] * stride_ql
            + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None],
            other=0.0,
        )
        do = tl.load(
            do_ptr
            + b * stride_dob
            + hq * stride_doh
            + offs_m[:, None] * stride_dol
            + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None],
            other=0.0,
        )
        lse = tl.load(
            lse_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ll,
            mask=mask_m,
            other=0.0,
        )
        delta = tl.load(
            delta_ptr + b * stride_lb + hq * stride_lh + offs_m * stride_ll,
            mask=mask_m,
            other=0.0,
        )

        k_base = k_ptr + b * stride_kb + hkv * stride_kh
        v_base = v_ptr + b * stride_vb + hkv * stride_vh
        qk_scale = sm_scale * 1.4426950408889634

        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        if IS_PREFIX_CAUSAL:
            max_q = tl.minimum((pid_m + 1) * BLOCK_M - 1, L_q - 1)
            hi_n = tl.minimum(L_k, prefix_len + max_q + 1)
        else:
            hi_n = L_k

        for start_n in range(0, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L_k

            k = tl.load(
                k_base + offs_n[:, None] * stride_kl + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vl + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None],
                other=0.0,
            )

            qk = tl.dot(q, tl.trans(k)) * qk_scale
            if IS_PREFIX_CAUSAL:
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= prefix_len + offs_m[:, None])
            else:
                valid = mask_m[:, None] & mask_n[None, :]
            p = tl.where(valid, tl.exp2(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)

        dq = dq * sm_scale
        tl.store(
            dq_ptr
            + b * stride_dqb
            + hq * stride_dqh
            + offs_m[:, None] * stride_dql
            + offs_d[None, :] * stride_dqd,
            dq.to(dq_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _flash_attn_bwd_dkdv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        stride_qb,
        stride_ql,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kl,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vl,
        stride_vh,
        stride_vd,
        stride_dob,
        stride_dol,
        stride_doh,
        stride_dod,
        stride_lb,
        stride_lh,
        stride_ll,
        stride_dkb,
        stride_dkl,
        stride_dkh,
        stride_dkd,
        stride_dvb,
        stride_dvl,
        stride_dvh,
        stride_dvd,
        L_q,
        L_k,
        prefix_len,
        sm_scale,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_PREFIX_CAUSAL: tl.constexpr,
    ):
        """FlashAttention-2 backward dK/dV with native GQA accumulation in registers (zero atomics)."""
        pid_n = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        b = pid_bhkv // H_KV
        hkv = pid_bhkv % H_KV

        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_n = offs_n < L_k

        k = tl.load(
            k_ptr
            + b * stride_kb
            + hkv * stride_kh
            + offs_n[:, None] * stride_kl
            + offs_d[None, :] * stride_kd,
            mask=mask_n[:, None],
            other=0.0,
        )
        v = tl.load(
            v_ptr
            + b * stride_vb
            + hkv * stride_vh
            + offs_n[:, None] * stride_vl
            + offs_d[None, :] * stride_vd,
            mask=mask_n[:, None],
            other=0.0,
        )

        qk_scale = sm_scale * 1.4426950408889634
        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        if IS_PREFIX_CAUSAL:
            lo_m = tl.maximum(0, start_n - prefix_len)
        else:
            lo_m = 0

        for g in tl.static_range(0, GQA_GROUP):
            hq = hkv * GQA_GROUP + g
            q_base = q_ptr + b * stride_qb + hq * stride_qh
            do_base = do_ptr + b * stride_dob + hq * stride_doh
            lse_base = lse_ptr + b * stride_lb + hq * stride_lh
            delta_base = delta_ptr + b * stride_lb + hq * stride_lh

            for start_m in range(lo_m, L_q, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < L_q

                q = tl.load(
                    q_base + offs_m[:, None] * stride_ql + offs_d[None, :] * stride_qd,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                do = tl.load(
                    do_base + offs_m[:, None] * stride_dol + offs_d[None, :] * stride_dod,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                lse = tl.load(lse_base + offs_m * stride_ll, mask=mask_m, other=0.0)
                delta = tl.load(delta_base + offs_m * stride_ll, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * qk_scale
                if IS_PREFIX_CAUSAL:
                    valid = (
                        mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] <= prefix_len + offs_m[:, None])
                    )
                else:
                    valid = mask_m[:, None] & mask_n[None, :]
                p = tl.where(valid, tl.exp2(qk - lse[:, None]), 0.0)

                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk = dk * sm_scale
        tl.store(
            dk_ptr
            + b * stride_dkb
            + hkv * stride_dkh
            + offs_n[:, None] * stride_dkl
            + offs_d[None, :] * stride_dkd,
            dk.to(dk_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )
        tl.store(
            dv_ptr
            + b * stride_dvb
            + hkv * stride_dvh
            + offs_n[:, None] * stride_dvl
            + offs_d[None, :] * stride_dvd,
            dv.to(dv_ptr.dtype.element_ty),
            mask=mask_n[:, None],
        )

    # -----------------------------------------------------------------------
    # RMSNorm, Fused Add+RMSNorm, SwiGLU, Weighted Flow MSE
    # -----------------------------------------------------------------------

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        stride_x,
        stride_y,
        eps,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) * (1.0 / N)
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        y = x * rstd * w
        tl.store(y_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _rms_norm_bwd_dx_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        dx_ptr,
        dw_partial_ptr,
        stride_x,
        stride_dy,
        stride_dx,
        COMPUTE_DW: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)

        x_hat = x * rstd
        wdy = dy * w
        c = tl.sum(wdy * x_hat, axis=0) * (1.0 / N)
        dx = (wdy - x_hat * c) * rstd
        tl.store(dx_ptr + row * stride_dx + offs, dx, mask=mask)
        if COMPUTE_DW:
            tl.store(dw_partial_ptr + row * N + offs, dy * x_hat, mask=mask)

    @triton.jit
    def _add_rms_norm_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        y_ptr,
        new_res_ptr,
        rstd_ptr,
        stride_x,
        stride_res,
        stride_y,
        stride_nres,
        eps,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused residual add + RMSNorm forward: new_res = x + res; y = rms_norm(new_res) * w."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
        z = x + r
        tl.store(new_res_ptr + row * stride_nres + offs, z, mask=mask)
        var = tl.sum(z * z, axis=0) * (1.0 / N)
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = z * rstd * w
        tl.store(y_ptr + row * stride_y + offs, y, mask=mask)

    @triton.jit
    def _add_rms_norm_bwd_kernel(
        z_ptr,
        w_ptr,
        dy_ptr,
        dres_out_ptr,
        rstd_ptr,
        dz_ptr,
        dw_partial_ptr,
        stride_z,
        stride_dy,
        stride_dres,
        stride_dz,
        HAS_DRES: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        N: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused backward for residual add + RMSNorm: dz = dx = d_res_in = d_norm + d_res_out."""
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        z = tl.load(z_ptr + row * stride_z + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        z_hat = z * rstd
        if COMPUTE_DW:
            tl.store(dw_partial_ptr + row * N + offs, dy * z_hat, mask=mask)

        g = dy * w
        c = tl.sum(g * z_hat, axis=0) * (1.0 / N)
        dz = rstd * (g - z_hat * c)
        if HAS_DRES:
            dres = tl.load(dres_out_ptr + row * stride_dres + offs, mask=mask, other=0.0).to(tl.float32)
            dz = dz + dres
        tl.store(dz_ptr + row * stride_dz + offs, dz, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(gate_ptr, up_ptr, dout_ptr, dgate_ptr, dup_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_ptr + offs, dout * u * dsilu, mask=mask)
        tl.store(dup_ptr + offs, dout * silu, mask=mask)

    @triton.jit
    def _weighted_flow_mse_fwd_bwd_kernel(
        v_ptr,
        u_ptr,
        w_ptr,
        denom_ptr,
        loss_partial_ptr,
        grad_ptr,
        n_elements,
        stride_b,
        BLOCK: tl.constexpr,
    ):
        """Fused weighted MSE without GPU-CPU sync: denom_ptr holds sum(w) * stride_b on device."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        b_idx = offs // stride_b
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + b_idx, mask=mask, other=0.0).to(tl.float32)
        denom = tl.load(denom_ptr).to(tl.float32)
        inv_denom = 1.0 / denom
        diff = v - u
        sq = w * diff * diff * inv_denom
        tl.store(loss_partial_ptr + pid, tl.sum(tl.where(mask, sq, 0.0), axis=0))
        tl.store(grad_ptr + offs, (2.0 * inv_denom) * w * diff, mask=mask)


# ---------------------------------------------------------------------------
# Zero-Graph-Break @torch.library.custom_op Registrations (torch.compile safe)
# ---------------------------------------------------------------------------

_CUSTOM_OPS_REGISTERED = False


def _register_custom_ops() -> None:
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED or not _TRITON_AVAILABLE or not hasattr(torch.library, "custom_op"):
        return
    _CUSTOM_OPS_REGISTERED = True

    # ---- 1. Single-tensor RoPE ------------------------------------------------

    @torch.library.custom_op("vam::rope_fwd", mutates_args=())
    def _rope_fwd_op(x: Tensor, positions: Tensor, max_wavelength: float) -> Tensor:
        B, L, H, D = x.shape
        d_half = D // 2
        x_c = x.contiguous()
        pos_c = positions.contiguous()
        out = torch.empty_like(x_c)
        _rope_token_kernel[(B * L,)](
            x_c,
            pos_c,
            out,
            x_c.stride(0),
            x_c.stride(1),
            x_c.stride(2),
            x_c.stride(3),
            pos_c.stride(0),
            pos_c.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            L,
            H=H,
            BLOCK_H=triton.next_power_of_2(H),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            LOG_MAX_WL=float(math.log(max_wavelength)),
            SIGN=1,
        )
        return out

    @_rope_fwd_op.register_fake
    def _rope_fwd_fake(x: Tensor, positions: Tensor, max_wavelength: float) -> Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("vam::rope_bwd", mutates_args=())
    def _rope_bwd_op(grad_out: Tensor, positions: Tensor, max_wavelength: float) -> Tensor:
        B, L, H, D = grad_out.shape
        d_half = D // 2
        go_c = grad_out.contiguous()
        pos_c = positions.contiguous()
        gx = torch.empty_like(go_c)
        _rope_token_kernel[(B * L,)](
            go_c,
            pos_c,
            gx,
            go_c.stride(0),
            go_c.stride(1),
            go_c.stride(2),
            go_c.stride(3),
            pos_c.stride(0),
            pos_c.stride(1),
            gx.stride(0),
            gx.stride(1),
            gx.stride(2),
            gx.stride(3),
            L,
            H=H,
            BLOCK_H=triton.next_power_of_2(H),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            LOG_MAX_WL=float(math.log(max_wavelength)),
            SIGN=-1,
        )
        return gx

    @_rope_bwd_op.register_fake
    def _rope_bwd_fake(grad_out: Tensor, positions: Tensor, max_wavelength: float) -> Tensor:
        return torch.empty_like(grad_out)

    def _rope_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        _, positions, max_wavelength = inputs
        ctx.save_for_backward(positions)
        ctx.max_wavelength = max_wavelength

    def _rope_bwd(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        (positions,) = ctx.saved_tensors
        return torch.ops.vam.rope_bwd(grad_out, positions, ctx.max_wavelength), None, None

    _rope_fwd_op.register_autograd(_rope_bwd, setup_context=_rope_setup)

    # ---- 2. Fused Q+K RoPE ----------------------------------------------------

    @torch.library.custom_op("vam::qk_rope_fwd", mutates_args=())
    def _qk_rope_fwd_op(
        q: Tensor, k: Tensor, positions: Tensor, max_wavelength: float
    ) -> tuple[Tensor, Tensor]:
        B, L, H_q, D = q.shape
        H_k = k.shape[2]
        d_half = D // 2
        q_c = q.contiguous()
        k_c = k.contiguous()
        pos_c = positions.contiguous()
        oq = torch.empty_like(q_c)
        ok = torch.empty_like(k_c)
        _fused_qk_rope_kernel[(B * L,)](
            q_c,
            k_c,
            pos_c,
            oq,
            ok,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            pos_c.stride(0),
            pos_c.stride(1),
            oq.stride(0),
            oq.stride(1),
            oq.stride(2),
            oq.stride(3),
            ok.stride(0),
            ok.stride(1),
            ok.stride(2),
            ok.stride(3),
            L,
            H_Q=H_q,
            BLOCK_HQ=triton.next_power_of_2(H_q),
            H_K=H_k,
            BLOCK_HK=triton.next_power_of_2(H_k),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            LOG_MAX_WL=float(math.log(max_wavelength)),
            SIGN=1,
        )
        return oq, ok

    @_qk_rope_fwd_op.register_fake
    def _qk_rope_fwd_fake(
        q: Tensor, k: Tensor, positions: Tensor, max_wavelength: float
    ) -> tuple[Tensor, Tensor]:
        return torch.empty_like(q), torch.empty_like(k)

    @torch.library.custom_op("vam::qk_rope_bwd", mutates_args=())
    def _qk_rope_bwd_op(
        dq: Tensor, dk: Tensor, positions: Tensor, max_wavelength: float
    ) -> tuple[Tensor, Tensor]:
        B, L, H_q, D = dq.shape
        H_k = dk.shape[2]
        d_half = D // 2
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        pos_c = positions.contiguous()
        gq = torch.empty_like(dq_c)
        gk = torch.empty_like(dk_c)
        _fused_qk_rope_kernel[(B * L,)](
            dq_c,
            dk_c,
            pos_c,
            gq,
            gk,
            dq_c.stride(0),
            dq_c.stride(1),
            dq_c.stride(2),
            dq_c.stride(3),
            dk_c.stride(0),
            dk_c.stride(1),
            dk_c.stride(2),
            dk_c.stride(3),
            pos_c.stride(0),
            pos_c.stride(1),
            gq.stride(0),
            gq.stride(1),
            gq.stride(2),
            gq.stride(3),
            gk.stride(0),
            gk.stride(1),
            gk.stride(2),
            gk.stride(3),
            L,
            H_Q=H_q,
            BLOCK_HQ=triton.next_power_of_2(H_q),
            H_K=H_k,
            BLOCK_HK=triton.next_power_of_2(H_k),
            D_HALF=d_half,
            BLOCK_D=triton.next_power_of_2(d_half),
            LOG_MAX_WL=float(math.log(max_wavelength)),
            SIGN=-1,
        )
        return gq, gk

    @_qk_rope_bwd_op.register_fake
    def _qk_rope_bwd_fake(
        dq: Tensor, dk: Tensor, positions: Tensor, max_wavelength: float
    ) -> tuple[Tensor, Tensor]:
        return torch.empty_like(dq), torch.empty_like(dk)

    def _qk_rope_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
        q, k, positions, max_wavelength = inputs
        ctx.save_for_backward(positions)
        ctx.max_wavelength = max_wavelength
        ctx.q_shape = q.shape
        ctx.k_shape = k.shape
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype

    def _qk_rope_bwd(
        ctx: Any, dq: Tensor | None, dk: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        (positions,) = ctx.saved_tensors
        if dq is not None and dk is not None:
            gq, gk = torch.ops.vam.qk_rope_bwd(dq, dk, positions, ctx.max_wavelength)
            return gq, gk, None, None
        gq = torch.ops.vam.rope_bwd(dq, positions, ctx.max_wavelength) if dq is not None else None
        gk = torch.ops.vam.rope_bwd(dk, positions, ctx.max_wavelength) if dk is not None else None
        return gq, gk, None, None

    _qk_rope_fwd_op.register_autograd(_qk_rope_bwd, setup_context=_qk_rope_setup)

    # ---- 3. Prefix-Causal / Unmasked GQA FlashAttention-2 ---------------------

    @torch.library.custom_op("vam::flash_attn_fwd", mutates_args=())
    def _flash_attn_fwd_op(
        q: Tensor, k: Tensor, v: Tensor, prefix_len: int, sm_scale: float
    ) -> tuple[Tensor, Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        B, L_q, H_q, D = q_c.shape
        _, L_k, H_kv, _ = k_c.shape
        gqa_group = H_q // H_kv

        out = torch.empty_like(q_c)
        lse = torch.empty((B, H_q, L_q), device=q_c.device, dtype=torch.float32)

        block_m = 16 if L_q <= 16 else 32
        block_n = 16 if L_k <= 16 else 32
        is_prefix_causal = prefix_len >= 0

        grid = (triton.cdiv(L_q, block_m), B * H_q)
        _flash_attn_fwd_kernel[grid](
            q_c,
            k_c,
            v_c,
            out,
            lse,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            L_q,
            L_k,
            prefix_len,
            sm_scale,
            H_Q=H_q,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_PREFIX_CAUSAL=is_prefix_causal,
            num_warps=4,
            num_stages=2,
        )
        return out, lse

    @_flash_attn_fwd_op.register_fake
    def _flash_attn_fwd_fake(
        q: Tensor, k: Tensor, v: Tensor, prefix_len: int, sm_scale: float
    ) -> tuple[Tensor, Tensor]:
        B, L_q, H_q, _ = q.shape
        return torch.empty_like(q), torch.empty((B, H_q, L_q), device=q.device, dtype=torch.float32)

    @torch.library.custom_op("vam::flash_attn_bwd", mutates_args=())
    def _flash_attn_bwd_op(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        grad_out: Tensor,
        lse: Tensor,
        prefix_len: int,
        sm_scale: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        o_c = out.contiguous()
        do_c = grad_out.contiguous()
        lse_c = lse.contiguous()
        B, L_q, H_q, D = q_c.shape
        _, L_k, H_kv, _ = k_c.shape
        gqa_group = H_q // H_kv

        block_m = 16 if L_q <= 16 else 32
        block_n = 16 if L_k <= 16 else 32
        is_prefix_causal = prefix_len >= 0

        delta = torch.empty((B, H_q, L_q), device=q_c.device, dtype=torch.float32)
        _flash_attn_bwd_preprocess_kernel[(triton.cdiv(L_q, block_m), B * H_q)](
            o_c,
            do_c,
            delta,
            o_c.stride(0),
            o_c.stride(1),
            o_c.stride(2),
            o_c.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            delta.stride(0),
            delta.stride(1),
            delta.stride(2),
            L_q,
            H_Q=H_q,
            HEAD_DIM=D,
            BLOCK_M=block_m,
            num_warps=4,
        )

        dq = torch.empty_like(q_c)
        _flash_attn_bwd_dq_kernel[(triton.cdiv(L_q, block_m), B * H_q)](
            q_c,
            k_c,
            v_c,
            do_c,
            lse_c,
            delta,
            dq,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            lse_c.stride(0),
            lse_c.stride(1),
            lse_c.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dq.stride(3),
            L_q,
            L_k,
            prefix_len,
            sm_scale,
            H_Q=H_q,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_PREFIX_CAUSAL=is_prefix_causal,
            num_warps=4,
            num_stages=2,
        )

        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        _flash_attn_bwd_dkdv_kernel[(triton.cdiv(L_k, block_n), B * H_kv)](
            q_c,
            k_c,
            v_c,
            do_c,
            lse_c,
            delta,
            dk,
            dv,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            q_c.stride(3),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            k_c.stride(3),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            v_c.stride(3),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            do_c.stride(3),
            lse_c.stride(0),
            lse_c.stride(1),
            lse_c.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dk.stride(3),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            dv.stride(3),
            L_q,
            L_k,
            prefix_len,
            sm_scale,
            H_KV=H_kv,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            IS_PREFIX_CAUSAL=is_prefix_causal,
            num_warps=4,
            num_stages=2,
        )
        return dq, dk, dv

    @_flash_attn_bwd_op.register_fake
    def _flash_attn_bwd_fake(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        grad_out: Tensor,
        lse: Tensor,
        prefix_len: int,
        sm_scale: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _flash_attn_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
        q, k, v, prefix_len, sm_scale = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.prefix_len = prefix_len
        ctx.sm_scale = sm_scale

    def _flash_attn_bwd(
        ctx: Any, grad_out: Tensor, _grad_lse: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, None, None]:
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = torch.ops.vam.flash_attn_bwd(q, k, v, out, grad_out, lse, ctx.prefix_len, ctx.sm_scale)
        return dq, dk, dv, None, None

    _flash_attn_fwd_op.register_autograd(_flash_attn_bwd, setup_context=_flash_attn_setup)

    # ---- 4. Fused Add + RMSNorm ----------------------------------------------

    @torch.library.custom_op("vam::fused_add_rms_norm_fwd", mutates_args=())
    def _fused_add_rms_norm_fwd_op(
        x: Tensor, residual: Tensor, weight: Tensor, eps: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.contiguous().reshape(-1, N)
        r_2d = residual.contiguous().reshape(-1, N)
        M = x_2d.shape[0]
        w_c = weight.contiguous()
        y_2d = torch.empty((M, N), device=x_2d.device, dtype=w_c.dtype)
        z_2d = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x_2d.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _add_rms_norm_fwd_kernel[(M,)](
            x_2d,
            r_2d,
            w_c,
            y_2d,
            z_2d,
            rstd,
            x_2d.stride(0),
            r_2d.stride(0),
            y_2d.stride(0),
            z_2d.stride(0),
            float(eps),
            N=N,
            BLOCK_N=block_n,
        )
        return y_2d.view(orig_shape), z_2d.view(orig_shape), rstd

    @_fused_add_rms_norm_fwd_op.register_fake
    def _fused_add_rms_norm_fwd_fake(
        x: Tensor, residual: Tensor, weight: Tensor, eps: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        M = x.numel() // x.shape[-1]
        y = torch.empty(x.shape, device=x.device, dtype=weight.dtype)
        z = torch.empty_like(x)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        return y, z, rstd

    @torch.library.custom_op("vam::fused_add_rms_norm_bwd", mutates_args=())
    def _fused_add_rms_norm_bwd_op(
        z: Tensor, weight: Tensor, dy: Tensor, d_new_res: Tensor, rstd: Tensor, has_dres: bool
    ) -> tuple[Tensor, Tensor]:
        orig_shape = z.shape
        N = orig_shape[-1]
        z_2d = z.contiguous().reshape(-1, N)
        M = z_2d.shape[0]
        w_c = weight.contiguous()
        dy_2d = dy.contiguous().reshape(M, N)
        dres_2d = d_new_res.contiguous().reshape(M, N) if has_dres else z_2d
        dz_2d = torch.empty((M, N), device=z_2d.device, dtype=z_2d.dtype)
        dw_partial = torch.empty((M, N), device=z_2d.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _add_rms_norm_bwd_kernel[(M,)](
            z_2d,
            w_c,
            dy_2d,
            dres_2d,
            rstd,
            dz_2d,
            dw_partial,
            z_2d.stride(0),
            dy_2d.stride(0),
            dres_2d.stride(0),
            dz_2d.stride(0),
            HAS_DRES=has_dres,
            COMPUTE_DW=True,
            N=N,
            BLOCK_N=block_n,
        )
        dw = dw_partial.sum(dim=0).to(w_c.dtype)
        return dz_2d.view(orig_shape), dw

    @_fused_add_rms_norm_bwd_op.register_fake
    def _fused_add_rms_norm_bwd_fake(
        z: Tensor, weight: Tensor, dy: Tensor, d_new_res: Tensor, rstd: Tensor, has_dres: bool
    ) -> tuple[Tensor, Tensor]:
        return torch.empty_like(z), torch.empty_like(weight)

    @torch.library.custom_op("vam::fused_add_rms_norm_bwd_nodw", mutates_args=())
    def _fused_add_rms_norm_bwd_nodw_op(
        z: Tensor, weight: Tensor, dy: Tensor, d_new_res: Tensor, rstd: Tensor, has_dres: bool
    ) -> Tensor:
        orig_shape = z.shape
        N = orig_shape[-1]
        z_2d = z.contiguous().reshape(-1, N)
        M = z_2d.shape[0]
        w_c = weight.contiguous()
        dy_2d = dy.contiguous().reshape(M, N)
        dres_2d = d_new_res.contiguous().reshape(M, N) if has_dres else z_2d
        dz_2d = torch.empty((M, N), device=z_2d.device, dtype=z_2d.dtype)
        block_n = triton.next_power_of_2(N)
        _add_rms_norm_bwd_kernel[(M,)](
            z_2d,
            w_c,
            dy_2d,
            dres_2d,
            rstd,
            dz_2d,
            dz_2d,  # unused because COMPUTE_DW=False
            z_2d.stride(0),
            dy_2d.stride(0),
            dres_2d.stride(0),
            dz_2d.stride(0),
            HAS_DRES=has_dres,
            COMPUTE_DW=False,
            N=N,
            BLOCK_N=block_n,
        )
        return dz_2d.view(orig_shape)

    @_fused_add_rms_norm_bwd_nodw_op.register_fake
    def _fused_add_rms_norm_bwd_nodw_fake(
        z: Tensor, weight: Tensor, dy: Tensor, d_new_res: Tensor, rstd: Tensor, has_dres: bool
    ) -> Tensor:
        return torch.empty_like(z)

    def _fused_add_rms_norm_setup(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        x, residual, weight, _ = inputs
        _, z, rstd = output
        ctx.save_for_backward(z, weight, rstd)
        ctx.x_dtype = x.dtype
        ctx.res_dtype = residual.dtype

    def _fused_add_rms_norm_bwd(
        ctx: Any, dy: Tensor | None, d_new_res: Tensor | None, _d_rstd: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor | None, None]:
        z, weight, rstd = ctx.saved_tensors
        dy_t = dy if dy is not None else torch.zeros_like(z, dtype=weight.dtype)
        has_dres = d_new_res is not None
        dres_t = d_new_res if has_dres else z
        if ctx.needs_input_grad[2]:
            dz, dw = torch.ops.vam.fused_add_rms_norm_bwd(z, weight, dy_t, dres_t, rstd, has_dres)
        else:
            dz = torch.ops.vam.fused_add_rms_norm_bwd_nodw(z, weight, dy_t, dres_t, rstd, has_dres)
            dw = None
        dx = dz if dz.dtype == ctx.x_dtype else dz.to(ctx.x_dtype)
        dr = dz if dz.dtype == ctx.res_dtype else dz.to(ctx.res_dtype)
        return dx, dr, dw, None

    _fused_add_rms_norm_fwd_op.register_autograd(
        _fused_add_rms_norm_bwd, setup_context=_fused_add_rms_norm_setup
    )

    # ---- 5. SwiGLU -----------------------------------------------------------

    @torch.library.custom_op("vam::swiglu_fwd", mutates_args=())
    def _swiglu_fwd_op(gate: Tensor, up: Tensor) -> Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        n_el = g_c.numel()
        block = 1024
        _swiglu_fwd_kernel[(triton.cdiv(n_el, block),)](g_c, u_c, out, n_el, BLOCK=block)
        return out

    @_swiglu_fwd_op.register_fake
    def _swiglu_fwd_fake(gate: Tensor, up: Tensor) -> Tensor:
        return torch.empty_like(gate)

    @torch.library.custom_op("vam::swiglu_bwd", mutates_args=())
    def _swiglu_bwd_op(gate: Tensor, up: Tensor, dout: Tensor) -> tuple[Tensor, Tensor]:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        do_c = dout.contiguous()
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        n_el = g_c.numel()
        block = 1024
        _swiglu_bwd_kernel[(triton.cdiv(n_el, block),)](g_c, u_c, do_c, dg, du, n_el, BLOCK=block)
        return dg, du

    @_swiglu_bwd_op.register_fake
    def _swiglu_bwd_fake(gate: Tensor, up: Tensor, dout: Tensor) -> tuple[Tensor, Tensor]:
        return torch.empty_like(gate), torch.empty_like(up)

    def _swiglu_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        gate, up = inputs
        ctx.save_for_backward(gate, up)

    def _swiglu_bwd(ctx: Any, dout: Tensor) -> tuple[Tensor, Tensor]:
        gate, up = ctx.saved_tensors
        return torch.ops.vam.swiglu_bwd(gate, up, dout)

    _swiglu_fwd_op.register_autograd(_swiglu_bwd, setup_context=_swiglu_setup)

    # ---- 6. Weighted Flow MSE (zero GPU-CPU sync) ----------------------------

    @torch.library.custom_op("vam::weighted_flow_mse_fwd", mutates_args=())
    def _weighted_flow_mse_fwd_op(
        v_pred: Tensor, u_target: Tensor, sample_weights: Tensor
    ) -> tuple[Tensor, Tensor]:
        v_c = v_pred.contiguous()
        u_c = u_target.contiguous()
        B = v_c.shape[0]
        stride_b = v_c.numel() // B
        w_c = sample_weights.contiguous().reshape(B).to(device=v_c.device, dtype=torch.float32)
        denom = (w_c.sum().clamp_min(1e-6) * float(stride_b)).reshape(1)
        n_el = v_c.numel()
        block = 1024
        n_blocks = triton.cdiv(n_el, block)
        loss_partial = torch.empty((n_blocks,), device=v_c.device, dtype=torch.float32)
        grad_v = torch.empty_like(v_c)
        _weighted_flow_mse_fwd_bwd_kernel[(n_blocks,)](
            v_c,
            u_c,
            w_c,
            denom,
            loss_partial,
            grad_v,
            n_el,
            stride_b,
            BLOCK=block,
        )
        return loss_partial.sum(), grad_v

    @_weighted_flow_mse_fwd_op.register_fake
    def _weighted_flow_mse_fwd_fake(
        v_pred: Tensor, u_target: Tensor, sample_weights: Tensor
    ) -> tuple[Tensor, Tensor]:
        return torch.empty((), device=v_pred.device, dtype=torch.float32), torch.empty_like(v_pred)

    def _weighted_flow_mse_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
        _, grad_v = output
        ctx.save_for_backward(grad_v)

    def _weighted_flow_mse_bwd(
        ctx: Any, grad_out: Tensor, _grad_gv: Tensor | None
    ) -> tuple[Tensor, None, None]:
        (grad_v,) = ctx.saved_tensors
        return grad_v * grad_out.to(grad_v.dtype), None, None

    _weighted_flow_mse_fwd_op.register_autograd(
        _weighted_flow_mse_bwd, setup_context=_weighted_flow_mse_setup
    )


_register_custom_ops()


# ---------------------------------------------------------------------------
# Legacy RMSNorm Autograd Function (kept for direct calls)
# ---------------------------------------------------------------------------


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> Tensor:
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.contiguous().reshape(-1, N)
        M = x_2d.shape[0]
        w_c = weight.contiguous()
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        _rms_norm_fwd_kernel[(M,)](
            x_2d,
            w_c,
            y_2d,
            rstd,
            x_2d.stride(0),
            y_2d.stride(0),
            float(eps),
            N=N,
            BLOCK_N=block_n,
        )
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: Tensor) -> tuple[Tensor, Tensor | None, None]:
        x_2d, w_c, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        dy_2d = dy.contiguous().reshape(M, N)
        dx_2d = torch.empty_like(x_2d)
        compute_dw = bool(ctx.needs_input_grad[1])
        dw_partial = torch.empty((M, N), device=x_2d.device, dtype=torch.float32) if compute_dw else dx_2d
        block_n = triton.next_power_of_2(N)
        _rms_norm_bwd_dx_kernel[(M,)](
            x_2d,
            w_c,
            dy_2d,
            rstd,
            dx_2d,
            dw_partial,
            x_2d.stride(0),
            dy_2d.stride(0),
            dx_2d.stride(0),
            COMPUTE_DW=compute_dw,
            N=N,
            BLOCK_N=block_n,
        )
        dw = dw_partial.sum(dim=0).to(w_c.dtype) if compute_dw else None
        return dx_2d.view(ctx.orig_shape), dw, None


# ---------------------------------------------------------------------------
# Public API (CUDA Triton Custom Ops + Exact CPU/MPS PyTorch Fallbacks)
# ---------------------------------------------------------------------------


def triton_apply_rope(x: Tensor, positions: Tensor, max_wavelength: float = 10_000.0) -> Tensor:
    """Drop-in fused Triton RoPE for ``x: [B, L, H, D]``, ``positions: [B, L]``."""
    if (
        _CUSTOM_OPS_REGISTERED
        and triton_available()
        and x.is_cuda
        and positions.is_cuda
        and x.shape[-1] <= 512
        and x.shape[-2] <= 64
    ):
        return torch.ops.vam.rope_fwd(x, positions, float(max_wavelength))
    d_half = x.shape[-1] // 2
    dtype = x.dtype
    x_f = x.to(torch.float32)
    freq_exp = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=x.device)
    radians = positions[..., None].to(torch.float32) / (max_wavelength**freq_exp)[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = x_f.split(d_half, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


def triton_apply_qk_rope(
    q: Tensor, k: Tensor, positions: Tensor, max_wavelength: float = 10_000.0
) -> tuple[Tensor, Tensor]:
    """Fused Q+K Triton RoPE for ``q: [B, L, H_q, D]``, ``k: [B, L, H_k, D]``, ``positions: [B, L]``."""
    if (
        _CUSTOM_OPS_REGISTERED
        and triton_available()
        and q.is_cuda
        and k.is_cuda
        and positions.is_cuda
        and q.shape[-1] == k.shape[-1]
        and q.shape[-1] <= 512
        and q.shape[-2] <= 64
        and k.shape[-2] <= 64
    ):
        return torch.ops.vam.qk_rope_fwd(q, k, positions, float(max_wavelength))
    return (
        triton_apply_rope(q, positions, max_wavelength=max_wavelength),
        triton_apply_rope(k, positions, max_wavelength=max_wavelength),
    )


def triton_prefix_causal_flash_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    prefix_len: int = -1,
    sm_scale: float | None = None,
) -> Tensor:
    """Custom Triton FlashAttention-2 (fwd + bwd) with native GQA on ``[B, L, H, D]`` tensors.

    Args:
        q: ``[B, L_q, H_q, D]`` query tensor.
        k: ``[B, L_k, H_kv, D]`` key tensor (``H_q % H_kv == 0``).
        v: ``[B, L_k, H_kv, D]`` value tensor.
        prefix_len: If ``< 0``, full unmasked attention. If ``>= 0``, query ``i`` attends to
            keys ``j <= prefix_len + i`` (SmolVLA prefix-bidirectional + suffix-causal mask).
        sm_scale: Softmax scale; defaults to ``D ** -0.5``.
    """
    D = q.shape[-1]
    scale = float(D**-0.5) if sm_scale is None else float(sm_scale)
    if (
        _CUSTOM_OPS_REGISTERED
        and triton_available()
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and D in (32, 64, 128)
        and q.shape[2] % k.shape[2] == 0
    ):
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)
        out, _ = torch.ops.vam.flash_attn_fwd(q, k, v, int(prefix_len), scale)
        return out

    # Exact PyTorch reference fallback (CPU/MPS or unsupported head_dim)
    B, L_q, H_q, _ = q.shape
    _, L_k, H_kv, _ = k.shape
    gqa = H_q // H_kv
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    if gqa > 1:
        k_t = k_t.repeat_interleave(gqa, dim=1)
        v_t = v_t.repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q_t.float(), k_t.float().transpose(-2, -1)) * scale
    if prefix_len >= 0:
        qi = torch.arange(L_q, device=q.device)[:, None]
        kj = torch.arange(L_k, device=q.device)[None, :]
        mask = kj <= (prefix_len + qi)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(v_t.dtype)
    return torch.matmul(probs, v_t).transpose(1, 2).contiguous()


def triton_rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Drop-in fused Triton RMSNorm."""
    if triton_available() and x.is_cuda and weight.is_cuda and x.shape[-1] <= 8192:
        return _TritonRMSNormFn.apply(x, weight, float(eps))
    orig_dtype = x.dtype
    x_f = x.to(torch.float32)
    var = x_f.pow(2).mean(-1, keepdim=True)
    return weight * (x_f * torch.rsqrt(var + eps)).to(orig_dtype)


def triton_fused_add_rms_norm(
    x: Tensor, residual: Tensor, weight: Tensor, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    """Fused residual add + RMSNorm (fwd + bwd, zero graph breaks): returns ``(norm(x + res) * w, x + res)``."""
    if (
        _CUSTOM_OPS_REGISTERED
        and triton_available()
        and x.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and x.shape[-1] <= 8192
    ):
        y, new_res, _ = torch.ops.vam.fused_add_rms_norm_fwd(x, residual, weight, float(eps))
        return y, new_res
    new_res = x + residual
    w = weight
    if hasattr(F, "rms_norm"):
        inp = new_res.to(w.dtype) if new_res.dtype != w.dtype else new_res
        return F.rms_norm(inp, (w.shape[0],), w, float(eps)), new_res
    z_f = new_res.to(torch.float32)
    y = (z_f * torch.rsqrt(z_f.pow(2).mean(-1, keepdim=True) + eps)).to(w.dtype) * w
    return y, new_res


def triton_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Drop-in fused Triton ``silu(gate) * up`` (zero graph breaks)."""
    if _CUSTOM_OPS_REGISTERED and triton_available() and gate.is_cuda and up.is_cuda:
        return torch.ops.vam.swiglu_fwd(gate, up)
    return F.silu(gate) * up


def triton_weighted_flow_mse(v_pred: Tensor, u_target: Tensor, sample_weights: Tensor) -> Tensor:
    """Drop-in fused Triton sample-weighted flow-matching MSE loss (zero GPU-CPU sync)."""
    if _CUSTOM_OPS_REGISTERED and triton_available() and v_pred.is_cuda and u_target.is_cuda:
        loss, _ = torch.ops.vam.weighted_flow_mse_fwd(v_pred, u_target, sample_weights)
        return loss
    w = sample_weights.to(device=v_pred.device, dtype=torch.float32).reshape(-1, *([1] * (v_pred.ndim - 1)))
    sq = (v_pred.float() - u_target.float()).pow(2)
    return (sq * w).sum() / (w.sum().clamp_min(1e-6) * (v_pred.numel() // v_pred.shape[0]))


def patch_model_with_triton_kernels(model: nn.Module, *, patch_mlp: bool | None = None) -> dict[str, int]:
    """Patch LlamaRMSNorm (and optionally LlamaMLP SwiGLU) in-place with fused CUDA/Triton ops.

    Preserves 100% of parameter names, shapes, and ``state_dict`` compatibility.
    """
    counts = {"fused_rms_norm": 0, "triton_swiglu": 0}
    use_triton = triton_available()
    has_f_rms = torch.cuda.is_available() and hasattr(F, "rms_norm")
    if not use_triton and not has_f_rms:
        return counts
    if patch_mlp is None:
        patch_mlp = use_triton and (os.environ.get("LEROBOT_TRITON_SWIGLU", "0") != "0")
    else:
        patch_mlp = bool(patch_mlp and use_triton)
    for mod in model.modules():
        cls_name = type(mod).__name__
        eps_attr = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
        if has_f_rms and "RMSNorm" in cls_name and eps_attr is not None and hasattr(mod, "weight"):
            eps = float(eps_attr)

            def _make_rms_fwd(m: nn.Module, e: float):
                def _fwd(hidden_states: Tensor) -> Tensor:
                    w = m.weight
                    if w is not None:
                        if hidden_states.dtype != w.dtype:
                            hidden_states = hidden_states.to(w.dtype)
                        return F.rms_norm(hidden_states, (w.shape[0],), w, e)
                    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, e)

                return _fwd

            mod.forward = _make_rms_fwd(mod, eps)  # type: ignore[method-assign]
            counts["fused_rms_norm"] += 1
        elif (
            patch_mlp
            and cls_name == "LlamaMLP"
            and hasattr(mod, "gate_proj")
            and hasattr(mod, "up_proj")
            and hasattr(mod, "down_proj")
        ):

            def _make_mlp_fwd(m: nn.Module):
                def _fwd(x: Tensor) -> Tensor:
                    return m.down_proj(triton_swiglu(m.gate_proj(x), m.up_proj(x)))

                return _fwd

            mod.forward = _make_mlp_fwd(mod)  # type: ignore[method-assign]
            counts["triton_swiglu"] += 1
    return counts
