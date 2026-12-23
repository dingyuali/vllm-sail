# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 QK normalization, NeoX RoPE and BF16 paged KV insertion."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _partial_rope(
    y,
    t,
    t_mask,
    tm,
    positions_ptr,
    cos_sin_ptr,
    cache_stride,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr = False,
):
    """Apply partial NeoX RoPE using a register flip for the paired values."""
    GROUPS: tl.constexpr = BLOCK_D // ROT_DIM
    d = tl.arange(0, BLOCK_D)
    y4 = tl.reshape(y, (BLOCK_T, GROUPS, 2, HALF_ROT))
    partner_y = tl.reshape(tl.flip(y4, 2), (BLOCK_T, BLOCK_D))

    position = tl.load(positions_ptr + t, mask=t_mask, other=0).to(tl.int64)
    cache_row = cos_sin_ptr + position[:, None] * cache_stride
    j = tl.arange(0, HALF_ROT)[None, :]
    cos_j = tl.load(cache_row + j, mask=tm, other=0.0).to(tl.float32)
    sin_j = tl.load(cache_row + HALF_ROT + j, mask=tm, other=0.0).to(tl.float32)
    # [t, g, h, j] -> cos_j[t, j] is independent of g and h, which is
    # exactly cos[d] = cache[d % HALF_ROT] and
    # sin[d] = cache[HALF_ROT + d % HALF_ROT].  The shape tuple has to be
    # spelled inline: binding it to a local name first made Triton's parser
    # hand broadcast_to something it read as a tensor.
    cos = tl.reshape(
        tl.broadcast_to(cos_j[:, None, None, :], (BLOCK_T, GROUPS, 2, HALF_ROT)),
        (BLOCK_T, BLOCK_D),
    )
    sin = tl.reshape(
        tl.broadcast_to(sin_j[:, None, None, :], (BLOCK_T, GROUPS, 2, HALF_ROT)),
        (BLOCK_T, BLOCK_D),
    )

    rotated = (d < ROT_DIM)[None, :] & tm
    sign = tl.where(d < HALF_ROT, -1.0, 1.0)[None, :]
    if EXPLICIT_FMA:
        return tl.where(rotated, tl.fma(sign * partner_y, sin, y * cos), y)
    return tl.where(rotated, y * cos + sign * partner_y * sin, y)


@triton.jit
def _neox_partial_rope_gather(
    y,
    qkv_ptr,
    weight_ptr,
    positions_ptr,
    cos_sin_ptr,
    col,
    qkv_row_stride,
    rstd,
    t,
    t_mask,
    tm,
    d,
    cache_stride,
    ROT_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr = False,
):
    """Reload the paired value when the rotary width does not divide the tile."""
    rot = d < ROT_DIM
    first = d < HALF_ROT
    # NEOX pairs lane d with d + HALF_ROT in the first half and with
    # d - HALF_ROT in the second, and cos/sin for both halves live at
    # index d % HALF_ROT (cos) and HALF_ROT + d % HALF_ROT (sin).
    partner_d = tl.where(first, d + HALF_ROT, d - HALF_ROT)
    cache_j = tl.where(first, d, d - HALF_ROT)
    sign = tl.where(first, -1.0, 1.0)[None, :]
    pm = tm & rot[None, :]

    partner_x = tl.load(
        qkv_ptr + t[:, None] * qkv_row_stride + col + partner_d[None, :],
        mask=pm,
        other=0.0,
    ).to(tl.float32)
    partner_w = tl.load(weight_ptr + partner_d, mask=rot, other=0.0)
    # Same rounding rule as the caller applies to y: fp32 through the norm,
    # one rounding to the activation dtype before the rotation products.
    partner = (
        (partner_x * rstd * (partner_w.to(tl.float32) + WEIGHT_OFFSET)[None, :])
        .to(qkv_ptr.dtype.element_ty)
        .to(tl.float32)
    )

    position = tl.load(positions_ptr + t, mask=t_mask, other=0).to(tl.int64)
    cache_row = cos_sin_ptr + position[:, None] * cache_stride
    cos = tl.load(cache_row + cache_j[None, :], mask=pm, other=0.0).to(tl.float32)
    sin = tl.load(cache_row + HALF_ROT + cache_j[None, :], mask=pm, other=0.0).to(
        tl.float32
    )
    if EXPLICIT_FMA:
        return tl.where(pm, tl.fma(sign * partner, sin, y * cos), y)
    return tl.where(pm, y * cos + sign * partner * sin, y)


@triton.jit
def _gemma_norm_partial_rope(
    x,
    qkv_ptr,
    weight_ptr,
    positions_ptr,
    cos_sin_ptr,
    col,
    qkv_row_stride,
    t,
    t_mask,
    tm,
    d,
    cache_stride,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    ROT_DIVIDES: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr = False,
):
    """Normalize one head and round to the activation dtype before RoPE."""
    weight = tl.load(weight_ptr + d, mask=d < HEAD_DIM, other=0.0)
    ss = tl.sum(x * x, axis=1)
    if EXPLICIT_FMA:
        rstd = tl.rsqrt(tl.fma(ss, 1.0 / HEAD_DIM, EPS))[:, None]
    else:
        rstd = tl.rsqrt(ss / HEAD_DIM + EPS)[:, None]
    y = x * rstd * (weight.to(tl.float32) + WEIGHT_OFFSET)[None, :]
    # Round once before rotating, the way ir.ops.rms_norm hands a bf16
    # tensor to rotary_embedding.  Skipping it would leave the whole
    # epilogue in fp32 and drift further from the unfused result.
    y = y.to(qkv_ptr.dtype.element_ty).to(tl.float32)
    if ROT_DIM > 0:
        if ROT_DIVIDES:
            y = _partial_rope(
                y,
                t,
                t_mask,
                tm,
                positions_ptr,
                cos_sin_ptr,
                cache_stride,
                BLOCK_T,
                BLOCK_D,
                ROT_DIM,
                HALF_ROT,
                EXPLICIT_FMA,
            )
        else:
            y = _neox_partial_rope_gather(
                y,
                qkv_ptr,
                weight_ptr,
                positions_ptr,
                cos_sin_ptr,
                col,
                qkv_row_stride,
                rstd,
                t,
                t_mask,
                tm,
                d,
                cache_stride,
                ROT_DIM,
                HALF_ROT,
                WEIGHT_OFFSET,
                EXPLICIT_FMA,
            )
    return y


def _tensor_version(tensor: torch.Tensor) -> int | None:
    try:
        return tensor._version
    except (AttributeError, RuntimeError):
        return None


def cached_inv_scale(
    scale: torch.Tensor | None,
) -> tuple[torch.Tensor | None, bool]:
    """Return ``(inv_scale, True)`` using a version-keyed cache when safe.

    Contract: intended for static per-layer FP8 KV scales (e.g. vLLM
    ``_k_scale`` / ``_v_scale``) that remain fixed for the lifetime of a
    captured CUDA graph. If a scale tensor is mutated in place after capture,
    callers must recapture any graph that consumed the cached reciprocal
    tensor (Python-side ``_version`` checks only run on eager/recapture calls).
    Avoids allocating or mutating tensors during CUDA graph capture on a cache
    miss, and bypasses caching on inference-mode tensors without ``_version``.
    """
    if scale is None:
        return None, False
    version = _tensor_version(scale)
    if version is None:
        return scale, False
    cached = getattr(scale, "_sail_inv_scale_cache", None)
    if cached is not None and cached[0] == version and cached[1].device == scale.device:
        return cached[1], True
    if scale.is_cuda and torch.cuda.is_current_stream_capturing():
        return scale, False
    inv = torch.reciprocal(scale)
    try:
        scale._sail_inv_scale_cache = (version, inv)
    except Exception:
        return scale, False
    return inv, True


@triton.jit
def _scatter_kv_head(
    value,
    cache_ptr,
    slot_mapping_ptr,
    head_offset,
    d,
    t,
    t_mask,
    dm,
    block_stride,
    token_stride,
    num_slot_rows,
    BLOCK_SIZE: tl.constexpr,
    scale_ptr=None,
    FP8_KV: tl.constexpr = False,
    SCALE_IS_INV: tl.constexpr = False,
):
    """Scatter one head, skipping negative slots and padded rows."""
    page = tl.load(
        slot_mapping_ptr + t, mask=t_mask & (t < num_slot_rows), other=-1
    ).to(tl.int64)
    valid = (page >= 0)[:, None] & dm
    ptr = (
        cache_ptr
        + (page // BLOCK_SIZE)[:, None] * block_stride
        + (page % BLOCK_SIZE)[:, None] * token_stride
        + head_offset
        + d[None, :]
    )
    if FP8_KV:
        inv_s = tl.load(scale_ptr) if SCALE_IS_INV else 1.0 / tl.load(scale_ptr)
        val = tl.minimum(tl.maximum(value.to(tl.float32) * inv_s, -448.0), 448.0).to(
            tl.float8e4nv
        )
    else:
        val = value.to(cache_ptr.dtype.element_ty)
    tl.store(ptr, val, mask=valid)


@triton.jit
def _qknorm_rope_cache_kernel(
    qkv_ptr,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    q_out_ptr,
    k_out_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    qkv_row_stride,
    cache_stride,
    kc_block_stride,
    kc_token_stride,
    kc_head_stride,
    vc_block_stride,
    vc_token_stride,
    vc_head_stride,
    num_tokens,
    num_slot_rows,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    ROT_DIVIDES: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    slot=None,
    pid_t=None,
    EXPLICIT_FMA: tl.constexpr = False,
    k_scale_ptr=None,
    v_scale_ptr=None,
    FP8_KV: tl.constexpr = False,
    SCALE_IS_INV: tl.constexpr = False,
):
    """Assign each program one Q, K or V head and a tile of tokens."""
    if slot is None:
        slot = tl.program_id(0)
    if pid_t is None:
        pid_t = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_tokens
    tm = t_mask[:, None]
    d = tl.arange(0, BLOCK_D)
    dm = (d < HEAD_DIM)[None, :]
    load_mask = tm & dm

    if slot < NQ:
        col = slot * HEAD_DIM
        x = tl.load(
            qkv_ptr + t[:, None] * qkv_row_stride + col + d[None, :],
            mask=load_mask,
            other=0.0,
        ).to(tl.float32)
        y = _gemma_norm_partial_rope(
            x,
            qkv_ptr,
            q_weight_ptr,
            positions_ptr,
            cos_sin_ptr,
            col,
            qkv_row_stride,
            t,
            t_mask,
            tm,
            d,
            cache_stride,
            BLOCK_T,
            BLOCK_D,
            HEAD_DIM,
            ROT_DIM,
            HALF_ROT,
            ROT_DIVIDES,
            EPS,
            WEIGHT_OFFSET,
            EXPLICIT_FMA,
        )
        tl.store(
            q_out_ptr + t[:, None] * Q_SIZE + col + d[None, :],
            y.to(q_out_ptr.dtype.element_ty),
            mask=load_mask,
        )
    elif slot < NQ + NK:
        head_col = (slot - NQ) * HEAD_DIM
        col = Q_SIZE + head_col
        x = tl.load(
            qkv_ptr + t[:, None] * qkv_row_stride + col + d[None, :],
            mask=load_mask,
            other=0.0,
        ).to(tl.float32)
        y = _gemma_norm_partial_rope(
            x,
            qkv_ptr,
            k_weight_ptr,
            positions_ptr,
            cos_sin_ptr,
            col,
            qkv_row_stride,
            t,
            t_mask,
            tm,
            d,
            cache_stride,
            BLOCK_T,
            BLOCK_D,
            HEAD_DIM,
            ROT_DIM,
            HALF_ROT,
            ROT_DIVIDES,
            EPS,
            WEIGHT_OFFSET,
            EXPLICIT_FMA,
        )
        out = y.to(k_out_ptr.dtype.element_ty)
        tl.store(
            k_out_ptr + t[:, None] * KV_SIZE + head_col + d[None, :],
            out,
            mask=load_mask,
        )
        if WRITE_CACHE:
            _scatter_kv_head(
                out,
                key_cache_ptr,
                slot_mapping_ptr,
                (slot - NQ) * kc_head_stride,
                d,
                t,
                t_mask,
                dm,
                kc_block_stride,
                kc_token_stride,
                num_slot_rows,
                BLOCK_SIZE,
                k_scale_ptr,
                FP8_KV,
                SCALE_IS_INV,
            )
    else:
        head_col = (slot - NQ - NK) * HEAD_DIM
        col = Q_SIZE + KV_SIZE + head_col
        raw = tl.load(
            qkv_ptr + t[:, None] * qkv_row_stride + col + d[None, :],
            mask=load_mask,
            other=0.0,
        )
        if WRITE_CACHE:
            _scatter_kv_head(
                raw,
                value_cache_ptr,
                slot_mapping_ptr,
                (slot - NQ - NK) * vc_head_stride,
                d,
                t,
                t_mask,
                dm,
                vc_block_stride,
                vc_token_stride,
                num_slot_rows,
                BLOCK_SIZE,
                v_scale_ptr,
                FP8_KV,
                SCALE_IS_INV,
            )


def _fused_prepare(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    norm_weight_bias: float,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare Q and K and scatter K/V into the caller-owned cache."""
    rows = qkv.shape[0]
    fp8_kv = key_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    scale_is_inv = False
    ks_arg, vs_arg = k_scale, v_scale
    if fp8_kv:
        inv_k, ok_k = cached_inv_scale(k_scale)
        inv_v, ok_v = cached_inv_scale(v_scale)
        if ok_k and ok_v:
            ks_arg, vs_arg, scale_is_inv = inv_k, inv_v, True
    # Full RoPE pairs two 96-wide halves without reloading partners, and
    # Q-head grouping shares q_weight and cos/sin across adjacent Q heads.
    if rotary_dim == 192 and rows > 0:
        from .sliding_qknorm_rope_cache import (
            sliding_paired,
            sliding_paired_launch_config,
        )

        tile, num_warps, q_group = sliding_paired_launch_config(rows, num_q_heads)
        if triton.cdiv(rows, tile) <= 65535:
            q, k, _ = sliding_paired(
                qkv,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions,
                slot_mapping,
                key_cache,
                value_cache,
                num_q_heads,
                num_kv_heads,
                192,
                rotary_dim,
                eps,
                norm_weight_bias,
                tile=tile,
                k_scale=ks_arg,
                v_scale=vs_arg,
                num_warps=num_warps,
                scale_is_inv=scale_is_inv,
                q_group=q_group,
            )
            return q, k
    q_size, kv_size = num_q_heads * 192, num_kv_heads * 192
    q = qkv.new_empty((rows, q_size))
    k = qkv.new_empty((rows, kv_size))
    kc_in = key_cache.view(torch.float8_e4m3fn) if fp8_kv else key_cache
    vc_in = value_cache.view(torch.float8_e4m3fn) if fp8_kv else value_cache
    _qknorm_rope_cache_kernel[(num_q_heads + 2 * num_kv_heads, rows)](
        qkv,
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        q,
        k,
        kc_in,
        vc_in,
        slot_mapping,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        kc_in.stride(0),
        kc_in.stride(1),
        kc_in.stride(2),
        vc_in.stride(0),
        vc_in.stride(1),
        vc_in.stride(2),
        rows,
        slot_mapping.numel(),
        Q_SIZE=q_size,
        KV_SIZE=kv_size,
        NQ=num_q_heads,
        NK=num_kv_heads,
        HEAD_DIM=192,
        BLOCK_D=256,
        ROT_DIM=rotary_dim,
        HALF_ROT=rotary_dim // 2,
        ROT_DIVIDES=rotary_dim == 64,
        EPS=eps,
        WEIGHT_OFFSET=norm_weight_bias,
        BLOCK_SIZE=key_cache.shape[1],
        WRITE_CACHE=True,
        BLOCK_T=1,
        k_scale_ptr=ks_arg,
        v_scale_ptr=vs_arg,
        FP8_KV=fp8_kv,
        SCALE_IS_INV=scale_is_inv,
        num_warps=1,
    )
    return q, k


def _sm80_launch_config(rows: int, rotary_dim: int) -> tuple[int, int]:
    if rows <= 32:
        return 1, 1
    if rows <= 128:
        return 4, 4
    return (4, 1) if rotary_dim == 64 else (8, 4)


def _fused_prepare_sm80(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    norm_weight_bias: float,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use independent token tiles on 810E, outside the M890 paired launcher."""
    rows = qkv.shape[0]
    tile, warps = _sm80_launch_config(rows, rotary_dim)
    if triton.cdiv(rows, tile) > 65535:
        raise ValueError("SM80 QK token grid exceeds the second launch dimension")
    q_size, kv_size = num_q_heads * 192, num_kv_heads * 192
    q = qkv.new_empty((rows, q_size))
    k = qkv.new_empty((rows, kv_size))
    if not rows:
        return q, k
    _qknorm_rope_cache_kernel[
        (num_q_heads + 2 * num_kv_heads, triton.cdiv(rows, tile))
    ](
        qkv,
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        q,
        k,
        key_cache,
        value_cache,
        slot_mapping,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        rows,
        slot_mapping.numel(),
        Q_SIZE=q_size,
        KV_SIZE=kv_size,
        NQ=num_q_heads,
        NK=num_kv_heads,
        HEAD_DIM=192,
        BLOCK_D=256,
        ROT_DIM=rotary_dim,
        HALF_ROT=rotary_dim // 2,
        ROT_DIVIDES=rotary_dim == 64,
        EPS=eps,
        WEIGHT_OFFSET=norm_weight_bias,
        BLOCK_SIZE=key_cache.shape[1],
        WRITE_CACHE=True,
        BLOCK_T=tile,
        num_warps=warps,
    )
    return q, k


def _fused_prepare_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    norm_weight_bias: float,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        qkv.new_empty((qkv.shape[0], num_q_heads * 192)),
        qkv.new_empty((qkv.shape[0], num_kv_heads * 192)),
    )


_registered = False


def register_ops() -> None:
    """Register the cache mutations before model compilation."""
    global _registered
    if _registered:
        return
    from vllm.platforms import current_platform

    prepare = _fused_prepare
    if current_platform.is_ppu() and current_platform.is_device_capability(80):
        prepare = _fused_prepare_sm80
    direct_register_custom_op(
        op_name="ppu_step5_qknorm_rope_cache",
        op_func=prepare,
        mutates_args=["key_cache", "value_cache"],
        fake_impl=_fused_prepare_fake,
    )
    _registered = True
