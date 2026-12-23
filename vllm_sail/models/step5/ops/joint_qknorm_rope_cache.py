# SPDX-License-Identifier: Apache-2.0
"""Combine the Step5 main and indexer preparation CTAs in one PPU launch."""

import torch
from vllm.models.step5.nvidia.ops.summary_update import summary_layout
from vllm.triton_utils import tl, triton

from vllm_sail.models.step5.ops.indexer_per_token import (
    _dsa_indexer_qknorm_rope_kernel_per_token,
)
from vllm_sail.models.step5.ops.qknorm_rope_cache import _qknorm_rope_cache_kernel
from vllm_sail.models.step5.ops.sliding_qknorm_rope_cache import _sliding_paired
from vllm_sail.models.step5.ops.soft_fp8 import _indexer_norm_rope, indexer_fp16


@triton.jit
def _prepare_main_at(
    m_qkv_ptr,
    m_positions_ptr,
    m_q_weight_ptr,
    m_k_weight_ptr,
    m_cos_sin_ptr,
    m_q_out_ptr,
    m_k_out_ptr,
    m_key_cache_ptr,
    m_value_cache_ptr,
    m_slot_mapping_ptr,
    m_qkv_row_stride,
    m_cache_stride,
    m_kc_block_stride,
    m_kc_token_stride,
    m_kc_head_stride,
    m_vc_block_stride,
    m_vc_token_stride,
    m_vc_head_stride,
    m_num_tokens,
    m_num_slot_rows,
    m_Q_SIZE: tl.constexpr,
    m_KV_SIZE: tl.constexpr,
    m_NQ: tl.constexpr,
    m_NK: tl.constexpr,
    m_HEAD_DIM: tl.constexpr,
    m_BLOCK_D: tl.constexpr,
    m_ROT_DIM: tl.constexpr,
    m_HALF_ROT: tl.constexpr,
    m_ROT_DIVIDES: tl.constexpr,
    m_EPS: tl.constexpr,
    m_WEIGHT_OFFSET: tl.constexpr,
    m_BLOCK_SIZE: tl.constexpr,
    m_WRITE_CACHE: tl.constexpr,
    m_BLOCK_T: tl.constexpr,
    head,
    token,
    PAIRED: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr,
    k_scale,
    v_scale,
    FP8_KV: tl.constexpr,
    SCALE_IS_INV: tl.constexpr = False,
):
    if PAIRED:
        _sliding_paired(
            m_qkv_ptr,
            m_q_weight_ptr,
            m_k_weight_ptr,
            m_cos_sin_ptr,
            m_positions_ptr,
            m_slot_mapping_ptr,
            m_q_out_ptr,
            m_k_out_ptr,
            m_key_cache_ptr,
            m_value_cache_ptr,
            m_num_tokens,
            m_num_slot_rows,
            m_qkv_row_stride,
            m_cache_stride,
            m_kc_block_stride,
            m_kc_token_stride,
            m_kc_head_stride,
            m_vc_block_stride,
            m_vc_token_stride,
            m_vc_head_stride,
            m_NQ,
            m_NK,
            m_BLOCK_SIZE,
            m_EPS,
            m_WEIGHT_OFFSET,
            1,
            head=head,
            row_group=token,
            EXPLICIT_FMA=EXPLICIT_FMA,
            k_scale=k_scale,
            v_scale=v_scale,
            FP8_KV=FP8_KV,
            SCALE_IS_INV=SCALE_IS_INV,
        )
    else:
        _qknorm_rope_cache_kernel(
            m_qkv_ptr,
            m_positions_ptr,
            m_q_weight_ptr,
            m_k_weight_ptr,
            m_cos_sin_ptr,
            m_q_out_ptr,
            m_k_out_ptr,
            m_key_cache_ptr,
            m_value_cache_ptr,
            m_slot_mapping_ptr,
            m_qkv_row_stride,
            m_cache_stride,
            m_kc_block_stride,
            m_kc_token_stride,
            m_kc_head_stride,
            m_vc_block_stride,
            m_vc_token_stride,
            m_vc_head_stride,
            m_num_tokens,
            m_num_slot_rows,
            m_Q_SIZE,
            m_KV_SIZE,
            m_NQ,
            m_NK,
            m_HEAD_DIM,
            m_BLOCK_D,
            m_ROT_DIM,
            m_HALF_ROT,
            m_ROT_DIVIDES,
            m_EPS,
            m_WEIGHT_OFFSET,
            m_BLOCK_SIZE,
            m_WRITE_CACHE,
            m_BLOCK_T,
            slot=head,
            pid_t=token,
            EXPLICIT_FMA=EXPLICIT_FMA,
            k_scale_ptr=k_scale,
            v_scale_ptr=v_scale,
            FP8_KV=FP8_KV,
            SCALE_IS_INV=SCALE_IS_INV,
        )


@triton.jit
def _joint_slot_first(
    i_Q,
    i_K,
    i_W,
    i_QWeight,
    i_KWeight,
    i_KBias,
    i_Rope,
    i_Positions,
    i_QOut,
    i_KOut,
    i_WOut,
    i_Z,
    i_Slots,
    i_Mean,
    i_Ring,
    i_RingBase,
    i_UPDATE_CSA: tl.constexpr,
    i_CSA_ROWS,
    i_Z_STRIDE: tl.constexpr,
    i_SLOT_STRIDE: tl.constexpr,
    i_RING_CAPACITY: tl.constexpr,
    i_MEAN_BLOCK: tl.constexpr,
    i_MEAN_BLOCK_SIZE: tl.constexpr,
    i_Q_STRIDE: tl.constexpr,
    i_K_STRIDE: tl.constexpr,
    i_W_STRIDE: tl.constexpr,
    i_HEADS: tl.constexpr,
    i_PAD_HEADS: tl.constexpr,
    i_GROUPS: tl.constexpr,
    i_TOKENS,
    i_ROTARY: tl.constexpr,
    i_ROPE_STRIDE: tl.constexpr,
    i_EPS: tl.constexpr,
    i_WEIGHT_BIAS: tl.constexpr,
    i_NATIVE_ROPE: tl.constexpr,
    m_qkv_ptr,
    m_positions_ptr,
    m_q_weight_ptr,
    m_k_weight_ptr,
    m_cos_sin_ptr,
    m_q_out_ptr,
    m_k_out_ptr,
    m_key_cache_ptr,
    m_value_cache_ptr,
    m_slot_mapping_ptr,
    m_qkv_row_stride,
    m_cache_stride,
    m_kc_block_stride,
    m_kc_token_stride,
    m_kc_head_stride,
    m_vc_block_stride,
    m_vc_token_stride,
    m_vc_head_stride,
    m_num_tokens,
    m_num_slot_rows,
    m_Q_SIZE: tl.constexpr,
    m_KV_SIZE: tl.constexpr,
    m_NQ: tl.constexpr,
    m_NK: tl.constexpr,
    m_HEAD_DIM: tl.constexpr,
    m_BLOCK_D: tl.constexpr,
    m_ROT_DIM: tl.constexpr,
    m_HALF_ROT: tl.constexpr,
    m_ROT_DIVIDES: tl.constexpr,
    m_EPS: tl.constexpr,
    m_WEIGHT_OFFSET: tl.constexpr,
    m_BLOCK_SIZE: tl.constexpr,
    m_WRITE_CACHE: tl.constexpr,
    m_BLOCK_T: tl.constexpr,
    PAIRED: tl.constexpr,
    k_scale,
    v_scale,
    FP8_KV: tl.constexpr,
    i_PAD_FOLD: tl.constexpr,
    i_NUM_PAD_PROG: tl.constexpr,
    SCALE_IS_INV: tl.constexpr = False,
):
    token = tl.program_id(0)
    slot = tl.program_id(1)
    n_idx: tl.constexpr = (
        (i_HEADS + i_NUM_PAD_PROG + 1) if i_PAD_FOLD else (i_PAD_HEADS + 1)
    )
    if i_PAD_FOLD and i_NUM_PAD_PROG == 1 and slot == i_HEADS:
        # Collapse the trivial pad-zero rows into one program. Real Q and K
        # stay on the unchanged 1D _indexer_norm_rope below, so their bytes and
        # per-program cost match the unpacked reference exactly; only the
        # HEADS..PAD_HEADS zero writes are folded (encode_e4m3(0)==0x00, fp16
        # store of zero is +0.0, matching the unpacked pad-row writes).
        pad = tl.arange(0, i_PAD_HEADS)
        padmask = pad >= i_HEADS
        d = tl.arange(0, 256)
        tl.store(
            i_QOut + (token * i_PAD_HEADS + pad[:, None]) * 256 + d[None, :],
            0,
            padmask[:, None],
        )
        tl.store(i_WOut + token * i_PAD_HEADS + pad, 0.0, padmask)
    elif slot < n_idx:
        _indexer_norm_rope(
            i_Q,
            i_K,
            i_W,
            i_QWeight,
            i_KWeight,
            i_KBias,
            i_Rope,
            i_Positions,
            i_QOut,
            i_KOut,
            i_WOut,
            i_Z,
            i_Slots,
            i_Mean,
            i_Ring,
            i_RingBase,
            i_UPDATE_CSA,
            i_CSA_ROWS,
            i_Z_STRIDE,
            i_SLOT_STRIDE,
            i_RING_CAPACITY,
            i_MEAN_BLOCK,
            i_MEAN_BLOCK_SIZE,
            i_Q_STRIDE,
            i_K_STRIDE,
            i_W_STRIDE,
            i_HEADS,
            i_PAD_HEADS,
            i_GROUPS,
            i_TOKENS,
            i_ROTARY,
            i_ROPE_STRIDE,
            i_EPS,
            i_WEIGHT_BIAS,
            i_NATIVE_ROPE,
            SLOT_FIRST=True,
            token=token,
            program_slot=(
                (i_GROUPS * i_PAD_HEADS) if (i_PAD_FOLD and slot >= i_HEADS) else slot
            ),
        )
    else:
        _prepare_main_at(
            m_qkv_ptr,
            m_positions_ptr,
            m_q_weight_ptr,
            m_k_weight_ptr,
            m_cos_sin_ptr,
            m_q_out_ptr,
            m_k_out_ptr,
            m_key_cache_ptr,
            m_value_cache_ptr,
            m_slot_mapping_ptr,
            m_qkv_row_stride,
            m_cache_stride,
            m_kc_block_stride,
            m_kc_token_stride,
            m_kc_head_stride,
            m_vc_block_stride,
            m_vc_token_stride,
            m_vc_head_stride,
            m_num_tokens,
            m_num_slot_rows,
            m_Q_SIZE,
            m_KV_SIZE,
            m_NQ,
            m_NK,
            m_HEAD_DIM,
            m_BLOCK_D,
            m_ROT_DIM,
            m_HALF_ROT,
            m_ROT_DIVIDES,
            m_EPS,
            m_WEIGHT_OFFSET,
            m_BLOCK_SIZE,
            m_WRITE_CACHE,
            m_BLOCK_T,
            head=slot - n_idx,
            token=token,
            EXPLICIT_FMA=True,
            PAIRED=PAIRED,
            k_scale=k_scale,
            v_scale=v_scale,
            FP8_KV=FP8_KV,
            SCALE_IS_INV=SCALE_IS_INV,
        )


# Avoid the slower PPU layout selected by the indexer Q row-stride hint.
@triton.jit(do_not_specialize_on_alignment=["i_q_stride_t"])
def _joint_per_token(
    m_qkv_ptr,
    m_positions_ptr,
    m_q_weight_ptr,
    m_k_weight_ptr,
    m_cos_sin_ptr,
    m_q_out_ptr,
    m_k_out_ptr,
    m_key_cache_ptr,
    m_value_cache_ptr,
    m_slot_mapping_ptr,
    m_qkv_row_stride,
    m_cache_stride,
    m_kc_block_stride,
    m_kc_token_stride,
    m_kc_head_stride,
    m_vc_block_stride,
    m_vc_token_stride,
    m_vc_head_stride,
    m_num_tokens,
    m_num_slot_rows,
    m_Q_SIZE: tl.constexpr,
    m_KV_SIZE: tl.constexpr,
    m_NQ: tl.constexpr,
    m_NK: tl.constexpr,
    m_HEAD_DIM: tl.constexpr,
    m_BLOCK_D: tl.constexpr,
    m_ROT_DIM: tl.constexpr,
    m_HALF_ROT: tl.constexpr,
    m_ROT_DIVIDES: tl.constexpr,
    m_EPS: tl.constexpr,
    m_WEIGHT_OFFSET: tl.constexpr,
    m_BLOCK_SIZE: tl.constexpr,
    m_WRITE_CACHE: tl.constexpr,
    m_BLOCK_T: tl.constexpr,
    i_q_ptr,
    i_k_ptr,
    i_positions_ptr,
    i_q_weight_ptr,
    i_k_weight_ptr,
    i_k_bias_ptr,
    i_cos_sin_ptr,
    i_q_out_ptr,
    i_k_out_ptr,
    i_weights_ptr,
    i_weights_out_ptr,
    i_weights_stride,
    i_q_stride_t,
    i_k_stride_t,
    i_cache_stride,
    i_q_col_offset,
    i_k_col_offset,
    i_num_tokens,
    i_Q_HEADS: tl.constexpr,
    i_PAD_HEADS: tl.constexpr,
    i_PROXY_DIM: tl.constexpr,
    i_BLOCK_D: tl.constexpr,
    i_ROT_DIM: tl.constexpr,
    i_HALF_ROT: tl.constexpr,
    i_EPS: tl.constexpr,
    i_Q_WEIGHT_OFFSET: tl.constexpr,
    i_BLOCK_T: tl.constexpr,
    PAIRED: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
    k_scale,
    v_scale,
    FP8_KV: tl.constexpr,
    LARGE_GRID: tl.constexpr = False,
    SCALE_IS_INV: tl.constexpr = False,
):
    token = tl.program_id(1)
    if LARGE_GRID:
        token = token.to(tl.int64) + tl.program_id(2).to(tl.int64) * tl.num_programs(1)
        if token >= m_num_tokens:
            return
    slot = tl.program_id(0)
    main_heads: tl.constexpr = m_NQ + 2 * m_NK
    if slot < main_heads:
        _prepare_main_at(
            m_qkv_ptr,
            m_positions_ptr,
            m_q_weight_ptr,
            m_k_weight_ptr,
            m_cos_sin_ptr,
            m_q_out_ptr,
            m_k_out_ptr,
            m_key_cache_ptr,
            m_value_cache_ptr,
            m_slot_mapping_ptr,
            m_qkv_row_stride,
            m_cache_stride,
            m_kc_block_stride,
            m_kc_token_stride,
            m_kc_head_stride,
            m_vc_block_stride,
            m_vc_token_stride,
            m_vc_head_stride,
            m_num_tokens,
            m_num_slot_rows,
            m_Q_SIZE,
            m_KV_SIZE,
            m_NQ,
            m_NK,
            m_HEAD_DIM,
            m_BLOCK_D,
            m_ROT_DIM,
            m_HALF_ROT,
            m_ROT_DIVIDES,
            m_EPS,
            m_WEIGHT_OFFSET,
            m_BLOCK_SIZE,
            m_WRITE_CACHE,
            m_BLOCK_T,
            head=slot,
            token=token,
            EXPLICIT_FMA=False,
            PAIRED=PAIRED,
            k_scale=k_scale,
            v_scale=v_scale,
            FP8_KV=FP8_KV,
            SCALE_IS_INV=SCALE_IS_INV,
        )
    else:
        _dsa_indexer_qknorm_rope_kernel_per_token(
            i_q_ptr,
            i_k_ptr,
            i_positions_ptr,
            i_q_weight_ptr,
            i_k_weight_ptr,
            i_k_bias_ptr,
            i_cos_sin_ptr,
            i_q_out_ptr,
            i_k_out_ptr,
            i_weights_ptr,
            i_weights_out_ptr,
            i_weights_stride,
            i_q_stride_t,
            i_k_stride_t,
            i_cache_stride,
            i_q_col_offset,
            i_k_col_offset,
            i_num_tokens,
            i_Q_HEADS,
            i_PAD_HEADS,
            i_PROXY_DIM,
            i_BLOCK_D,
            i_ROT_DIM,
            i_HALF_ROT,
            i_EPS,
            i_Q_WEIGHT_OFFSET,
            i_BLOCK_T,
            pid_t=token,
            head_group=slot - main_heads if i_Q_HEADS > HEADS_PER_CTA else 0,
            HEADS_PER_CTA=HEADS_PER_CTA,
        )


def joint_prepare(
    query,
    key,
    weights,
    q_weight,
    k_weight,
    k_bias,
    cos_sin_cache,
    positions,
    eps,
    zero_centered,
    native_rope,
    main_inputs,
    decode_cache=None,
    decode_ring=None,
    decode_z=None,
    decode_slots=None,
    *,
    per_token=False,
):
    """Launch validated Step5 main and indexer preparation."""
    (
        qkv,
        main_qw,
        main_kw,
        main_rope,
        slots,
        kc,
        vc,
        nq,
        nk,
        rotary,
        main_eps,
        main_bias,
        k_scale,
        v_scale,
    ) = main_inputs
    tokens = query.shape[0]
    heads = query.shape[1] // 256
    padded = max(heads, 8)
    q = torch.empty(
        (tokens, 1, padded, 256),
        device=query.device,
        dtype=torch.float16 if indexer_fp16() else torch.float8_e4m3fn,
    )
    k = key.new_empty((tokens, 1, 256))
    w = weights.new_empty((tokens, 1, padded), dtype=torch.float32)
    main_q = qkv.new_empty((tokens, nq * 192))
    main_k = qkv.new_empty((tokens, nk * 192))
    main_v = qkv[:, (nq + nk) * 192 :]
    fp8_kv = kc.dtype != torch.bfloat16
    if fp8_kv:
        kc, vc = kc.view(torch.float8_e4m3fn), vc.view(torch.float8_e4m3fn)
    else:
        k_scale = v_scale = None
    main = (
        qkv,
        positions,
        main_qw,
        main_kw,
        main_rope,
        main_q,
        main_k,
        kc,
        vc,
        slots,
        qkv.stride(0),
        main_rope.stride(0),
        *kc.stride()[:3],
        *vc.stride()[:3],
        tokens,
        slots.numel(),
        nq * 192,
        nk * 192,
        nq,
        nk,
        192,
        256,
        rotary,
        rotary // 2,
        rotary == 64,
        main_eps,
        main_bias,
        kc.shape[1],
        True,
        1,
    )
    index_q = q if q.dtype == torch.float16 else q.view(torch.uint8)
    main_heads = nq + 2 * nk
    paired = rotary == 192
    scale_is_inv = False
    ks_arg, vs_arg = k_scale, v_scale
    if fp8_kv:
        from .qknorm_rope_cache import cached_inv_scale

        inv_k, ok_k = cached_inv_scale(k_scale)
        inv_v, ok_v = cached_inv_scale(v_scale)
        if ok_k and ok_v:
            ks_arg, vs_arg, scale_is_inv = inv_k, inv_v, True
    if per_token:
        indexer = (
            query,
            key,
            positions,
            q_weight,
            k_weight,
            k_bias,
            cos_sin_cache,
            index_q,
            k,
            weights,
            w,
            weights.stride(0),
            query.stride(0),
            key.stride(0),
            cos_sin_cache.stride(0),
            0,
            0,
            tokens,
            heads,
            padded,
            256,
            256,
            cos_sin_cache.shape[1],
            cos_sin_cache.shape[1] // 2,
            eps,
            float(zero_centered),
            1,
        )
        heads_per_cta = 4
        token_groups = triton.cdiv(tokens, 65535)
        token_rows = triton.cdiv(tokens, token_groups)
        grid = (main_heads + heads // heads_per_cta, token_rows, token_groups)
        _joint_per_token[grid](
            *main,
            *indexer,
            PAIRED=paired,
            HEADS_PER_CTA=heads_per_cta,
            LARGE_GRID=token_groups > 1,
            k_scale=ks_arg,
            v_scale=vs_arg,
            FP8_KV=fp8_kv,
            SCALE_IS_INV=scale_is_inv,
            num_warps=1,
        )
    else:
        update = decode_cache is not None
        indexer = (
            query,
            key,
            weights,
            q_weight,
            k_weight,
            k_bias,
            cos_sin_cache,
            positions,
            index_q,
            k,
            w,
            decode_z,
            decode_slots,
            decode_cache.mean if update else None,
            decode_ring.rows if update else None,
            decode_ring.metadata().base if update else None,
            update,
            decode_slots.numel() if update else 0,
            decode_z.stride(0) if update else 0,
            decode_slots.stride(0) if update else 0,
            decode_ring.capacity if update else 8,
            *(summary_layout(decode_cache.mean) if update else (0, 8)),
            query.stride(0),
            key.stride(0),
            weights.stride(0),
            heads,
            padded,
            1,
            tokens,
            cos_sin_cache.shape[1],
            cos_sin_cache.stride(0),
            eps,
            float(zero_centered),
            native_rope,
        )
        pad_fold = (
            float(zero_centered) == 1.0
            and heads in (4, 8)
            and cos_sin_cache.shape[1] in (32, 64)
            # Tiny-M keeps the unpacked pad programs: folding four parallel
            # zero-writes into one program loses when the GPU is underutilized.
            and tokens > 64
        )
        num_pad_prog = 1 if padded > heads else 0
        indexer_slots = (heads + num_pad_prog + 1) if pad_fold else (padded + 1)
        _joint_slot_first[(tokens, main_heads + indexer_slots)](
            *indexer,
            *main,
            i_PAD_FOLD=pad_fold,
            i_NUM_PAD_PROG=num_pad_prog,
            PAIRED=paired,
            k_scale=ks_arg,
            v_scale=vs_arg,
            FP8_KV=fp8_kv,
            SCALE_IS_INV=scale_is_inv,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return q, k, w, main_q, main_k, main_v


def can_fused_joint_prepare_update(
    query,
    key,
    weights,
    q_weight,
    k_weight,
    k_bias,
    cos_sin_cache,
    positions,
    zero_centered,
    main_inputs,
    z,
    verify_slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    ring_capacity,
) -> bool:
    """Return True if the 1-launch HGGC fused decode prepare+update kernel can run."""
    from vllm.platforms import current_platform

    from vllm_sail import _custom_ops

    if (
        not current_platform.is_ppu()
        or not current_platform.has_device_capability(89)
        or indexer_fp16()
        or _custom_ops.step5_dsa_joint_prepare_update_op() is None
    ):
        return False
    (
        qkv,
        main_qw,
        main_kw,
        main_rope,
        main_slots,
        kc,
        vc,
        nq,
        nk,
        rotary,
        _main_eps,
        _main_bias,
        k_scale,
        v_scale,
    ) = main_inputs
    tokens = query.shape[0]
    requests = seq_lens.shape[0] if seq_lens.ndim == 1 else 0
    if not (0 < tokens <= 1024 and requests > 0):
        return False
    if (
        query.ndim != 2
        or key.ndim != 2
        or (weights is not None and weights.ndim != 2)
        or cos_sin_cache.ndim != 2
        or qkv.ndim != 2
        or main_rope.ndim != 2
        or z.ndim not in (2, 3)
        or mean.ndim != 3
        or ring.ndim != 2
        or kc.ndim != 4
        or vc.shape != kc.shape
    ):
        return False
    heads = query.shape[1] // 256
    if (
        query.shape[1] % 256 != 0
        or (nq, heads, cos_sin_cache.shape[1]) not in ((16, 4, 32), (8, 8, 64))
        or nk != 1
        or rotary != 64
        or main_rope.shape[1] != 64
        or key.shape != (tokens, 256)
        or (weights is not None and weights.shape != (tokens, heads))
        or z.shape[0] != tokens
        or z.shape[-1] != 256
        or qkv.shape != (tokens, (nq + 2) * 192)
        or kc.shape[2:] != (1, 192)
        or mean.shape[2] != 256
        or mean.shape[1] * 8 != kc.shape[1]
        or ring.shape[1] != 512
        or ring_capacity < 8
        or float(zero_centered) != 1.0
    ):
        return False
    dev = query.device
    device_tensors = [
        key,
        q_weight,
        k_weight,
        k_bias,
        cos_sin_cache,
        positions,
        z,
        verify_slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        qkv,
        main_qw,
        main_kw,
        main_rope,
        main_slots,
        kc,
        vc,
    ]
    if weights is not None:
        device_tensors.append(weights)
    if not query.is_cuda or any(t.device != dev for t in device_tensors):
        return False
    fp8_kv = kc.dtype != torch.bfloat16
    if (
        query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or ring.dtype != torch.bfloat16
        or qkv.dtype != torch.bfloat16
        or (
            weights is not None and weights.dtype not in (torch.float32, torch.bfloat16)
        )
        or q_weight.dtype not in (torch.bfloat16, torch.float32)
        or k_weight.dtype != q_weight.dtype
        or k_bias.dtype != q_weight.dtype
        or cos_sin_cache.dtype not in (torch.bfloat16, torch.float32)
        or main_qw.dtype not in (torch.bfloat16, torch.float32)
        or main_kw.dtype != main_qw.dtype
        or main_rope.dtype not in (torch.bfloat16, torch.float32)
        or mean.dtype != torch.uint8
        or vc.dtype != kc.dtype
        or (fp8_kv and kc.dtype not in (torch.uint8, torch.float8_e4m3fn))
    ):
        return False
    if fp8_kv and any(
        s is None
        or not s.is_cuda
        or s.device != dev
        or s.dtype != torch.float32
        or s.numel() != 1
        for s in (k_scale, v_scale)
    ):
        return False
    if (
        not positions.is_contiguous()
        or positions.shape != (tokens,)
        or positions.dtype != torch.int64
        or not verify_slots.is_contiguous()
        or verify_slots.ndim != 1
        or verify_slots.numel() < tokens
        or verify_slots.dtype != torch.int64
        or not main_slots.is_contiguous()
        or main_slots.ndim != 1
        or main_slots.numel() > tokens
        or main_slots.dtype != torch.int64
        or not query_start_loc.is_contiguous()
        or query_start_loc.ndim != 1
        or query_start_loc.numel() < requests + 1
        or query_start_loc.dtype != torch.int32
        or not seq_lens.is_contiguous()
        or seq_lens.dtype != torch.int32
        or not ring_base.is_contiguous()
        or ring_base.ndim != 1
        or ring_base.numel() < tokens
        or ring_base.dtype != torch.int64
        or not ring.is_contiguous()
        or mean.stride(1) != 256
        or mean.stride(2) != 1
    ):
        return False
    for w_t, dim_n in (
        (q_weight, 256),
        (k_weight, 256),
        (k_bias, 256),
        (main_qw, 192),
        (main_kw, 192),
    ):
        if (
            not w_t.is_contiguous()
            or w_t.shape != (dim_n,)
            or (w_t.data_ptr() & 15) != 0
        ):
            return False
    for t in (query, key, z, cos_sin_cache, qkv, main_rope):
        if t.stride(-1) != 1 or (t.stride(0) & 7) != 0 or (t.data_ptr() & 15) != 0:
            return False
    if (weights is not None and weights.stride(1) != 1) or (ring.data_ptr() & 15) != 0:
        return False
    kv_align = 8 if fp8_kv else 16
    for c_t in (kc, vc):
        if (
            c_t.stride(3) != 1
            or (c_t.data_ptr() & (kv_align - 1)) != 0
            or any((c_t.stride(i) & 7) != 0 for i in range(3))
        ):
            return False
    return True


def joint_prepare_and_update_verify(
    query,
    key,
    weights,
    q_weight,
    k_weight,
    k_bias,
    cos_sin_cache,
    positions,
    eps,
    zero_centered,
    native_rope,
    main_inputs,
    z,
    verify_slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    ring_capacity,
):
    """Run the 1-launch HGGC fused DSA decode prepare + CSA update_verify kernel."""
    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.qknorm_rope_cache import cached_inv_scale

    (
        qkv,
        main_qw,
        main_kw,
        main_rope,
        main_slots,
        kc,
        vc,
        nq,
        nk,
        _rotary,
        main_eps,
        main_bias,
        k_scale,
        v_scale,
    ) = main_inputs
    tokens = query.shape[0]
    heads = query.shape[1] // 256
    padded = max(heads, 8)
    q = torch.empty(
        (tokens, 1, padded, 256), device=query.device, dtype=torch.float8_e4m3fn
    )
    k = key.new_empty((tokens, 1, 256))
    w = weights.new_empty((tokens, 1, padded), dtype=torch.float32)
    main_q = qkv.new_empty((tokens, nq * 192))
    main_k = qkv.new_empty((tokens, nk * 192))
    main_v = qkv[:, (nq + nk) * 192 :]
    fp8_kv = kc.dtype != torch.bfloat16
    ks_arg, vs_arg, scale_is_inv = None, None, False
    if fp8_kv:
        inv_k, ok_k = cached_inv_scale(k_scale)
        inv_v, ok_v = cached_inv_scale(v_scale)
        if ok_k and ok_v:
            ks_arg, vs_arg, scale_is_inv = inv_k, inv_v, True
        else:
            ks_arg, vs_arg = k_scale, v_scale
    op = _custom_ops.step5_dsa_joint_prepare_update_op()
    op(
        query,
        key,
        weights,
        q_weight,
        k_weight,
        k_bias,
        cos_sin_cache,
        positions,
        q,
        k,
        w,
        z,
        verify_slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        qkv,
        main_qw,
        main_kw,
        main_rope,
        main_slots,
        kc,
        vc,
        main_q,
        main_k,
        int(nq),
        int(ring_capacity),
        float(eps),
        float(zero_centered),
        bool(native_rope),
        float(main_eps),
        float(main_bias),
        ks_arg,
        vs_arg,
        scale_is_inv,
    )
    return q, k, w, main_q, main_k, main_v
