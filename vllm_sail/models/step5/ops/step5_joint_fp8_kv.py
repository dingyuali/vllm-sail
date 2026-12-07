# SPDX-License-Identifier: Apache-2.0
"""Native-ordered main QK preparation for the Step5 joint FP8 cache path."""

from vllm.triton_utils import tl, triton


@triton.jit
def _encode_cache(x, scale):
    x = tl.div_rn(x.to(tl.float32), tl.load(scale))
    x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    return x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def _main_prepare_fp8(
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
    num_slot_rows,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    k_scale,
    v_scale,
    slot,
    pid_t,
):
    # Preserve the native 16-lane sequential FMA and ascending XOR tree.
    d = tl.arange(0, 256)
    live = d < 192
    base = qkv_ptr + pid_t * qkv_row_stride + slot * 192
    raw = tl.load(base + d, live, other=0)
    if slot < NQ + NK:
        lane = tl.arange(0, 16)
        squares = tl.full((16,), 0, tl.float32)
        for i in tl.static_range(12):
            col = lane * 4 + i % 4 + (i // 4) * 64
            value = tl.load(base + col).to(tl.float32)
            squares = tl.fma(value, value, squares)
        for i in tl.static_range(4):
            squares = squares + tl.gather(squares, lane ^ (1 << i), 0)
        ss = tl.sum(tl.where(lane == 0, squares, 0.0), 0)
        inverse = tl.rsqrt(tl.div_rn(ss, 192.0) + EPS)
        wp = q_weight_ptr if slot < NQ else k_weight_ptr
        weight = tl.load(wp + d, live, other=0).to(tl.float32) + WEIGHT_OFFSET
        normalized = (
            (raw.to(tl.float32) * inverse * weight).to(raw.dtype).to(tl.float32)
        )
        other = tl.reshape(tl.flip(tl.reshape(normalized, (4, 2, 32)), 1), (256,))
        pos = tl.load(positions_ptr + pid_t)
        cos = tl.load(cos_sin_ptr + pos * cache_stride + d % HALF_ROT).to(tl.float32)
        sin = tl.load(cos_sin_ptr + pos * cache_stride + HALF_ROT + d % HALF_ROT).to(
            tl.float32
        )
        mul = tl.extra.cuda.libdevice.mul_rn(normalized, cos)
        low = tl.extra.cuda.libdevice.sub_rn(
            mul, tl.extra.cuda.libdevice.mul_rn(other, sin)
        )
        high = tl.fma(other, sin, mul)
        result = tl.where(
            d < ROT_DIM, tl.where(d < HALF_ROT, low, high), normalized
        ).to(raw.dtype)
        if slot < NQ:
            tl.store(q_out_ptr + pid_t * Q_SIZE + slot * 192 + d, result, live)
        else:
            tl.store(k_out_ptr + pid_t * KV_SIZE + (slot - NQ) * 192 + d, result, live)
    else:
        result = raw
    if slot >= NQ:
        mapping = tl.load(slot_mapping_ptr + pid_t, pid_t < num_slot_rows, other=-1)
        if mapping >= 0:
            if slot < NQ + NK:
                offset = (
                    mapping // BLOCK_SIZE * kc_block_stride
                    + mapping % BLOCK_SIZE * kc_token_stride
                )
                offset += (slot - NQ) * kc_head_stride
                addr = key_cache_ptr + offset
                scale = k_scale
            else:
                offset = (
                    mapping // BLOCK_SIZE * vc_block_stride
                    + mapping % BLOCK_SIZE * vc_token_stride
                )
                offset += (slot - NQ - NK) * vc_head_stride
                addr = value_cache_ptr + offset
                scale = v_scale
            tl.store(addr + d, _encode_cache(result, scale), live)


@triton.jit
def _prepare_native_fp8_at(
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
    num_slot_rows,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF_ROT: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    k_scale,
    v_scale,
    slot,
    pid_t,
):
    # Two attention Q heads share the warp; cache quantization is only for K/V.
    MAIN_GROUP: tl.constexpr = 2
    if slot < triton.cdiv(NQ, MAIN_GROUP):
        h = slot * MAIN_GROUP + tl.arange(0, MAIN_GROUP)
        d = tl.arange(0, 256)
        lane = tl.arange(0, 16)
        base = qkv_ptr + pid_t * qkv_row_stride + h[:, None] * 192
        ss = tl.full((MAIN_GROUP, 16), 0, tl.float32)
        for i in tl.static_range(12):
            col = lane * 4 + i % 4 + i // 4 * 64
            value = tl.load(base + col[None, :]).to(tl.float32)
            ss = tl.fma(value, value, ss)
        for i in tl.static_range(4):
            other = tl.broadcast_to((lane ^ (1 << i))[None, :], (MAIN_GROUP, 16))
            ss += tl.gather(ss, other, 1)
        ss = tl.sum(tl.where(lane[None, :] == 0, ss, 0.0), axis=1)
        inverse = tl.rsqrt(tl.div_rn(ss, 192.0) + EPS)
        weight = tl.load(q_weight_ptr + d, d < 192, other=0).to(tl.float32)
        raw = tl.load(base + d[None, :], d[None, :] < 192, other=0)
        x = (
            (raw.to(tl.float32) * inverse[:, None] * (weight + WEIGHT_OFFSET)[None, :])
            .to(raw.dtype)
            .to(tl.float32)
        )
        other = tl.reshape(
            tl.flip(tl.reshape(x, (MAIN_GROUP, 4, 2, 32)), 2), (MAIN_GROUP, 256)
        )
        pos = tl.load(positions_ptr + pid_t)
        cos = tl.load(cos_sin_ptr + pos * cache_stride + d % HALF_ROT).to(tl.float32)[
            None, :
        ]
        sin = tl.load(cos_sin_ptr + pos * cache_stride + HALF_ROT + d % HALF_ROT).to(
            tl.float32
        )[None, :]
        mul = tl.extra.cuda.libdevice.mul_rn(x, cos)
        low = tl.extra.cuda.libdevice.sub_rn(
            mul, tl.extra.cuda.libdevice.mul_rn(other, sin)
        )
        high = tl.fma(other, sin, mul)
        out = tl.where(
            d[None, :] < ROT_DIM, tl.where(d[None, :] < HALF_ROT, low, high), x
        )
        tl.store(
            q_out_ptr + pid_t * Q_SIZE + h[:, None] * 192 + d[None, :],
            out.to(raw.dtype),
            d[None, :] < 192,
        )
    else:
        kv_head = slot - triton.cdiv(NQ, MAIN_GROUP) + NQ
        _main_prepare_fp8(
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
            num_slot_rows,
            Q_SIZE,
            KV_SIZE,
            NQ,
            NK,
            ROT_DIM,
            HALF_ROT,
            EPS,
            WEIGHT_OFFSET,
            BLOCK_SIZE,
            k_scale,
            v_scale,
            kv_head,
            pid_t,
        )
