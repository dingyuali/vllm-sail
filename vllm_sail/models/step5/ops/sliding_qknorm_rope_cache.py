# SPDX-License-Identifier: Apache-2.0
"""Paired full-RoPE fusion for Step5 sliding layers."""

from vllm.triton_utils import tl, triton


@triton.jit
def _sliding_paired(
    QKV,
    QW,
    KW,
    Rope,
    Pos,
    Slots,
    Q,
    K,
    KC,
    VC,
    rows,
    slot_count,
    row_stride,
    rope_stride,
    kb,
    kt,
    kh,
    vb,
    vt,
    vh,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    BIAS: tl.constexpr,
    TILE: tl.constexpr,
    head=None,
    row_group=None,
    EXPLICIT_FMA: tl.constexpr = False,
    k_scale=None,
    v_scale=None,
    FP8_KV: tl.constexpr = False,
    q_scale=None,
    FP8_Q: tl.constexpr = False,
    SCALE_IS_INV: tl.constexpr = False,
):
    if head is None:
        head = tl.program_id(0)
    if row_group is None:
        row_group = tl.program_id(1)
    row = row_group * TILE + tl.arange(0, TILE)
    pair = tl.arange(0, 128)
    live = (row[:, None] < rows) & (pair[None, :] < 96)
    src = QKV + row[:, None] * row_stride + head * 192 + pair[None, :]
    x = tl.load(src, live, other=0)
    z = tl.load(src + 96, live, other=0)
    if head < NQ + NK:
        weight = QW if head < NQ else KW
        a, b = x.to(tl.float32), z.to(tl.float32)
        sums = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1)
        if EXPLICIT_FMA:
            rstd = tl.rsqrt(tl.fma(sums, 1.0 / 192.0, EPS))[:, None]
        else:
            rstd = tl.rsqrt(sums / 192.0 + EPS)[:, None]
        wa = tl.load(weight + pair, pair < 96, other=0).to(tl.float32) + BIAS
        wb = tl.load(weight + 96 + pair, pair < 96, other=0).to(tl.float32) + BIAS
        a = (a * rstd * wa[None, :]).to(x.dtype).to(tl.float32)
        b = (b * rstd * wb[None, :]).to(z.dtype).to(tl.float32)
        pos = tl.load(Pos + row, row < rows, other=0).to(tl.int64)
        rope = Rope + pos[:, None] * rope_stride + pair[None, :]
        c = tl.load(rope, live, other=0).to(tl.float32)
        s = tl.load(rope + 96, live, other=0).to(tl.float32)
        if EXPLICIT_FMA:
            xf = tl.fma(-b, s, a * c)
            zf = tl.fma(a, s, b * c)
        else:
            xf = a * c - b * s
            zf = b * c + a * s
        if head < NQ:
            q_out = Q + row[:, None] * (NQ * 192) + head * 192 + pair[None, :]
            if FP8_Q:
                inv_q = tl.load(q_scale) if SCALE_IS_INV else (1.0 / tl.load(q_scale))
                xq = tl.minimum(tl.maximum(xf * inv_q, -448.0), 448.0).to(tl.float8e4nv)
                zq = tl.minimum(tl.maximum(zf * inv_q, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(q_out, xq, live)
                tl.store(q_out + 96, zq, live)
            else:
                tl.store(q_out, xf.to(x.dtype), live)
                tl.store(q_out + 96, zf.to(z.dtype), live)
        else:
            x = xf.to(x.dtype)
            z = zf.to(z.dtype)
            k_out = K + row[:, None] * (NK * 192) + (head - NQ) * 192 + pair[None, :]
            tl.store(k_out, x, live)
            tl.store(k_out + 96, z, live)
    if head >= NQ:
        slot = tl.load(Slots + row, (row < rows) & (row < slot_count), other=-1).to(
            tl.int64
        )
        live = live & (slot[:, None] >= 0)
        page = (slot // PAGE)[:, None]
        offset = (slot % PAGE)[:, None]
        if head < NQ + NK:
            dst = KC + page * kb + offset * kt + (head - NQ) * kh + pair[None, :]
        else:
            dst = VC + page * vb + offset * vt + (head - NQ - NK) * vh + pair[None, :]
        if FP8_KV:
            sp = k_scale if head < NQ + NK else v_scale
            inv_s = tl.load(sp) if SCALE_IS_INV else (1.0 / tl.load(sp))
            x_out = tl.minimum(tl.maximum(x.to(tl.float32) * inv_s, -448.0), 448.0).to(
                tl.float8e4nv
            )
            z_out = tl.minimum(tl.maximum(z.to(tl.float32) * inv_s, -448.0), 448.0).to(
                tl.float8e4nv
            )
            tl.store(dst, x_out, live)
            tl.store(dst + 96, z_out, live)
        else:
            tl.store(dst, x, live)
            tl.store(dst + 96, z, live)


@triton.jit
def _sliding_paired_grouped(
    QKV,
    QW,
    KW,
    Rope,
    Pos,
    Slots,
    Q,
    K,
    KC,
    VC,
    rows,
    slot_count,
    row_stride,
    rope_stride,
    kb,
    kt,
    kh,
    vb,
    vt,
    vh,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    BIAS: tl.constexpr,
    TILE: tl.constexpr,
    Q_GROUP: tl.constexpr,
    EXPLICIT_FMA: tl.constexpr = False,
    k_scale=None,
    v_scale=None,
    FP8_KV: tl.constexpr = False,
    q_scale=None,
    FP8_Q: tl.constexpr = False,
    SCALE_IS_INV: tl.constexpr = False,
):
    unit = tl.program_id(0)
    row_group = tl.program_id(1)
    row = row_group * TILE + tl.arange(0, TILE)
    pair = tl.arange(0, 128)
    live = (row[:, None] < rows) & (pair[None, :] < 96)
    num_q_units: tl.constexpr = (NQ + Q_GROUP - 1) // Q_GROUP
    if unit < num_q_units:
        # Share q_weight, positions, cos/sin, and inv_q across Q_GROUP Q heads.
        wa = tl.load(QW + pair, pair < 96, other=0).to(tl.float32) + BIAS
        wb = tl.load(QW + 96 + pair, pair < 96, other=0).to(tl.float32) + BIAS
        pos = tl.load(Pos + row, row < rows, other=0).to(tl.int64)
        rope = Rope + pos[:, None] * rope_stride + pair[None, :]
        c = tl.load(rope, live, other=0).to(tl.float32)
        s = tl.load(rope + 96, live, other=0).to(tl.float32)
        if FP8_Q:
            inv_q = tl.load(q_scale) if SCALE_IS_INV else (1.0 / tl.load(q_scale))
        for g in tl.static_range(0, Q_GROUP):
            head = unit * Q_GROUP + g
            if head < NQ:
                src = QKV + row[:, None] * row_stride + head * 192 + pair[None, :]
                x = tl.load(src, live, other=0)
                z = tl.load(src + 96, live, other=0)
                a, b = x.to(tl.float32), z.to(tl.float32)
                sums = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1)
                if EXPLICIT_FMA:
                    rstd = tl.rsqrt(tl.fma(sums, 1.0 / 192.0, EPS))[:, None]
                else:
                    rstd = tl.rsqrt(sums / 192.0 + EPS)[:, None]
                a = (a * rstd * wa[None, :]).to(x.dtype).to(tl.float32)
                b = (b * rstd * wb[None, :]).to(z.dtype).to(tl.float32)
                if EXPLICIT_FMA:
                    xf = tl.fma(-b, s, a * c)
                    zf = tl.fma(a, s, b * c)
                else:
                    xf = a * c - b * s
                    zf = b * c + a * s
                q_out = Q + row[:, None] * (NQ * 192) + head * 192 + pair[None, :]
                if FP8_Q:
                    xq = tl.minimum(tl.maximum(xf * inv_q, -448.0), 448.0).to(
                        tl.float8e4nv
                    )
                    zq = tl.minimum(tl.maximum(zf * inv_q, -448.0), 448.0).to(
                        tl.float8e4nv
                    )
                    tl.store(q_out, xq, live)
                    tl.store(q_out + 96, zq, live)
                else:
                    tl.store(q_out, xf.to(x.dtype), live)
                    tl.store(q_out + 96, zf.to(z.dtype), live)
    else:
        head = NQ + (unit - num_q_units)
        src = QKV + row[:, None] * row_stride + head * 192 + pair[None, :]
        x = tl.load(src, live, other=0)
        z = tl.load(src + 96, live, other=0)
        if head < NQ + NK:
            a, b = x.to(tl.float32), z.to(tl.float32)
            sums = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1)
            if EXPLICIT_FMA:
                rstd = tl.rsqrt(tl.fma(sums, 1.0 / 192.0, EPS))[:, None]
            else:
                rstd = tl.rsqrt(sums / 192.0 + EPS)[:, None]
            wa = tl.load(KW + pair, pair < 96, other=0).to(tl.float32) + BIAS
            wb = tl.load(KW + 96 + pair, pair < 96, other=0).to(tl.float32) + BIAS
            a = (a * rstd * wa[None, :]).to(x.dtype).to(tl.float32)
            b = (b * rstd * wb[None, :]).to(z.dtype).to(tl.float32)
            pos = tl.load(Pos + row, row < rows, other=0).to(tl.int64)
            rope = Rope + pos[:, None] * rope_stride + pair[None, :]
            c = tl.load(rope, live, other=0).to(tl.float32)
            s = tl.load(rope + 96, live, other=0).to(tl.float32)
            if EXPLICIT_FMA:
                xf = tl.fma(-b, s, a * c)
                zf = tl.fma(a, s, b * c)
            else:
                xf = a * c - b * s
                zf = b * c + a * s
            x = xf.to(x.dtype)
            z = zf.to(z.dtype)
            k_out = K + row[:, None] * (NK * 192) + (head - NQ) * 192 + pair[None, :]
            tl.store(k_out, x, live)
            tl.store(k_out + 96, z, live)
        slot = tl.load(Slots + row, (row < rows) & (row < slot_count), other=-1).to(
            tl.int64
        )
        live = live & (slot[:, None] >= 0)
        page = (slot // PAGE)[:, None]
        offset = (slot % PAGE)[:, None]
        if head < NQ + NK:
            dst = KC + page * kb + offset * kt + (head - NQ) * kh + pair[None, :]
        else:
            dst = VC + page * vb + offset * vt + (head - NQ - NK) * vh + pair[None, :]
        if FP8_KV:
            sp = k_scale if head < NQ + NK else v_scale
            inv_s = tl.load(sp) if SCALE_IS_INV else (1.0 / tl.load(sp))
            x_out = tl.minimum(tl.maximum(x.to(tl.float32) * inv_s, -448.0), 448.0).to(
                tl.float8e4nv
            )
            z_out = tl.minimum(tl.maximum(z.to(tl.float32) * inv_s, -448.0), 448.0).to(
                tl.float8e4nv
            )
            tl.store(dst, x_out, live)
            tl.store(dst + 96, z_out, live)
        else:
            tl.store(dst, x, live)
            tl.store(dst + 96, z, live)


def sliding_paired_launch_config(rows: int, num_q_heads: int) -> tuple[int, int, int]:
    """Return tuned (tile, num_warps, q_group) for Step-5 D=192 full-RoPE SWA on M890."""
    if rows <= 128:
        return 1, 1, min(2, num_q_heads)
    if rows < 4096:
        return 4, 2, min(2, num_q_heads)
    return 4, 2, min(4, num_q_heads)


def sliding_paired(
    qkv,
    qw,
    kw,
    rope,
    positions,
    slots,
    kc,
    vc,
    heads,
    kv_heads,
    head_dim,
    rotary_dim,
    eps,
    bias,
    *,
    tile,
    k_scale=None,
    v_scale=None,
    q_scale=None,
    fp8_q=False,
    num_warps=1,
    scale_is_inv=False,
    q_group=1,
):
    import torch

    assert head_dim == rotary_dim == 192
    rows = qkv.shape[0]
    q = (
        torch.empty((rows, heads * 192), dtype=torch.float8_e4m3fn, device=qkv.device)
        if fp8_q
        else qkv.new_empty((rows, heads * 192))
    )
    k = qkv.new_empty((rows, kv_heads * 192))
    fp8_kv = kc.dtype in (torch.uint8, torch.float8_e4m3fn)
    kc_in = kc.view(torch.float8_e4m3fn) if fp8_kv else kc
    vc_in = vc.view(torch.float8_e4m3fn) if fp8_kv else vc
    if q_group > 1:
        num_q_units = (heads + q_group - 1) // q_group
        _sliding_paired_grouped[(num_q_units + 2 * kv_heads, triton.cdiv(rows, tile))](
            qkv,
            qw,
            kw,
            rope,
            positions,
            slots,
            q,
            k,
            kc_in,
            vc_in,
            rows,
            slots.numel(),
            qkv.stride(0),
            rope.stride(0),
            *kc_in.stride()[:3],
            *vc_in.stride()[:3],
            heads,
            kv_heads,
            kc.shape[1],
            eps,
            bias,
            tile,
            q_group,
            k_scale=k_scale,
            v_scale=v_scale,
            FP8_KV=fp8_kv,
            q_scale=q_scale,
            FP8_Q=fp8_q,
            SCALE_IS_INV=scale_is_inv,
            num_warps=num_warps,
        )
    else:
        _sliding_paired[(heads + 2 * kv_heads, triton.cdiv(rows, tile))](
            qkv,
            qw,
            kw,
            rope,
            positions,
            slots,
            q,
            k,
            kc_in,
            vc_in,
            rows,
            slots.numel(),
            qkv.stride(0),
            rope.stride(0),
            *kc_in.stride()[:3],
            *vc_in.stride()[:3],
            heads,
            kv_heads,
            kc.shape[1],
            eps,
            bias,
            tile,
            k_scale=k_scale,
            v_scale=v_scale,
            FP8_KV=fp8_kv,
            q_scale=q_scale,
            FP8_Q=fp8_q,
            SCALE_IS_INV=scale_is_inv,
            num_warps=num_warps,
        )
    return q, k, qkv[:, (heads + kv_heads) * 192 :]
