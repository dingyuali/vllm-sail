# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-split Step5 SWA for selected PPU M890 decode shapes.

The online softmax and gated epilogue follow upstream Step5 SWA decode.
"""

from vllm.models.step5.nvidia.ops.swa_decode import _gate
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["scale"])
def _swa_decode_mtp(
    Q,
    K,
    V,
    Table,
    Lengths,
    Gate,
    Out,
    scale,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_PAGE: tl.constexpr,
    K_TOKEN: tl.constexpr,
    V_PAGE: tl.constexpr,
    V_TOKEN: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    LENGTH_ROW: tl.constexpr,
    GATE_ROW: tl.constexpr,
    GATE_HEAD: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    QUERY_LEN: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PACK: tl.constexpr,
    TILE: tl.constexpr,
    REUSE_LIVE_KV: tl.constexpr,
    NARROW_KV_OFFSETS: tl.constexpr,
    OFFSET_SHIFT: tl.constexpr = 0,
):
    first_token = tl.program_id(0) * PACK
    request = first_token // QUERY_LEN
    end = (
        tl.load(Lengths + request * LENGTH_ROW)
        - (QUERY_LEN - 1)
        + first_token % QUERY_LEN
    )
    start = tl.maximum(end - 512, 0)
    row = tl.arange(0, PACK * 16)
    head = row % 16
    token = first_token + row // 16
    d = tl.arange(0, 64)
    q = Q + token.to(tl.int64)[:, None] * Q_ROW + head[:, None] * Q_HEAD + d[None, :]
    q0 = tl.load(q)
    q1 = tl.load(q + 64)
    q2 = tl.load(q + 128)

    maximum = tl.full((PACK * 16,), -float("inf"), tl.float32)
    total = tl.zeros((PACK * 16,), tl.float32)
    acc0 = tl.zeros((PACK * 16, 64), tl.float32)
    acc1 = tl.zeros((PACK * 16, 64), tl.float32)
    acc2 = tl.zeros((PACK * 16, 64), tl.float32)
    scale2 = scale * 1.4426950408889634
    # Three 64-wide MMA tiles keep the 256-token working set manageable.
    extent: tl.constexpr = 512 + PACK - 1
    visible_extent = tl.minimum(tl.maximum(end + PACK - 1 - start, 0), extent)
    tiles = tl.cdiv(visible_extent if REUSE_LIVE_KV else extent, TILE)
    for tile in tl.range(0, tiles, num_stages=1):
        position = start + tile * TILE + tl.arange(0, TILE)
        live = position < end + PACK - 1
        if REUSE_LIVE_KV:
            # A partial tile reads the first live key in its unused lanes.
            # Keep the original score mask and avoid predicating each K/V load.
            address = tl.where(live, position, start)
            page = tl.load(
                Table + request * TABLE_ROW + address // PAGE_SIZE,
                end + PACK - 1 > 0,
                other=0,
            ).to(tl.int64)
            slot = address % PAGE_SIZE
            load_mask = tl.full((TILE,), True, tl.int1)
        else:
            page = tl.load(
                Table + request * TABLE_ROW + position // PAGE_SIZE, live, other=0
            ).to(tl.int64)
            slot = position % PAGE_SIZE
            load_mask = live
        if NARROW_KV_OFFSETS:
            page = page.to(tl.int32)
        if OFFSET_SHIFT:
            k_page = (page.to(tl.int32) * (K_PAGE >> OFFSET_SHIFT)).to(
                tl.int64
            ) << OFFSET_SHIFT
            v_page = (page.to(tl.int32) * (V_PAGE >> OFFSET_SHIFT)).to(
                tl.int64
            ) << OFFSET_SHIFT
        else:
            k_page = page * K_PAGE
            v_page = page * V_PAGE
        k = K + (k_page + slot * K_TOKEN)[:, None] + d[None, :]
        k0 = tl.load(k, load_mask[:, None], other=0)
        k1 = tl.load(k + 64, load_mask[:, None], other=0)
        k2 = tl.load(k + 128, load_mask[:, None], other=0)
        score = tl.dot(q1, tl.trans(k1), acc=tl.dot(q0, tl.trans(k0)))
        score += tl.dot(q2, tl.trans(k2))
        if OFFSET_SHIFT:
            v = V + (v_page + slot * V_TOKEN)[:, None] + d[None, :]
            v0 = tl.load(v, load_mask[:, None], other=0)
            v1 = tl.load(v + 64, load_mask[:, None], other=0)
            v2 = tl.load(v + 128, load_mask[:, None], other=0)
        visible = live[None, :]
        if PACK > 1:
            row_end = end + row // 16
            visible = (
                visible
                & (position[None, :] < row_end[:, None])
                & (position[None, :] >= row_end[:, None] - 512)
            )
        score = tl.where(visible, score * scale2, -float("inf"))
        updated = tl.maximum(maximum, tl.max(score, 1))
        pivot = tl.where(updated == -float("inf"), 0.0, updated)
        alpha = tl.exp2(maximum - pivot)
        weights = tl.exp2(score - pivot[:, None])
        total = total * alpha + tl.sum(weights, 1)

        if not OFFSET_SHIFT:
            v = V + (v_page + slot * V_TOKEN)[:, None] + d[None, :]
            v0 = tl.load(v, load_mask[:, None], other=0)
            v1 = tl.load(v + 64, load_mask[:, None], other=0)
            v2 = tl.load(v + 128, load_mask[:, None], other=0)
        probs = weights.to(v0.dtype)
        acc0 = acc0 * alpha[:, None] + tl.dot(probs, v0)
        acc1 = acc1 * alpha[:, None] + tl.dot(probs, v1)
        acc2 = acc2 * alpha[:, None] + tl.dot(probs, v2)
        maximum = updated

    inverse = tl.where(total > 0, 1.0 / tl.maximum(total, 1e-30), 0.0)
    sigmoid = _gate(Gate, token, head, True, True, GATE_ROW, GATE_HEAD)
    out = (
        Out
        + token.to(tl.int64)[:, None] * OUT_ROW
        + head[:, None] * OUT_HEAD
        + d[None, :]
    )
    dtype = Out.dtype.element_ty
    a0 = (acc0 * inverse[:, None]).to(dtype).to(tl.float32)
    a1 = (acc1 * inverse[:, None]).to(dtype).to(tl.float32)
    a2 = (acc2 * inverse[:, None]).to(dtype).to(tl.float32)
    tl.store(out, a0 * sigmoid[:, None])
    tl.store(out + 64, a1 * sigmoid[:, None])
    tl.store(out + 128, a2 * sigmoid[:, None])


@triton.jit(do_not_specialize=["scale"])
def _swa_decode_mtp_pack2(
    Q,
    K,
    V,
    Table,
    Lengths,
    Gate,
    Out,
    scale,
    Q_ROW: tl.constexpr,
    Q_HEAD: tl.constexpr,
    K_PAGE: tl.constexpr,
    K_TOKEN: tl.constexpr,
    V_PAGE: tl.constexpr,
    V_TOKEN: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    LENGTH_ROW: tl.constexpr,
    GATE_ROW: tl.constexpr,
    GATE_HEAD: tl.constexpr,
    OUT_ROW: tl.constexpr,
    OUT_HEAD: tl.constexpr,
    QUERY_LEN: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    NARROW_KV_OFFSETS: tl.constexpr,
):
    first_token = tl.program_id(0) * 2
    request = first_token // QUERY_LEN
    end = (
        tl.load(Lengths + request * LENGTH_ROW)
        - (QUERY_LEN - 1)
        + first_token % QUERY_LEN
    )
    start = tl.maximum(end - 512, 0)
    row = tl.arange(0, 32)
    head = row % 16
    token = first_token + row // 16
    d = tl.arange(0, 64)
    q = Q + token.to(tl.int64)[:, None] * Q_ROW + head[:, None] * Q_HEAD + d[None, :]
    q0 = tl.load(q)
    q1 = tl.load(q + 64)
    q2 = tl.load(q + 128)

    maximum = tl.full((32,), -float("inf"), tl.float32)
    total = tl.zeros((32,), tl.float32)
    acc0 = tl.zeros((32, 64), tl.float32)
    acc1 = tl.zeros((32, 64), tl.float32)
    acc2 = tl.zeros((32, 64), tl.float32)
    scale2 = scale * 1.4426950408889634

    # The two windows differ by one position (start + 512). Initializing from
    # that position before the loop skips short histories completely and avoids
    # post-loop rescaling and exp2.
    t_pos = start + 512
    if t_pos < end + 1:
        t_page = tl.load(Table + request * TABLE_ROW + t_pos // PAGE_SIZE).to(
            tl.int32 if NARROW_KV_OFFSETS else tl.int64
        )
        t_slot = t_pos % PAGE_SIZE
        tk = K + t_page * K_PAGE + t_slot * K_TOKEN + d
        tk0 = tl.load(tk)
        tk1 = tl.load(tk + 64)
        tk2 = tl.load(tk + 128)
        t_dot = tl.sum(
            (q0 * tk0[None, :]).to(tl.float32)
            + (q1 * tk1[None, :]).to(tl.float32)
            + (q2 * tk2[None, :]).to(tl.float32),
            1,
        )
        t_vis = row >= 16
        maximum = tl.where(t_vis, t_dot * scale2, -float("inf"))
        total = tl.where(t_vis, 1.0, 0.0)
        tv = V + t_page * V_PAGE + t_slot * V_TOKEN + d
        tv0 = tl.load(tv).to(tl.float32)
        tv1 = tl.load(tv + 64).to(tl.float32)
        tv2 = tl.load(tv + 128).to(tl.float32)
        acc0 = tl.where(t_vis[:, None], tv0[None, :], 0.0)
        acc1 = tl.where(t_vis[:, None], tv1[None, :], 0.0)
        acc2 = tl.where(t_vis[:, None], tv2[None, :], 0.0)

    visible_extent = tl.minimum(tl.maximum(end + 1 - start, 0), 512)
    tiles = tl.cdiv(visible_extent, TILE)
    row_end = end + row // 16
    for tile in tl.range(0, tiles, num_stages=1):
        position = start + tile * TILE + tl.arange(0, TILE)
        live = position < end + 1
        address = tl.where(live, position, start)
        page = tl.load(
            Table + request * TABLE_ROW + address // PAGE_SIZE, end + 1 > 0, other=0
        ).to(tl.int32 if NARROW_KV_OFFSETS else tl.int64)
        slot = address % PAGE_SIZE
        k_off = (page * K_PAGE + slot * K_TOKEN)[:, None] + d[None, :]
        k = K + k_off
        k0 = tl.load(k)
        k1 = tl.load(k + 64)
        k2 = tl.load(k + 128)
        score = tl.dot(q0, tl.trans(k0))
        score = tl.dot(q1, tl.trans(k1), acc=score)
        score = tl.dot(q2, tl.trans(k2), acc=score)

        # Issue V loads before softmax to overlap global memory latency.
        v_off = (
            k_off
            if (K_PAGE == V_PAGE and K_TOKEN == V_TOKEN)
            else (page * V_PAGE + slot * V_TOKEN)[:, None] + d[None, :]
        )
        v = V + v_off
        v0 = tl.load(v)
        v1 = tl.load(v + 64)
        v2 = tl.load(v + 128)

        visible = (
            live[None, :]
            & (position[None, :] < row_end[:, None])
            & (position[None, :] >= row_end[:, None] - 512)
        )
        score = tl.where(visible, score * scale2, -float("inf"))
        updated = tl.maximum(maximum, tl.max(score, 1))
        pivot = tl.where(updated == -float("inf"), 0.0, updated)
        alpha = tl.exp2(maximum - pivot)
        weights = tl.exp2(score - pivot[:, None])
        total = total * alpha + tl.sum(weights, 1)
        probs = weights.to(v0.dtype)
        acc0 = tl.dot(probs, v0, acc=acc0 * alpha[:, None])
        acc1 = tl.dot(probs, v1, acc=acc1 * alpha[:, None])
        acc2 = tl.dot(probs, v2, acc=acc2 * alpha[:, None])
        maximum = updated

    inverse = tl.where(total > 0, 1.0 / tl.maximum(total, 1e-30), 0.0)
    sigmoid = _gate(Gate, token, head, True, True, GATE_ROW, GATE_HEAD)
    out = (
        Out
        + token.to(tl.int64)[:, None] * OUT_ROW
        + head[:, None] * OUT_HEAD
        + d[None, :]
    )
    dtype = Out.dtype.element_ty
    a0 = (acc0 * inverse[:, None]).to(dtype).to(tl.float32)
    a1 = (acc1 * inverse[:, None]).to(dtype).to(tl.float32)
    a2 = (acc2 * inverse[:, None]).to(dtype).to(tl.float32)
    tl.store(out, a0 * sigmoid[:, None])
    tl.store(out + 64, a1 * sigmoid[:, None])
    tl.store(out + 128, a2 * sigmoid[:, None])


_NATIVE_OP_CHECKED = False
_NATIVE_OP = None
_NATIVE_PREFILL_OP_CHECKED = False
_NATIVE_PREFILL_OP = None


def _native_swa_op():
    global _NATIVE_OP_CHECKED, _NATIVE_OP
    if not _NATIVE_OP_CHECKED:
        _NATIVE_OP_CHECKED = True
        try:
            import torch

            import vllm_sail._C  # noqa: F401

            ppu_ops = getattr(torch.ops, "_ppu_C", None)
            _NATIVE_OP = getattr(ppu_ops, "step5_swa_native_decode", None)
        except Exception:
            _NATIVE_OP = None
    return _NATIVE_OP


def _native_swa_prefill_op():
    global _NATIVE_PREFILL_OP_CHECKED, _NATIVE_PREFILL_OP
    if not _NATIVE_PREFILL_OP_CHECKED:
        _NATIVE_PREFILL_OP_CHECKED = True
        try:
            import torch

            import vllm_sail._C  # noqa: F401

            ppu_ops = getattr(torch.ops, "_ppu_C", None)
            _NATIVE_PREFILL_OP = getattr(ppu_ops, "step5_swa_native_prefill", None)
        except Exception:
            _NATIVE_PREFILL_OP = None
    return _NATIVE_PREFILL_OP


def _select_native_plan(
    query, gate, table, lengths, query_len, out=None, *, compact_split5=False
):
    import torch

    if (
        gate.dtype != torch.bfloat16
        or table.dtype != torch.int32
        or lengths.dtype != torch.int32
        or (query.data_ptr() & 3) != 0
        or (query.stride(0) & 1) != 0
        or (query.stride(1) & 1) != 0
    ):
        return None
    if out is not None and (
        (out.data_ptr() & 3) != 0
        or (out.stride(0) & 1) != 0
        or (out.stride(1) & 1) != 0
    ):
        return None
    tokens = query.shape[0]
    if query_len <= 0 or tokens <= 0 or tokens % query_len != 0:
        return None
    requests = tokens // query_len
    if query_len == 4:
        if requests >= 79:
            return (4, 2)
        if requests >= 40:
            return (4, 1)
        if 27 <= requests <= 39:
            return (4, 4)
        if 14 <= requests <= 19:
            return (2, 4)
    elif query_len == 2:
        if requests >= 100:
            return (2, 2)
        if 22 <= requests <= 39:
            return (2, 4)
    elif query_len == 1:
        if 45 <= requests <= 78:
            return (1, 2)
        if compact_split5 and 32 <= requests <= 41:
            return (1, 5)
    return None


def _select_native_fp8_plan(query, gate, table, lengths, query_len, out=None):
    import torch

    if (
        gate.dtype != torch.bfloat16
        or table.dtype != torch.int32
        or lengths.dtype != torch.int32
        or (query.data_ptr() & 3) != 0
        or (query.stride(0) & 1) != 0
        or (query.stride(1) & 1) != 0
    ):
        return None
    if out is not None and (
        (out.data_ptr() & 3) != 0
        or (out.stride(0) & 1) != 0
        or (out.stride(1) & 1) != 0
    ):
        return None
    tokens = query.shape[0]
    if query_len <= 0 or tokens <= 0 or tokens % query_len != 0:
        return None
    requests = tokens // query_len
    if query_len == 4:
        if requests > 78:
            return (4, 1)
        if requests >= 40:
            return (2, 2)
        if requests >= 24:
            return (4, 4)
        return (2, 4)
    if query_len == 2:
        if requests > 117:
            return (2, 1)
        if requests >= 79:
            return (2, 2)
        if requests >= 40:
            return (2, 4)
        return (1, 4)
    if query_len in (1, 3):
        if tokens > 156:
            return (1, 1)
        if tokens >= 79:
            return (1, 2)
        return (1, 4)
    return None


def run_native_fp8_swa(
    query,
    key,
    value,
    table,
    lengths,
    gate,
    out,
    scale,
    query_len,
    k_scale,
    v_scale,
):
    import torch

    native_op = _native_swa_op()
    if native_op is None:
        return False
    fp8_dtypes = (torch.uint8, torch.float8_e4m3fn)
    if (
        not query.is_cuda
        or not key.is_cuda
        or not value.is_cuda
        or not table.is_cuda
        or not lengths.is_cuda
        or not gate.is_cuda
        or not out.is_cuda
        or key.device != query.device
        or value.device != query.device
        or table.device != query.device
        or lengths.device != query.device
        or gate.device != query.device
        or out.device != query.device
        or key.dtype not in fp8_dtypes
        or value.dtype not in fp8_dtypes
        or query.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or query.dim() != 3
        or query.shape[1:] != (16, 192)
        or out.shape != query.shape
        or gate.dim() != 2
        or gate.shape != (query.shape[0], 16)
        or len(key.shape) != 4
        or len(value.shape) != 4
        or key.shape[0] <= 0
        or value.shape[0] <= 0
        or key.shape[1] < 64
        or (key.shape[1] % 64) != 0
        or key.shape[1:] != value.shape[1:]
        or key.shape[2:] != (1, 192)
        or query.stride(-1) != 1
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or out.stride(-1) != 1
        or table.stride(-1) != 1
        or (key.data_ptr() & 15) != 0
        or (value.data_ptr() & 15) != 0
        or (key.stride(0) & 15) != 0
        or (key.stride(1) & 15) != 0
        or (value.stride(0) & 15) != 0
        or (value.stride(1) & 15) != 0
        or not isinstance(k_scale, torch.Tensor)
        or not isinstance(v_scale, torch.Tensor)
        or not k_scale.is_cuda
        or not v_scale.is_cuda
        or k_scale.device != query.device
        or v_scale.device != query.device
        or k_scale.dtype != torch.float32
        or v_scale.dtype != torch.float32
        or k_scale.numel() != 1
        or v_scale.numel() != 1
    ):
        return False
    plan = _select_native_fp8_plan(query, gate, table, lengths, query_len, out=out)
    if plan is None:
        return False
    from vllm_sail import envs

    native_pack, native_split = plan
    native_op(
        query,
        key,
        value,
        table,
        lengths,
        gate,
        out,
        float(scale),
        query_len,
        native_pack,
        native_split,
        k_scale,
        v_scale,
        envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA,
    )
    return True


def _is_valid_fp8_scale(scale_tensor, device) -> bool:
    import torch

    return (
        isinstance(scale_tensor, torch.Tensor)
        and scale_tensor.is_cuda
        and scale_tensor.device == device
        and scale_tensor.dtype == torch.float32
        and scale_tensor.numel() == 1
    )


def run_native_swa_prefill(
    query,
    key,
    value,
    table,
    query_start_loc,
    seq_lens,
    gate,
    out,
    scale,
    max_query_len,
    *,
    q_scale=None,
    k_scale=None,
    v_scale=None,
) -> bool:
    """Dispatch Step-5 SWA prefill + headwise_sigmoid_gate to native HGGC.

    Returns True when executed natively, or False so the caller can fall back
    to FA3 + in-place headwise_sigmoid_gate.
    """
    import torch

    prefill_op = _native_swa_prefill_op()
    if prefill_op is None or max_query_len <= 0:
        return False
    tokens = query.shape[0]
    num_reqs = seq_lens.shape[0] if seq_lens.dim() == 1 else 0
    if tokens <= 0 or num_reqs <= 0 or num_reqs > 65535:
        return False
    if (
        not query.is_cuda
        or not key.is_cuda
        or not value.is_cuda
        or not table.is_cuda
        or not query_start_loc.is_cuda
        or not seq_lens.is_cuda
        or not out.is_cuda
        or key.device != query.device
        or value.device != query.device
        or table.device != query.device
        or query_start_loc.device != query.device
        or seq_lens.device != query.device
        or out.device != query.device
        or key.shape[0] <= 0
        or value.shape[0] <= 0
    ):
        return False
    # Guard against ultra-skewed mixed prefill+decode batches where the 2D
    # (cdiv(max_query_len, 8), num_reqs) grid would launch mostly empty CTAs.
    if num_reqs * max_query_len > max(4 * tokens, 256):
        return False

    fp8_dtypes = (torch.uint8, torch.float8_e4m3fn)
    fp8_kv = key.dtype in fp8_dtypes and value.dtype in fp8_dtypes
    fp8_q = query.dtype in fp8_dtypes
    if out.dtype != torch.bfloat16:
        return False
    if fp8_kv:
        if not (fp8_q or query.dtype == torch.bfloat16):
            return False
        if not (
            _is_valid_fp8_scale(k_scale, query.device)
            and _is_valid_fp8_scale(v_scale, query.device)
        ):
            return False
        if (
            fp8_q
            and q_scale is not None
            and not _is_valid_fp8_scale(q_scale, query.device)
        ):
            return False
        # Pre-quantized FP8 Q (from _sliding_paired_grouped) beats FA3+gate
        # across all prefill lengths; BF16 Q with on-chip 2-pass quantization
        # wins up to M <= 2048.
        if not fp8_q and tokens > 2048:
            return False
    else:
        if (
            fp8_q
            or query.dtype != torch.bfloat16
            or key.dtype != torch.bfloat16
            or value.dtype != torch.bfloat16
        ):
            return False
        # BF16 native SWA prefill beats FA3+gate on short-to-medium batches
        # (up to 1.4x at M=512); larger BF16 prefills stay on FA3+gate.
        if tokens > 1536:
            return False

    if gate is not None and (
        gate.dtype != torch.bfloat16
        or gate.device != query.device
        or gate.dim() != 2
        or gate.shape != (tokens, 16)
    ):
        return False
    if (
        query.dim() != 3
        or query.shape[1:] != (16, 192)
        or out.shape != query.shape
        or key.dim() != 4
        or value.dim() != 4
        or key.shape[1] < 64
        or (key.shape[1] % 64) != 0
        or key.shape[1:] != value.shape[1:]
        or key.shape[2:] != (1, 192)
        or table.dtype != torch.int32
        or query_start_loc.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or not query_start_loc.is_contiguous()
        or not seq_lens.is_contiguous()
        or query_start_loc.dim() != 1
        or query_start_loc.shape[0] != num_reqs + 1
        or table.dim() != 2
        or table.shape[0] < num_reqs
        or query.stride(2) != 1
        or key.stride(3) != 1
        or value.stride(3) != 1
        or out.stride(2) != 1
        or table.stride(1) != 1
    ):
        return False

    q_stride_align = 3 if fp8_q else 1
    kv_stride_align = 15 if fp8_kv else 7
    if (
        (query.data_ptr() & 3) != 0
        or (out.data_ptr() & 3) != 0
        or (query.stride(0) & q_stride_align) != 0
        or (query.stride(1) & q_stride_align) != 0
        or (out.stride(0) & 1) != 0
        or (out.stride(1) & 1) != 0
        or (key.data_ptr() & 15) != 0
        or (value.data_ptr() & 15) != 0
        or (key.stride(0) & kv_stride_align) != 0
        or (key.stride(1) & kv_stride_align) != 0
        or (value.stride(0) & kv_stride_align) != 0
        or (value.stride(1) & kv_stride_align) != 0
    ):
        return False

    prefill_op(
        query,
        key,
        value,
        table,
        query_start_loc,
        seq_lens,
        gate,
        out,
        float(scale),
        int(max_query_len),
        8,
        q_scale if (fp8_kv and fp8_q) else None,
        k_scale if fp8_kv else None,
        v_scale if fp8_kv else None,
    )
    return True


def run_mtp_swa(
    query,
    key,
    value,
    table,
    lengths,
    gate,
    out,
    scale,
    query_len,
    *,
    pack=1,
    tile=256,
    warps=4,
):
    import torch

    native_op = _native_swa_op()
    if (
        native_op is not None
        and query.is_cuda
        and key.is_cuda
        and value.is_cuda
        and table.is_cuda
        and lengths.is_cuda
        and gate.is_cuda
        and out.is_cuda
        and key.device == query.device
        and value.device == query.device
        and table.device == query.device
        and lengths.device == query.device
        and gate.device == query.device
        and out.device == query.device
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and query.dim() == 3
        and query.shape[1:] == (16, 192)
        and out.shape == query.shape
        and gate.dim() == 2
        and gate.shape == (query.shape[0], 16)
        and len(key.shape) == 4
        and len(value.shape) == 4
        and key.shape[0] > 0
        and value.shape[0] > 0
        and key.shape[1] >= 64
        and (key.shape[1] % 64) == 0
        and key.shape[1:] == value.shape[1:]
        and key.shape[2:] == (1, 192)
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and value.stride(-1) == 1
        and out.stride(-1) == 1
        and table.stride(-1) == 1
        and (key.data_ptr() & 15) == 0
        and (value.data_ptr() & 15) == 0
        and (key.stride(0) & 7) == 0
        and (key.stride(1) & 7) == 0
        and (value.stride(0) & 7) == 0
        and (value.stride(1) & 7) == 0
    ):
        from vllm_sail import envs

        split5_op = getattr(native_op, "split5", None) if query_len == 1 else None
        # Small pools and short page tables favor the existing Triton path.
        sub_pages = key.shape[1] // 64
        compact_split5 = (
            split5_op is not None
            and envs.VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY
            and key.shape[0] * sub_pages >= 4096
            and table.shape[1] * key.shape[1] >= 512
        )
        plan = _select_native_plan(
            query,
            gate,
            table,
            lengths,
            query_len,
            out=out,
            compact_split5=compact_split5,
        )
        if plan is not None:
            native_pack, native_split = plan
            if native_split == 5:
                native_op = split5_op
            native_op(
                query,
                key,
                value,
                table,
                lengths,
                gate,
                out,
                float(scale),
                query_len,
                native_pack,
                native_split,
            )
            return

    # Each KV view can have a different page and token stride.
    page_size = key.shape[1]
    fits_i32 = all(
        (cache.shape[0] - 1) * cache.stride(0) + (page_size - 1) * cache.stride(1) + 191
        < 2**31
        for cache in (key, value)
    )
    if pack == 2:
        _swa_decode_mtp_pack2[(query.shape[0] // 2,)](
            query,
            key,
            value,
            table,
            lengths,
            gate,
            out,
            scale,
            *query.stride()[:2],
            *key.stride()[:2],
            *value.stride()[:2],
            table.stride(0),
            lengths.stride(0),
            *gate.stride(),
            *out.stride()[:2],
            query_len,
            page_size,
            tile,
            fits_i32,
            num_warps=warps,
        )
        return
    main_verify_batch = query_len == 4 and pack == 1 and query.shape[0] == 64
    unpacked = pack == 1 and not main_verify_batch
    packed_verify_batch = pack == 4 and query.shape[0] >= 160
    narrow_offsets = (unpacked or packed_verify_batch) and fits_i32
    # For selected Q1/Q2 shapes, scale the physical page offset by 64
    # elements before multiplying, then restore the full-width address.
    # This keeps the page multiplication narrow even in a large KV pool.
    offset_shift = 0
    scaled_shape = pack == 1 and (
        (query_len == 1 and 42 <= query.shape[0] <= 44)
        or (query_len == 2 and 32 <= query.shape[0] < 40)
    )
    if scaled_shape and not fits_i32:
        from vllm_sail import envs

        if envs.VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY and all(
            cache.stride(0) % 64 == 0
            and (cache.shape[0] - 1) * (cache.stride(0) // 64) < 2**31
            for cache in (key, value)
        ):
            offset_shift = 6
    _swa_decode_mtp[(query.shape[0] // pack,)](
        query,
        key,
        value,
        table,
        lengths,
        gate,
        out,
        scale,
        *query.stride()[:2],
        *key.stride()[:2],
        *value.stride()[:2],
        table.stride(0),
        lengths.stride(0),
        *gate.stride(),
        *out.stride()[:2],
        query_len,
        page_size,
        pack,
        tile,
        narrow_offsets
        or bool(offset_shift)
        or main_verify_batch
        or (query_len == 1 and pack == 1 and query.shape[0] <= 42)
        or packed_verify_batch,
        narrow_offsets,
        offset_shift,
        num_warps=warps,
    )
