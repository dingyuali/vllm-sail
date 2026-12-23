# SPDX-License-Identifier: Apache-2.0
"""E2E kernel tests for fused Step-5 DSA decode score+select+prepare on M890."""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _require_m890_op():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU device unavailable")
    cap = torch.cuda.get_device_capability()
    if cap < (8, 9):
        pytest.skip(f"Requires sm89+ (Zhenwu M890), got sm{cap[0]}{cap[1]}")
    import vllm_sail._C  # noqa: F401
    from vllm_sail import _custom_ops

    op = _custom_ops.step5_dsa_decode_score_select_prepare_op()
    assert op is not None, "step5_dsa_decode_score_select_prepare op is unavailable"
    return op


def _make_fused_inputs(
    *,
    num_reqs: int,
    seq_lens_list: list[int],
    block_size: int,
    inactive_mask: list[bool] | None = None,
    extra_pages: int = 1,
    seed: int = 0,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    qlen = 4
    rows = num_reqs * qlen
    max_seq = max(seq_lens_list)
    pages_per_req = (max_seq + block_size - 1) // block_size + extra_pages
    total_pages = num_reqs * pages_per_req
    rpb = block_size // 8
    capacity = ((pages_per_req * rpb + 15) // 16) * 16

    q_fp8 = torch.randn(
        (rows, 1, 8, 256), device=device, dtype=torch.bfloat16, generator=gen
    ).to(torch.float8_e4m3fn)
    w = torch.randn((rows, 1, 8), device=device, dtype=torch.float32, generator=gen)
    mean = torch.randint(
        0, 127, (total_pages, rpb, 256), device=device, dtype=torch.uint8, generator=gen
    )
    kv_cache = torch.zeros(
        (total_pages, 1, block_size, 384), device=device, dtype=torch.float8_e4m3fn
    )
    table = (
        torch.arange(total_pages, device=device, dtype=torch.int32)
        .view(num_reqs, pages_per_req)
        .contiguous()
    )
    seq_lens = torch.tensor(seq_lens_list, device=device, dtype=torch.int32)

    slots_list = []
    for r, sl in enumerate(seq_lens_list):
        for j in range(qlen):
            idx = r * qlen + j
            if inactive_mask is not None and inactive_mask[idx]:
                slots_list.append(-1)
            else:
                pos = max(0, sl - qlen + j)
                page = int(table[r, pos // block_size].item())
                slots_list.append(page * block_size + (pos % block_size))
    slots = torch.tensor(slots_list, device=device, dtype=torch.int64)
    return q_fp8, w, mean, table, slots, seq_lens, kv_cache, capacity


@pytest.mark.parametrize("block_size", [64, 192])
@pytest.mark.parametrize(
    "case_name,seq_lens_list,inactive_tail",
    [
        # Fast path crossing the 1016-token boundary (live = [127, 127, 128, 128])
        ("fast_cross_1016", [1018, 1018, 2048, 2048, 512, 1020, 4096, 1018], False),
        # Fast path at eff_cap boundary (seq fills scored window: cur == capacity - 1)
        (
            "fast_eff_cap_boundary",
            [1024, 1024, 1020, 1024, 1024, 1024, 1024, 1024],
            False,
        ),
        # Fast path with partially inactive MTP verify tokens (live=0 mixed with live>=128)
        (
            "fast_partial_inactive",
            [2048, 1024, 4096, 2048, 1536, 2048, 1024, 2048],
            True,
        ),
        # Radix Top-512 path (>4096 tokens) with partially inactive MTP tokens
        (
            "radix_partial_inactive",
            [6144, 6144, 5120, 6144, 4608, 6144, 5120, 6144],
            True,
        ),
    ],
)
def test_step5_dsa_decode_score_select_prepare_parity_and_no_deadlock(
    block_size: int,
    case_name: str,
    seq_lens_list: list[int],
    inactive_tail: bool,
):
    """Verify fused score+select+prepare matches separate ops without CTA deadlock."""
    op = _require_m890_op()
    from vllm_sail import _custom_ops

    if block_size != 64:
        op = getattr(op, "wide", None)
        assert op is not None, "wide score_select_prepare op is unavailable"

    num_reqs = len(seq_lens_list)
    rows = num_reqs * 4
    inactive_mask = [(inactive_tail and (i % 4 == 3)) for i in range(rows)]
    q_fp8, w, mean, table, slots, seq_lens, kv_cache, capacity = _make_fused_inputs(
        num_reqs=num_reqs,
        seq_lens_list=seq_lens_list,
        block_size=block_size,
        inactive_mask=inactive_mask,
        extra_pages=0 if case_name == "fast_eff_cap_boundary" else 1,
        seed=42,
    )
    dev = q_fp8.device
    active = torch.empty((rows,), dtype=torch.bool, device=dev)
    positions = torch.empty((rows,), dtype=torch.int64, device=dev)
    current = torch.empty((rows,), dtype=torch.int64, device=dev)
    lengths = torch.empty((rows,), dtype=torch.int32, device=dev)
    topk_lengths = torch.empty((rows,), dtype=torch.int32, device=dev)
    packed_fused = torch.empty((rows, 513), dtype=torch.int64, device=dev)

    op(
        q_fp8.view(torch.uint8),
        w,
        mean,
        table,
        slots,
        seq_lens,
        kv_cache,
        active,
        positions,
        current,
        lengths,
        topk_lengths,
        packed_fused,
        q_fp8.stride(0),
        w.stride(0),
        table.shape[1],
        table.stride(0),
        slots.stride(0),
        seq_lens.stride(0),
        mean.shape[0],
        mean.stride(0),
        capacity,
        4,
    )
    torch.cuda.synchronize()

    # Compare against separate decode_score_native + select_and_prepare
    score_op = _custom_ops.step5_dsa_decode_score_native_op()
    sel_op = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    if block_size != 64:
        score_op = getattr(score_op, "wide", None)
        sel_op = getattr(sel_op, "wide", None)
    assert score_op is not None and sel_op is not None

    ref_active = torch.empty_like(active)
    ref_pos = torch.empty_like(positions)
    ref_cur = torch.empty_like(current)
    ref_lens = torch.empty_like(lengths)
    ref_topk = torch.empty_like(topk_lengths)
    ref_scores = torch.empty((rows, capacity), dtype=torch.float32, device=dev)
    score_op(
        q_fp8.view(torch.uint8),
        w,
        mean,
        table,
        slots,
        seq_lens,
        ref_scores,
        ref_active,
        ref_pos,
        ref_cur,
        ref_lens,
        ref_topk,
        q_fp8.stride(0),
        w.stride(0),
        table.shape[1],
        table.stride(0),
        slots.stride(0),
        seq_lens.stride(0),
        mean.shape[0],
        mean.stride(0),
        capacity,
        ref_scores.stride(0),
        4,
    )
    packed_ref = torch.empty_like(packed_fused)
    sel_op(
        ref_scores,
        ref_cur,
        kv_cache,
        table,
        ref_pos,
        ref_active,
        packed_ref,
        4,
    )
    torch.cuda.synchronize()

    assert torch.equal(active, ref_active), f"{case_name}: active mismatch"
    assert torch.equal(positions, ref_pos), f"{case_name}: positions mismatch"
    assert torch.equal(current, ref_cur), f"{case_name}: current mismatch"
    assert torch.equal(lengths, ref_lens), f"{case_name}: lengths mismatch"
    assert torch.equal(topk_lengths, ref_topk), f"{case_name}: topk_lengths mismatch"
    assert torch.equal(packed_fused[:, 512], packed_ref[:, 512]), (
        f"{case_name}: current-region slot 512 mismatch"
    )
    assert torch.equal(
        packed_fused[:, :512].sort(dim=-1).values,
        packed_ref[:, :512].sort(dim=-1).values,
    ), f"{case_name}: packed_output multiset mismatch"


def test_step5_dsa_decode_score_select_prepare_negative_validation():
    """Verify launcher rejects bad lengths, strides, and input/output aliases."""
    op = _require_m890_op()
    q_fp8, w, mean, table, slots, seq_lens, kv_cache, capacity = _make_fused_inputs(
        num_reqs=8,
        seq_lens_list=[1024] * 8,
        block_size=64,
        seed=7,
    )
    rows = q_fp8.shape[0]
    dev = q_fp8.device
    active = torch.empty((rows,), dtype=torch.bool, device=dev)
    positions = torch.empty((rows,), dtype=torch.int64, device=dev)
    current = torch.empty((rows,), dtype=torch.int64, device=dev)
    lengths = torch.empty((rows,), dtype=torch.int32, device=dev)
    topk_lengths = torch.empty((rows,), dtype=torch.int32, device=dev)
    packed = torch.empty((rows, 513), dtype=torch.int64, device=dev)

    def _call(**overrides):
        args = dict(
            q=q_fp8.view(torch.uint8),
            w=w,
            mean=mean,
            table=table,
            slots=slots,
            seq_lens=seq_lens,
            kv_cache=kv_cache,
            active=active,
            positions=positions,
            current=current,
            lengths=lengths,
            topk_lengths=topk_lengths,
            packed=packed,
            q_token=q_fp8.stride(0),
            w_token=w.stride(0),
            table_cols=table.shape[1],
            table_row=table.stride(0),
            slot_stride=slots.stride(0),
            seq_stride=seq_lens.stride(0),
            cache_pages=mean.shape[0],
            mean_block=mean.stride(0),
            capacity=capacity,
            qlen=4,
        )
        args.update(overrides)
        op(
            args["q"],
            args["w"],
            args["mean"],
            args["table"],
            args["slots"],
            args["seq_lens"],
            args["kv_cache"],
            args["active"],
            args["positions"],
            args["current"],
            args["lengths"],
            args["topk_lengths"],
            args["packed"],
            args["q_token"],
            args["w_token"],
            args["table_cols"],
            args["table_row"],
            args["slot_stride"],
            args["seq_stride"],
            args["cache_pages"],
            args["mean_block"],
            args["capacity"],
            args["qlen"],
        )

    # 1) Short output vector (length 1 vs rows=32) must be rejected before launch
    with pytest.raises(RuntimeError):
        _call(active=torch.empty((1,), dtype=torch.bool, device=dev))
    # 2) Mismatched explicit stride must be rejected
    with pytest.raises(RuntimeError):
        _call(q_token=q_fp8.stride(0) + 16)
    # 3) Output-output alias (positions == current) must be rejected
    with pytest.raises(RuntimeError):
        _call(current=positions)
    # 4) Input-output alias (positions == slots) must be rejected
    with pytest.raises(RuntimeError):
        _call(positions=slots)
    # 5) Mismatched cache_pages must be rejected
    with pytest.raises(RuntimeError):
        _call(cache_pages=mean.shape[0] + 1)


@pytest.mark.parametrize("block_size", [64, 192])
@pytest.mark.parametrize("kv_dtype_name", ["bf16", "fp8"])
@pytest.mark.parametrize("summary_updated", [False, True])
def test_try_fused_score_select_decode_end_to_end_wrapper(
    block_size: int,
    kv_dtype_name: str,
    summary_updated: bool,
    monkeypatch,
):
    """Verify _try_fused_score_select_decode matches full separate decode attention."""
    _require_m890_op()
    from types import SimpleNamespace

    import vllm_sail
    from vllm_sail import _custom_ops, envs
    from vllm_sail.models.step5.ops import dsa_native as modern

    vllm_sail.register_out_of_tree()
    from vllm_sail.patch.performance import step5_dsa_prefill as patch_mod

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SELECTOR_PPU", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND", "native")
    monkeypatch.setenv("VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", "1")
    assert envs.VLLM_SAIL_STEP5_DSA_SELECTOR_PPU

    num_reqs = 8
    rows = num_reqs * 4
    seq_lens_list = [1018, 2048, 1024, 2048, 1536, 2048, 1024, 2048]
    inactive_mask = [(i % 4 == 3) or (i // 4 == 7) for i in range(rows)]
    q_fp8, w, mean, table, slots, seq_lens, kv_fp8, capacity = _make_fused_inputs(
        num_reqs=num_reqs,
        seq_lens_list=seq_lens_list,
        block_size=block_size,
        inactive_mask=inactive_mask,
        seed=123,
    )
    dev = q_fp8.device
    gen = torch.Generator(device=dev).manual_seed(123)
    query = torch.randn(
        (rows, 16, 192), device=dev, dtype=torch.bfloat16, generator=gen
    )
    kv_bf16 = torch.randn(kv_fp8.shape, device=dev, dtype=torch.bfloat16, generator=gen)
    if kv_dtype_name == "fp8":
        kv_cache = kv_bf16.clamp(-240, 240).to(torch.float8_e4m3fn)
        kv_scales = (
            torch.tensor([1.0], device=dev, dtype=torch.float32),
            torch.tensor([1.0], device=dev, dtype=torch.float32),
        )
    else:
        kv_cache = kv_bf16
        kv_scales = (None, None)

    update_calls = []

    class _DummySummary:
        def __init__(self, m):
            self.mean = m

        def update_verify(self, *args):
            update_calls.append("update_verify")

    dummy_self = SimpleNamespace(
        sparse_topk=512,
        max_num_regions=capacity,
        scale=192**-0.5,
        num_speculative_tokens=3,
        summary_cache=_DummySummary(mean),
        csa_ring=SimpleNamespace(),
    )
    meta = SimpleNamespace(
        block_table=table,
        slot_mapping=slots,
        seq_lens=seq_lens,
        query_start_loc=torch.arange(0, rows + 1, 4, device=dev, dtype=torch.int32),
    )
    out_fused = torch.zeros_like(query)
    proxy_key = torch.empty((rows, 1, 256), device=dev, dtype=torch.bfloat16)
    proxy_z = torch.empty((rows, 1, 256), device=dev, dtype=torch.bfloat16)

    ok = patch_mod._try_fused_score_select_decode(
        dummy_self,
        query,
        kv_cache,
        meta,
        out_fused,
        q_fp8,
        proxy_key,
        w,
        proxy_z,
        summary_updated=summary_updated,
        kv_scales=kv_scales,
        query_len=4,
    )
    assert ok is True
    assert update_calls == ([] if summary_updated else ["update_verify"])

    # Separate reference: decode_score_native + select_and_prepare + native_decode
    score_op = _custom_ops.step5_dsa_decode_score_native_op()
    sel_op = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    if block_size != 64:
        score_op = score_op.wide
        sel_op = sel_op.wide
    ref_scores = torch.empty((rows, capacity), dtype=torch.float32, device=dev)
    ref_active = torch.empty((rows,), dtype=torch.bool, device=dev)
    ref_pos = torch.empty((rows,), dtype=torch.int64, device=dev)
    ref_cur = torch.empty((rows,), dtype=torch.int64, device=dev)
    ref_lens = torch.empty((rows,), dtype=torch.int32, device=dev)
    ref_topk = torch.empty((rows,), dtype=torch.int32, device=dev)
    score_op(
        q_fp8.view(torch.uint8),
        w,
        mean,
        table,
        slots,
        seq_lens,
        ref_scores,
        ref_active,
        ref_pos,
        ref_cur,
        ref_lens,
        ref_topk,
        q_fp8.stride(0),
        w.stride(0),
        table.shape[1],
        table.stride(0),
        slots.stride(0),
        seq_lens.stride(0),
        mean.shape[0],
        mean.stride(0),
        capacity,
        ref_scores.stride(0),
        4,
    )
    ref_packed = torch.empty((rows, 513), dtype=torch.int64, device=dev)
    sel_op(ref_scores, ref_cur, kv_cache, table, ref_pos, ref_active, ref_packed, 4)
    out_ref = torch.zeros_like(query)
    decode_op = modern.compiled_op(modern.decode_op_kind(dev, block_size))
    extra_kw = (
        {"k_scale": kv_scales[0], "v_scale": kv_scales[1], "fp8_mma": True}
        if kv_dtype_name == "fp8"
        else {}
    )
    decode_op(
        query,
        kv_cache,
        ref_packed,
        table,
        ref_pos,
        ref_active,
        out_ref,
        dummy_self.scale,
        4,
        True,
        None,
        True,
        True,
        **extra_kw,
    )
    torch.cuda.synchronize()
    diff = (out_fused.float() - out_ref.float()).abs().max().item()
    assert diff < 1e-2, f"max_abs={diff} exceeds tolerance"

    # num_regions > 512 must fall through to the separate path (returns False)
    wide_table = torch.zeros((num_reqs, 100), dtype=torch.int32, device=dev)
    meta_long = SimpleNamespace(
        block_table=wide_table,
        slot_mapping=slots,
        seq_lens=seq_lens,
        query_start_loc=meta.query_start_loc,
    )
    dummy_self.max_num_regions = 1024
    assert (
        patch_mod._try_fused_score_select_decode(
            dummy_self,
            query,
            kv_cache,
            meta_long,
            out_fused,
            q_fp8,
            proxy_key,
            w,
            proxy_z,
            summary_updated=True,
            kv_scales=kv_scales,
            query_len=4,
        )
        is False
    )


def test_decode_score_select_packed_slot_at_eff_cap_boundary():
    """Verify packed last slot clamps to eff_cap (matching select_and_prepare)."""
    op = _require_m890_op()
    from vllm_sail import _custom_ops

    sel_op = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    assert sel_op is not None

    dev = torch.device("cuda")
    num_reqs, qlen, block_size, eff_cap = 8, 4, 64, 32
    rows = num_reqs * qlen
    rpb = block_size // 8
    pages_per_req = eff_cap // rpb
    num_pages = num_reqs * pages_per_req + 4

    q_fp8 = torch.zeros((rows, 1, 8, 256), dtype=torch.uint8, device=dev)
    w = torch.ones((rows, 1, 8), dtype=torch.float32, device=dev)
    mean = torch.zeros((num_pages, rpb, 256), dtype=torch.uint8, device=dev)
    kv_cache = torch.zeros(
        (num_pages, 1, block_size, 384), dtype=torch.bfloat16, device=dev
    )
    table = torch.arange(num_reqs * pages_per_req, dtype=torch.int32, device=dev).view(
        num_reqs, pages_per_req
    )
    # seq_lens = eff_cap * 8 + 8 -> current_in >= eff_cap on token 3
    seq_lens = torch.full((num_reqs,), eff_cap * 8 + 8, dtype=torch.int32, device=dev)
    slots = torch.zeros((rows,), dtype=torch.int64, device=dev)

    packed = torch.empty((rows, 513), dtype=torch.int64, device=dev)
    out_pos = torch.empty((rows,), dtype=torch.int64, device=dev)
    out_cur = torch.empty((rows,), dtype=torch.int64, device=dev)
    out_act = torch.empty((rows,), dtype=torch.bool, device=dev)
    out_len = torch.empty((rows,), dtype=torch.int32, device=dev)
    out_tlen = torch.empty((rows,), dtype=torch.int32, device=dev)
    op(
        q_fp8,
        w,
        mean,
        table,
        slots,
        seq_lens,
        kv_cache,
        out_act,
        out_pos,
        out_cur,
        out_len,
        out_tlen,
        packed,
        q_fp8.stride(0),
        w.stride(0),
        table.shape[1],
        table.stride(0),
        slots.stride(0),
        seq_lens.stride(0),
        mean.shape[0],
        mean.stride(0),
        eff_cap,
        qlen,
    )
    ref_scores = torch.zeros((rows, eff_cap), dtype=torch.float32, device=dev)
    ref_packed = torch.empty((rows, 513), dtype=torch.int64, device=dev)
    sel_op(ref_scores, out_cur, kv_cache, table, out_pos, out_act, ref_packed, qlen)
    torch.cuda.synchronize()
    assert torch.equal(packed[:, 512], ref_packed[:, 512])
