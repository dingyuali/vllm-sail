# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 prefill score v2."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("block_size", [128, 256, 384, 512, 1024])
def test_prefill_score_v2_packs_large_blocks(monkeypatch, block_size):
    from types import SimpleNamespace

    import torch
    from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.score_pipeline import LayerScoreContext
    from vllm_sail.models.step5.ops.sparse_attention_opt import grouped_paged_logits

    if _custom_ops.step5_dsa_prefill_score_native_op() is None:
        pytest.skip("step5_dsa_prefill_score_native op not compiled")

    # The same logical history is placed in different physical pages, with
    # a strided cache, reversed page IDs, and a partial final score page.
    regions = 8191
    history = torch.arange(8192 * 256, device="cuda", dtype=torch.int32)
    history = ((history // 256 + history % 256) % 120).to(torch.uint8).view(-1, 256)
    torch.manual_seed(31)
    query = (torch.randn(512, 1, 4, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(512, 1, 4, device="cuda")
    lengths = torch.arange(regions - 511, regions + 1, device="cuda", dtype=torch.int32)
    spans = torch.tensor(
        [(row, 16, 0) for row in range(0, 512, 16)], device="cuda", dtype=torch.int32
    )
    native = _custom_ops.step5_dsa_prefill_score_native
    calls = []

    def record(*args):
        calls.append(args[1])
        return native(*args)

    monkeypatch.setattr(_custom_ops, "step5_dsa_prefill_score_native", record)
    adapter = object()
    original_pack = Step5FlashInferSparse.pack_summaries
    expected = None
    for summaries in (8, block_size // 8):
        count = (history.shape[0] + summaries - 1) // summaries
        mean = torch.zeros(count, summaries + 1, 256, device="cuda", dtype=torch.uint8)
        mean = mean[:, :summaries]
        table = torch.arange(count - 1, -1, -1, device="cuda", dtype=torch.int32)[None]
        logical = torch.zeros_like(mean)
        logical.view(-1, 256)[: history.shape[0]].copy_(history)
        mean.index_copy_(0, table[0].long(), logical)
        impl = SimpleNamespace(
            adapter=adapter, summary_cache=SimpleNamespace(mean=mean)
        )
        meta = SimpleNamespace(block_table=table, num_actual_reqs=1)
        context = LayerScoreContext(impl, meta, query, None, 1)
        context.group = 0
        context.runtime = (None, None, regions)
        packed, pages = context.pack(original_pack, adapter, mean, table, regions)
        assert context.rejected is None
        assert context.packed[0] is packed
        assert context.pack(original_pack, adapter, mean, table, regions)[0] is packed
        assert pages == 256
        scores = grouped_paged_logits(
            query,
            weights,
            packed,
            lengths,
            spans,
            regions,
            pages,
            4,
            1,
            unit_scales_h4=True,
        )
        assert calls[-1] is packed
        if expected is None:
            expected = packed, scores
        else:
            torch.testing.assert_close(packed, expected[0], atol=0, rtol=0)
            torch.testing.assert_close(scores, expected[1], atol=0, rtol=0)


@pytest.mark.parametrize(
    ("rows", "regions", "next_n"), [(8192, 4096, 2), (8192, 4095, 1), (8160, 4096, 2)]
)
def test_prefill_score_v2_mixed_history(monkeypatch, rows, regions, next_n):
    from types import SimpleNamespace

    import torch
    import triton

    from vllm_sail.models.step5.ops import score_pipeline, sparse_attention_opt

    torch.manual_seed(31)
    query = (torch.randn(rows, 1, 4, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 4, device="cuda")
    weights[0, 0, 0] = float("nan")
    pages = triton.cdiv(regions, 32)
    packed = torch.empty((2 * pages, 32 * 260), device="cuda", dtype=torch.uint8)
    packed[:, :8192].copy_(
        (torch.randn(2 * pages, 8192, device="cuda") / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    packed[1, :8192] = 0
    # Give one full-history row a Top-512 boundary separated by a few FP32 ULPs.
    tie_row = 9 * next_n
    q_bytes = query[tie_row, 0].view(torch.uint8)
    q_bytes.zero_()
    q_bytes[0, 254] = 0x38
    q_bytes[1, 255] = 0x38
    weights[tie_row, 0] = torch.tensor([1.0, 2**-20, 0.0, 0.0], device="cuda")
    key_bytes = packed[:pages, :8192].view(pages, 32, 256)
    key_bytes[:, :, 254] = 0x38
    key_bytes[:, :, 255] = 0
    key_bytes[:15, :, 254] = 0x40
    key_bytes[15, :31, 254] = 0x40
    key_bytes[15, 31, 255] = 0x38
    packed[:, 8192:].view(torch.float32).fill_(1)
    packed = packed.view(2 * pages, 32, 1, 260)
    lengths = (
        torch.tensor(
            [0, 1, 31, 32, 33, 511, 512, 513, regions - 1, regions],
            device="cuda",
            dtype=torch.int32,
        )
        .repeat(triton.cdiv(rows // next_n, 10))[: rows // next_n]
        .contiguous()
    )
    runtime = [None] * 9
    runtime[2] = regions
    runtime[4] = [SimpleNamespace(lengths=lengths)]
    runtime[8] = [(lengths, None)] if next_n == 2 else None
    monkeypatch.setattr(score_pipeline, "_layer_compact", lambda *_: True)
    monkeypatch.setattr(score_pipeline, "_layer_runtime_key", lambda *_: ())
    plan = score_pipeline.LayerScorePlan(
        runtime, (0, rows // 2, rows), [(0, rows, ())], query, 1, "v2"
    )
    expected_group = 32 if rows >= 8192 and regions >= 4096 else 16
    assert plan.group_rows == expected_group

    def spans(size):
        return torch.tensor(
            [
                (i, min(size, rows - i), int(i >= rows // 2))
                for i in range(0, rows, size)
            ],
            device="cuda",
            dtype=torch.int32,
        )

    args = (query, weights, packed, lengths)
    expected = sparse_attention_opt.grouped_paged_logits(
        *args, spans(16), regions, pages, 4, next_n, group_rows=16
    )
    launches = []
    submit = sparse_attention_opt._submit_scores

    def record(kernel, grid, launch_args, config, *args, **kwargs):
        launches.append((grid[1], config["BULK_TAIL"]))
        return submit(kernel, grid, launch_args, config, *args, **kwargs)

    from vllm_sail import _custom_ops

    monkeypatch.setattr(_custom_ops, "step5_dsa_prefill_score_native_op", lambda: None)
    monkeypatch.setattr(sparse_attention_opt, "_submit_scores", record)
    actual = sparse_attention_opt.grouped_paged_logits(
        *args,
        plan.spans,
        regions,
        pages,
        4,
        next_n,
        group_rows=plan.group_rows,
        grid_cap=plan.grid_cap,
        warps=4 if expected_group == 32 else 2,
        unit_scales_h4=plan.unit_scales_h4,
    )
    assert launches[0][1] == (expected_group == 32)
    if expected_group == 32:
        assert launches[0][0] == 4
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    top = expected[tie_row].topk(513)
    assert 0 < (top.values[511] - top.values[512]).item() <= 1e-5
    assert top.indices[511].item() == 511
    torch.testing.assert_close(
        actual[tie_row].topk(512).indices.sort().values,
        top.indices[:512].sort().values,
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("regions", [4095, 1025])
def test_prefill_score_native_unaligned_width(monkeypatch, regions):
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops import sparse_attention_opt

    native_op = _custom_ops.step5_dsa_prefill_score_native_op()
    if native_op is None:
        pytest.skip("step5_dsa_prefill_score_native op not compiled")

    torch.manual_seed(17)
    rows = 35
    pages = (regions + 31) // 32
    query = torch.randn(rows, 1, 4, 256, device="cuda", dtype=torch.float32).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn(rows, 1, 4, device="cuda", dtype=torch.float32)
    packed = torch.empty((pages, 8320), device="cuda", dtype=torch.uint8)
    packed[:, :8192] = (
        torch.randn(pages, 8192, device="cuda", dtype=torch.float32)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    packed[:, 8192:] = torch.ones(pages, 32, device="cuda", dtype=torch.float32).view(
        torch.uint8
    )
    lengths = torch.tensor(
        [0, 1, 15, 16, 17, 511, 512, 513, regions - 3, regions - 1, regions] * 3
        + [7, 1023],
        device="cuda",
        dtype=torch.int32,
    )[:rows]
    spans = torch.tensor(
        [[0, 32, 0], [32, rows - 32, 0]], device="cuda", dtype=torch.int32
    )

    native_calls = []
    original_native = _custom_ops.step5_dsa_prefill_score_native

    def record_native(*args, **kwargs):
        native_calls.append(1)
        return original_native(*args, **kwargs)

    monkeypatch.setattr(_custom_ops, "step5_dsa_prefill_score_native", record_native)
    actual = sparse_attention_opt.grouped_paged_logits(
        query,
        weights,
        packed,
        lengths,
        spans,
        regions,
        pages,
        4,
        1,
        group_rows=32,
        grid_cap=8,
        warps=4,
        unit_scales_h4=True,
    )
    assert native_calls == [1]

    monkeypatch.setattr(_custom_ops, "step5_dsa_prefill_score_native_op", lambda: None)
    expected = sparse_attention_opt.grouped_paged_logits(
        query,
        weights,
        packed,
        lengths,
        spans,
        regions,
        pages,
        4,
        1,
        group_rows=32,
        grid_cap=8,
        warps=4,
        unit_scales_h4=True,
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=True)
    for r in range(rows):
        live = int(lengths[r].item())
        if live < regions:
            assert torch.all(actual[r, live:] == float("-inf"))


@pytest.mark.parametrize("next_n", [1, 2])
def test_bucketed_native_prefill_scores_and_pages(next_n):
    import torch
    from vllm.models.step5.nvidia.ops.sparse_indexer import PagedPrefillMetadata

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.prefill_score_buckets import (
        bucket_layout,
        chunk_views,
        select_bucketed,
    )
    from vllm_sail.utils.deep_select import is_deep_select_available

    dense_op = _custom_ops.step5_dsa_prefill_score_native_op()
    bucket_op = _custom_ops.step5_dsa_prefill_score_bucketed_op()
    if dense_op is None or bucket_op is None or not is_deep_select_available():
        pytest.skip("Requires native score kernels and the DeepSelect wheel")

    torch.manual_seed(875)
    device = "cuda"
    regions, rows, split = 8192, 128, 64
    span_rows = [(row, 32, int(row >= split)) for row in range(0, rows, 32)]
    layout = bucket_layout((0, split, rows), (64, 65536), span_rows, regions)
    assert len(layout) == 2
    spans = torch.tensor(span_rows, dtype=torch.int32, device=device)
    query = (torch.randn(rows, 1, 4, 256, device=device) / 8).to(torch.float8_e4m3fn)
    summaries = (
        (torch.randn(512, 32, 1, 260, device=device) / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    weights = torch.randn(rows, 1, 4, device=device)
    weights[17].zero_()
    weights[29, 0, 1] = torch.nan
    token = torch.arange(rows, device=device, dtype=torch.int64)
    current = (token // 8 + torch.where(token < split, 0, 8176)).contiguous()
    lengths = (current[next_n - 1 :: next_n] + 1).int().contiguous()
    dense = torch.empty((rows, regions), device=device)
    compact = torch.empty(
        sum((end - begin) * pitch for begin, end, _, _, pitch in layout),
        device=device,
    )
    args = (query, summaries, weights, lengths, spans)
    dense_op(*args, dense, regions, 256, next_n)
    bucket_op(
        *args, compact, regions, 256, next_n, [value for b in layout for value in b]
    )
    effective = lengths.repeat_interleave(next_n)
    for begin, tile in zip(
        (0, split), chunk_views(compact, layout, 0, rows).views, strict=True
    ):
        end = begin + tile.shape[0]
        valid = torch.arange(tile.shape[1], device=device) < effective[begin:end, None]
        torch.testing.assert_close(
            tile[valid],
            dense[begin:end, : tile.shape[1]][valid],
            atol=0,
            rtol=0,
            equal_nan=True,
        )

    # The selection chunk spans both buckets and writes absolute page offsets.
    begin, end = 32, 96
    current = current[begin:end]
    owners = (token[begin:end] >= split).int()
    table = torch.arange(2 * (regions // 8), device=device, dtype=torch.int32).view(
        2, -1
    )
    pointers = torch.cat(
        (
            torch.zeros(1, device=device, dtype=torch.int32),
            (current.clamp(max=512).int() + 1).cumsum(0, dtype=torch.int32),
        )
    )
    pages_a = torch.empty(int(pointers[-1].item()), dtype=torch.int32, device=device)
    pages_b = torch.empty_like(pages_a)
    page_args = (owners, table)
    a = select_bucketed(
        chunk_views(dense.flatten(), ((0, rows, 0, 0, regions),), begin, end),
        current,
        512,
        current.int(),
        PagedPrefillMetadata(*page_args, pages_a, pointers, 64, 8),
        True,
    )
    b = select_bucketed(
        chunk_views(compact, layout, begin, end),
        current,
        512,
        current.int(),
        PagedPrefillMetadata(*page_args, pages_b, pointers, 64, 8),
        True,
    )
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(pages_a, pages_b, atol=0, rtol=0)


@pytest.mark.parametrize("block_size", [64, 128, 192, 256, 384])
@pytest.mark.parametrize("regions", [513, 4095, 8192])
def test_prefill_score_v2_direct_pack_h4_bit_exact(block_size, regions):
    """Single-pass pack_summary_pages_h4 + prefill_score_native(8192) is bit-exact."""
    import torch
    from vllm.models.step5.nvidia.ops import sparse_indexer

    from vllm_sail import _custom_ops

    if (
        _custom_ops.step5_dsa_prefill_score_native_op() is None
        or _custom_ops.step5_dsa_pack_summary_pages_h4_op() is None
    ):
        pytest.skip("Requires native prefill score and pack_summary_pages_h4 ops")

    torch.manual_seed(77 + block_size + regions)
    rpb = block_size // 8
    batch = 4
    pages = ((regions + 127) // 128) * 4
    cols = (regions + rpb - 1) // rpb + 1
    cache_blocks = batch * cols + 5
    mean = torch.randint(
        0, 240, (cache_blocks, rpb + 1, 256), dtype=torch.uint8, device="cuda"
    )[:, :rpb]
    bt = (
        torch.randperm(batch * cols, dtype=torch.int32, device="cuda")
        .view(batch, cols)
        .contiguous()
    )
    bt[:, -1] = -1

    packed_leg, pages_leg, _ = sparse_indexer._pack_summaries(mean, bt, regions)
    assert pages_leg == pages

    packed_h4 = torch.empty((batch * pages, 8192), dtype=torch.uint8, device="cuda")
    _custom_ops.step5_dsa_pack_summary_pages_h4(mean, bt, packed_h4, regions, pages)

    rows = 128
    query = (torch.randn(rows, 1, 4, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 4, device="cuda", dtype=torch.float32)
    lengths = torch.randint(1, regions + 1, (rows,), dtype=torch.int32, device="cuda")
    spans = torch.tensor(
        [(i * 32, 32, i % batch) for i in range(rows // 32)],
        dtype=torch.int32,
        device="cuda",
    )

    out_leg = torch.empty((rows, regions), dtype=torch.float32, device="cuda")
    out_fus = torch.empty((rows, regions), dtype=torch.float32, device="cuda")
    _custom_ops.step5_dsa_prefill_score_native(
        query, packed_leg, weights, lengths, spans, out_leg, regions, pages, 1
    )
    _custom_ops.step5_dsa_prefill_score_native(
        query, packed_h4, weights, lengths, spans, out_fus, regions, pages, 1
    )
    torch.cuda.synchronize()
    assert torch.equal(out_leg, out_fus)
