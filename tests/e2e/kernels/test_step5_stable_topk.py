# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 stable topk and 4-in-1 select+prepare."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]

_TOPK = 512
_REGION_TOKENS = 8


def _make_extreme_scores(rows: int, width: int, device: str, seed: int):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn(rows, width, generator=gen, dtype=torch.float32)
    # Mix boundary and extreme distributions across rows.
    for r in range(rows):
        kind = r % 8
        if kind == 1:
            # Quantized ties (many duplicate values)
            scores[r].mul_(4.0).round_()
        elif kind == 2:
            # All ties (+0.0 / -0.0)
            scores[r].fill_(0.0)
            scores[r, ::2] = -0.0
        elif kind == 3:
            # Partial NaNs
            scores[r, ::7] = float("nan")
        elif kind == 4:
            # Mostly NaNs
            scores[r].fill_(float("nan"))
            scores[r, ::31] = 1.5
        elif kind == 5:
            # All NaNs
            scores[r].fill_(float("nan"))
        elif kind == 6:
            # +/- inf mixed with finite
            scores[r, ::17] = float("inf")
            scores[r, 1::23] = float("-inf")
        elif kind == 7:
            # All identical non-zero finite values
            scores[r].fill_(-3.25)
    return scores.to(device=device)


def _encode_reference_regions(
    selected,
    kv_cache,
    block_table,
    positions,
    active,
    query_len: int,
):
    """CPU reference matching step5_dsa_decode_fused::PrepareParams::encode."""

    sel = selected.cpu().tolist()
    tbl = block_table.cpu().tolist()
    pos = positions.cpu().tolist()
    act = active.cpu().tolist()

    page_count = kv_cache.shape[0]
    page_size = kv_cache.shape[2]
    regions_per_page = page_size // _REGION_TOKENS
    block_stride = kv_cache.stride(0)
    token_stride = kv_cache.stride(2)
    table_width = block_table.shape[1]
    requests = block_table.shape[0]

    out = []
    for row in range(len(sel)):
        if not act[row]:
            out.append([])
            continue
        p = pos[row]
        req = row // query_len
        encoded = []
        for region_id in sel[row][: _TOPK + 1]:
            if region_id < 0 or region_id > p // _REGION_TOKENS:
                continue
            if req < 0 or req >= requests:
                continue
            logical_page, in_page = divmod(region_id, regions_per_page)
            if logical_page >= table_width:
                continue
            page = tbl[req][logical_page]
            if page < 0 or page >= page_count:
                continue
            kv_off = page * block_stride + in_page * _REGION_TOKENS * token_stride
            visible = min(_REGION_TOKENS, p - region_id * _REGION_TOKENS + 1)
            encoded.append(((kv_off >> 6) << 4) | visible)
        encoded.sort()
        out.append(encoded)
    return out


def test_decode_stable_selector_matches_reference_after_graph_replay():
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    torch.manual_seed(165)
    scores = torch.randn(8, 32768, device="cuda")
    scores[1].mul_(4).round_()
    scores[2].fill_(0.0)
    scores[2, ::2] = -0.0
    scores[3, ::19] = float("nan")
    scores[4, ::13] = float("inf")
    current = torch.tensor(
        [8199, 8704, 9216, 8192, 8192, 32, 4095, 9217], device="cuda"
    )
    select_regions(scores, current, 512, sort=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = select_regions(scores, current, 512, sort=False)

    for _ in range(2):
        expected = select_regions(scores, current, 512, sort=True)
        graph.replay()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        current.add_(1)


@pytest.mark.parametrize("rows", [32, 48])
def test_decode_select_and_prepare_matches_reference_across_tiers(rows):
    """Verify 3-in-1 and 4-in-1 across 1024t/512t dispatch, all 3 tiers, and graph replay."""
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    if getattr(torch.ops._ppu_C, "step5_dsa_decode_select_and_prepare", None) is None:
        pytest.skip("step5_dsa_decode_select_and_prepare op is not compiled")

    width = 32768
    query_len = 4
    requests = rows // query_len
    page_size = 64
    regions_per_page = page_size // _REGION_TOKENS
    table_width = width // regions_per_page
    page_count = table_width + 16

    scores = _make_extreme_scores(rows, width, "cuda", seed=2026 + rows)

    # Span Direct-Rank (0, 1, 64), Hybrid (65..17408), and Tier-3 (>17408..32768).
    tier_currents = [
        0,
        1,
        64,
        65,
        512,
        1024,
        4096,
        8704,
        16384,
        17408,
        17409,
        20000,
        32768,
    ]
    current = torch.tensor(
        [tier_currents[r % len(tier_currents)] for r in range(rows)],
        dtype=torch.int64,
        device="cuda",
    )
    positions = current * _REGION_TOKENS + (
        torch.arange(rows, dtype=torch.int64, device="cuda") % _REGION_TOKENS
    )
    active = torch.ones(rows, dtype=torch.bool, device="cuda")
    active[0] = False  # Exercise inactive row path

    # Strided KV cache geometry matching production [blocks, kv_heads=1, block_size, 2*head_dim=384].
    kv_cache = torch.empty(
        (page_count, 1, page_size, 384), dtype=torch.bfloat16, device="cuda"
    )
    block_table = (
        torch.arange(table_width, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(requests, table_width)
        .contiguous()
    )

    # 1. Verify 3-in-1 fused selector is bit-exact against sort=True reference.
    ref_selected = select_regions(scores, current, _TOPK, sort=True)
    fused_3in1 = select_regions(scores, current, _TOPK, sort=False)
    torch.testing.assert_close(fused_3in1, ref_selected, atol=0, rtol=0)

    # 2. Verify 4-in-1 select+prepare inside CUDA Graph capture + replay.
    packed = torch.empty((rows, _TOPK + 1), dtype=torch.int64, device="cuda")
    _custom_ops.step5_dsa_decode_select_and_prepare(
        scores, current, kv_cache, block_table, positions, active, packed, query_len
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _custom_ops.step5_dsa_decode_select_and_prepare(
            scores, current, kv_cache, block_table, positions, active, packed, query_len
        )
    graph.replay()

    expected_packed = _encode_reference_regions(
        ref_selected, kv_cache, block_table, positions, active, query_len
    )
    packed_cpu = packed.cpu().tolist()
    for r in range(rows):
        if not active[r].item():
            assert packed_cpu[r][0] == 0
            continue
        actual_valid = sorted(v for v in packed_cpu[r] if v != 0)
        assert actual_valid == expected_packed[r], (
            f"row={r} current={current[r].item()} mismatch: "
            f"len(actual)={len(actual_valid)} vs len(expected)={len(expected_packed[r])}"
        )


@pytest.mark.parametrize("rows", [32, 48])
@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize("page_size", [64, 256, 384, 1024])
def test_decode_select_and_prepare_end_to_end_matches_unfused_decode(
    rows, use_gate, page_size
):
    """Verify 4-in-1 + preprepared=True native decode matches unfused select + decode."""
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops import dsa_native as modern
    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    decode_op = modern.compiled_op("decode_wide" if page_size > 128 else "decode")
    select_prep = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    if page_size > 128:
        select_prep = getattr(select_prep, "wide", None)
    if decode_op is None or select_prep is None:
        pytest.skip("Step-5 native decode or select_and_prepare op is not compiled")

    width = 24576
    query_len = 4
    requests = rows // query_len
    regions_per_page = page_size // _REGION_TOKENS
    table_width = (width + regions_per_page - 1) // regions_per_page
    page_count = table_width + 4

    torch.manual_seed(77 + rows + int(use_gate))
    query = torch.randn((rows, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    # Production strided KV cache view: block_stride >= 2 * page_size * 384 (required by can_prepare).
    kv_cache_full = (
        torch.randn(
            (page_count, 2, page_size, 384), dtype=torch.bfloat16, device="cuda"
        )
        * 0.25
    )
    kv_cache = kv_cache_full[:, :1, :, :]
    scores = torch.randn((rows, width), dtype=torch.float32, device="cuda")
    # Cover Direct-Rank (32), Hybrid (4096, 16384), and Tier-3 (20480).
    cur_vals = [32, 512, 4096, 16384, 20480]
    current = torch.tensor(
        [cur_vals[r % len(cur_vals)] for r in range(rows)],
        dtype=torch.int64,
        device="cuda",
    )
    positions = current * _REGION_TOKENS + (
        torch.arange(rows, dtype=torch.int64, device="cuda") % _REGION_TOKENS
    )
    active = torch.ones(rows, dtype=torch.bool, device="cuda")
    active[-1] = False
    block_table = (
        torch.arange(table_width, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(requests, table_width)
        .contiguous()
    )
    gate = (
        torch.randn((rows, 16), dtype=torch.bfloat16, device="cuda")
        if use_gate
        else None
    )
    scale = 192**-0.5

    # Check both selector variants against an independent stable CPU rank.
    ref_regions = torch.full((rows, _TOPK + 1), -1, dtype=torch.int64)
    for row, (row_scores, end) in enumerate(
        zip(scores.cpu(), current.cpu().tolist(), strict=True)
    ):
        count = min(_TOPK, end)
        chosen = torch.argsort(row_scores[:end], descending=True, stable=True)[:count]
        ref_regions[row, _TOPK - count : _TOPK] = chosen.sort().values
        ref_regions[row, _TOPK] = end
    ref_regions = ref_regions.to(query.device)
    selected = select_regions(scores, current, _TOPK, sort=True)
    torch.testing.assert_close(selected, ref_regions, atol=0, rtol=0)
    ref_out = torch.empty_like(query)
    decode_op(
        query,
        kv_cache,
        ref_regions,
        block_table,
        positions,
        active,
        ref_out,
        scale,
        query_len,
        True,
        gate,
        True,
        False,
    )

    packed = torch.empty((rows, _TOPK + 1), dtype=torch.int64, device="cuda")
    select_prep(
        scores, current, kv_cache, block_table, positions, active, packed, query_len
    )
    expected = _encode_reference_regions(
        ref_regions, kv_cache, block_table, positions, active, query_len
    )
    for row, codes in enumerate(packed[:-1].cpu().tolist()):
        assert sorted(code for code in codes if code) == expected[row], row
    fused_out = torch.empty_like(query)
    decode_op(
        query,
        kv_cache,
        packed,
        block_table,
        positions,
        active,
        fused_out,
        scale,
        query_len,
        True,
        gate,
        True,
        True,
    )

    torch.testing.assert_close(fused_out, ref_out, atol=2e-3, rtol=1e-2)


def test_decode_selector_misaligned_scores_falls_back_cleanly():
    """Contiguous FP32 view with 4-byte offset must bypass float4 fused paths cleanly."""
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import select_regions
    from vllm_sail.patch.performance.step5_dsa_prefill import (
        _can_fused_select_and_prepare,
    )

    rows = 32
    width = 24576
    query_len = 4
    requests = rows // query_len
    page_size = 64
    table_width = width // (page_size // _REGION_TOKENS)
    page_count = table_width + 4

    torch.manual_seed(313)
    backing = torch.randn(rows * width + 1, dtype=torch.float32, device="cuda")
    misaligned_scores = backing[1:].view(rows, width)
    assert misaligned_scores.is_contiguous()
    assert (misaligned_scores.data_ptr() & 15) != 0

    current = torch.full((rows,), 4096, dtype=torch.int64, device="cuda")
    positions = current * _REGION_TOKENS + 3
    active = torch.ones(rows, dtype=torch.bool, device="cuda")
    block_table = (
        torch.arange(table_width, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .expand(requests, table_width)
        .contiguous()
    )
    query = torch.empty((rows, 16, 192), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(query)
    kv_cache = torch.empty(
        (page_count, 2, page_size, 384), dtype=torch.bfloat16, device="cuda"
    )[:, :1, :, :]

    assert not _can_fused_select_and_prepare(
        query,
        kv_cache,
        misaligned_scores,
        current,
        _TOPK,
        block_table,
        positions,
        active,
        out,
        query_len,
    )

    actual = select_regions(misaligned_scores, current, _TOPK, sort=False)
    expected = select_regions(misaligned_scores, current, _TOPK, sort=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("rows", "regions", "kind"),
    [
        (32, 516, "random"),
        (32, 516, "nan"),
        (1024, 4096, "ties"),
        (1024, 8192, "inf"),
        (1024, 16384, "random"),
    ],
)
def test_prefill_fused_selector_matches_reference(rows, regions, kind):
    """Single-pass SM89 prefill selector must be bit-exact vs threads=256/1024 reference."""
    import torch

    from vllm_sail.models.step5.ops.selector_v2 import select_regions

    torch.manual_seed(909 + rows + regions)
    scores = torch.randn((rows, regions), dtype=torch.float32, device="cuda")
    if kind == "ties":
        scores.mul_(4).round_()
    elif kind == "nan":
        scores[:, ::37] = float("nan")
        scores[::3] = float("nan")
    elif kind == "inf":
        scores[:, ::53] = float("inf")
        scores[:, ::71] = float("-inf")

    current = torch.randint(0, regions + 1, (rows,), dtype=torch.int64, device="cuda")
    current[:6] = torch.tensor(
        [0, 1, 511, 512, regions - 1, regions], dtype=torch.int64, device="cuda"
    )

    ref_threads = 256 if rows >= 1000 else 1024
    expected = select_regions(scores, current, _TOPK, sort=True, threads=ref_threads)
    actual_sorted = select_regions(scores, current, _TOPK, sort=True)
    actual_unsorted = select_regions(scores, current, _TOPK, sort=False)
    torch.testing.assert_close(actual_sorted, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_unsorted, expected, atol=0, rtol=0)
