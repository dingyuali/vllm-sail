# SPDX-License-Identifier: Apache-2.0
"""E2E tests for Step-5 BF16 native DSA prefill with FP8 KV cache on Zhenwu M890."""

from __future__ import annotations

import math

import pytest
import torch

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _skip_unless_m890():
    if not torch.cuda.is_available():
        pytest.skip("requires PPU/CUDA device")
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("requires Zhenwu M890 (cap 8.9)")
    import vllm_sail._C  # noqa: F401

    assert hasattr(torch.ops._ppu_C, "step5_dsa_native_prefill"), (
        "step5_dsa_native_prefill must be compiled on Zhenwu M890"
    )
    from vllm_sail.models.step5.ops.dsa_native import _op_supports_fp8_scales

    assert _op_supports_fp8_scales(torch.ops._ppu_C.step5_dsa_native_prefill), (
        "step5_dsa_native_prefill schema must expose k_scale/v_scale on Zhenwu M890"
    )


def _reference_prefill_fp8(
    q: torch.Tensor,
    cache_fp8: torch.Tensor,
    regions: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
) -> torch.Tensor:
    """FP32 reference over dequantized FP8 paged KV cache."""
    device = q.device
    rows, heads, dim = q.shape
    block_size = cache_fp8.shape[2]
    width = regions.shape[1]
    kv_f32 = cache_fp8.view(torch.float8_e4m3fn).float()
    out = torch.zeros((rows, heads, dim), device=device, dtype=torch.float32)
    q_f32 = q.float()
    for r in range(rows):
        p = int(pos[r].item())
        if p < 0:
            continue
        live = min(width, p // 8 + 1)
        req = int(owners[r].item())
        ks = []
        vs = []
        for s in range(live):
            reg = int(regions[r, width - live + s].item())
            if reg < 0 or reg > p // 8:
                continue
            page = int(table[req, (reg * 8) // block_size].item())
            off = (reg * 8) % block_size
            n = min(8, p - reg * 8 + 1)
            kv_slice = kv_f32[page, 0, off : off + n]
            ks.append(kv_slice[:, :dim] * k_scale)
            vs.append(kv_slice[:, dim:] * v_scale)
        if not ks:
            continue
        k_cat = torch.cat(ks, dim=0)  # [T, D]
        v_cat = torch.cat(vs, dim=0)  # [T, D]
        logits = torch.matmul(q_f32[r], k_cat.transpose(0, 1)) * scale
        probs = torch.softmax(logits, dim=-1)
        out[r] = torch.matmul(probs, v_cat)
    return out.to(torch.bfloat16)


def _make_problem(
    *,
    req_q_lens: list[int],
    req_kv_lens: list[int],
    heads: int,
    block_size: int,
    cache_dtype: torch.dtype,
    k_scale_val: float,
    v_scale_val: float,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dim = 192
    num_reqs = len(req_q_lens)
    total_q = sum(req_q_lens)
    max_kv = max(req_kv_lens)
    pages_per_req = (max_kv + block_size - 1) // block_size
    total_pages = num_reqs * pages_per_req

    q = (
        torch.randn(
            (total_q, heads, dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.5
    )
    kv_bf16 = torch.randn(
        (total_pages, 1, block_size, 2 * dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    cache_e4m3 = kv_bf16.to(torch.float8_e4m3fn)
    cache = cache_e4m3.view(torch.uint8) if cache_dtype == torch.uint8 else cache_e4m3

    perm = torch.randperm(total_pages, device="cuda", generator=gen).to(torch.int32)
    table = perm.view(num_reqs, pages_per_req).contiguous()

    starts = [0]
    owners_list = []
    pos_list = []
    for req_idx, (ql, kvl) in enumerate(zip(req_q_lens, req_kv_lens, strict=True)):
        starts.append(starts[-1] + ql)
        owners_list.append(torch.full((ql,), req_idx, device="cuda", dtype=torch.int64))
        pos_list.append(torch.arange(kvl - ql, kvl, device="cuda", dtype=torch.int64))
    owners = torch.cat(owners_list)
    pos = torch.cat(pos_list)

    max_regions = (max_kv + 7) // 8
    width = min(513, max_regions)
    regions = torch.full((total_q, width), -1, device="cuda", dtype=torch.int64)
    for r in range(total_q):
        p = int(pos[r].item())
        live = min(width, p // 8 + 1)
        avail = p // 8 + 1
        if avail <= live:
            sel = torch.arange(avail, device="cuda", dtype=torch.int64)
        else:
            sel = (
                torch.randperm(avail, device="cuda", generator=gen)[:live].sort().values
            )
        # Inject one invalid (-1) slot occasionally to test masking
        if live > 3 and r % 7 == 0:
            sel[1] = -1
        regions[r, width - live :] = sel

    k_scale = torch.tensor([k_scale_val], device="cuda", dtype=torch.float32)
    v_scale = torch.tensor([v_scale_val], device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(dim)
    logical = max(1, (max_kv + 7) // 8)
    return (
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        starts,
        logical,
        scale,
        k_scale,
        v_scale,
    )


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("query_tile", [1, 2, 4, 8])
@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.uint8])
@pytest.mark.parametrize("block_size", [64, 128])
def test_step5_dsa_native_prefill_fp8_kv_accuracy(
    heads: int,
    query_tile: int,
    cache_dtype: torch.dtype,
    block_size: int,
):
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import _upload_tiles, request_tiles

    q, cache, regions, table, owners, pos, starts, logical, scale, k_scale, v_scale = (
        _make_problem(
            req_q_lens=[13, 21],
            req_kv_lens=[197, 260],
            heads=heads,
            block_size=block_size,
            cache_dtype=cache_dtype,
            k_scale_val=0.73,
            v_scale_val=1.41,
            seed=heads * 100 + query_tile * 10 + block_size,
        )
    )
    tiles = _upload_tiles(request_tiles(starts, 0, q.shape[0], 16), q.device)
    out = torch.empty_like(q)
    torch.ops._ppu_C.step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out,
        logical,
        scale,
        query_tile,
        k_scale,
        v_scale,
    )
    ref = _reference_prefill_fp8(
        q, cache, regions, table, owners, pos, scale, 0.73, 1.41
    )
    assert out.isfinite().all()
    diff = (out.float() - ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"


def test_step5_dsa_native_prefill_fp8_kv_partition_scaled_and_lifecycle():
    """Exercise Partition=True, Scaled=True (groups > 64) and NativePrefill lifecycle."""
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import NativePrefill

    # 1088 tokens -> 68 groups of 16 rows (> 64 triggers Partition=True, Scaled=True)
    req_q_lens = [544, 544]
    req_kv_lens = [1024, 1280]
    q, cache, regions, table, owners, pos, starts, logical, scale, k_scale, v_scale = (
        _make_problem(
            req_q_lens=req_q_lens,
            req_kv_lens=req_kv_lens,
            heads=16,
            block_size=64,
            cache_dtype=torch.float8_e4m3fn,
            k_scale_val=0.85,
            v_scale_val=1.25,
            seed=4242,
        )
    )
    consumer = NativePrefill(
        q.shape,
        q.device,
        pos.cpu().tolist(),
        regions.shape[1],
        scale,
        query_tile=8,
        batch_attention=True,
    )
    consumer.owners = owners
    consumer.chunk_rows = (544, 544)
    consumer.fixup_positions(pos)

    out = torch.empty_like(q)
    reason = consumer.bind(q, cache, table, starts, out, k_scale, v_scale)
    assert reason is None, f"unexpected bind reject: {reason}"
    consumer.prepare_chunk(0, q[:544], cache, regions[:544], table, owners[:544])
    consumer.prepare_chunk(544, q[544:], cache, regions[544:], table, owners[544:])
    consumer.finish(q, cache, out)
    consumer.release()

    # Verify a deterministic sample of rows against FP32 reference
    sample_idx = torch.tensor([0, 7, 15, 256, 543, 544, 800, 1087], device="cuda")
    ref_sample = _reference_prefill_fp8(
        q[sample_idx],
        cache,
        regions[sample_idx],
        table,
        owners[sample_idx],
        pos[sample_idx],
        scale,
        0.85,
        1.25,
    )
    got_sample = out[sample_idx]
    assert out.isfinite().all()
    diff = (got_sample.float() - ref_sample.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        got_sample.float().flatten(), ref_sample.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"


def test_step5_dsa_native_prefill_fp8_kv_non_batched_and_invalid_scales():
    """Exercise NativePrefill(batch_attention=False) and invalid FP8 scale rejection."""
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import NativePrefill

    q, cache, regions, table, owners, pos, starts, logical, scale, k_scale, v_scale = (
        _make_problem(
            req_q_lens=[16, 20],
            req_kv_lens=[128, 192],
            heads=16,
            block_size=64,
            cache_dtype=torch.float8_e4m3fn,
            k_scale_val=0.9,
            v_scale_val=1.1,
            seed=9001,
        )
    )
    consumer = NativePrefill(
        q.shape,
        q.device,
        pos.cpu().tolist(),
        regions.shape[1],
        scale,
        query_tile=8,
        batch_attention=False,
    )
    consumer.owners = owners
    consumer.chunk_rows = (16, 20)
    consumer.fixup_positions(pos)

    out = torch.empty_like(q)
    assert consumer.bind(q, cache, table, starts, out, None, v_scale) == "fp8_kv_scale"
    assert (
        consumer.bind(q, cache, table, starts, out, k_scale.to(torch.bfloat16), v_scale)
        == "fp8_kv_scale"
    )

    reason = consumer.bind(q, cache, table, starts, out, k_scale, v_scale)
    assert reason is None, f"unexpected bind reject: {reason}"
    consumer.prepare_chunk(0, q[:16], cache, regions[:16], table, owners[:16])
    consumer.prepare_chunk(16, q[16:], cache, regions[16:], table, owners[16:])
    consumer.finish(q, cache, out)
    consumer.release()

    ref = _reference_prefill_fp8(q, cache, regions, table, owners, pos, scale, 0.9, 1.1)
    assert out.isfinite().all()
    diff = (out.float() - ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"


@pytest.mark.parametrize("heads", [8, 16])
def test_step5_dsa_native_prefill_fp8_kv_private_path(heads: int):
    """Exercise native_tile<Private=true, FP8=true> (union count > 4 * kWidth = 2052)."""
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import _upload_tiles, request_tiles

    gen = torch.Generator(device="cuda").manual_seed(7000 + heads)
    dim = 192
    block_size = 64
    q_len = 8
    width = 513
    # 8 rows with disjoint 512-region slices -> union count = 4096 > 4 * 513 (2052),
    # forcing step5_native_attention_kernel to dispatch native_tile<Private=true, FP8=true>.
    kv_len = 32768  # 4096 regions
    num_pages = kv_len // block_size
    q = (
        torch.randn(
            (q_len, heads, dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.5
    )
    kv_bf16 = torch.randn(
        (num_pages, 1, block_size, 2 * dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    cache = kv_bf16.to(torch.float8_e4m3fn)
    table = (
        torch.randperm(num_pages, device="cuda", generator=gen)
        .to(torch.int32)
        .view(1, num_pages)
        .contiguous()
    )
    owners = torch.zeros((q_len,), device="cuda", dtype=torch.int64)
    pos = torch.full((q_len,), kv_len - 1, device="cuda", dtype=torch.int64)
    regions = torch.empty((q_len, width), device="cuda", dtype=torch.int64)
    for r in range(q_len):
        base = r * 512
        regions[r, :512] = torch.arange(
            base, base + 512, device="cuda", dtype=torch.int64
        )
        regions[r, 512] = -1

    tiles = _upload_tiles(request_tiles([0, q_len], 0, q_len, 16), q.device)
    out = torch.empty_like(q)
    k_scale = torch.tensor([0.77], device="cuda", dtype=torch.float32)
    v_scale = torch.tensor([1.33], device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(dim)
    logical = kv_len // 8

    torch.ops._ppu_C.step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out,
        logical,
        scale,
        8,
        k_scale,
        v_scale,
    )
    ref = _reference_prefill_fp8(
        q, cache, regions, table, owners, pos, scale, 0.77, 1.33
    )
    assert out.isfinite().all()
    diff = (out.float() - ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"


def test_step5_dsa_native_prefill_fp8_kv_custom_ops_api():
    """Exercise _custom_ops.step5_dsa_native_prefill FP8 forwarding and error guards."""
    _skip_unless_m890()
    from vllm_sail._custom_ops import step5_dsa_native_prefill
    from vllm_sail.models.step5.ops.dsa_native import _upload_tiles, request_tiles

    q, cache, regions, table, owners, pos, starts, logical, scale, k_scale, v_scale = (
        _make_problem(
            req_q_lens=[16],
            req_kv_lens=[160],
            heads=16,
            block_size=64,
            cache_dtype=torch.float8_e4m3fn,
            k_scale_val=0.8,
            v_scale_val=1.2,
            seed=8080,
        )
    )
    tiles = _upload_tiles(request_tiles(starts, 0, q.shape[0], 16), q.device)
    out = torch.empty_like(q)

    step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out,
        logical,
        scale,
        8,
        k_scale,
        v_scale,
    )
    ref = _reference_prefill_fp8(q, cache, regions, table, owners, pos, scale, 0.8, 1.2)
    assert out.isfinite().all()
    diff = (out.float() - ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"

    with pytest.raises(ValueError, match="fp8_kv_scale"):
        step5_dsa_native_prefill(
            q, cache, regions, table, owners, pos, tiles, out, logical, scale, 8
        )

    alias_scale = out.view(torch.float32).reshape(-1)[:1]
    with pytest.raises(ValueError, match="output_alias"):
        step5_dsa_native_prefill(
            q,
            cache,
            regions,
            table,
            owners,
            pos,
            tiles,
            out,
            logical,
            scale,
            8,
            alias_scale,
            v_scale,
        )


def test_step5_dsa_native_prefill_fp8_kv_split_rows():
    """Exercise Partition=True, Scaled=True, SplitRows=True, FP8=True (cut_code > 0)."""
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import _upload_tiles, request_tiles

    gen = torch.Generator(device="cuda").manual_seed(6161)
    heads, dim, block_size = 16, 192, 64
    # 1040 rows -> 65 groups of 16 rows (> 64 triggers Partition=True, Scaled=True).
    # Within each 8-row tile, rows 0..3 and rows 4..7 share 256 regions and each
    # half has 257 exclusive regions -> state.count = 770 <= 2052, paired = 256,
    # paired * 20 >= state.count -> cut_code > 0 -> SplitRows=True.
    q_len = 1040
    kv_len = 8192  # 1024 regions
    num_pages = kv_len // block_size

    q = (
        torch.randn(
            (q_len, heads, dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.5
    )
    kv_bf16 = torch.randn(
        (num_pages, 1, block_size, 2 * dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    cache = kv_bf16.to(torch.float8_e4m3fn)
    table = (
        torch.randperm(num_pages, device="cuda", generator=gen)
        .to(torch.int32)
        .view(1, num_pages)
        .contiguous()
    )
    owners = torch.zeros((q_len,), device="cuda", dtype=torch.int64)
    pos = torch.full((q_len,), kv_len - 1, device="cuda", dtype=torch.int64)

    shared = torch.arange(0, 256, device="cuda", dtype=torch.int64)
    left_only = torch.arange(256, 513, device="cuda", dtype=torch.int64)
    right_only = torch.arange(513, 770, device="cuda", dtype=torch.int64)
    left_row = torch.cat([shared, left_only])
    right_row = torch.cat([shared, right_only])
    tile_pair = torch.cat(
        [left_row.unsqueeze(0).expand(4, -1), right_row.unsqueeze(0).expand(4, -1)],
        dim=0,
    )
    regions = tile_pair.repeat(q_len // 8, 1).contiguous()

    tiles = _upload_tiles(request_tiles([0, q_len], 0, q_len, 16), q.device)
    out = torch.empty_like(q)
    k_scale = torch.tensor([0.82], device="cuda", dtype=torch.float32)
    v_scale = torch.tensor([1.18], device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(dim)
    logical = kv_len // 8

    torch.ops._ppu_C.step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out,
        logical,
        scale,
        8,
        k_scale,
        v_scale,
    )
    assert out.isfinite().all()

    sample_idx = torch.tensor([0, 3, 4, 7, 512, 516, 1035, 1039], device="cuda")
    ref_sample = _reference_prefill_fp8(
        q[sample_idx],
        cache,
        regions[sample_idx],
        table,
        owners[sample_idx],
        pos[sample_idx],
        scale,
        0.82,
        1.18,
    )
    got_sample = out[sample_idx]
    diff = (got_sample.float() - ref_sample.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        got_sample.float().flatten(), ref_sample.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"


def test_step5_dsa_native_prefill_fp8_kv_issue_value_early():
    """Exercise Partition=True, Scaled=True, IssueValueEarly=True, FP8=True."""
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import _upload_tiles, request_tiles

    gen = torch.Generator(device="cuda").manual_seed(7272)
    heads, dim, block_size = 16, 192, 64
    # 1040 rows -> 65 groups (> 64 triggers Partition=True, Scaled=True).
    # All rows select the exact same full dense set of 512 regions (0..511)
    # with pos = 4095 -> count == width == live == 512 and cut_code == 0,
    # forcing native_tile<false, 16, false, IssueValueEarly=true, true, true, true>.
    q_len = 1040
    kv_len = 4096  # 512 regions
    width = 512
    num_pages = kv_len // block_size

    q = (
        torch.randn(
            (q_len, heads, dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.5
    )
    kv_bf16 = torch.randn(
        (num_pages, 1, block_size, 2 * dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    cache = kv_bf16.to(torch.float8_e4m3fn)
    table = (
        torch.randperm(num_pages, device="cuda", generator=gen)
        .to(torch.int32)
        .view(1, num_pages)
        .contiguous()
    )
    owners = torch.zeros((q_len,), device="cuda", dtype=torch.int64)
    pos = torch.full((q_len,), kv_len - 1, device="cuda", dtype=torch.int64)
    regions = (
        torch.arange(width, device="cuda", dtype=torch.int64)
        .unsqueeze(0)
        .expand(q_len, width)
        .contiguous()
    )

    tiles = _upload_tiles(request_tiles([0, q_len], 0, q_len, 16), q.device)
    out = torch.empty_like(q)
    k_scale = torch.tensor([0.79], device="cuda", dtype=torch.float32)
    v_scale = torch.tensor([1.22], device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(dim)
    logical = kv_len // 8

    torch.ops._ppu_C.step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out,
        logical,
        scale,
        8,
        k_scale,
        v_scale,
    )
    assert out.isfinite().all()

    sample_idx = torch.tensor([0, 7, 8, 15, 512, 519, 1032, 1039], device="cuda")
    ref_sample = _reference_prefill_fp8(
        q[sample_idx],
        cache,
        regions[sample_idx],
        table,
        owners[sample_idx],
        pos[sample_idx],
        scale,
        0.79,
        1.22,
    )
    got_sample = out[sample_idx]
    diff = (got_sample.float() - ref_sample.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        got_sample.float().flatten(), ref_sample.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"max_abs={diff.max().item()}"
    assert cos > 0.9998, f"cos={cos}"


@pytest.mark.parametrize("query_tile", [1, 2, 4, 8])
def test_step5_dsa_native_prefill_fp8_kv_extreme_q(query_tile: int):
    """Verify finite BF16 Q outside FP16 range (|Q|=65536 and |Q|=1e-6) avoids NaN/underflow."""
    _skip_unless_m890()
    from vllm_sail.models.step5.ops.dsa_native import _upload_tiles, request_tiles

    dim, heads, block_size, q_len = 192, 16, 64, 8
    table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    owners = torch.zeros((q_len,), device="cuda", dtype=torch.int64)
    pos = torch.full((q_len,), 31, device="cuda", dtype=torch.int64)
    regions = (
        torch.arange(4, device="cuda", dtype=torch.int64)
        .unsqueeze(0)
        .expand(q_len, 4)
        .contiguous()
    )
    tiles = _upload_tiles(request_tiles([0, q_len], 0, q_len, 16), pos.device)
    k_scale = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    v_scale = torch.tensor([1.0], device="cuda", dtype=torch.float32)

    # Case 1: Q = 65536 (finite in BF16, overflows unscaled FP16), K = 0, V = 1 -> output must be 1.0
    q_huge = torch.full(
        (q_len, heads, dim), 65536.0, device="cuda", dtype=torch.bfloat16
    )
    cache_k0_v1 = torch.zeros(
        (1, 1, block_size, 2 * dim), device="cuda", dtype=torch.bfloat16
    )
    cache_k0_v1[..., dim:] = 1.0
    cache_fp8 = cache_k0_v1.to(torch.float8_e4m3fn)
    out = torch.empty_like(q_huge)
    torch.ops._ppu_C.step5_dsa_native_prefill(
        q_huge,
        cache_fp8,
        regions,
        table,
        owners,
        pos,
        tiles,
        out,
        4,
        1.0 / math.sqrt(dim),
        query_tile,
        k_scale,
        v_scale,
    )
    assert out.isfinite().all()
    assert (out.float() - 1.0).abs().max().item() < 1e-2

    # Case 2: Tiny Q = 1e-6 (subnormal in FP16 without prescaling) with non-zero K/V
    gen = torch.Generator(device="cuda").manual_seed(9191 + query_tile)
    q_tiny = (
        torch.randn(
            (q_len, heads, dim), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 1e-6
    )
    kv_rand = torch.randn(
        (1, 1, block_size, 2 * dim), device="cuda", dtype=torch.bfloat16, generator=gen
    ).to(torch.float8_e4m3fn)
    out_tiny = torch.empty_like(q_tiny)
    scale_tiny = 1e6 / math.sqrt(dim)
    torch.ops._ppu_C.step5_dsa_native_prefill(
        q_tiny,
        kv_rand,
        regions,
        table,
        owners,
        pos,
        tiles,
        out_tiny,
        4,
        scale_tiny,
        query_tile,
        k_scale,
        v_scale,
    )
    ref_tiny = _reference_prefill_fp8(
        q_tiny, kv_rand, regions, table, owners, pos, scale_tiny, 1.0, 1.0
    )
    assert out_tiny.isfinite().all()
    diff = (out_tiny.float() - ref_tiny.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        out_tiny.float().flatten(), ref_tiny.float().flatten(), dim=0
    ).item()
    assert diff.max().item() < 0.03, f"tiny_q max_abs={diff.max().item()}"
    assert cos > 0.9998, f"tiny_q cos={cos}"


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("query_tile", [1, 2, 4, 8])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_step5_dsa_native_prefill_fused_gate_bit_exact(
    heads: int,
    query_tile: int,
    kv_dtype: torch.dtype,
):
    """Fused headwise_sigmoid_gate in BF16 MMA native prefill must be bit-exact."""
    _skip_unless_m890()
    from vllm.models.step5.nvidia.ops.attention_gate import headwise_sigmoid_gate

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.dsa_native import (
        NativePrefill,
        _op_supports_gate,
        _upload_tiles,
        request_tiles,
    )

    op = torch.ops._ppu_C.step5_dsa_native_prefill
    assert _op_supports_gate(op), "step5_dsa_native_prefill op missing gate schema"

    (
        q,
        cache_fp8,
        regions,
        table,
        owners,
        pos,
        starts,
        logical,
        scale,
        k_scale,
        v_scale,
    ) = _make_problem(
        req_q_lens=[13, 21],
        req_kv_lens=[197, 260],
        heads=heads,
        block_size=64,
        cache_dtype=torch.float8_e4m3fn,
        k_scale_val=0.85,
        v_scale_val=1.25,
        seed=900 + heads * 10 + query_tile,
    )
    if kv_dtype == torch.bfloat16:
        cache = cache_fp8.to(torch.bfloat16)
        scale_kw = {}
    else:
        cache = cache_fp8
        scale_kw = {"k_scale": k_scale, "v_scale": v_scale}

    gen = torch.Generator(device="cuda").manual_seed(777 + heads + query_tile)
    # Non-contiguous outer stride to verify gs/gh handling
    gate_buf = torch.randn(
        (q.shape[0], heads + 4), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    gate = gate_buf[:, :heads]

    tiles = _upload_tiles(request_tiles(starts, 0, q.shape[0], 16), q.device)
    out_unfused = torch.empty_like(q)
    _custom_ops.step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out_unfused,
        logical,
        scale,
        query_tile,
        **scale_kw,
    )
    ref = headwise_sigmoid_gate(out_unfused.flatten(1), gate).view_as(out_unfused)

    out_fused = torch.empty_like(q)
    _custom_ops.step5_dsa_native_prefill(
        q,
        cache,
        regions,
        table,
        owners,
        pos,
        tiles,
        out_fused,
        logical,
        scale,
        query_tile,
        gate=gate,
        **scale_kw,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_fused.view(torch.uint16), ref.view(torch.uint16)), (
        f"heads={heads} tile={query_tile} kv={kv_dtype}: "
        f"max_abs={(out_fused.float() - ref.float()).abs().max().item()}"
    )

    # Also verify NativePrefill batched lifecycle sets _gate_applied=True and matches ref
    plan = NativePrefill(
        query_shape=q.shape,
        device=q.device,
        host_positions=pos.cpu().tolist(),
        region_count=regions.shape[1],
        scale=scale,
        query_tile=query_tile,
        batch_attention=True,
    )
    plan.owners = owners
    plan.chunk_rows = (q.shape[0],)
    plan.fixup_positions(pos)
    out_plan = torch.empty_like(q)
    reason = plan.bind(
        q,
        cache,
        table,
        starts,
        out_plan,
        k_scale if kv_dtype != torch.bfloat16 else None,
        v_scale if kv_dtype != torch.bfloat16 else None,
        gate=gate,
    )
    assert reason is None, f"NativePrefill.bind rejected: {reason}"
    plan.prepare_chunk(0, q, cache, regions, table, owners)
    plan.finish(q, cache, out_plan)
    assert plan._gate_applied is True
    plan.release()
    torch.cuda.synchronize()
    assert torch.equal(out_plan.view(torch.uint16), ref.view(torch.uint16))


def test_step5_dsa_native_prefill_fused_gate_non_batched_and_edges():
    """Cover non-batched multi-chunk gate slicing, gh>1, empty rows, and broadcast gate fallback."""
    _skip_unless_m890()
    from vllm.models.step5.nvidia.ops.attention_gate import headwise_sigmoid_gate

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.dsa_native import (
        NativePrefill,
        _upload_tiles,
        request_tiles,
    )

    heads = 16
    (
        q,
        cache_fp8,
        regions,
        table,
        owners,
        pos,
        starts,
        logical,
        scale,
        k_scale,
        v_scale,
    ) = _make_problem(
        req_q_lens=[13, 21],
        req_kv_lens=[197, 260],
        heads=heads,
        block_size=64,
        cache_dtype=torch.float8_e4m3fn,
        k_scale_val=0.85,
        v_scale_val=1.25,
        seed=1234,
    )
    # Force an empty/all-masked row (denom == 0) in chunk 0
    regions[3].fill_(-1)

    gen = torch.Generator(device="cuda").manual_seed(1235)
    # Non-unit inner stride gh == 2
    gate_wide = torch.randn(
        (q.shape[0], heads * 2), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    gate_gh2 = gate_wide[:, ::2]
    assert gate_gh2.stride(1) == 2

    tiles = _upload_tiles(request_tiles(starts, 0, q.shape[0], 16), q.device)
    out_unfused = torch.empty_like(q)
    _custom_ops.step5_dsa_native_prefill(
        q,
        cache_fp8,
        regions,
        table,
        owners,
        pos,
        tiles,
        out_unfused,
        logical,
        scale,
        8,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    ref = headwise_sigmoid_gate(out_unfused.flatten(1), gate_gh2.contiguous()).view_as(
        out_unfused
    )

    # 1. Multi-chunk non-batched NativePrefill with gh == 2 and empty row
    plan = NativePrefill(
        query_shape=q.shape,
        device=q.device,
        host_positions=pos.cpu().tolist(),
        region_count=regions.shape[1],
        scale=scale,
        query_tile=8,
        batch_attention=False,
    )
    plan.owners = owners
    plan.chunk_rows = (13, 21)
    plan.fixup_positions(pos)
    out_nb = torch.empty_like(q)
    reason = plan.bind(
        q, cache_fp8, table, starts, out_nb, k_scale, v_scale, gate=gate_gh2
    )
    assert reason is None
    assert plan._gate is gate_gh2
    plan.prepare_chunk(0, q[:13], cache_fp8, regions[:13], table, owners[:13])
    assert plan._gate_applied is False
    plan.prepare_chunk(13, q[13:], cache_fp8, regions[13:], table, owners[13:])
    assert plan._gate_applied is True
    plan.finish(q, cache_fp8, out_nb)
    plan.release()
    torch.cuda.synchronize()
    assert torch.equal(out_nb.view(torch.uint16), ref.view(torch.uint16))
    assert not out_nb[3].count_nonzero()

    # 2. Broadcast 0-stride gate must be cleanly skipped in bind() without raising ValueError
    gate_bcast = gate_wide[:1, :heads].expand(q.shape[0], heads)
    plan2 = NativePrefill(
        query_shape=q.shape,
        device=q.device,
        host_positions=pos.cpu().tolist(),
        region_count=regions.shape[1],
        scale=scale,
        query_tile=8,
        batch_attention=True,
    )
    plan2.owners = owners
    plan2.chunk_rows = (q.shape[0],)
    plan2.fixup_positions(pos)
    out_bcast = torch.empty_like(q)
    reason2 = plan2.bind(
        q, cache_fp8, table, starts, out_bcast, k_scale, v_scale, gate=gate_bcast
    )
    assert reason2 is None
    assert plan2._gate is None
    plan2.prepare_chunk(0, q, cache_fp8, regions, table, owners)
    plan2.finish(q, cache_fp8, out_bcast)
    assert plan2._gate_applied is False
    plan2.release()
    torch.cuda.synchronize()
    assert torch.equal(out_bcast.view(torch.uint16), out_unfused.view(torch.uint16))
