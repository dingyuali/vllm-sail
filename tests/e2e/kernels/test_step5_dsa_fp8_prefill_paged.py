# SPDX-License-Identifier: Apache-2.0
"""Device parity and guard tests for Step-5 direct paged FP8 DSA prefill."""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.ppu


def _require_sm89_paged_prefill_ops():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU device is unavailable")
    if tuple(torch.cuda.get_device_capability(0)) != (8, 9):
        pytest.skip("Step-5 paged FP8 prefill requires SM89 (ZW-M890P)")

    from vllm_sail import _custom_ops

    op_dense = _custom_ops.step5_dsa_fp8_prefill_op()
    op_paged = _custom_ops.step5_dsa_fp8_prefill_paged_op()
    if op_dense is None or op_paged is None:
        pytest.skip("step5_dsa_fp8_prefill / step5_dsa_fp8_prefill_paged not compiled")
    return op_dense, op_paged


@pytest.mark.parametrize(
    "name,q_len,kv_len,block_size,width,dtype_name,mode,inject_nan,invalid_page",
    [
        (
            "sparse_bs64_e4m3",
            512,
            8192,
            64,
            513,
            "float8_e4m3fn",
            "sparse",
            False,
            False,
        ),
        (
            "sparse_bs64_uint8_invpage",
            512,
            8192,
            64,
            513,
            "uint8",
            "sparse",
            False,
            True,
        ),
        (
            "dense_complete_bs64",
            256,
            2048,
            64,
            513,
            "float8_e4m3fn",
            "dense",
            False,
            False,
        ),
        (
            "dense_small_bs32",
            256,
            2048,
            32,
            513,
            "float8_e4m3fn",
            "dense",
            False,
            False,
        ),
        (
            "wide_sparse_bs192_tail_and_invalid_page",
            64,
            8133,
            192,
            513,
            "uint8",
            "sparse_i64",
            False,
            True,
        ),
        (
            "wide_dense_bs192_page_boundaries",
            256,
            2041,
            192,
            513,
            "float8_e4m3fn",
            "dense",
            False,
            False,
        ),
        (
            "wide_bs960_reuse",
            256,
            8133,
            960,
            513,
            "float8_e4m3fn",
            "reuse_i64",
            False,
            False,
        ),
        (
            "fallback_splits_q32",
            32,
            8192,
            64,
            513,
            "float8_e4m3fn",
            "sparse",
            False,
            False,
        ),
        (
            "fallback_dup_q256",
            256,
            4096,
            64,
            513,
            "float8_e4m3fn",
            "duplicate",
            False,
            False,
        ),
        (
            "masked_nan_protection",
            256,
            4096,
            64,
            513,
            "float8_e4m3fn",
            "sparse",
            True,
            False,
        ),
        (
            "non_aligned_kv_len",
            512,
            8133,
            64,
            513,
            "float8_e4m3fn",
            "sparse",
            False,
            False,
        ),
        (
            "sparse_int64_regions",
            512,
            8192,
            64,
            513,
            "float8_e4m3fn",
            "sparse_i64",
            False,
            False,
        ),
        (
            "reuse_q4_int64_regions",
            512,
            8192,
            64,
            513,
            "float8_e4m3fn",
            "reuse_i64",
            False,
            False,
        ),
    ],
)
def test_step5_dsa_fp8_prefill_paged_bit_exact(
    name, q_len, kv_len, block_size, width, dtype_name, mode, inject_nan, invalid_page
):
    import torch

    from vllm_sail.models.step5.ops.fp8_prefill_inputs import (
        prepare_fp8_prefill_inputs,
    )

    op_dense, op_paged = _require_sm89_paged_prefill_ops()
    if block_size & (block_size - 1):
        op_paged = getattr(op_paged, "wide", None)
        assert op_paged is not None, "wide FP8 paged prefill op is not compiled"
    torch.manual_seed(42)
    device = "cuda"
    heads, dim = 16, 192
    scale = 1.0 / math.sqrt(dim)
    num_logical = (kv_len + block_size - 1) // block_size
    num_phys = num_logical + 8

    q = torch.randn((q_len, heads, dim), dtype=torch.bfloat16, device=device)
    cache_raw = torch.randn(
        (num_phys, 1, block_size, 2 * dim), dtype=torch.bfloat16, device=device
    )
    cache = cache_raw.clamp(-448, 448).to(torch.float8_e4m3fn)
    if dtype_name == "uint8":
        cache = cache.view(torch.uint8)
    pages = torch.randperm(num_phys, dtype=torch.int32, device=device)[
        :num_logical
    ].contiguous()
    if invalid_page and num_logical > 4:
        pages[2] = -1
    positions = torch.arange(kv_len - q_len, kv_len, dtype=torch.int64, device=device)
    if mode == "dense":
        regions = torch.full((q_len, width), -1, dtype=torch.int32, device=device)
        for i in range(q_len):
            lim = int(positions[i].item()) // 8
            if lim > 0:
                regions[i, :lim] = torch.arange(lim, dtype=torch.int32, device=device)
            regions[i, -1] = lim
    elif mode == "duplicate":
        regions = torch.randint(
            0, kv_len // 8, (q_len, width), dtype=torch.int32, device=device
        )
        regions[:, 1] = regions[:, 0]
    elif mode == "reuse_i64":
        # Unique, overlapping regions across adjacent 4 queries so Q4 KV reuse
        # (reuse::prefill_mixed_paged) is selected instead of the fallback path.
        num_regions = kv_len // 8
        groups = (q_len + 3) // 4
        g_base = torch.randint(
            0, num_regions - width - 120, (groups, 1), dtype=torch.int64, device=device
        )
        offsets = torch.arange(width, dtype=torch.int64, device=device)[None, :]
        regions = g_base.repeat_interleave(4, dim=0)[:q_len] + offsets
        q_in_g = (torch.arange(q_len, device=device) % 4)[:, None].to(torch.int64)
        regions[:, -32:] = regions[:, -32:] + q_in_g * 32
        regions[:, -2] = -1
        regions[:, -1] = (1 << 32) + 1
        positions = torch.full((q_len,), kv_len - 1, dtype=torch.int64, device=device)
    elif mode == "sparse_i64":
        regions = torch.randint(
            0, kv_len // 8, (q_len, width), dtype=torch.int64, device=device
        )
        regions[:, ::17] = -1
        regions[:, ::29] = (1 << 32) + 1
    else:
        regions = torch.randint(
            0, kv_len // 8, (q_len, width), dtype=torch.int32, device=device
        )
        regions[:, ::17] = -1

    if inject_nan:
        last_pp = int(pages[-1].item())
        cache.view(torch.uint8)[last_pp, 0, -1, :] = 0x7F
        positions = torch.clamp(positions, max=kv_len - block_size - 1)
        regions = torch.clamp(regions, max=(kv_len - block_size) // 8 - 1)

    k, v, slots = prepare_fp8_prefill_inputs(cache, pages, regions, kv_len)
    ref = torch.empty_like(q)
    op_dense(q, k, v, slots, positions, 8, kv_len, scale, 1.0, 0.75, 1.25, ref)

    out = torch.empty_like(q)
    op_paged(
        q,
        cache,
        pages,
        regions.unsqueeze(1),
        positions,
        8,
        kv_len,
        scale,
        1.0,
        0.75,
        1.25,
        out,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), f"{name}: non-finite output"
    assert torch.equal(out, ref), (
        f"{name}: max_abs={(out.float() - ref.float()).abs().max().item()}"
    )


def test_step5_dsa_fp8_prefill_paged_guards_and_int64_dispatch(monkeypatch):
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.dsa_native import fp8_prefill_request
    from vllm_sail.models.step5.ops.fp8_prefill_inputs import (
        prepare_fp8_prefill_inputs,
    )

    op_dense, op_paged = _require_sm89_paged_prefill_ops()
    torch.manual_seed(11)
    device = "cuda"
    rows = 8
    q = torch.randn((rows, 16, 192), dtype=torch.bfloat16, device=device)
    cache = (
        torch.randn((4, 1, 64, 384), dtype=torch.bfloat16, device=device)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    pages = torch.arange(4, dtype=torch.int32, device=device)
    positions = torch.full((rows,), 63, dtype=torch.int64, device=device)

    # Region width > 1024 must be rejected to protect grouped_live_tiles SMEM.
    wide_regions = torch.zeros((rows, 1, 1025), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        op_paged(
            q, cache, pages, wide_regions, positions, 8, 64, 0.1, 1.0, 1.0, 1.0, None
        )

    # Non-positive / non-finite scales must be rejected.
    small_regions = torch.zeros((rows, 1, 8), dtype=torch.int32, device=device)
    for bad_scales in ((1.0, 0.0, 1.0), (1.0, 1.0, -1.0), (float("nan"), 1.0, 1.0)):
        with pytest.raises(RuntimeError):
            op_paged(
                q, cache, pages, small_regions, positions, 8, 64, 0.1, *bad_scales, None
            )

    # int64 regions (matching NativeFP8Prefill's batch buffer) with two distinct
    # valid regions (0 and 1) plus 2**32 sentinels must dispatch to paged_op
    # directly and must not truncate 2**32 to region 0.
    paged_hits = [0]

    def _spy_paged(*args, **kwargs):
        paged_hits[0] += 1
        return op_paged(*args, **kwargs)

    monkeypatch.setattr(
        _custom_ops, "step5_dsa_fp8_prefill_paged_op", lambda: _spy_paged
    )

    int64_regions = torch.full((rows, 8), 1 << 32, dtype=torch.int64, device=device)
    int64_regions[:, 0] = 0
    int64_regions[:, 1] = 1
    k, v, slots = prepare_fp8_prefill_inputs(cache, pages, int64_regions, 64)
    ref = torch.empty_like(q)
    op_dense(q, k, v, slots, positions, 8, 64, 0.1, 1.0, 0.75, 1.25, ref)

    # Sanity check: truncating 2**32 -> 0 would change the normalized attention output.
    trunc_regions = int64_regions.to(torch.int32)
    kt, vt, slots_t = prepare_fp8_prefill_inputs(cache, pages, trunc_regions, 64)
    bad_ref = torch.empty_like(q)
    op_dense(q, kt, vt, slots_t, positions, 8, 64, 0.1, 1.0, 0.75, 1.25, bad_ref)
    assert not torch.equal(ref, bad_ref), "test setup must distinguish 2**32 truncation"

    out = torch.empty_like(q)
    fp8_prefill_request(
        q,
        cache,
        int64_regions,
        pages,
        positions,
        64,
        0.1,
        out,
        k_scale=0.75,
        v_scale=1.25,
    )
    torch.cuda.synchronize()
    assert paged_hits[0] == 1, "short Q with int64 regions must hit paged_op directly"
    assert torch.equal(out, ref)


@pytest.mark.parametrize(
    "rows,block,kv_len,width,paged",
    [
        (32, 64, 65536, 513, True),
        (32, 192, 65536, 513, True),
        (64, 640, 65536, 513, True),
        (64, 48, 65536, 513, False),
        (64, 640, 65536, 1024, False),
        (128, 640, 65536, 257, True),
        (128, 640, 65536, 513, False),
        (128, 640, 65537, 513, True),
        (256, 640, 65536, 513, False),
        (384, 640, 131072, 513, True),
        (512, 640, 131072, 513, True),
        (513, 640, 131072, 513, False),
        (64, 640, 32768, 513, False),
        (16, 640, 8192, 513, True),
    ],
)
@pytest.mark.parametrize("wide_op", [False, True])
def test_step5_dsa_fp8_prefill_dispatch(
    monkeypatch, rows, block, kv_len, width, paged, wide_op
):
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops import fp8_prefill_inputs
    from vllm_sail.models.step5.ops.dsa_native import fp8_prefill_request

    direct_result, wide_result, gather_result = object(), object(), object()

    def direct(*args):
        return direct_result

    if wide_op:
        direct.wide = lambda *args: wide_result
    monkeypatch.setattr(_custom_ops, "step5_dsa_fp8_prefill_paged_op", lambda: direct)
    monkeypatch.setattr(
        _custom_ops,
        "step5_dsa_fp8_prefill_op",
        lambda: lambda *args: gather_result,
    )
    monkeypatch.setattr(
        fp8_prefill_inputs, "prepare_fp8_prefill_inputs", lambda *args: (None,) * 3
    )
    q = torch.empty(rows, 16, 192, dtype=torch.bfloat16)
    cache = torch.empty(1, 1, block, 384, dtype=torch.uint8)
    regions = torch.empty(rows, width, dtype=torch.int64)
    pages = torch.zeros(1, dtype=torch.int32)
    pos = torch.zeros(rows, dtype=torch.int64)
    out = fp8_prefill_request(q, cache, regions, pages, pos, kv_len, 0.1, q)
    if paged and block & (block - 1) == 0:
        assert out is direct_result
    elif paged and wide_op:
        assert out is wide_result
    else:
        assert out is gather_result


@pytest.mark.parametrize("block", [192, 256])
def test_wide_fp8_prefill_plans_from_mrv2_upper_bounds(monkeypatch, block):
    import numpy as np
    import torch
    from vllm.forward_context import override_forward_context
    from vllm.models.step5.nvidia.ops.sparse_prefill_pages import kv_page_stride

    from tests.support.step5_attention_cases import prefill_lifecycle_case
    from tests.support.step5_attention_testing import prepare_case
    from vllm_sail.models.step5.ops.dsa_native import NativeFP8Prefill

    _require_sm89_paged_prefill_ops()
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND", "native")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_PPU", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v0")
    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", "0")
    case = prefill_lifecycle_case(block=block, scored=False, rows=32)
    case["tensors"]["kv_cache"]["dtype"] = "torch.float8_e4m3fn"
    for name in ("k_scale", "v_scale"):
        case["tensors"][name] = {"shape": [1], "dtype": "torch.float32"}
    case["synthetic"].update(k_scale=0.75, v_scale=1.25)
    data = prepare_case(case, "native")
    metadata = data.metadata
    query = data.tensors["query"]
    cache = data.tensors["kv_cache"]
    layout = data.module._PrefillLayout(
        16, 192, 1, query.dtype, True, block, kv_page_stride(cache)
    )
    exact_lengths = np.array(case["synthetic"]["seq_lens"])
    actual_positions = metadata.step5_runtime[1]
    upper_bounds = exact_lengths + np.array([3, 0])

    def run():
        with override_forward_context(data.context):
            data.reset()
            return data.call().clone()

    exact_native = run()
    original_cpu = torch.Tensor.cpu
    length_reads = []

    def track_cpu(tensor, *args, **kwargs):
        if tensor.is_cuda and tensor.data_ptr() == metadata.seq_lens.data_ptr():
            length_reads.append(True)
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", track_cpu)
    data.impl.num_speculative_tokens = 3
    metadata.step5_runtime = data.impl.plan_prefill_step(
        metadata, query.shape[0], upper_bounds, layout, actual_positions
    )
    planned = metadata.step5_runtime
    assert isinstance(planned[5], NativeFP8Prefill)
    assert planned[5].positions.data_ptr() == actual_positions.data_ptr()
    assert planned[5].host_positions[0] == data.host_positions[0] + 3
    torch.testing.assert_close(run(), exact_native, atol=0, rtol=0)
    assert not length_reads

    with monkeypatch.context() as reference_env:
        reference_env.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND", "flashinfer")
        metadata.step5_runtime = data.impl.plan_prefill_step(
            metadata, query.shape[0], exact_lengths, layout
        )
        exact_reference = run()

    metadata.step5_runtime = planned
    monkeypatch.setattr(planned[5], "bind", lambda *args: "test_bind_rejection")
    torch.testing.assert_close(run(), exact_reference, atol=0, rtol=0)
    torch.testing.assert_close(run(), exact_reference, atol=0, rtol=0)
    assert len(length_reads) == 1
    assert metadata.step5_runtime is planned
