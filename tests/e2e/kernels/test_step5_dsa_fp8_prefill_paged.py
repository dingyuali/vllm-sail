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
    assert op_dense is not None and op_paged is not None, (
        "step5_dsa_fp8_prefill / step5_dsa_fp8_prefill_paged must be compiled on SM89"
    )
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
        (128, 640, 65536, 513, True),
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

    direct_result, wide_result, from_paged_result, gather_result = (
        object(),
        object(),
        object(),
        object(),
    )

    def direct(*args):
        return direct_result

    if wide_op:
        direct.wide = lambda *args: wide_result
    monkeypatch.setattr(_custom_ops, "step5_dsa_fp8_prefill_paged_op", lambda: direct)
    monkeypatch.setattr(
        _custom_ops,
        "step5_dsa_fp8_prefill_from_paged_op",
        lambda: lambda *args: from_paged_result,
    )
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
    valid_block = block >= 8 and ((block & (block - 1)) == 0 or block % 64 == 0)
    if paged and block & (block - 1) == 0:
        assert out is direct_result
    elif paged and wide_op:
        assert out is wide_result
    elif valid_block:
        assert out is from_paged_result
        monkeypatch.setattr(
            _custom_ops, "step5_dsa_fp8_prefill_from_paged_op", lambda: None
        )
        assert (
            fp8_prefill_request(q, cache, regions, pages, pos, kv_len, 0.1, q)
            is gather_result
        )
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


@pytest.mark.parametrize(
    ("case_name", "kv_len", "width", "v_bias"),
    [
        ("dense_reuse_pos_v", 4096, 512, 48.0),
        ("sparse_reuse_64k_pos_v", 65536, 513, 48.0),
        ("extreme_v_fallback", 4096, 512, 300.0),
    ],
)
def test_step5_dsa_fp8_prefill_fp16_overflow_guard_flat_logits(
    case_name, kv_len, width, v_bias
):
    """Exercise kLaneDenomCap guard on Q4 reuse (q_len>=128, width<=513) and fallback."""
    import torch

    from vllm_sail.models.step5.ops.fp8_prefill_inputs import (
        prepare_fp8_prefill_inputs,
    )

    op_dense, op_paged = _require_sm89_paged_prefill_ops()
    torch.manual_seed(2026 + kv_len + int(v_bias))
    device = "cuda"
    # q_len=256 >= 128 and >= SM count ensures try_reuse=true and splits=1
    # so reuse::prefill (FP16 PV accumulator with kLaneDenomCap guard) executes.
    q_len, block_size, heads, dim = 256, 64, 16, 192
    num_pages = kv_len // block_size
    scale = 1.0 / (dim**0.5)
    k_scale, v_scale = 0.75, 1.25

    # Near-uniform Q/K logits + same-sign large V would overflow unguarded FP16
    # PV accumulators; v_bias=48 stays guarded, v_bias=300 verifies FP32 fallback.
    q = torch.randn((q_len, heads, dim), dtype=torch.bfloat16, device=device) * 0.05
    k_bf16 = (
        torch.randn(
            (num_pages, 1, block_size, dim), dtype=torch.bfloat16, device=device
        )
        * 0.05
    )
    v_bf16 = (
        v_bias
        + torch.randn(
            (num_pages, 1, block_size, dim), dtype=torch.bfloat16, device=device
        )
        * 4.0
    )
    cache = (
        torch.cat([k_bf16, v_bf16], dim=-1)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    pages = torch.randperm(num_pages, dtype=torch.int32, device=device).contiguous()
    positions = torch.full((q_len,), kv_len - 1, dtype=torch.int64, device=device)
    selected_regions = torch.linspace(0, kv_len // 8 - 1, width, device=device).to(
        torch.int32
    )
    regions = selected_regions.unsqueeze(0).expand(q_len, width).contiguous()

    k, v, slots = prepare_fp8_prefill_inputs(cache, pages, regions, kv_len)
    out_dense = torch.empty_like(q)
    out_paged = torch.empty_like(q)
    set_rec = torch.ops._ppu_C.step5_dsa_fp8_prefill_set_record_fallback
    get_fb = torch.ops._ppu_C.step5_dsa_fp8_prefill_last_fallback_count
    set_rec(True)
    try:
        op_dense(
            q,
            k,
            v,
            slots,
            positions,
            8,
            kv_len,
            scale,
            1.0,
            k_scale,
            v_scale,
            out_dense,
        )
        dense_fb = get_fb()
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
            k_scale,
            v_scale,
            out_paged,
        )
        paged_fb = get_fb()
    finally:
        set_rec(False)
    torch.cuda.synchronize()
    if v_bias <= 48:
        assert dense_fb == 0 and paged_fb == 0, (
            f"{case_name}: expected 0 FP32 fallbacks on guarded FP16 path, "
            f"got dense_fb={dense_fb}, paged_fb={paged_fb}"
        )
    else:
        assert dense_fb > 0 and paged_fb > 0, (
            f"{case_name}: expected FP32 overflow fallback (>0), "
            f"got dense_fb={dense_fb}, paged_fb={paged_fb}"
        )
    assert torch.isfinite(out_dense).all(), f"{case_name}: dense non-finite"
    assert torch.isfinite(out_paged).all(), f"{case_name}: paged non-finite"
    assert torch.equal(out_paged, out_dense), f"{case_name}: paged != dense"

    # Verify accuracy against FP32 reference on sampled rows across Q4 groups.
    sample_rows = torch.tensor([0, 1, 3, 64, 127, 128, 254, 255], device=device)
    kv_f32 = cache[pages.long(), 0].reshape(kv_len, 2 * dim).float()
    sel_tok = (
        selected_regions.long().unsqueeze(1) * 8
        + torch.arange(8, device=device).unsqueeze(0)
    ).reshape(-1)
    k_f32 = kv_f32[sel_tok, :dim] * k_scale
    v_f32 = kv_f32[sel_tok, dim:] * v_scale
    q_f32 = q[sample_rows].float()
    logits = torch.einsum("qhd,kd->qhk", q_f32, k_f32) * scale
    probs = torch.softmax(logits, dim=-1)
    ref = torch.einsum("qhk,kd->qhd", probs, v_f32)
    got = out_paged[sample_rows].float()
    cos = torch.nn.functional.cosine_similarity(
        got.flatten(), ref.flatten(), dim=0
    ).item()
    rel = (got - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
    # Unnormalized denominator uses FP32 probabilities while PV MMA quantizes P
    # to E4M3 (3-bit mantissa, 0.5 ULP = 6.25%), so flat same-sign V can have
    # up to ~6.25% coherent rounding offset.
    assert cos > 0.999, f"{case_name}: cos={cos}"
    assert rel < 0.08, f"{case_name}: max_rel={rel}"


@pytest.mark.parametrize(
    ("name", "q_len", "kv_len", "gqa", "kv_dtype", "use_paged", "inject_nan"),
    [
        ("planar_bf16_splits", 8, 4096, 16, "bf16", False, False),
        ("planar_bf16_gqa8", 16, 4096, 8, "bf16", False, False),
        ("planar_bf16_reuse", 256, 4096, 16, "bf16", False, False),
        ("planar_fp8_splits", 8, 4096, 16, "fp8", False, False),
        ("planar_fp8_reuse", 256, 4096, 16, "fp8", False, False),
        ("planar_fp8_masked_nan", 256, 4096, 16, "fp8", False, True),
        ("paged_fp8_splits", 8, 4096, 16, "fp8", True, False),
        ("paged_fp8_reuse_i64", 256, 4096, 16, "fp8", True, False),
    ],
)
def test_step5_dsa_fp8_prefill_fused_gate_bit_exact(
    name, q_len, kv_len, gqa, kv_dtype, use_paged, inject_nan
):
    """Fused headwise sigmoid gate must be bit-exact with headwise_sigmoid_gate."""
    import torch
    from vllm.models.step5.nvidia.ops.attention_gate import headwise_sigmoid_gate

    op_dense, op_paged = _require_sm89_paged_prefill_ops()
    torch.manual_seed(99 + q_len + gqa)
    device = "cuda"
    scale = 1.0 / math.sqrt(192.0)
    q = torch.randn((q_len, gqa, 192), dtype=torch.bfloat16, device=device)
    gate_wide = torch.randn((q_len, gqa * 2), dtype=torch.bfloat16, device=device)
    gate = gate_wide[:, ::2]  # non-contiguous stride
    pos = (
        torch.full((q_len,), kv_len - 97, dtype=torch.int64, device=device)
        if inject_nan
        else torch.arange(kv_len - q_len, kv_len, dtype=torch.int64, device=device)
    )
    max_reg = (kv_len - 128) // 8 if inject_nan else kv_len // 8

    if use_paged:
        block_size = 64
        num_pages = kv_len // block_size + 4
        cache = (
            torch.randn(
                (num_pages, 1, block_size, 384), dtype=torch.bfloat16, device=device
            )
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        pages = torch.randperm(num_pages, dtype=torch.int32, device=device)[
            : kv_len // block_size
        ]
        rdtype = torch.int64 if "i64" in name else torch.int32
        regions = torch.randint(
            0, max_reg, (q_len, 1, 513), dtype=rdtype, device=device
        )
        out_ref = torch.empty_like(q)
        op_paged(
            q, cache, pages, regions, pos, 8, kv_len, scale, 1.0, 1.1, 0.9, out_ref
        )
        ref = headwise_sigmoid_gate(out_ref.flatten(1), gate).view_as(out_ref)
        out_fused = torch.empty_like(q)
        op_paged(
            q,
            cache,
            pages,
            regions,
            pos,
            8,
            kv_len,
            scale,
            1.0,
            1.1,
            0.9,
            out_fused,
            gate,
        )
    else:
        dt = torch.float8_e4m3fn if kv_dtype == "fp8" else torch.bfloat16
        k = torch.randn((kv_len, 1, 192), dtype=torch.bfloat16, device=device).to(dt)
        v = torch.randn((kv_len, 1, 192), dtype=torch.bfloat16, device=device).to(dt)
        if inject_nan:
            v.view(torch.uint8)[kv_len - 1, 0, 0] = 0x7F
        regions = torch.randint(
            0, max_reg, (q_len, 1, 513), dtype=torch.int32, device=device
        )
        out_ref = torch.empty_like(q)
        op_dense(q, k, v, regions, pos, 8, kv_len, scale, 1.0, 1.25, 0.75, out_ref)
        ref = headwise_sigmoid_gate(out_ref.flatten(1), gate).view_as(out_ref)
        out_fused = torch.empty_like(q)
        op_dense(
            q, k, v, regions, pos, 8, kv_len, scale, 1.0, 1.25, 0.75, out_fused, gate
        )

    torch.cuda.synchronize()
    assert torch.equal(out_fused.view(torch.uint16), ref.view(torch.uint16)), (
        f"{name}: max_abs={(out_fused.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.parametrize(
    ("name", "q_len", "kv_len", "block_size", "dtype_name", "use_gate", "edge"),
    [
        ("bf16_q600_gate", 600, 8192, 64, "bf16", True, "normal"),
        ("bf16_bs32_invalid", 128, 8192, 32, "bf16", False, "invalid"),
        ("bf16_nan_fallback", 64, 4096, 64, "bf16", True, "nan"),
        ("fp8_q600_gate", 600, 8192, 64, "fp8", True, "normal"),
        ("fp8_uint8_bs128_i32", 600, 8192, 128, "uint8", True, "i32"),
        ("bf16_wide_bs192_gate", 600, 8192, 192, "bf16", True, "normal"),
        ("fp8_nan_fallback", 64, 4096, 64, "fp8", True, "nan"),
    ],
)
def test_step5_dsa_fp8_prefill_from_paged_matches_planar(
    name, q_len, kv_len, block_size, dtype_name, use_gate, edge
):
    """Fused paged-to-planar FP8/BF16 prefill must be bit-exact vs prepare + planar."""
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.dsa_native import fp8_prefill_request
    from vllm_sail.models.step5.ops.fp8_prefill_inputs import (
        prepare_fp8_prefill_inputs,
    )

    op_dense, _ = _require_sm89_paged_prefill_ops()
    op_from_paged = _custom_ops.step5_dsa_fp8_prefill_from_paged_op()
    if op_from_paged is None:
        pytest.skip("step5_dsa_fp8_prefill_from_paged op is not compiled")

    torch.manual_seed(2026)
    device = "cuda"
    heads = 16
    dim = 192
    scale = dim**-0.5
    num_logical = (kv_len + block_size - 1) // block_size
    num_phys = num_logical + 8

    q = torch.randn((q_len, heads, dim), dtype=torch.bfloat16, device=device) * 0.5
    cache_bf16 = (
        torch.randn(
            (num_phys, 1, block_size, 2 * dim), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    if dtype_name == "bf16":
        cache = cache_bf16
        k_scale, v_scale = 1.0, 1.0
    elif dtype_name == "fp8":
        cache = cache_bf16.clamp(-448, 448).to(torch.float8_e4m3fn)
        k_scale, v_scale = 0.75, 1.25
    else:
        cache = cache_bf16.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        k_scale, v_scale = 0.75, 1.25

    pages = torch.randperm(num_phys, dtype=torch.int32, device=device)[
        :num_logical
    ].contiguous()
    if edge == "invalid" and num_logical > 4:
        pages[2] = -1

    positions = torch.arange(kv_len - q_len, kv_len, dtype=torch.int64, device=device)
    rdtype = torch.int32 if edge == "i32" else torch.int64
    regions = torch.randint(0, kv_len // 8, (q_len, 513), dtype=rdtype, device=device)
    regions[:, -1] = -1

    if edge == "nan":
        p0 = int(pages[0].item())
        if dtype_name == "bf16":
            cache[p0, 0, 0, 0] = float("nan")
        else:
            cache.view(torch.uint8)[p0, 0, 0, 0] = 0x7F
        regions[0, 0] = 0

    gate = (
        torch.randn((q_len, heads), dtype=torch.bfloat16, device=device)
        if use_gate
        else None
    )
    gate_args = (gate,) if gate is not None else ()

    k, v, slots = prepare_fp8_prefill_inputs(cache, pages, regions, kv_len)
    ref = torch.empty_like(q)
    op_dense(
        q,
        k,
        v,
        slots,
        positions,
        8,
        kv_len,
        scale,
        1.0,
        k_scale,
        v_scale,
        ref,
        *gate_args,
    )

    out_direct = torch.empty_like(q)
    op_from_paged(
        q,
        cache,
        pages,
        regions.unsqueeze(1),
        positions,
        8,
        kv_len,
        scale,
        1.0,
        k_scale,
        v_scale,
        out_direct,
        *gate_args,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_direct.view(torch.uint16), ref.view(torch.uint16)), (
        f"{name}: direct from_paged mismatch"
    )

    if q_len > 512 or dtype_name == "bf16":
        out_hl = torch.empty_like(q)
        fp8_prefill_request(
            q,
            cache,
            regions,
            pages,
            positions,
            kv_len,
            scale,
            out_hl,
            k_scale=k_scale,
            v_scale=v_scale,
            gate=gate,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_hl.view(torch.uint16), ref.view(torch.uint16)), (
            f"{name}: fp8_prefill_request mismatch"
        )


@pytest.mark.parametrize(
    ("name", "q_len", "kv_heads", "dtype_name", "fb_mode"),
    [
        ("tail_q1025_fp8", 1025, 1, "fp8", "tail"),
        ("dup_1pct_bf16", 1024, 1, "bf16", "dup_1pct"),
        ("dup_25pct_h2_fp8", 512, 2, "fp8", "dup_25pct"),
        ("nan_all_fp8", 512, 1, "fp8", "nan"),
        ("fp16_overflow_fp8", 256, 1, "fp8", "fp16_overflow"),
        ("fp16_overflow_bf16", 256, 1, "bf16", "fp16_overflow"),
    ],
)
def test_step5_dsa_fp8_prefill_compacted_fallback_regimes(
    name, q_len, kv_heads, dtype_name, fb_mode
):
    """Compacted persistent fallback must be bit-exact across tail/dup/multi-head/NaN."""
    import torch

    from vllm_sail import _custom_ops

    op_dense, _ = _require_sm89_paged_prefill_ops()
    op_from_paged = _custom_ops.step5_dsa_fp8_prefill_from_paged_op()
    if op_from_paged is None:
        pytest.skip("step5_dsa_fp8_prefill_from_paged op is not compiled")

    torch.manual_seed(3031)
    device = "cuda"
    kv_len = 8192
    block_size = 64
    heads = kv_heads * 16
    scale = 192.0**-0.5
    num_logical = kv_len // block_size
    num_phys = num_logical + 8

    q = torch.randn((q_len, heads, 192), dtype=torch.bfloat16, device=device) * 0.5
    raw = (
        torch.randn(
            (num_phys, kv_heads, block_size, 384), dtype=torch.bfloat16, device=device
        )
        * 0.5
    )
    if dtype_name == "bf16":
        cache = raw
        k_scale, v_scale = 1.0, 1.0
    else:
        cache = raw.clamp(-448, 448).to(torch.float8_e4m3fn)
        k_scale, v_scale = 0.75, 1.25

    pages = torch.randperm(num_phys, dtype=torch.int32, device=device)[
        :num_logical
    ].contiguous()
    positions = torch.full((q_len,), kv_len - 1, dtype=torch.int64, device=device)
    groups = (q_len + 3) // 4
    g_base = torch.randint(
        0, kv_len // 8 - 545, (groups, kv_heads, 1), dtype=torch.int32, device=device
    )
    regions = g_base.repeat_interleave(4, dim=0)[:q_len] + torch.arange(
        513, dtype=torch.int32, device=device
    ).view(1, 1, 513)

    if fb_mode == "dup_1pct":
        regions[0, :, 1] = regions[0, :, 0]
        regions[min(q_len - 1, 400), :, 1] = regions[min(q_len - 1, 400), :, 0]
    elif fb_mode == "dup_25pct":
        regions[::16, :, 1] = regions[::16, :, 0]
    elif fb_mode == "nan":
        p0 = int(pages[0].item())
        cache.view(torch.uint8)[p0, 0, 0, 0] = 0x7F
        regions[0, :, 0] = 0
    elif fb_mode == "fp16_overflow":
        # Zero K + high-magnitude V forces uniform attention weights (sum=4104)
        # so reuse::prefill's unnormalized FP16 PV accumulator exceeds 65,504
        # and dynamically appends overflowing groups to fallback_list for FP32.
        raw[:, :, :, :192] = 0.0
        raw[:, :, :, 192:] = 64.0
        cache = (
            raw
            if dtype_name == "bf16"
            else raw.clamp(-448, 448).to(torch.float8_e4m3fn)
        )

    gate = torch.randn((q_len, heads), dtype=torch.bfloat16, device=device)
    flat = cache[pages].permute(0, 2, 1, 3).reshape(-1, kv_heads, 384)[:kv_len]
    k_planar = flat[:, :, :192].contiguous()
    v_planar = flat[:, :, 192:].contiguous()

    # Compare against non-reuse planar reference (q_len sliced to 64-query chunks < 128).
    ref = torch.empty_like(q)
    for start in range(0, q_len, 64):
        end = min(q_len, start + 64)
        op_dense(
            q[start:end],
            k_planar,
            v_planar,
            regions[start:end],
            positions[start:end],
            8,
            kv_len,
            scale,
            1.0,
            k_scale,
            v_scale,
            ref[start:end],
            gate[start:end],
        )

    out_planar = torch.empty_like(q)
    op_dense(
        q,
        k_planar,
        v_planar,
        regions,
        positions,
        8,
        kv_len,
        scale,
        1.0,
        k_scale,
        v_scale,
        out_planar,
        gate,
    )
    out_from_paged = torch.empty_like(q)
    op_from_paged(
        q,
        cache,
        pages,
        regions.to(torch.int64),
        positions,
        8,
        kv_len,
        scale,
        1.0,
        k_scale,
        v_scale,
        out_from_paged,
        gate,
    )
    torch.cuda.synchronize()
    # Both reuse+compacted-fallback paths must match each other bit-exact and match
    # non-reuse reference within FP8 reduction tolerance (bit-exact on fallback rows).
    assert torch.equal(
        out_from_paged.view(torch.uint16), out_planar.view(torch.uint16)
    ), f"{name}: from_paged vs planar mismatch"
    if fb_mode in ("nan", "fp16_overflow"):
        if fb_mode == "fp16_overflow":
            assert out_from_paged.isfinite().all(), (
                f"{name}: non-finite output after fallback"
            )
        assert torch.equal(out_from_paged.view(torch.uint16), ref.view(torch.uint16)), (
            f"{name}: {fb_mode} fallback must be bit-exact vs non-reuse ref"
        )
    else:
        torch.testing.assert_close(out_from_paged, ref, atol=2e-2, rtol=2e-2)
