# SPDX-License-Identifier: Apache-2.0
"""Device parity tests for Step-5 native HGGC FP8 DSA decode attention."""

import math

import pytest

pytestmark = pytest.mark.ppu


def _make_kv_cache(num_blocks, groups, block_size, dtype, paired_stride=True):
    import torch

    if paired_stride and groups == 1:
        raw = torch.empty((num_blocks, 2, block_size, 384), dtype=dtype, device="cuda")
        kv = raw[:, :1, :, :]
    else:
        kv = torch.empty(
            (num_blocks, groups, block_size, 384), dtype=dtype, device="cuda"
        )
    if dtype == torch.bfloat16:
        kv.normal_(0, 0.5)
    else:
        vals = torch.randn(kv.shape, device="cuda", dtype=torch.float32) * 0.5
        fp8 = vals.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        kv.copy_(fp8.view(dtype))
    return kv


def _ref_sparse_decode(
    q,
    kv,
    regions,
    block_table,
    positions,
    active,
    scale,
    query_len,
    clear_inactive,
    gate,
    k_scale,
    v_scale,
):
    import torch

    rows, heads, _ = q.shape
    _, groups, block_size, _ = kv.shape
    out = torch.zeros_like(q)
    kv_view = kv.view(torch.float8_e4m3fn) if kv.dtype != torch.bfloat16 else kv
    ks = float(k_scale.item()) if k_scale is not None else 1.0
    vs = float(v_scale.item()) if v_scale is not None else 1.0
    for r in range(rows):
        if not bool(active[r].item()):
            if clear_inactive:
                out[r].zero_()
            continue
        req = r // (query_len * groups)
        grp = r % groups
        pos = int(positions[r].item())
        valid_regs = [int(x) for x in regions[r].tolist() if int(x) >= 0]
        if not valid_regs:
            out[r].zero_()
            continue
        k_list, v_list, mask_list = [], [], []
        for reg in valid_regs:
            tok_base = reg * 8
            phys_page = int(block_table[req, tok_base // block_size].item())
            tok_in_page = tok_base % block_size
            chunk = kv_view[phys_page, grp, tok_in_page : tok_in_page + 8, :]
            k_list.append(chunk[:, :192].float() * ks)
            v_list.append(chunk[:, 192:].float() * vs)
            mask_list.append(
                torch.arange(tok_base, tok_base + 8, device=q.device) <= pos
            )
        K = torch.cat(k_list, dim=0)
        V = torch.cat(v_list, dim=0)
        M = torch.cat(mask_list, dim=0)
        logits = (q[r].float() @ K.t()) * scale
        logits = logits.masked_fill(~M.unsqueeze(0), float("-inf"))
        o = torch.softmax(logits, dim=-1) @ V
        if gate is not None:
            g = torch.sigmoid(
                gate[r // groups, grp * heads : (grp + 1) * heads].float()
            )
            o = o * g.unsqueeze(-1)
        out[r] = o.to(torch.bfloat16)
    return out


def _require_sm89_decode_op(block_size=128):
    import torch

    from vllm_sail.models.step5.ops import dsa_native

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Step-5 native FP8 DSA decode requires SM89 (Zhenwu M890)")
    op = dsa_native.compiled_op("decode")
    if op is None:
        pytest.skip("step5_dsa_native_decode op is not compiled")
    if block_size > 128:
        op = dsa_native.compiled_op("decode_wide")
        assert op is not None, "wide FP8 decode op is not compiled"
    return op


@pytest.mark.parametrize(
    "rows,heads,groups,query_len,n_regions,dtype_name,paired,use_gate",
    [
        (64, 16, 1, 2, 65, "float8_e4m3fn", True, False),
        (64, 16, 1, 2, 65, "uint8", True, True),
        (32, 16, 1, 2, 48, "float8_e4m3fn", False, True),
        (1, 16, 1, 1, 33, "float8_e4m3fn", False, True),
        (4, 16, 1, 1, 33, "float8_e4m3fn", False, True),
        (32, 8, 1, 2, 33, "float8_e4m3fn", False, True),
        (8, 16, 2, 1, 25, "float8_e4m3fn", False, True),
        (64, 16, 1, 2, 65, "bfloat16", True, True),
    ],
)
def test_step5_native_decode_fp8_parity(
    rows, heads, groups, query_len, n_regions, dtype_name, paired, use_gate
):
    import torch
    import torch.nn.functional as F

    op = _require_sm89_decode_op()
    torch.manual_seed(42)
    dtype = getattr(torch, dtype_name)
    block_size = 128
    reqs = rows // (query_len * groups)
    pages_per_req = max(64, (n_regions * 8 + block_size - 1) // block_size + 4)
    kv = _make_kv_cache(
        reqs * pages_per_req + 8, groups, block_size, dtype, paired_stride=paired
    )
    q = torch.randn((rows, heads, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    block_table = torch.randperm(
        reqs * pages_per_req, device="cuda", dtype=torch.int32
    ).view(reqs, pages_per_req)
    regions = (
        torch.arange(n_regions, dtype=torch.int64, device="cuda")
        .unsqueeze(0)
        .expand(rows, -1)
        .clone()
    )
    if n_regions > 8:
        regions[:, n_regions - 2] = -1
    positions = torch.full(
        (rows,), (n_regions - 1) * 8 + 5, dtype=torch.int64, device="cuda"
    )
    active = torch.ones((rows,), dtype=torch.bool, device="cuda")
    if rows > 2:
        active[1] = False
    gate = (
        torch.randn(
            (rows // groups, groups * heads), dtype=torch.bfloat16, device="cuda"
        )
        if use_gate
        else None
    )
    scale = 1.0 / math.sqrt(192.0)
    is_fp8 = dtype != torch.bfloat16
    k_scale = (
        torch.tensor([0.75], dtype=torch.float32, device="cuda") if is_fp8 else None
    )
    v_scale = (
        torch.tensor([1.25], dtype=torch.float32, device="cuda") if is_fp8 else None
    )

    ref = _ref_sparse_decode(
        q,
        kv,
        regions,
        block_table,
        positions,
        active,
        scale,
        query_len,
        True,
        gate,
        k_scale,
        v_scale,
    )
    if is_fp8:
        for fp8_mma, (max_tol, min_cos) in (
            (False, (0.01, 0.9999)),
            (True, (0.02, 0.999)),
        ):
            out = torch.full_like(q, 7.0)
            op(
                q,
                kv,
                regions,
                block_table,
                positions,
                active,
                out,
                scale,
                query_len,
                True,
                gate,
                paired,
                False,
                k_scale,
                v_scale,
                fp8_mma,
            )
            torch.cuda.synchronize()
            max_abs = (out.float() - ref.float()).abs().max().item()
            cos = F.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            assert max_abs < max_tol and cos > min_cos, (
                f"fp8_mma={fp8_mma} max_abs={max_abs}, cos={cos}"
            )
    else:
        out = torch.full_like(q, 7.0)
        op(
            q,
            kv,
            regions,
            block_table,
            positions,
            active,
            out,
            scale,
            query_len,
            True,
            gate,
            paired,
            False,
        )
        torch.cuda.synchronize()
        max_abs = (out.float() - ref.float()).abs().max().item()
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert max_abs < 0.01 and cos > 0.9999, f"max_abs={max_abs}, cos={cos}"


@pytest.mark.parametrize(
    "rows,block_size", [(32, 128), (64, 128), (32, 192), (32, 256)]
)
def test_step5_native_decode_fp8_fused_select_and_cudagraph(rows, block_size):
    import torch
    import torch.nn.functional as F

    from vllm_sail import _custom_ops

    op = _require_sm89_decode_op(block_size)
    sel_prep = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    if sel_prep is None:
        pytest.skip("step5_dsa_decode_select_and_prepare op is not compiled")
    if block_size > 128:
        sel_prep = getattr(sel_prep, "wide", None)
        assert sel_prep is not None, "wide fused decode selector is not compiled"

    torch.manual_seed(7)
    heads, query_len = 16, 2
    score_regions = 16388
    pages_needed = (score_regions * 8 + block_size - 1) // block_size
    reqs = rows // query_len
    kv = _make_kv_cache(
        reqs * pages_needed + 8, 1, block_size, torch.float8_e4m3fn, paired_stride=True
    )
    q = torch.randn((rows, heads, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    block_table = torch.randperm(
        reqs * pages_needed, dtype=torch.int32, device="cuda"
    ).view(reqs, pages_needed)
    scores = torch.randn((rows, score_regions), dtype=torch.float32, device="cuda")
    cur_reg = score_regions - 2
    current = torch.full((rows,), cur_reg, dtype=torch.int64, device="cuda")
    positions = current * 8 + 5
    active = torch.ones((rows,), dtype=torch.bool, device="cuda")
    gate = torch.randn((rows, heads), dtype=torch.bfloat16, device="cuda")
    packed = torch.empty((rows, 513), dtype=torch.int64, device="cuda")
    k_scale = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(192.0)

    # Independent PyTorch reference: top-512 regions from [0, cur_reg) + partially
    # visible current region (6/8 tokens live at positions = cur_reg * 8 + 5).
    topk_idx = torch.topk(scores[:, :cur_reg], 512, dim=-1).indices.to(torch.int64)
    ref_regions = torch.cat([topk_idx, current.unsqueeze(-1)], dim=-1)
    sample = [0, 1, rows // 2 - 1, rows - 1]
    sample_bt = block_table[[r // query_len for r in sample]]
    ref_sample = _ref_sparse_decode(
        q[sample],
        kv,
        ref_regions[sample],
        sample_bt,
        positions[sample],
        active[sample],
        scale,
        1,
        True,
        gate[sample],
        k_scale,
        v_scale,
    )

    for fp8_mma, (max_tol, min_cos) in (
        (False, (0.01, 0.9999)),
        (True, (0.02, 0.999)),
    ):
        out_eager = torch.zeros_like(q)
        out_raw = torch.zeros_like(q)
        out_graph = torch.zeros_like(q)
        op(
            q,
            kv,
            ref_regions,
            block_table,
            positions,
            active,
            out_raw,
            scale,
            query_len,
            True,
            gate,
            True,
            False,
            k_scale,
            v_scale,
            fp8_mma,
        )
        sel_prep(scores, current, kv, block_table, positions, active, packed, query_len)
        op(
            q,
            kv,
            packed,
            block_table,
            positions,
            active,
            out_eager,
            scale,
            query_len,
            True,
            gate,
            True,
            True,
            k_scale,
            v_scale,
            fp8_mma,
        )
        torch.cuda.synchronize()

        out_sample = out_eager[sample]
        max_abs = (out_sample.float() - ref_sample.float()).abs().max().item()
        cos = F.cosine_similarity(
            out_sample.float().flatten(), ref_sample.float().flatten(), dim=0
        ).item()
        assert max_abs < max_tol and cos > min_cos, (
            f"fused long-history fp8_mma={fp8_mma}: max_abs={max_abs}, cos={cos}"
        )
        torch.testing.assert_close(out_raw, out_eager, atol=max_tol, rtol=0.01)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sel_prep(
                scores, current, kv, block_table, positions, active, packed, query_len
            )
            op(
                q,
                kv,
                packed,
                block_table,
                positions,
                active,
                out_graph,
                scale,
                query_len,
                True,
                gate,
                True,
                True,
                k_scale,
                v_scale,
                fp8_mma,
            )
        g.replay()
        torch.cuda.synchronize()
        assert (out_eager.float() - out_graph.float()).abs().max().item() < 1e-3


@pytest.mark.parametrize(
    ("rows", "query_len", "paired_stride"),
    [
        (128, 4, False),  # Splits=3, contiguous 1x block_stride
        (192, 4, True),  # Splits=2
        (256, 4, False),  # Splits=1 direct write, zero partial/merge
        (256, 1, False),  # Splits=1 direct write, qlen=1
        (512, 4, False),  # Splits=3, 128-request large batch
    ],
)
def test_step5_dsa_fp8_decode_large_batch_prepared(rows, query_len, paired_stride):
    """Verify large-batch FP8 DSA decode (Splits=1/2/3, qlen=1/4, 1x/2x stride)."""
    import torch
    import torch.nn.functional as F

    from vllm_sail import _custom_ops

    op = _require_sm89_decode_op()
    sel_prep = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    if sel_prep is None:
        pytest.skip("step5_dsa_decode_select_and_prepare op is not compiled")
    torch.manual_seed(17 + rows + query_len)
    heads, block_size, score_regions = 16, 64, 16388
    pages_per_req = 128
    reqs = rows // query_len
    total_pages = 256
    kv = _make_kv_cache(
        total_pages, 1, block_size, torch.float8_e4m3fn, paired_stride=paired_stride
    )
    q = torch.randn((rows, heads, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    block_table = torch.randint(
        0, total_pages, (reqs, pages_per_req), dtype=torch.int32, device="cuda"
    )
    scores = torch.randn((rows, score_regions), dtype=torch.float32, device="cuda")
    cur_reg = pages_per_req * (block_size // 8) - 2
    current = torch.full((rows,), cur_reg, dtype=torch.int64, device="cuda")
    positions = current * 8 + 5
    active = torch.ones((rows,), dtype=torch.bool, device="cuda")
    active[-2] = False
    gate = torch.randn((rows, heads), dtype=torch.bfloat16, device="cuda")
    packed = torch.empty((rows, 513), dtype=torch.int64, device="cuda")
    k_scale = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(192.0)

    sel_prep(scores, current, kv, block_table, positions, active, packed, query_len)
    out = torch.full_like(q, 5.0)
    op(
        q,
        kv,
        packed,
        block_table,
        positions,
        active,
        out,
        scale,
        query_len,
        True,
        gate,
        True,
        True,
        k_scale,
        v_scale,
        True,
    )
    torch.cuda.synchronize()
    assert (out[-2] == 0).all(), "inactive row must be zeroed"

    topk_idx = torch.topk(scores[:, :cur_reg], 512, dim=-1).indices.to(torch.int64)
    ref_regions = torch.cat([topk_idx, current.unsqueeze(-1)], dim=-1)
    sample = [0, 1, rows // 2, rows - 1]
    sample_bt = block_table[[r // query_len for r in sample]]
    ref_sample = _ref_sparse_decode(
        q[sample],
        kv,
        ref_regions[sample],
        sample_bt,
        positions[sample],
        active[sample],
        scale,
        1,
        True,
        gate[sample],
        k_scale,
        v_scale,
    )
    out_sample = out[sample]
    max_abs = (out_sample.float() - ref_sample.float()).abs().max().item()
    cos = F.cosine_similarity(
        out_sample.float().flatten(), ref_sample.float().flatten(), dim=0
    ).item()
    assert max_abs < 0.02 and cos > 0.999, (
        f"rows={rows} qlen={query_len}: max_abs={max_abs}, cos={cos}"
    )


@pytest.mark.parametrize(
    ("rows", "query_len", "contiguous_stride"),
    [
        (32, 1, True),
        (64, 4, True),
        (96, 4, False),
        (128, 4, True),
        (256, 4, True),
    ],
)
def test_step5_dsa_bf16_decode_single_wave_splits(rows, query_len, contiguous_stride):
    """Verify P1-4 BF16 Prepared stream_attention across Splits={1,2,3,4,7}, qlen=1, 1x stride."""
    import torch

    from vllm_sail import _custom_ops

    op = _require_sm89_decode_op()
    sel_prep = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    if sel_prep is None:
        pytest.skip("step5_dsa_decode_select_and_prepare op is not compiled")

    torch.manual_seed(4041 + rows + query_len)
    device = "cuda"
    block_size = 64
    ctx = 16384
    num_logical = ctx // block_size
    num_phys = num_logical + 16
    requests = rows // query_len

    if contiguous_stride:
        kv = (
            torch.randn(
                (num_phys, 1, block_size, 384), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )
    else:
        kv = (
            torch.randn(
                (num_phys, 2, block_size, 384), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )[:, :1, :, :]
    block_table = (
        torch.randperm(num_phys, dtype=torch.int32, device=device)[:num_logical]
        .unsqueeze(0)
        .expand(requests, num_logical)
        .contiguous()
    )
    q = torch.randn((rows, 16, 192), dtype=torch.bfloat16, device=device) * 0.25
    gate = torch.randn((rows, 16), dtype=torch.bfloat16, device=device)
    positions = torch.full((rows,), ctx - 1, dtype=torch.int64, device=device)
    active = torch.ones((rows,), dtype=torch.bool, device=device)
    active[-2] = False

    scores = torch.randn((rows, 2048), dtype=torch.float32, device=device)
    current = torch.full((rows,), 2047, dtype=torch.int64, device=device)
    packed = torch.empty((rows, 513), dtype=torch.int64, device=device)
    sel_prep(scores, current, kv, block_table, positions, active, packed, query_len)

    scale = 192.0**-0.5
    out = torch.full_like(q, 1.5)
    op(
        q,
        kv,
        packed,
        block_table,
        positions,
        active,
        out,
        scale,
        query_len,
        True,
        gate,
        True,
        True,
    )
    torch.cuda.synchronize()
    assert (out[-2] == 0).all(), "inactive row must be zeroed"

    topk_idx = torch.topk(scores[:, :2047], 512, dim=-1).indices.to(torch.int64)
    raw_regions = torch.cat([topk_idx, current.unsqueeze(-1)], dim=-1)
    ref = torch.full_like(q, 1.5)
    op(
        q,
        kv,
        raw_regions,
        block_table,
        positions,
        active,
        ref,
        scale,
        query_len,
        True,
        gate,
        False,
        False,
    )
    torch.cuda.synchronize()
    max_abs = (out.float() - ref.float()).abs().max().item()
    assert torch.isfinite(out).all() and max_abs < 2e-2, (
        f"BF16 rows={rows} qlen={query_len}: max_abs={max_abs}"
    )

    if rows >= 192:
        # Exercise Splits=1 clear_inactive=False (gate=None) preservation
        out_nc = torch.full_like(q, 2.5)
        op(
            q,
            kv,
            packed,
            block_table,
            positions,
            active,
            out_nc,
            scale,
            query_len,
            False,
            None,
            True,
            True,
        )
        torch.cuda.synchronize()
        assert (out_nc[-2] == 2.5).all(), (
            "clear_inactive=False must preserve inactive output"
        )
