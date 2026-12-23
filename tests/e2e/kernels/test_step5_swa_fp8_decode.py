# SPDX-License-Identifier: Apache-2.0
"""Device parity tests for Step-5 native HGGC FP8 SWA decode attention."""

import math

import pytest

pytestmark = pytest.mark.ppu


def _make_swa_kv(num_pages, dtype, block_size=64):
    import torch

    if dtype == torch.bfloat16:
        k = (
            torch.randn((num_pages, block_size, 1, 192), dtype=dtype, device="cuda")
            * 0.5
        )
        v = (
            torch.randn((num_pages, block_size, 1, 192), dtype=dtype, device="cuda")
            * 0.5
        )
        return k, v
    kf = (
        (torch.randn((num_pages, block_size, 1, 192), device="cuda") * 0.5)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    vf = (
        (torch.randn((num_pages, block_size, 1, 192), device="cuda") * 0.5)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    return kf.view(dtype), vf.view(dtype)


def _ref_swa_decode(
    q, k_cache, v_cache, block_table, seq_lens, gate, scale, query_len, k_scale, v_scale
):
    import torch

    rows = q.shape[0]
    block_size = k_cache.shape[1]
    out = torch.zeros_like(q)
    kv_k = (
        k_cache.view(torch.float8_e4m3fn)
        if k_cache.dtype != torch.bfloat16
        else k_cache
    )
    kv_v = (
        v_cache.view(torch.float8_e4m3fn)
        if v_cache.dtype != torch.bfloat16
        else v_cache
    )
    ks = float(k_scale.item()) if k_scale is not None else 1.0
    vs = float(v_scale.item()) if v_scale is not None else 1.0
    for r in range(rows):
        req = r // query_len
        q_off = r % query_len
        sl = int(seq_lens[req].item())
        pos = sl - query_len + q_off
        lo = max(0, pos - 511)
        if pos < 0:
            continue
        k_list, v_list = [], []
        for tok in range(lo, pos + 1):
            pg = int(block_table[req, tok // block_size].item())
            slot = tok % block_size
            k_list.append(kv_k[pg, slot, 0, :].float() * ks)
            v_list.append(kv_v[pg, slot, 0, :].float() * vs)
        K = torch.stack(k_list, dim=0)
        V = torch.stack(v_list, dim=0)
        logits = (q[r].float() @ K.t()) * scale
        o = torch.softmax(logits, dim=-1) @ V
        g = torch.sigmoid(gate[r].float()).to(torch.bfloat16).float()
        out[r] = (o.to(torch.bfloat16).float() * g.unsqueeze(-1)).to(torch.bfloat16)
    return out


def _require_sm89_swa_op():
    import torch

    from vllm_sail.models.step5.ops.swa_decode import _native_swa_op

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Step-5 native FP8 SWA decode requires SM89 (Zhenwu M890)")
    op = _native_swa_op()
    if op is None:
        pytest.skip("step5_swa_native_decode op is not compiled")
    return op


@pytest.mark.parametrize(
    "requests,query_len,pack,split,dtype_name",
    [
        (8, 1, 1, 1, "float8_e4m3fn"),
        (8, 1, 1, 2, "float8_e4m3fn"),
        (8, 1, 1, 4, "uint8"),
        (64, 1, 1, 4, "float8_e4m3fn"),
        (8, 2, 2, 1, "float8_e4m3fn"),
        (8, 2, 2, 2, "float8_e4m3fn"),
        (8, 2, 2, 4, "float8_e4m3fn"),
        (48, 4, 2, 2, "float8_e4m3fn"),
        (39, 4, 4, 4, "float8_e4m3fn"),
        (64, 4, 4, 1, "float8_e4m3fn"),
        (128, 4, 4, 1, "float8_e4m3fn"),
        (8, 4, 4, 1, "float8_e4m3fn"),
        (8, 4, 4, 2, "uint8"),
        (8, 4, 4, 4, "float8_e4m3fn"),
        (8, 4, 4, 1, "bfloat16"),
        (8, 4, 2, 2, "bfloat16"),
        (8, 1, 1, 2, "bfloat16"),
    ],
)
def test_step5_swa_native_fp8_parity(requests, query_len, pack, split, dtype_name):
    import torch
    import torch.nn.functional as F

    op = _require_sm89_swa_op()
    torch.manual_seed(42)
    dtype = getattr(torch, dtype_name)
    rows = requests * query_len
    pages_per_req = 20
    k, v = _make_swa_kv(requests * pages_per_req + 8, dtype)
    q = torch.randn((rows, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    gate = torch.randn((rows, 16), dtype=torch.bfloat16, device="cuda")
    bt = torch.randperm(
        requests * pages_per_req, device="cuda", dtype=torch.int32
    ).view(requests, pages_per_req)
    seq_vals = (17, 133, 512, 1029)
    seq_lens = torch.tensor(
        [seq_vals[i % len(seq_vals)] for i in range(requests)],
        dtype=torch.int32,
        device="cuda",
    )
    scale = 1.0 / math.sqrt(192.0)
    is_fp8 = dtype != torch.bfloat16
    ks = torch.tensor([0.75], dtype=torch.float32, device="cuda") if is_fp8 else None
    vs = torch.tensor([1.25], dtype=torch.float32, device="cuda") if is_fp8 else None
    ref = _ref_swa_decode(q, k, v, bt, seq_lens, gate, scale, query_len, ks, vs)
    if is_fp8:
        for fp8_mma, (max_tol, min_cos) in (
            (False, (0.01, 0.9999)),
            (True, (0.02, 0.999)),
        ):
            out = torch.full_like(q, 7.0)
            op(
                q,
                k,
                v,
                bt,
                seq_lens,
                gate,
                out,
                scale,
                query_len,
                pack,
                split,
                ks,
                vs,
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
        op(q, k, v, bt, seq_lens, gate, out, scale, query_len, pack, split)
        torch.cuda.synchronize()
        max_abs = (out.float() - ref.float()).abs().max().item()
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert max_abs < 0.01 and cos > 0.9999, f"max_abs={max_abs}, cos={cos}"


def test_step5_swa_native_fp8_cudagraph(monkeypatch):
    import torch

    from vllm_sail.models.step5.ops.swa_decode import run_native_fp8_swa

    _require_sm89_swa_op()
    torch.manual_seed(7)
    reqs, qlen = 32, 2
    k, v = _make_swa_kv(reqs * 20 + 8, torch.float8_e4m3fn)
    q = torch.randn((reqs * qlen, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    gate = torch.randn((reqs * qlen, 16), dtype=torch.bfloat16, device="cuda")
    bt = torch.arange(reqs * 20, dtype=torch.int32, device="cuda").view(reqs, 20)
    sl = torch.full((reqs,), 1024, dtype=torch.int32, device="cuda")
    ks = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    vs = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(192.0)
    for mma_flag in ("0", "1"):
        monkeypatch.setenv("VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", mma_flag)
        out_e = torch.zeros_like(q)
        out_g = torch.zeros_like(q)
        assert run_native_fp8_swa(q, k, v, bt, sl, gate, out_e, scale, qlen, ks, vs)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            assert run_native_fp8_swa(q, k, v, bt, sl, gate, out_g, scale, qlen, ks, vs)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_e, out_g)


@pytest.mark.parametrize("block_size", [128, 192, 256])
@pytest.mark.parametrize("dtype_name", ["float8_e4m3fn", "bfloat16"])
def test_step5_swa_native_wide_block_parity(block_size, dtype_name):
    import torch
    import torch.nn.functional as F

    op = _require_sm89_swa_op()
    torch.manual_seed(123 + block_size)
    dtype = getattr(torch, dtype_name)
    requests, query_len = 12, 4
    rows = requests * query_len
    pages_per_req = (1200 + block_size - 1) // block_size + 1
    k, v = _make_swa_kv(requests * pages_per_req + 8, dtype, block_size=block_size)
    q = torch.randn((rows, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    gate = torch.randn((rows, 16), dtype=torch.bfloat16, device="cuda")
    bt = torch.randperm(
        requests * pages_per_req, device="cuda", dtype=torch.int32
    ).view(requests, pages_per_req)
    seq_vals = (0, 1, 63, 64, 65, 191, 192, 193, 511, 512, 513, 1029)
    seq_lens = torch.tensor(seq_vals, dtype=torch.int32, device="cuda")
    page_start = torch.arange(pages_per_req, device="cuda") * block_size
    bt = bt.masked_fill(page_start[None, :] >= seq_lens[:, None], -1)
    scale = 1.0 / math.sqrt(192.0)
    is_fp8 = dtype != torch.bfloat16
    ks = torch.tensor([0.75], dtype=torch.float32, device="cuda") if is_fp8 else None
    vs = torch.tensor([1.25], dtype=torch.float32, device="cuda") if is_fp8 else None
    ref = _ref_swa_decode(q, k, v, bt, seq_lens, gate, scale, query_len, ks, vs)
    for pack, split in ((2, 2), (4, 1), (4, 4)):
        if is_fp8:
            for fp8_mma, (max_tol, min_cos) in (
                (False, (0.01, 0.9999)),
                (True, (0.02, 0.999)),
            ):
                out = torch.full_like(q, 7.0)
                op(
                    q,
                    k,
                    v,
                    bt,
                    seq_lens,
                    gate,
                    out,
                    scale,
                    query_len,
                    pack,
                    split,
                    ks,
                    vs,
                    fp8_mma,
                )
                torch.cuda.synchronize()
                max_abs = (out.float() - ref.float()).abs().max().item()
                cos = F.cosine_similarity(
                    out.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                assert max_abs < max_tol and cos > min_cos, (
                    f"bs={block_size} ({pack},{split}) mma={fp8_mma}: "
                    f"max_abs={max_abs}, cos={cos}"
                )
        else:
            out = torch.full_like(q, 7.0)
            op(q, k, v, bt, seq_lens, gate, out, scale, query_len, pack, split)
            torch.cuda.synchronize()
            max_abs = (out.float() - ref.float()).abs().max().item()
            cos = F.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            assert max_abs < 0.01 and cos > 0.9999, (
                f"bs={block_size} ({pack},{split}): max_abs={max_abs}, cos={cos}"
            )


def test_step5_swa_native_fp8_wide_block_cudagraph(monkeypatch):
    import torch

    from vllm_sail.models.step5.ops.swa_decode import run_native_fp8_swa

    _require_sm89_swa_op()
    torch.manual_seed(17)
    reqs, qlen, block_size = 48, 4, 192
    pages_per_req = (1024 + block_size - 1) // block_size + 1
    k, v = _make_swa_kv(
        reqs * pages_per_req + 8, torch.float8_e4m3fn, block_size=block_size
    )
    q = torch.randn((reqs * qlen, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    gate = torch.randn((reqs * qlen, 16), dtype=torch.bfloat16, device="cuda")
    bt = torch.arange(reqs * pages_per_req, dtype=torch.int32, device="cuda").view(
        reqs, pages_per_req
    )
    sl = torch.full((reqs,), 1024, dtype=torch.int32, device="cuda")
    ks = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    vs = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(192.0)
    monkeypatch.setenv("VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", "1")
    out_e = torch.zeros_like(q)
    out_g = torch.zeros_like(q)
    assert run_native_fp8_swa(q, k, v, bt, sl, gate, out_e, scale, qlen, ks, vs)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        assert run_native_fp8_swa(q, k, v, bt, sl, gate, out_g, scale, qlen, ks, vs)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_e, out_g)
