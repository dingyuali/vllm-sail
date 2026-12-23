# SPDX-License-Identifier: Apache-2.0
"""Device parity and routing tests for Step-5 native HGGC SWA prefill."""

import math

import pytest

pytestmark = pytest.mark.ppu


def _require_sm89_swa_prefill_op():
    import torch

    from vllm_sail.models.step5.ops.swa_decode import _native_swa_prefill_op

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Step-5 native SWA prefill requires SM89 (Zhenwu M890)")
    op = _native_swa_prefill_op()
    assert op is not None, "step5_swa_native_prefill op is not compiled"
    return op


def _ref_swa_prefill_fp32(
    q, k_cache, v_cache, bt, qstart, seq_lens, gate, scale, qs, ks, vs
):
    import torch

    block_size = k_cache.shape[1]
    out = torch.zeros((q.shape[0], 16, 192), dtype=torch.bfloat16, device="cuda")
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
    if q.dtype != torch.bfloat16:
        q_s = float(qs.item()) if qs is not None else 1.0
        qf = q.view(torch.float8_e4m3fn).float() * q_s
    else:
        qf = q.float()
    k_s = float(ks.item()) if ks is not None else 1.0
    v_s = float(vs.item()) if vs is not None else 1.0
    for r in range(seq_lens.shape[0]):
        s0 = int(qstart[r].item())
        s1 = int(qstart[r + 1].item())
        ql = s1 - s0
        sl = int(seq_lens[r].item())
        if ql <= 0 or sl <= 0:
            continue
        hist = sl - ql
        pages = (sl + block_size - 1) // block_size
        k_req = torch.cat(
            [kv_k[int(bt[r, p].item()), :, 0, :].float() * k_s for p in range(pages)],
            dim=0,
        )[:sl]
        v_req = torch.cat(
            [kv_v[int(bt[r, p].item()), :, 0, :].float() * v_s for p in range(pages)],
            dim=0,
        )[:sl]
        for j in range(ql):
            pos = hist + j
            lo = max(0, pos - 511)
            logits = (qf[s0 + j] @ k_req[lo : pos + 1].t()) * scale
            o = torch.softmax(logits, dim=-1) @ v_req[lo : pos + 1]
            if gate is not None:
                g = torch.sigmoid(gate[s0 + j].float()).to(torch.bfloat16).float()
                out[s0 + j] = (o.to(torch.bfloat16).float() * g.unsqueeze(-1)).to(
                    torch.bfloat16
                )
            else:
                out[s0 + j] = o.to(torch.bfloat16)
    return out


@pytest.mark.parametrize("block_size", [64, 128, 192])
@pytest.mark.parametrize(
    "mode",
    ["bf16", "fp8_fp8q", "fp8_bf16q", "fp8_u8_fp8q", "bf16_ungated", "fp8_ungated"],
)
def test_step5_swa_native_prefill_varlen_prefix_parity(block_size, mode):
    import torch
    import torch.nn.functional as F

    op = _require_sm89_swa_prefill_op()
    torch.manual_seed(123 + block_size)

    q_lens = [1, 7, 13, 64, 65, 193, 513]
    prefixes = [0, 5, 64, 0, 200, 500, 1024]
    seq_lens_list = [p + ql for p, ql in zip(prefixes, q_lens, strict=True)]
    num_reqs = len(q_lens)
    total_tokens = sum(q_lens)
    max_qlen = max(q_lens)
    max_slen = max(seq_lens_list)
    scale = 1.0 / math.sqrt(192.0)

    qstart = torch.tensor(
        [0] + [sum(q_lens[: i + 1]) for i in range(num_reqs)],
        dtype=torch.int32,
        device="cuda",
    )
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    pages_per_req = (max_slen + block_size - 1) // block_size + 1
    num_pages = num_reqs * pages_per_req + 4
    bt = (
        torch.randperm(num_reqs * pages_per_req, dtype=torch.int32, device="cuda")
        .view(num_reqs, pages_per_req)
        .contiguous()
    )
    p_starts = torch.arange(pages_per_req, device="cuda") * block_size
    bt = bt.masked_fill(p_starts[None, :] >= seq_lens[:, None], -1)

    q_bf16 = (
        torch.randn((total_tokens, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.5
    )
    gate = (
        None
        if "ungated" in mode
        else torch.randn((total_tokens, 16), dtype=torch.bfloat16, device="cuda")
    )
    out = torch.full_like(q_bf16, 7.0)

    if mode.startswith("bf16"):
        k_cache = (
            torch.randn(
                (num_pages, block_size, 1, 192), dtype=torch.bfloat16, device="cuda"
            )
            * 0.5
        )
        v_cache = (
            torch.randn(
                (num_pages, block_size, 1, 192), dtype=torch.bfloat16, device="cuda"
            )
            * 0.5
        )
        op(
            q_bf16,
            k_cache,
            v_cache,
            bt,
            qstart,
            seq_lens,
            gate,
            out,
            scale,
            max_qlen,
            8,
        )
        ref = _ref_swa_prefill_fp32(
            q_bf16,
            k_cache,
            v_cache,
            bt,
            qstart,
            seq_lens,
            gate,
            scale,
            None,
            None,
            None,
        )
        max_err = (out.float() - ref.float()).abs().max().item()
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert torch.isfinite(out).all()
        assert max_err < 0.008, f"BF16 mode={mode} blk={block_size}: max_err={max_err}"
        assert cos > 0.99995, f"BF16 mode={mode} blk={block_size}: cos={cos}"
    else:
        qs_t = torch.tensor([0.85], dtype=torch.float32, device="cuda")
        ks_t = torch.tensor([0.75], dtype=torch.float32, device="cuda")
        vs_t = torch.tensor([1.25], dtype=torch.float32, device="cuda")
        k_fp8 = (
            (torch.randn((num_pages, block_size, 1, 192), device="cuda") * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        v_fp8 = (
            (torch.randn((num_pages, block_size, 1, 192), device="cuda") * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        if mode == "fp8_u8_fp8q":
            k_in, v_in = k_fp8.view(torch.uint8), v_fp8.view(torch.uint8)
        else:
            k_in, v_in = k_fp8, v_fp8
        if mode == "fp8_bf16q":
            q_in, qs_in = q_bf16, None
        else:
            q_in = (q_bf16.float() / 0.85).clamp(-448, 448).to(torch.float8_e4m3fn)
            qs_in = qs_t
        op(
            q_in,
            k_in,
            v_in,
            bt,
            qstart,
            seq_lens,
            gate,
            out,
            scale,
            max_qlen,
            8,
            qs_in,
            ks_t,
            vs_t,
        )
        ref = _ref_swa_prefill_fp32(
            q_in, k_in, v_in, bt, qstart, seq_lens, gate, scale, qs_in, ks_t, vs_t
        )
        max_err = (out.float() - ref.float()).abs().max().item()
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert torch.isfinite(out).all()
        assert max_err < 0.035, f"FP8 mode={mode} blk={block_size}: max_err={max_err}"
        assert cos > 0.999, f"FP8 mode={mode} blk={block_size}: cos={cos}"


def test_step5_swa_native_prefill_fp8_extreme_v_overflow_guard():
    """Verify dynamic log2_p_scale halving prevents FP16 accumulator overflow."""
    import torch
    import torch.nn.functional as F

    op = _require_sm89_swa_prefill_op()
    torch.manual_seed(7)

    q_lens = [17, 513]
    prefixes = [128, 1024]
    seq_lens_list = [p + ql for p, ql in zip(prefixes, q_lens, strict=True)]
    num_reqs = len(q_lens)
    total_tokens = sum(q_lens)
    max_qlen = max(q_lens)
    max_slen = max(seq_lens_list)
    scale = 1.0 / math.sqrt(192.0)

    qstart = torch.tensor(
        [0, q_lens[0], total_tokens], dtype=torch.int32, device="cuda"
    )
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    pages_per_req = (max_slen + 63) // 64
    num_pages = num_reqs * pages_per_req
    bt = (
        torch.arange(num_pages, dtype=torch.int32, device="cuda")
        .view(num_reqs, pages_per_req)
        .contiguous()
    )

    q_fp8 = (
        (torch.randn((total_tokens, 16, 192), device="cuda") * 0.5)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    gate = torch.randn((total_tokens, 16), dtype=torch.bfloat16, device="cuda")
    qs_t = torch.tensor([0.85], dtype=torch.float32, device="cuda")
    ks_t = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    vs_small = torch.tensor([0.005], dtype=torch.float32, device="cuda")

    cases = [
        (
            "rand_v150",
            (torch.randn((num_pages, 64, 1, 192), device="cuda") * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn),
            (torch.randn((num_pages, 64, 1, 192), device="cuda") * 150.0)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn),
        ),
        (
            "uniform_logits_v448",
            torch.zeros((num_pages, 64, 1, 192), device="cuda").to(torch.float8_e4m3fn),
            torch.full((num_pages, 64, 1, 192), 448.0, device="cuda").to(
                torch.float8_e4m3fn
            ),
        ),
    ]
    for name, k_fp8, v_fp8 in cases:
        out = torch.empty((total_tokens, 16, 192), dtype=torch.bfloat16, device="cuda")
        op(
            q_fp8,
            k_fp8,
            v_fp8,
            bt,
            qstart,
            seq_lens,
            gate,
            out,
            scale,
            max_qlen,
            8,
            qs_t,
            ks_t,
            vs_small,
        )
        ref = _ref_swa_prefill_fp32(
            q_fp8, k_fp8, v_fp8, bt, qstart, seq_lens, gate, scale, qs_t, ks_t, vs_small
        )
        assert torch.isfinite(out).all(), f"{name}: non-finite output"
        cos = F.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.999, f"{name}: cos={cos}"


def test_step5_swa_native_prefill_routing_helper():
    """Verify run_native_swa_prefill dispatches eligible shapes and falls back cleanly."""
    import torch

    _require_sm89_swa_prefill_op()
    from vllm_sail.models.step5.ops.swa_decode import run_native_swa_prefill

    scale = 1.0 / math.sqrt(192.0)
    qs_t = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    ks_t = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    vs_t = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    # 1) BF16 eligible (M=512) -> True; BF16 large (M=2048) -> False (FA3 fallback)
    k_bf16 = torch.randn((64, 64, 1, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    v_bf16 = torch.randn((64, 64, 1, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    bt = torch.arange(32, dtype=torch.int32, device="cuda").view(1, 32).contiguous()

    q512 = torch.randn((512, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    g512 = torch.randn((512, 16), dtype=torch.bfloat16, device="cuda")
    o512 = torch.empty_like(q512)
    qstart512 = torch.tensor([0, 512], dtype=torch.int32, device="cuda")
    slen512 = torch.tensor([512], dtype=torch.int32, device="cuda")
    assert run_native_swa_prefill(
        q512, k_bf16, v_bf16, bt, qstart512, slen512, g512, o512, scale, 512
    )
    assert torch.isfinite(o512).all()

    q2048 = torch.randn((2048, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    g2048 = torch.randn((2048, 16), dtype=torch.bfloat16, device="cuda")
    o2048 = torch.empty_like(q2048)
    qstart2048 = torch.tensor([0, 2048], dtype=torch.int32, device="cuda")
    slen2048 = torch.tensor([2048], dtype=torch.int32, device="cuda")
    assert not run_native_swa_prefill(
        q2048, k_bf16, v_bf16, bt, qstart2048, slen2048, g2048, o2048, scale, 2048
    )

    # 2) FP8 + FP8 Q at M=4096 -> True; FP8 + BF16 Q at M=4096 -> False
    k_fp8 = k_bf16.to(torch.float8_e4m3fn)
    v_fp8 = v_bf16.to(torch.float8_e4m3fn)
    bt64 = torch.arange(64, dtype=torch.int32, device="cuda").view(1, 64).contiguous()
    q4096_bf16 = (
        torch.randn((4096, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    )
    q4096_fp8 = q4096_bf16.to(torch.float8_e4m3fn)
    g4096 = torch.randn((4096, 16), dtype=torch.bfloat16, device="cuda")
    o4096 = torch.empty_like(q4096_bf16)
    qstart4096 = torch.tensor([0, 4096], dtype=torch.int32, device="cuda")
    slen4096 = torch.tensor([4096], dtype=torch.int32, device="cuda")
    assert run_native_swa_prefill(
        q4096_fp8,
        k_fp8,
        v_fp8,
        bt64,
        qstart4096,
        slen4096,
        g4096,
        o4096,
        scale,
        4096,
        q_scale=qs_t,
        k_scale=ks_t,
        v_scale=vs_t,
    )
    assert torch.isfinite(o4096).all()
    ref4096 = _ref_swa_prefill_fp32(
        q4096_fp8,
        k_fp8,
        v_fp8,
        bt64,
        qstart4096,
        slen4096,
        g4096,
        scale,
        qs_t,
        ks_t,
        vs_t,
    )
    cos4096 = torch.nn.functional.cosine_similarity(
        o4096.float().flatten(), ref4096.float().flatten(), dim=0
    ).item()
    assert cos4096 > 0.999, f"M=4096 FP8 prefill cos={cos4096}"
    assert (o4096.float() - ref4096.float()).abs().max().item() < 0.035

    # 3) FP8 Q with q_scale=None must default to 1.0 and match explicit q_scale=1.0
    o4096_none = torch.empty_like(q4096_bf16)
    o4096_one = torch.empty_like(q4096_bf16)
    one_t = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    assert run_native_swa_prefill(
        q4096_fp8,
        k_fp8,
        v_fp8,
        bt64,
        qstart4096,
        slen4096,
        g4096,
        o4096_none,
        scale,
        4096,
        q_scale=None,
        k_scale=ks_t,
        v_scale=vs_t,
    )
    assert run_native_swa_prefill(
        q4096_fp8,
        k_fp8,
        v_fp8,
        bt64,
        qstart4096,
        slen4096,
        g4096,
        o4096_one,
        scale,
        4096,
        q_scale=one_t,
        k_scale=ks_t,
        v_scale=vs_t,
    )
    torch.cuda.synchronize()
    assert torch.equal(o4096_none, o4096_one)

    assert not run_native_swa_prefill(
        q4096_bf16,
        k_fp8,
        v_fp8,
        bt64,
        qstart4096,
        slen4096,
        g4096,
        o4096,
        scale,
        4096,
        q_scale=None,
        k_scale=ks_t,
        v_scale=vs_t,
    )
