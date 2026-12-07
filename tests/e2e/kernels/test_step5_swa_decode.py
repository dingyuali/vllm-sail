# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 swa decode."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize("window", [256, 512])
@pytest.mark.parametrize(
    ("requests", "query_len", "splits", "pack"),
    [
        (36, 1, 2, 1),
        (44, 1, 1, 1),
        (24, 2, 1, 1),
        (16, 3, 1, 1),
        (16, 4, 1, 1),
        (20, 4, 1, 1),
        (21, 4, 1, 1),
        (24, 4, 1, 1),
        (64, 2, 1, 2),
        (78, 2, 1, 2),
        (32, 4, 2, 4),
        (64, 4, 1, 4),
    ],
)
def test_swa_decode_mtp_matches_upstream(
    monkeypatch, window, requests, query_len, splits, pack
):
    import inspect

    import torch
    from vllm.models.step5.nvidia.ops import swa_decode

    import vllm_sail
    from vllm_sail.models.step5.ops import swa_decode as optimized

    vllm_sail.register_out_of_tree()
    launch = swa_decode.swa_decode_gated
    reference = inspect.unwrap(launch)
    assert launch is not reference
    torch.manual_seed(32)
    q = torch.randn(
        (requests * query_len, 16, 192), device="cuda", dtype=torch.bfloat16
    )
    k, v = (
        torch.randn((16, 64, 1, 192), device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    table = torch.randperm(16, device="cuda", dtype=torch.int32).repeat(requests, 1)
    lengths = torch.tensor(
        [0, 1, 3, 4, 63, 64, 65, 511, 512, 513, 575, 576, 577, 640, 1000, 1024],
        device="cuda",
        dtype=torch.int32,
    )
    lengths = lengths.repeat((requests + 15) // 16)[:requests]
    # Unused page-table entries need not contain physical cache pages.
    page_start = torch.arange(table.shape[1], device="cuda") * 64
    table.masked_fill_(page_start[None, :] >= lengths[:, None], -1)
    gate = torch.randn((requests * query_len, 16), device="cuda", dtype=torch.bfloat16)
    expected, actual = torch.empty_like(q), torch.empty_like(q)
    args = (q, k, v, table, lengths, gate)
    cfg = dict(
        scale=192**-0.5, window=window, query_len=query_len, splits=splits, pack=pack
    )
    reference(*args, expected, **cfg)
    launches = []
    run = optimized.run_mtp_swa

    def record(*args, **kwargs):
        launches.append(True)
        return run(*args, **kwargs)

    monkeypatch.setattr(optimized, "run_mtp_swa", record)
    launch(*args, actual, **cfg)
    assert launches == ([True] if window == 512 else [])
    torch.testing.assert_close(
        actual, expected, atol=0.00390625 if window == 512 else 0, rtol=0
    )


@pytest.mark.parametrize("unit_gate", [False, True], ids=["bf16-gate", "unit-gate"])
def test_swa_decode_mtp_matches_unfused_fa3(monkeypatch, unit_gate):
    import inspect
    from itertools import combinations

    import torch
    from vllm.models.step5.nvidia.ops import attention_gate, swa_decode

    import vllm_sail
    from vllm_sail.attention.flash_attn import flash_attn_varlen_func
    from vllm_sail.models.step5.ops import swa_decode as optimized

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_SWA_DECODE", "1")
    vllm_sail.register_out_of_tree()
    launch = swa_decode.swa_decode_gated
    original = inspect.unwrap(launch)
    unfused_gate = inspect.unwrap(attention_gate.headwise_sigmoid_gate)
    assert original is not launch
    torch.manual_seed(5)
    requests, query_len, history, page_size, tail_pages = 16, 4, 65536, 64, 12
    rows = requests * query_len
    table = torch.zeros(
        requests, history // page_size + 1, device="cuda", dtype=torch.int32
    )
    table[:, -tail_pages:] = torch.randperm(
        requests * tail_pages, device="cuda", dtype=torch.int32
    ).view(requests, tail_pages)
    lengths = history - torch.randint(
        0, page_size, (requests,), device="cuda", dtype=torch.int32
    )
    query = torch.randn(rows, 16, 192, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(rows, 16, device="cuda", dtype=torch.bfloat16)
    if unit_gate:
        gate.fill_(20)
        assert torch.all(gate.sigmoid() == 1)
    key, value = torch.randn(
        requests * tail_pages,
        2,
        page_size,
        1,
        192,
        device="cuda",
        dtype=torch.bfloat16,
    ).unbind(1)
    unfused, baseline, actual = (torch.empty_like(query) for _ in range(3))
    scale = 192**-0.5
    starts = torch.arange(0, rows + 1, query_len, device="cuda", dtype=torch.int32)
    flash_attn_varlen_func(
        query,
        key,
        value,
        query_len,
        starts,
        history,
        seqused_k=lengths,
        causal=True,
        window_size=[511, 0],
        block_table=table,
        fa_version=3,
        num_splits=1,
        softmax_scale=scale,
        out=unfused,
    )
    gated = unfused_gate(unfused.flatten(1), gate).view_as(query)
    if unit_gate:
        torch.testing.assert_close(gated, unfused, atol=0, rtol=0)

    arguments = (query, key, value, table, lengths, gate)
    config = dict(scale=scale, window=512, query_len=query_len, splits=1, pack=1)
    original(*arguments, baseline, **config)
    calls = []
    run = optimized.run_mtp_swa

    def record(*args, **kwargs):
        calls.append(True)
        return run(*args, **kwargs)

    monkeypatch.setattr(optimized, "run_mtp_swa", record)
    launch(*arguments, actual, **config)
    assert calls == [True]

    paths = {
        "unfused FA3": gated,
        "original Triton": baseline,
        "optimized Triton": actual,
    }
    for (left_name, left), (right_name, right) in combinations(paths.items(), 2):
        comparison = f"{left_name} vs {right_name}"
        torch.testing.assert_close(left, right, atol=0.00390625, rtol=0, msg=comparison)
        assert (left.float() - right.float()).abs().mean().item() <= 2e-4, comparison


@pytest.mark.parametrize("case", ["offset_query", "offset_out", "odd_query_stride", "odd_out_stride"])
def test_swa_decode_misaligned_query_or_output_falls_back_to_triton(case, monkeypatch):
    """Misaligned BF16 query/output views or odd outer strides must fall back to Triton."""
    import torch

    from vllm_sail.models.step5.ops import swa_decode as optimized

    requests = 16
    query_len = 4
    tokens = requests * query_len
    page_size = 64
    num_pages = requests * 10

    torch.manual_seed(404)
    aligned_q = torch.randn((tokens, 16, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    aligned_out = torch.empty_like(aligned_q)
    key = torch.randn((num_pages, page_size, 1, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    value = torch.randn((num_pages, page_size, 1, 192), dtype=torch.bfloat16, device="cuda") * 0.25
    gate = torch.randn((tokens, 16), dtype=torch.bfloat16, device="cuda") * 0.25
    table = (
        torch.arange(num_pages, dtype=torch.int32, device="cuda")
        .view(requests, -1)
        .contiguous()
    )
    lengths = torch.full((requests,), 512, dtype=torch.int32, device="cuda")
    scale = 192**-0.5

    assert optimized._select_native_plan(aligned_q, gate, table, lengths, query_len, out=aligned_out) == (2, 4)

    query = aligned_q
    out = aligned_out.clone()
    if case == "offset_query":
        buf = torch.empty(aligned_q.numel() + 1, dtype=torch.bfloat16, device="cuda")
        query = buf[1:].view_as(aligned_q)
        query.copy_(aligned_q)
        assert (query.data_ptr() & 3) != 0
    elif case == "offset_out":
        buf = torch.empty(aligned_out.numel() + 1, dtype=torch.bfloat16, device="cuda")
        out = buf[1:].view_as(aligned_out)
        assert (out.data_ptr() & 3) != 0
    elif case == "odd_query_stride":
        backing = torch.empty((tokens, 16, 193), dtype=torch.bfloat16, device="cuda")
        query = backing[:, :, :192]
        query.copy_(aligned_q)
        assert (query.stride(1) & 1) == 1
    elif case == "odd_out_stride":
        backing = torch.empty((tokens, 16, 193), dtype=torch.bfloat16, device="cuda")
        out = backing[:, :, :192]
        assert (out.stride(1) & 1) == 1

    assert optimized._select_native_plan(query, gate, table, lengths, query_len, out=out) is None

    # Ensure native_op is never invoked on misaligned inputs and Triton matches aligned output.
    def _forbid_native(*args, **kwargs):
        raise AssertionError("native SWA op must not be called for misaligned query/out")

    optimized.run_mtp_swa(aligned_q, key, value, table, lengths, gate, aligned_out, scale, query_len, pack=2)
    monkeypatch.setattr(optimized, "_native_swa_op", lambda: _forbid_native)
    optimized.run_mtp_swa(query, key, value, table, lengths, gate, out, scale, query_len, pack=2)
    torch.testing.assert_close(out, aligned_out, atol=0.00390625, rtol=0)
