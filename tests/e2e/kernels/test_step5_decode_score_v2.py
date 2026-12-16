# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 decode score v2."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


@pytest.mark.parametrize(("query_len", "mode"), [(1, "v0"), (4, "v0"), (4, "v2")])
@pytest.mark.parametrize(
    ("block_size", "history"),
    [(block, 8193) for block in (128, 192, 256, 320, 384, 448, 512, 896, 960, 1024)]
    + [(block, 32767) for block in (192, 320, 448, 704, 960)]
    + [(block, 131071) for block in (192, 448, 960, 1024)],
)
def test_decode_adapter_reads_wide_summary_blocks(
    monkeypatch, query_len, mode, block_size, history
):
    import torch
    from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.soft_fp8 import DirectScoresLaunch
    from vllm_sail.patch.enhancement.models.step5_indexer_fp16 import _decode_logits

    native = _custom_ops.step5_dsa_decode_score_native_op()
    if mode == "v2" and getattr(native, "wide", None) is None:
        pytest.skip("wide Step5 native decode scorer is not compiled")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", mode)
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v0")
    torch.manual_seed(127)
    tokens = 32 if query_len == 1 else 16
    if mode == "v2" and block_size in (320, 960):
        tokens = 128
    q = (torch.randn(tokens, 1, 8, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(tokens, 1, 8, device="cuda")
    values = (torch.randn(history, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    slots = torch.arange(tokens, device="cuda")
    slots[::7] = -1
    seq_lens = torch.linspace(61, history * 8, tokens // query_len, device="cuda").to(
        torch.int32
    )
    adapter = Step5FlashInferSparse.__new__(Step5FlashInferSparse)
    adapter._num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    calls = []
    worker_counts = []
    submit = DirectScoresLaunch._submit

    def record(call, args, kwargs, backend, source_args=None):
        calls.append(backend)
        worker_counts.append((args if source_args is None else source_args)[27])
        return submit(call, args, kwargs, backend, source_args)

    monkeypatch.setattr(DirectScoresLaunch, "_submit", staticmethod(record))

    def scores(summaries):
        blocks = (history + summaries - 1) // summaries
        mean = torch.empty(blocks, summaries + 1, 256, device="cuda", dtype=torch.uint8)
        mean = mean[:, :summaries]
        logical = torch.zeros(blocks * summaries, 256, device="cuda", dtype=torch.uint8)
        logical[:history].copy_(values.view(torch.uint8))
        mean.copy_(logical.view_as(mean).flip(0))
        table = torch.arange(blocks - 1, -1, -1, device="cuda", dtype=torch.int32)
        return _decode_logits(
            adapter,
            q,
            weights,
            mean,
            table.expand(seq_lens.numel(), -1),
            history,
            slots,
            seq_lens,
            query_len=query_len,
        )

    expected, meta64 = scores(8)
    actual, wide = scores(block_size // 8)
    if mode == "v2":
        assert calls == ["direct_mtp_native", "direct_mtp_native"]
    elif query_len == 1 and 64 < 2 * adapter._num_sms <= 96:
        assert worker_counts == [3, 4]
    for name in ("active", "positions", "current", "lengths", "topk_lengths"):
        torch.testing.assert_close(getattr(wide, name), getattr(meta64, name))
    written = torch.arange(history, device="cuda") < wide.lengths[:, None]
    torch.testing.assert_close(actual[written], expected[written], atol=0, rtol=0)


@pytest.mark.parametrize(
    ("rows", "workers", "tile", "expected_workers", "warps"),
    [(64, 2, 64, 4, 2), (96, 1, 64, 2, 2), (128, 1, 128, 1, 4)],
)
def test_decode_score_v2_interleaved(
    monkeypatch, rows, workers, tile, expected_workers, warps
):
    import torch

    from vllm_sail.models.step5.ops.soft_fp8 import DirectScoresLaunch, _direct_scores

    torch.manual_seed(29)
    capacity, stride, pages = 8192, 1179648, 128
    query = (torch.randn(rows, 1, 8, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 8, device="cuda")
    mean = torch.empty_strided(
        (pages, 8, 256), (stride, 256, 1), dtype=torch.uint8, device="cuda"
    )
    mean.copy_(query.view(torch.uint8).reshape(rows, 8, 256).repeat(2, 1, 1)[:pages])
    table = torch.arange(capacity // 8, device="cuda", dtype=torch.int32)
    table = table.remainder(pages).repeat(rows // 4, 1)
    table[::3, ::11] = -1
    slots = torch.arange(rows, device="cuda")
    slots[::7] = -1
    # One inactive slot at each offset, including the last query of a request.
    slots[torch.arange(4, device="cuda") * 5] = -1
    seq = torch.full((rows // 4,), 65536, device="cuda", dtype=torch.int32)
    seq[1::3] = 1031
    seq[-3:] = torch.tensor([1, 3, 4], dtype=seq.dtype, device=seq.device)

    def outputs():
        return (
            torch.full((rows, capacity), 12345.0, device="cuda"),
            torch.empty(rows, device="cuda", dtype=torch.bool),
            *(torch.empty(rows, device="cuda", dtype=torch.int64) for _ in range(2)),
            *(torch.empty(rows, device="cuda", dtype=torch.int32) for _ in range(2)),
        )

    def args(out):
        return (
            query,
            weights,
            mean,
            table,
            slots,
            seq,
            *out,
            *query.stride()[:2],
            *weights.stride()[:2],
            table.shape[1],
            table.stride(0),
            slots.stride(0),
            seq.stride(0),
            pages,
            8,
            stride,
            capacity,
            capacity,
            8,
            128,
            workers,
            1,
            4,
        )

    expected, actual = outputs(), outputs()
    grid = (workers, rows)
    launch = DirectScoresLaunch(_direct_scores, _direct_scores, (0,))
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v0")
    launch[grid](*args(expected), num_warps=4, enable_fp_fusion=False)
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    seen = []
    submit = DirectScoresLaunch._submit

    def record(call, actual_args, kwargs, backend, source_args=None):
        seen.append(
            (backend, actual_args[26:28], kwargs["num_warps"], kwargs["HEAD_MAJOR"])
        )
        return submit(call, actual_args, kwargs, backend, source_args)

    monkeypatch.setattr(
        DirectScoresLaunch, "_native_score_op", staticmethod(lambda: None)
    )
    monkeypatch.setattr(DirectScoresLaunch, "_submit", staticmethod(record))
    launch[grid](*args(actual), num_warps=4, enable_fp_fusion=False)
    assert seen == [("direct_mtp", (tile, expected_workers), warps, True)]
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [32, 64, 96, 128])
@pytest.mark.parametrize("stride", [2048, 1179648])
def test_decode_score_v2_native_matches_triton(monkeypatch, rows, stride):
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.soft_fp8 import DirectScoresLaunch, _direct_scores

    if _custom_ops.step5_dsa_decode_score_native_op() is None:
        pytest.skip("step5_dsa_decode_score_native op is not compiled")

    torch.manual_seed(29)
    capacity, pages = 8192, 128
    query = (torch.randn(rows, 1, 8, 256, device="cuda") / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 8, device="cuda")
    mean = torch.empty_strided(
        (pages, 8, 256), (stride, 256, 1), dtype=torch.uint8, device="cuda"
    )
    mean.copy_(
        query.view(torch.uint8)
        .reshape(rows, 8, 256)
        .repeat((pages + rows - 1) // rows, 1, 1)[:pages]
    )
    table = torch.arange(capacity // 8, device="cuda", dtype=torch.int32)
    table = table.remainder(pages).repeat(rows // 4, 1)
    table[::3, ::11] = -1
    slots = torch.arange(rows, device="cuda")
    slots[::7] = -1
    slots[torch.arange(4, device="cuda") * 5] = -1
    seq = torch.full((rows // 4,), 65536, device="cuda", dtype=torch.int32)
    seq[1::3] = 1031
    seq[-3:] = torch.tensor([1, 3, 4], dtype=seq.dtype, device=seq.device)

    def outputs():
        return (
            torch.full((rows, capacity), 12345.0, device="cuda"),
            torch.empty(rows, device="cuda", dtype=torch.bool),
            *(torch.empty(rows, device="cuda", dtype=torch.int64) for _ in range(2)),
            *(torch.empty(rows, device="cuda", dtype=torch.int32) for _ in range(2)),
        )

    def args(out):
        return (
            query,
            weights,
            mean,
            table,
            slots,
            seq,
            *out,
            *query.stride()[:2],
            *weights.stride()[:2],
            table.shape[1],
            table.stride(0),
            slots.stride(0),
            seq.stride(0),
            pages,
            8,
            stride,
            capacity,
            capacity,
            8,
            128,
            1,
            1,
            4,
        )

    expected, actual, graphed = outputs(), outputs(), outputs()
    grid = (1, rows)
    launch = DirectScoresLaunch(_direct_scores, _direct_scores, (0,))

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v0")
    launch[grid](*args(expected), num_warps=4, enable_fp_fusion=False)

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    seen = []
    submit = DirectScoresLaunch._submit

    def record(call, actual_args, kwargs, backend, source_args=None):
        seen.append(backend)
        return submit(call, actual_args, kwargs, backend, source_args)

    monkeypatch.setattr(DirectScoresLaunch, "_submit", staticmethod(record))
    launch[grid](*args(actual), num_warps=4, enable_fp_fusion=False)
    assert seen == ["direct_mtp_native"]

    # Metadata must be bit-exact; scores allow tiny FP32 summation associativity.
    torch.testing.assert_close(actual[0], expected[0], atol=1e-4, rtol=1e-4)
    for a, b in zip(actual[1:], expected[1:], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    # Verify CUDA Graph capture and replay.
    g_args = args(graphed)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch[grid](*g_args, num_warps=4, enable_fp_fusion=False)
    graphed[0].fill_(12345.0)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graphed[0], actual[0], atol=0, rtol=0)
    for a, b in zip(graphed[1:], actual[1:], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
