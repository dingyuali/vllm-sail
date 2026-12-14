"""Compare the HGGC H4 unit-scale prefill scorer to the Step-5 Triton kernel.

Build next to this script on an M890 with the SAIL SDK:
    nvcc -arch=sm_89 -O3 -shared -Xcompiler -fPIC prefill_score.cu -o native.so
Run bench.py with row counts 12288 32768 or --irregular 1 191 1025.
"""

import argparse
import ctypes
import statistics
from pathlib import Path

import torch

from vllm_sail.models.step5.ops.sparse_attention_opt import _grouped_scores_sm89


def benchmark(rows, padded, irregular, seed, baseline_so, unaligned_query=False):
    torch.manual_seed(seed)
    device = "cuda"
    regions, pages, heads = 8192, 256, 4
    storage_heads = 8 if padded else heads
    q = (torch.randn(rows, storage_heads, 256, device=device) / 8).to(
        torch.float8_e4m3fn
    )[:, -heads:]
    if unaligned_query:
        storage = torch.empty(
            (rows, storage_heads * 256 + 16), device=device, dtype=q.dtype
        )
        strided = storage[:, 16 : 16 + heads * 256].view(rows, heads, 256)
        strided.copy_(q)
        q = strided
    weights = torch.randn(rows, storage_heads, device=device)[:, -heads:]
    weights[min(8, rows - 1), 0] = float("nan")
    keys = (
        (torch.randn(2 * pages, 8320, device=device) / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    row = torch.arange(rows, device=device, dtype=torch.int32)
    lengths = (
        (row // 8 + torch.where(row < rows // 2, 0, regions - rows // 8))
        .clamp(0, regions)
        .int()
    )
    if irregular:
        lengths = torch.randint(
            0, regions + 1, (rows,), dtype=torch.int32, device=device
        )
        lengths[:8] = torch.tensor([0, 1, 15, 16, 17, 31, 8191, 8192], device=device)[
            :rows
        ]
    spans = []
    for owner, (first, end) in enumerate(((0, rows // 2), (rows // 2, rows))):
        while first < end:
            count = min((1 + ((first + seed) % 32)) if irregular else 32, end - first)
            spans.append((first, count, owner))
            first += count
    spans = torch.tensor(spans, device=device, dtype=torch.int32)
    span_count = len(spans)
    out = torch.empty((rows, regions), device=device, dtype=torch.float32)
    scratch = torch.empty((len(keys), 8192), device=device, dtype=torch.uint8)

    def load_native(path):
        fn = ctypes.CDLL(str(path.resolve())).prefill_score
        fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        return fn

    native = load_native(Path(__file__).with_name("native.so"))
    previous = load_native(baseline_so) if baseline_so else None
    args = [x.data_ptr() for x in (q, keys, weights, lengths, spans, out, scratch)]

    def hggc(fn=native):
        status = fn(
            *args,
            span_count,
            len(keys),
            rows,
            q.stride(0),
            weights.stride(0),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"HGGC launch returned {status}")

    def triton():
        _grouped_scores_sm89[(span_count, 4)](
            q,
            keys,
            weights,
            lengths,
            spans,
            out,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            weights.stride(1),
            8320,
            1,
            regions,
            pages,
            heads,
            1,
            32,
            32,
            4,
            span_count,
            1024,
            4,
            rows * regions,
            True,
            True,
            True,
            num_warps=4,
        )

    triton()
    reference = out.clone()
    for sentinel in (12345.0, -23456.0):
        out.fill_(sentinel)
        hggc()
        torch.testing.assert_close(out, reference, rtol=0, atol=1e-6, equal_nan=True)
    if irregular:
        print(
            f"irregular spans: rows={rows} padded={padded} unaligned_query={unaligned_query} seed={seed} atol=1e-6",
            flush=True,
        )
        return
    if previous:
        out.fill_(12345.0)
        hggc(previous)
        torch.testing.assert_close(out, reference, rtol=0, atol=1e-6, equal_nan=True)
    graphs = []
    for fn in ((lambda: hggc(previous)) if previous else triton, hggc):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(4):
                fn()
        graphs.append(graph)
    samples = [[], []]
    for i in range(11):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            graphs[j].replay()
            start.record()
            graphs[j].replay()
            stop.record()
            stop.synchronize()
            samples[j].append(start.elapsed_time(stop) * 1000 / 4)
    base, optimized = map(statistics.median, samples)
    baseline_name = "previous_hggc" if previous else "triton"
    print(
        f"rows={rows} padded={padded} unaligned_query={unaligned_query} seed={seed} atol=1e-6 {baseline_name}_us={base:.2f} "
        f"hggc_us={optimized:.2f} speedup={base / optimized:.4f} "
        f"time_saved={1 - optimized / base:.2%}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", type=int, nargs="+")
    parser.add_argument("--padded", action="store_true")
    parser.add_argument("--irregular", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--baseline-so",
        type=Path,
        help="Time a previous HGGC library on the same inputs",
    )
    parser.add_argument(
        "--unaligned-query",
        action="store_true",
        help="Exercise the vector-load fallback with a 16-byte row offset",
    )
    args = parser.parse_args()
    for rows in args.rows:
        benchmark(
            rows,
            args.padded,
            args.irregular,
            args.seed,
            args.baseline_so,
            args.unaligned_query,
        )
