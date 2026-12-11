# SPDX-License-Identifier: Apache-2.0
"""Request-local score buffers for the existing rectangular DeepSelect API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class BucketedScores:
    """Rectangular views in the original order of one prefill selection chunk."""

    views: tuple[torch.Tensor, ...]


def bucket_layout(starts, lengths, spans, regions):
    """Plan contiguous buckets from CPU lengths or conservative upper bounds."""
    if len(starts) != len(lengths) + 1 or regions != 8192:
        return ()
    buckets = []
    cursor = 0
    requests = zip(starts[:-1], starts[1:], lengths, strict=True)
    for owner, (first, end, length) in enumerate(requests):
        if end <= first or length < end - first or length > regions * 8:
            return ()
        span_begin = cursor
        while cursor < len(spans) and spans[cursor][2] == owner:
            cursor += 1
        if cursor == span_begin:
            return ()
        # Keep at least K + 1 columns so the selector retains its full contract.
        bound = (int(length) + 7) // 8
        pitch = max(1024, 1 << (bound - 1).bit_length())
        if buckets and buckets[-1][4] == pitch:
            previous = buckets[-1]
            buckets[-1] = (previous[0], end, previous[2], cursor, pitch)
        else:
            buckets.append((first, end, span_begin, cursor, pitch))
    if cursor != len(spans) or len(buckets) > 4:
        return ()
    # Splitting has a launch cost. Avoid it for near-uniform long histories.
    elements = sum((end - first) * pitch for first, end, _, _, pitch in buckets)
    if elements * 4 > starts[-1] * regions * 3:
        return ()
    return tuple(buckets)


def chunk_views(storage, buckets, begin, end):
    """Return score tiles without gathering or copying their FP32 entries."""
    offset = 0
    views = []
    for first, last, _, _, pitch in buckets:
        size = (last - first) * pitch
        lo, hi = max(begin, first), min(end, last)
        if lo < hi:
            views.append(
                storage[
                    offset + (lo - first) * pitch : offset + (hi - first) * pitch
                ].view(hi - lo, pitch)
            )
        offset += size
    return BucketedScores(tuple(views))


def select_bucketed(scores, current, topk, topk_lengths, paged_prefill, sort):
    """Apply existing DeepSelect and Step-5 stabilization to each score tile."""
    import torch
    from vllm.models.step5.nvidia.ops.sparse_indexer import _stable_topk_regions
    from vllm.triton_utils import triton

    from vllm_sail.utils.deep_select import deep_select_topk

    rows = current.numel()
    output = torch.empty((rows, topk + 1), device=current.device, dtype=torch.int64)
    candidates = torch.empty((rows, topk), device=current.device, dtype=torch.int32)
    scratch = torch.empty_like(output, dtype=torch.int32)
    lengths = current.to(torch.int32) if topk_lengths is None else topk_lengths
    begin = 0
    for tile in scores.views:
        count = tile.shape[0]
        end = begin + count
        selected = candidates[begin:end]
        deep_select_topk(tile, topk, lengths[begin:end], selected)
        page_args = {}
        if paged_prefill is not None:
            page_args = dict(
                PREPARE_PREFILL=True,
                Owners=paged_prefill.owners[begin:end],
                Table=paged_prefill.block_table,
                Pages=paged_prefill.indices,
                Indptr=paged_prefill.indptr[begin : end + 1],
                OWNER_STRIDE=paged_prefill.owners.stride(0),
                TABLE_ROW=paged_prefill.block_table.stride(0),
                TABLE_COL=paged_prefill.block_table.stride(1),
                INDPTR_STRIDE=paged_prefill.indptr.stride(0),
                BLOCK_SIZE=paged_prefill.block_size,
                PAGE_STRIDE=paged_prefill.page_stride,
            )
        _stable_topk_regions[(count,)](
            tile,
            current[begin:end],
            selected,
            scratch[begin:end],
            output[begin:end],
            tile.stride(0),
            selected.stride(0),
            topk,
            triton.next_power_of_2(topk),
            1024,
            triton.next_power_of_2(topk + 1),
            SORT=sort,
            **page_args,
        )
        begin = end
    return output
