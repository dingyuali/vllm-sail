# SPDX-License-Identifier: Apache-2.0
"""Step5 selector_v2: exact FP32 cutoff, reusing upstream's stabilization and
page-write contract.
"""

from __future__ import annotations

from vllm_sail.step5_sparse_cases import profiled


def workspace_capacity(regions, topk):
    if type(regions) is not int or regions <= 0:
        raise ValueError("regions must be a positive integer")
    if type(topk) is not int or not 0 < topk <= 1024:
        raise ValueError("topk must be in 1..1024")
    return 0 if regions <= 16384 else ((regions + 16383) // 16384) * topk


@profiled("topk", backend="selector_v2", scope="kernel")
def raw_select(
    scores,
    current,
    table,
    workspace,
    regions,
    starts,
    *,
    region_block=8,
    page_size=64,
    topk=512,
    packed=False,
    threads=0,
    sorted=None,
):
    """Raw unordered candidates, current in the last column.

    ``current`` holds per-row region counts (position >> 3); the radix kernel
    consumes them directly. select_regions must order tied IDs stably. When
    ``sorted`` is provided the native epilogue also writes the stable ascending
    int64 selection there.
    """
    from vllm_sail import _custom_ops

    _custom_ops.step5_dsa_selector_v2(
        scores,
        current,
        table,
        workspace,
        regions,
        starts,
        region_block,
        page_size,
        topk,
        packed,
        threads,
        sorted,
    )


def allocate(scores, topk):
    import torch

    rows, regions = scores.shape
    capacity = workspace_capacity(regions, topk)
    return (
        torch.empty((rows, 1, capacity), dtype=torch.int32, device=scores.device),
        torch.empty((rows, 1, topk + 1), dtype=torch.int32, device=scores.device),
        torch.empty((rows, 1, topk + 1), dtype=torch.int32, device=scores.device),
        torch.empty(0, dtype=torch.int32, device=scores.device),
    )


def _use_decode_stabilization(rows, regions, k, sort, paged_prefill):
    return (
        not sort
        and paged_prefill is None
        and k == 512
        and rows <= 128
        and regions > 16384
    )


def _use_prefill_fused_select(
    rows, regions, k, paged_prefill, fused_sort, is_sm89, threads
):
    return (
        fused_sort
        and is_sm89
        and paged_prefill is None
        and threads == 0
        and k == 512
        and rows > 0
        and 512 < regions <= 16384
        and regions % 4 == 0
    )


def _use_decode_fused_select(rows, regions, k, paged_prefill, fused_sort, is_sm89):
    return (
        fused_sort
        and is_sm89
        and paged_prefill is None
        and k == 512
        and rows <= 128
        and regions > 16384
        and regions % 4 == 0
    )


def select_regions(
    scores,
    current,
    topk,
    backend="auto",
    *,
    topk_lengths=None,
    paged_prefill=None,
    sort=True,
    threads=0,
):
    """Ordered int64 selections identical to Step5 per_row.

    Includes all allocation and stabilization cost.
    """
    import torch
    from vllm.models.step5.nvidia.ops.sparse_indexer import (
        _stable_topk_regions,
        select_all_regions,
    )
    from vllm.triton_utils import triton

    if scores.ndim != 2 or scores.dtype != torch.float32 or not scores.is_contiguous():
        raise ValueError("scores must be contiguous FP32 [rows,regions]")
    rows, regions = scores.shape
    workspace_capacity(regions, topk)
    if backend not in ("auto", "per_row"):
        raise ValueError("selector_v2 only supports auto/per_row")
    k = min(topk, regions)
    if (
        current.shape != (rows,)
        or current.dtype != torch.int64
        or not current.is_contiguous()
    ):
        raise ValueError("current must be contiguous int64 [rows]")
    if current.device != scores.device:
        raise ValueError("scores/current must be on the same device")
    if regions <= topk:
        if paged_prefill is not None:
            raise ValueError("Fused prefill pages require scored prefill only")
        return select_all_regions(current, k)
    output = torch.empty((rows, k + 1), device=scores.device, dtype=torch.int64)
    if not rows:
        return output
    if paged_prefill is not None and paged_prefill.block_size not in (16, 32, 64, 128):
        raise ValueError("Unsupported prefill cache block size")
    # topk_lengths mirrors current (position >> 3); the int64 current already
    # carries the selection length, so casting it back would only add a copy.
    if topk_lengths is not None and (
        topk_lengths.shape != (rows,)
        or topk_lengths.dtype != torch.int32
        or topk_lengths.device != scores.device
        or not topk_lengths.is_contiguous()
    ):
        raise ValueError(
            "topk_lengths must be contiguous int32 [rows] on the same device"
        )
    from vllm_sail import envs

    is_sm89 = (
        envs.VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT
        and paged_prefill is None
        and k == 512
        and scores.is_cuda
        and (scores.data_ptr() & 15) == 0
        and tuple(torch.cuda.get_device_capability(scores.device)) >= (8, 9)
    )
    if _use_decode_fused_select(
        rows,
        regions,
        k,
        paged_prefill,
        envs.VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT,
        is_sm89,
    ) or _use_prefill_fused_select(
        rows,
        regions,
        k,
        paged_prefill,
        envs.VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT,
        is_sm89,
        threads,
    ):
        empty = torch.empty(0, dtype=torch.int32, device=scores.device)
        empty_out = torch.empty(0, dtype=torch.int32, device=scores.device)
        empty_starts = torch.empty(0, dtype=torch.int32, device=scores.device)
        empty_table = torch.empty(0, dtype=torch.int32, device=scores.device)
        raw_select(
            scores.view(rows, 1, regions),
            current,
            empty_table,
            empty,
            empty_out,
            empty_starts,
            topk=k,
            threads=threads,
            sorted=output,
        )
        return output
    workspace, candidates, starts, table = allocate(scores, k)
    # Fallback path when _use_prefill_fused_select does not engage (e.g. non-SM89,
    # explicit threads != 0, or unaligned regions): long prefill chunks keep the
    # Triton _stable_prefill_regions specialization at 3072..4096 rows.
    prefill_special = (
        paged_prefill is None and 3072 <= rows <= 4096 and k == 512 and regions <= 8192
    )
    use_native_sorted = (
        envs.VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT
        and paged_prefill is None
        and regions <= 16384
        and not prefill_special
    )
    raw_select(
        scores.view(rows, 1, regions),
        current,
        table,
        workspace,
        candidates,
        starts,
        topk=k,
        threads=threads,
        sorted=output if use_native_sorted else None,
    )
    if use_native_sorted:
        return output
    scratch = torch.empty((rows, k + 1), device=scores.device, dtype=torch.int32)
    if prefill_special:
        from .selector_prefill import _stable_prefill_regions

        _stable_prefill_regions[(rows,)](
            scores,
            current,
            candidates,
            scratch,
            output,
            scores.stride(0),
            regions,
            k,
            512,
            1024,
            triton.next_power_of_2(regions),
        )
        return output
    if _use_decode_stabilization(rows, regions, k, sort, paged_prefill):
        from .selector_decode import _stable_decode_regions

        _stable_decode_regions[(rows,)](
            scores, current, candidates, scratch, output, scores.stride(0), num_warps=8
        )
        return output
    page_kwargs = {}
    if paged_prefill is not None:
        page_kwargs = dict(
            PREPARE_PREFILL=True,
            Owners=paged_prefill.owners,
            Table=paged_prefill.block_table,
            Pages=paged_prefill.indices,
            Indptr=paged_prefill.indptr,
            OWNER_STRIDE=paged_prefill.owners.stride(0),
            TABLE_ROW=paged_prefill.block_table.stride(0),
            TABLE_COL=paged_prefill.block_table.stride(1),
            INDPTR_STRIDE=paged_prefill.indptr.stride(0),
            BLOCK_SIZE=paged_prefill.block_size,
            PAGE_STRIDE=paged_prefill.page_stride,
        )
    # The original per_row path sorts stably even with sort=False; both paths match.
    _stable_topk_regions[(rows,)](
        scores,
        current,
        candidates,
        scratch,
        output,
        scores.stride(0),
        k + 1,
        k,
        triton.next_power_of_2(k),
        1024,
        triton.next_power_of_2(k + 1),
        **page_kwargs,
        SORT=True,
    )
    return output
