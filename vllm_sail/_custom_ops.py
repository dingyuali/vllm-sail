# SPDX-License-Identifier: Apache-2.0
"""Python wrappers for the plugin's compiled extensions.

Phase-1 decision D2 (spec 1.8): PPU ops live under the plugin-private
namespaces ``torch.ops._ppu_C`` / ``torch.ops._ppu_moe_C`` — never under
upstream's ``_C`` / ``_moe_C`` — so the plugin installs cleanly beside a
stock vLLM wheel and can never shadow an upstream op. PPU code calls these
wrappers directly; there is deliberately **no** patch of upstream's
``vllm._custom_ops``.

The fork's only ``vllm/_custom_ops.py`` addition, ``ep_scatter_2_cuda``,
calls ``torch.ops._moe_C``; here it calls ``torch.ops._ppu_moe_C``.

The extensions only exist when the package was built against a PPU SDK
(``PPU_SDK`` set; see ``setup.py``). Importing this module always works —
on a CPU-only install the wrappers raise an actionable error on first call.
"""

from __future__ import annotations

import importlib
import logging

import torch

logger = logging.getLogger(__name__)

_ext_state: dict[str, bool | None] = {"_C": None, "_moe_C": None}


def _ext_loaded(name: str) -> bool:
    """Whether the named extension imported, cached per process.

    Importing registers the ops into their ``torch.ops._ppu_*`` namespaces
    as a static-initializer side effect of the shared library.
    """
    loaded = _ext_state[name]
    if loaded is None:
        try:
            importlib.import_module(f"vllm_sail.{name}")
            loaded = True
        except ImportError as exc:
            logger.info(
                "vllm_sail.%s unavailable (%s); built without PPU_SDK?", name, exc
            )
            loaded = False
        _ext_state[name] = loaded
    return bool(loaded)


def is_available() -> bool:
    """Whether any compiled PPU extension is loaded or loadable."""
    return _ext_loaded("_C") or _ext_loaded("_moe_C")


def _require(name: str, op: str) -> None:
    if not _ext_loaded(name):
        raise RuntimeError(
            f"torch.ops._ppu{name}.{op} is unavailable: vllm_sail.{name} was "
            "not built. Rebuild vllm-sail with PPU_SDK set (see setup.py); "
            "CPU-only installs cannot run PPU kernels."
        )


def step5_uniform_random(ids, weights, generator, padding=None) -> None:
    _require("_C", "step5_uniform_random")
    torch.ops._ppu_C.step5_uniform_random(ids, weights, generator, padding)


def ep_scatter_2_cuda(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor | None,
    recv_topk_ids: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_index: torch.Tensor,
    output_tensor_scale: torch.Tensor | None,
    with_scale: bool,
) -> None:
    """Scatter EP-received tokens into expert-contiguous layout (fork's
    ``vllm._custom_ops.ep_scatter_2_cuda``, on the plugin namespace)."""
    _require("_moe_C", "ep_scatter_2_cuda")
    torch.ops._ppu_moe_C.ep_scatter_2_cuda(
        recv_x,
        recv_x_scale,
        recv_topk_ids,
        expert_start_loc,
        output_tensor,
        output_index,
        output_tensor_scale,
        with_scale,
    )


def step5_dsa_native_prefill(
    query,
    cache,
    regions,
    table,
    owners,
    positions,
    tiles,
    output,
    logical_regions,
    scale,
    query_tile=0,
    k_scale=None,
    v_scale=None,
    gate=None,
) -> None:
    """Explicit API: bad metadata or a missing op raises; no implicit JIT/fallback.

    When ``cache`` uses an FP8 dtype (``float8_e4m3fn`` or ``uint8``),
    ``k_scale`` and ``v_scale`` must be 1-element strided ``float32`` CUDA
    tensors on ``query.device``; positive finite values are guaranteed by the
    caller to avoid per-layer device-to-host syncs. On sm89, the FP8 KV path
    prescales ``query`` per head by a power of two and runs FP16 MMA with FP32
    accumulation, so channels within a head that are many orders of magnitude
    smaller than that head's peak value (beyond FP16's dynamic range) may
    underflow to zero. When ``gate`` is provided, it must be a 2D BF16 CUDA
    tensor ``[rows, heads]`` on ``query.device`` and is fused into the epilogue.
    """
    from vllm_sail.models.step5.ops import dsa_native

    fp8_cache = getattr(cache, "dtype", None) in dsa_native._fp8_cache_dtypes()
    op_kind = None
    op = None
    allow_fp8 = False
    if fp8_cache or gate is not None:
        dev_reason = dsa_native.device_reason(query.device, prefill=True)
        if dev_reason is not None:
            raise ValueError("native prefill unsupported: " + dev_reason)
        op_kind = dsa_native.prefill_op_kind(query.device)
        op = dsa_native.compiled_op(op_kind)
        if op is None:
            raise RuntimeError("native prefill precompiled op is unavailable")
        if fp8_cache:
            allow_fp8 = op_kind == "prefill" and dsa_native._op_supports_fp8_scales(op)
        if gate is not None and not (
            op_kind == "prefill" and dsa_native._op_supports_gate(op)
        ):
            raise ValueError("native prefill unsupported: prefill_gate")
    reason = dsa_native.prefill_reason(
        query,
        cache,
        regions,
        table,
        owners,
        positions,
        tiles,
        output,
        logical_regions,
        scale,
        query_tile,
        allow_fp8_cache=allow_fp8,
        k_scale=k_scale,
        v_scale=v_scale,
        require_fp8_scales=fp8_cache,
        gate=gate,
    )
    if reason is not None:
        raise ValueError("native prefill unsupported: " + reason)
    if op is None:
        op = dsa_native.compiled_op(op_kind or dsa_native.prefill_op_kind(query.device))
    if op is None:
        raise RuntimeError("native prefill precompiled op is unavailable")
    extra_kw = {}
    if fp8_cache:
        extra_kw["k_scale"] = k_scale
        extra_kw["v_scale"] = v_scale
    if gate is not None:
        extra_kw["gate"] = gate
    op(
        query,
        cache,
        regions,
        table,
        owners,
        positions,
        tiles,
        output,
        logical_regions,
        scale,
        query_tile,
        **extra_kw,
    )


def step5_dsa_native_decode(
    query,
    cache,
    regions,
    table,
    positions,
    active,
    output,
    scale,
    query_len=1,
    clear_inactive=True,
    gate=None,
) -> None:
    """Explicit decode API; the gate keeps the BF16 double-rounding semantics."""
    from vllm_sail.models.step5.ops import dsa_native

    reason = dsa_native.decode_reason(
        query, cache, regions, table, positions, active, output, scale, query_len, gate
    )
    if reason is not None:
        raise ValueError("native decode unsupported: " + reason)
    op = dsa_native.compiled_op(dsa_native.decode_op_kind(query.device, cache.shape[2]))
    if op is None:
        raise RuntimeError("native decode precompiled op is unavailable")
    op(
        query,
        cache,
        regions,
        table,
        positions,
        active,
        output,
        scale,
        query_len,
        clear_inactive,
        gate,
    )


def step5_dsa_native_op(kind: str):
    """Prebuilt step5_dsa_native_<kind> op, or None if not loadable or registered."""
    name = "step5_dsa_native_" + kind
    op = getattr(torch.ops._ppu_C, name, None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, name, None)
    return op


def step5_dsa_decode_select_and_prepare_op():
    """Return the compiled step5_dsa_decode_select_and_prepare op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_decode_select_and_prepare", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_decode_select_and_prepare", None)
    return op


def step5_dsa_decode_select_and_prepare(
    scores,
    current,
    kv_cache,
    block_table,
    positions,
    active,
    packed_output,
    query_len,
) -> None:
    """Fused decode top-k=512 stable selection + prepare_decode_regions packing."""
    _ext_loaded("_C")
    torch.ops._ppu_C.step5_dsa_decode_select_and_prepare(
        scores,
        current,
        kv_cache,
        block_table,
        positions,
        active,
        packed_output,
        query_len,
    )


def step5_dsa_update_verify_op():
    """Return the compiled step5_dsa_update_verify op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_update_verify", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_update_verify", None)
    return op


def step5_dsa_joint_prepare_update_op():
    """Return compiled step5_dsa_joint_prepare_update op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_joint_prepare_update", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_joint_prepare_update", None)
    return op


def step5_dsa_update_verify(
    key,
    z,
    slots,
    query_start_loc,
    seq_lens,
    ring_base,
    mean,
    ring,
    ring_capacity,
) -> None:
    """Native HGGC 8-warp parallel CSA summary update for Step-5 MTP verify."""
    _ext_loaded("_C")
    torch.ops._ppu_C.step5_dsa_update_verify(
        key,
        z,
        slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        ring_capacity,
    )


def step5_dsa_update_prefill_op():
    """Return the compiled step5_dsa_update_prefill op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_update_prefill", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_update_prefill", None)
    return op


def step5_dsa_update_prefill(
    key,
    z,
    metadata,
    positions,
    ring_base,
    ring_slots,
    mean,
    ring,
    ring_capacity: int,
) -> None:
    """Native HGGC CSA prefill summary update and tail-ring writer."""
    _ext_loaded("_C")
    torch.ops._ppu_C.step5_dsa_update_prefill(
        key,
        z,
        metadata,
        positions,
        ring_base,
        ring_slots,
        mean,
        ring,
        int(ring_capacity),
    )


def step5_dsa_decode_score_native_op():
    """Return the compiled step5_dsa_decode_score_native op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_decode_score_native", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_decode_score_native", None)
    return op


def step5_dsa_decode_score_select_prepare_op():
    """Return the compiled step5_dsa_decode_score_select_prepare op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_decode_score_select_prepare", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_decode_score_select_prepare", None)
    return op


def step5_dsa_decode_score_native(
    q,
    w,
    mean,
    table,
    slots,
    seq_lens,
    scores,
    active,
    positions,
    current,
    lengths,
    topk_lengths,
    q_token,
    w_token,
    table_cols,
    table_row,
    slot_stride,
    seq_stride,
    cache_pages,
    mean_block,
    capacity,
    score_row,
    query_len,
) -> None:
    """Native HGGC FP8 E4M3 decode scorer for Step-5 MTP verify."""
    _ext_loaded("_C")
    torch.ops._ppu_C.step5_dsa_decode_score_native(
        q,
        w,
        mean,
        table,
        slots,
        seq_lens,
        scores,
        active,
        positions,
        current,
        lengths,
        topk_lengths,
        q_token,
        w_token,
        table_cols,
        table_row,
        slot_stride,
        seq_stride,
        cache_pages,
        mean_block,
        capacity,
        score_row,
        query_len,
    )


def step5_dsa_prefill_score_native_op():
    """Return the compiled step5_dsa_prefill_score_native op, or None if unavailable."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_prefill_score_native", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_prefill_score_native", None)
    return op


def step5_dsa_prefill_score_bucketed_op():
    """Return the optional rectangular bucket scorer."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_prefill_score_bucketed", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_prefill_score_bucketed", None)
    return op


def step5_dsa_pack_summary_pages_h4_op():
    """Return the compiled step5_dsa_pack_summary_pages_h4 op, or None."""
    op = getattr(torch.ops._ppu_C, "step5_dsa_pack_summary_pages_h4", None)
    if op is None and _ext_loaded("_C"):
        op = getattr(torch.ops._ppu_C, "step5_dsa_pack_summary_pages_h4", None)
    return op


def step5_dsa_pack_summary_pages_h4(
    mean,
    block_table,
    output,
    regions: int,
    pages_per_req: int,
) -> None:
    """Single-pass HGGC summary packer directly into prefill_h4_kernel layout."""
    _ext_loaded("_C")
    torch.ops._ppu_C.step5_dsa_pack_summary_pages_h4(
        mean,
        block_table,
        output,
        int(regions),
        int(pages_per_req),
    )


def step5_dsa_prefill_score_native(
    query,
    pages,
    weights,
    lengths,
    spans,
    output,
    regions: int,
    pages_per_req: int,
    next_n: int,
) -> None:
    """Native HGGC FP8 E4M3 prefill scorer for Step-5 DSA on Zhenwu M890."""
    _ext_loaded("_C")
    torch.ops._ppu_C.step5_dsa_prefill_score_native(
        query,
        pages,
        weights,
        lengths,
        spans,
        output,
        int(regions),
        int(pages_per_req),
        int(next_n),
    )


def step5_dsa_fp8_prefill_op():
    """Return the optional compiled FP8 prefill op."""
    if _ext_loaded("_C"):
        return getattr(torch.ops._ppu_C, "step5_dsa_fp8_prefill", None)
    return None


def step5_dsa_fp8_prefill_paged_op():
    """Return the optional compiled paged FP8 prefill op."""
    if _ext_loaded("_C"):
        return getattr(torch.ops._ppu_C, "step5_dsa_fp8_prefill_paged", None)
    return None


def step5_dsa_fp8_prefill_from_paged_op():
    """Return the optional compiled paged-to-planar FP8 prefill op."""
    if _ext_loaded("_C"):
        return getattr(torch.ops._ppu_C, "step5_dsa_fp8_prefill_from_paged", None)
    return None


def step5_dsa_selector_v2(
    scores,
    positions,
    table,
    workspace,
    regions,
    starts,
    region_block,
    page_size,
    topk,
    packed,
    threads,
    sorted=None,
) -> None:
    """Step5 selector v2 raw candidate selection (prebuilt op)."""
    _require("_C", "step5_dsa_selector_v2")
    torch.ops._ppu_C.step5_dsa_selector_v2(
        scores,
        positions,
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


def top_k_per_row_prefill_bf16(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    top_k: int,
) -> None:
    """BF16 top-k prefill sampler kernel (fork's ``sampler.cu`` addition,
    on the plugin namespace)."""
    _require("_C", "top_k_per_row_prefill_bf16")
    torch.ops._ppu_C.top_k_per_row_prefill_bf16(
        logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
    )
