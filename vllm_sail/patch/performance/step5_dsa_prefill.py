# SPDX-License-Identifier: Apache-2.0
"""Dispatch between the new BF16 native prefill/decode and default FlashInfer."""

from __future__ import annotations

import functools
import importlib
import sys
from contextvars import ContextVar

import torch
from vllm.platforms import current_platform

from vllm_sail import _custom_ops, envs
from vllm_sail.models.step5.ops import dsa_native as modern
from vllm_sail.models.step5.ops import score_pipeline
from vllm_sail.patch.utils import patch

_ADAPTER = "vllm.models.step5.nvidia.flashinfer_sparse"
_ATTENTION = "vllm.models.step5.nvidia.sparse_attention"
_REFERENCE = ContextVar("step5_prefill_reference", default=False)
_NATIVE_PLAN = ContextVar("step5_prefill_native_plan", default=False)
_SKIP_UPDATE_VERIFY = ContextVar("step5_skip_update_verify", default=False)
_update_verify_patched = False


def verify_skip_enabled() -> bool:
    """Return True when _forward_decode and update_verify skip hooks are active."""
    return _installed and _update_verify_patched


_ROUTE_ATTRIBUTE = "step5_sail_prefill_route"
_REASON = (
    "Step5 prefill reads the selected paged KV directly in the plugin, avoiding "
    "full BF16 staging. "
    "VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND=native explicitly enables the 20261110 890P BF16 "
    "prefill/decode and the independent SM80 BF16 prefill/decode; the PREFILL_PPU bool "
    "can also select the backend, and the "
    "default stays flashinfer. "
    "Unsupported native inputs restore the original FlashInfer runtime before "
    "launch; real launch errors still propagate. "
    "VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION explicitly enables chunked "
    "selection with attention batched at the end."
)
_AFFECTED = ">=0.33.0,<0.34.0"
_REMOVE_WHEN = "Upstream prefill attention natively supports PPU BF16/E4M3 paged KV without staging."
_installed = False
_PROFILE_REASON = (
    "When VLLM_SAIL_NVTX_PROFILE is enabled, the Step5 DSA forward entry records "
    "FW_SPARSE prefill/decode ranges with the actual input shape/dtype; it neither "
    "changes compute nor adds device syncs."
)
_PROFILE_REMOVE = (
    "Upstream Step5 DSA forward entry provides the same shape-aware NVTX ranges."
)


def _profile_forward(original, pd_type, selected_backend="default"):
    # Combined with native prefill into one patch so the method is not wrapped twice.
    @functools.wraps(original, updated=())
    def traced(*args, **kwargs):
        if not envs.VLLM_SAIL_NVTX_PROFILE:
            return original(*args, **kwargs)
        from vllm_sail.profiling import nvtx

        try:
            label = nvtx.step5_sparse_label(
                pd_type, args, kwargs, dump_dict=envs.VLLM_SAIL_NVTX_DUMP_DICT
            ).replace("backend:default,", f"backend:{selected_backend},", 1)
        except (AttributeError, IndexError, TypeError, ValueError):
            # Invalid metadata is left to the original entry; instrumentation
            # never masks its exception.
            return original(*args, **kwargs)
        nvtx.range_push(label)
        try:
            with nvtx.step5_op_phase(pd_type):
                return original(*args, **kwargs)
        finally:
            nvtx.range_pop()

    return traced


def backend():
    if envs.is_set("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND"):
        return envs.VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND
    if envs.is_set("VLLM_SAIL_STEP5_DSA_PREFILL_PPU"):
        return "native" if envs.VLLM_SAIL_STEP5_DSA_PREFILL_PPU else "flashinfer"
    return envs.VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND


def enabled():
    return (
        not _REFERENCE.get() and current_platform.is_ppu() and backend() != "flashinfer"
    )


def _runtime_type(paged):
    cls = type(paged)
    return f"{cls.__module__}.{cls.__qualname__}"


def _record_route(
    metadata,
    requested,
    paged,
    stage,
    reason=None,
    *,
    layout=None,
    positions=None,
    cache=None,
):
    """Diagnostics follow this batch's metadata.

    Only config and types are logged; no device reads and no tensor is kept.
    """
    effective = "native" if isinstance(paged, modern.NativePrefill) else "flashinfer"
    route = dict(getattr(metadata, _ROUTE_ATTRIBUTE, {}))
    route.update(
        requested=requested,
        effective=effective,
        stage=stage,
        reason=reason,
        runtime_type=_runtime_type(paged),
        source=__file__,
    )
    tile = getattr(paged, "query_tile", None)
    route["bq"] = tile if effective == "native" else None
    route["branch"] = (
        "native_sm80"
        if effective == "native"
        and modern.prefill_op_kind(paged.device) == "prefill_sm80"
        else "native_20261110"
        if effective == "native"
        else effective
    )
    route["counter_scope"] = "metadata routing only, not device hits"
    if layout is not None:
        starts = metadata.query_start_loc_cpu[: metadata.num_actual_reqs + 1].tolist()
        route.update(
            query_dtype=str(layout.dtype),
            heads_per_group=layout.heads_per_group,
            head_size=layout.head_size,
            quantized=layout.quantized,
            positions_provided=positions is not None,
            request_starts=starts,
            query_shape=(starts[-1], layout.heads_per_group, layout.head_size),
            groups=layout.groups,
            block_size=layout.block_size,
            page_stride=layout.page_stride,
        )
    if isinstance(paged, modern.NativePrefill):
        route.update(
            slots=paged.region_count,
            query_shape=paged.query_shape,
            requested_bq=paged.query_tile,
            batch_attention=paged.batch_attention,
            indexer_chunks=len(getattr(paged, "chunk_rows", ())),
        )
    if cache is not None:
        route.update(modern.cache_context(cache))
    extension = sys.modules.get("vllm_sail._C")
    route["extension"] = getattr(extension, "__file__", None)
    setattr(metadata, _ROUTE_ATTRIBUTE, route)
    if requested == "native":
        modern.record_route("prefill", route["branch"], reason, stage, route)
    return route


def _op_supports_extended_prepared() -> bool:
    import torch

    ns = getattr(getattr(torch, "ops", None), "_ppu_C", None)
    probe = getattr(ns, "step5_dsa_native_decode_has_extended_prepared", None)
    if probe is None:
        return False
    try:
        return bool(probe())
    except Exception:
        return False


def _can_fused_select_and_prepare(
    query,
    kv_cache,
    scores,
    current,
    topk,
    block_table,
    positions,
    active,
    out,
    query_len,
):
    import torch

    extended_prepared = _op_supports_extended_prepared()
    fp8_mma_path = (
        extended_prepared
        and kv_cache.dtype in modern._fp8_cache_dtypes()
        and envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA
    )
    bf16_path = extended_prepared and kv_cache.dtype == torch.bfloat16
    wide_prepared_path = fp8_mma_path or bf16_path
    rows = query.shape[0]
    rows_ok = (
        (32 <= rows <= 512 and rows % 2 == 0 and query_len >= 1)
        if fp8_mma_path
        else (32 <= rows <= 256 and rows % 2 == 0 and query_len >= 1)
        if bf16_path
        else (32 <= rows <= 128 and rows % 4 == 0 and query_len % 2 == 0)
    )
    if (
        not envs.VLLM_SAIL_STEP5_DSA_SELECTOR_PPU
        or not envs.VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT
        or backend() != "native"
        or not current_platform.is_ppu()
        or not current_platform.has_device_capability(89)
        or topk != 512
        or not rows_ok
        or scores.ndim != 2
        or scores.dtype != torch.float32
        or not scores.is_contiguous()
        or (scores.data_ptr() & 15) != 0
        or scores.shape[1] <= 16384
        or scores.shape[1] % 4 != 0
        or kv_cache.ndim != 4
        or kv_cache.dtype not in (torch.bfloat16, *modern._fp8_cache_dtypes())
        or kv_cache.shape[1] != 1
        or query.ndim != 3
        or query.shape[1] != 16
        or query.shape[2] != 192
        or query.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or current.dtype != torch.int64
        or not current.is_contiguous()
        or positions.dtype != torch.int64
        or not positions.is_contiguous()
        or active.dtype != torch.bool
        or not active.is_contiguous()
        or block_table.dtype != torch.int32
        or not block_table.is_contiguous()
        or kv_cache.stride(2) != 384
        or (wide_prepared_path and kv_cache.stride(0) % 64 != 0)
        or kv_cache.stride(0)
        < (1 if wide_prepared_path else 2) * kv_cache.shape[2] * 384
    ):
        return False
    block_size = kv_cache.shape[2]
    if block_size not in (16, 32) and (block_size < 64 or block_size % 64):
        return False
    last = (kv_cache.shape[0] - 1) * kv_cache.stride(0) + (block_size - 1) * 384
    return (last >> 6) <= 0xFFFFFFFF


def _install_native_decode(adapter_module):
    target = "vllm.models.step5.nvidia.ops.sparse_decode_attention"
    try:
        module = importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name and (target == exc.name or target.startswith(exc.name + ".")):
            return
        raise
    original = module.sparse_decode_attention
    replacement = functools.wraps(original, updated=())(
        modern.wrap_decode(original, backend, current_platform)
    )
    # Also update consumer aliases already imported; later imports get the new
    # wrapper anyway.
    aliases = [
        (name, attr)
        for name, loaded in list(sys.modules.items())
        if name.startswith("vllm.models.step5.nvidia") and loaded is not None
        for attr, value in list(vars(loaded).items())
        if value is original
    ]
    for name, attr in aliases:
        patch(
            name,
            attr,
            reason="Explicit native tries the new precompiled BF16 decode; unsupported inputs fall back before launch.",
            affected_versions=_AFFECTED,
            remove_when=_REMOVE_WHEN,
        )(replacement)

    orig_select_and_run = getattr(
        adapter_module.Step5FlashInferSparse, "select_and_run_decode_attention", None
    )
    if orig_select_and_run is not None:

        @functools.wraps(orig_select_and_run)
        def fused_select_and_run(
            self,
            query,
            kv_cache,
            scores,
            current,
            topk,
            block_table,
            positions,
            active,
            out,
            scale,
            *,
            topk_lengths=None,
            clear_inactive=True,
            k_scale=None,
            v_scale=None,
            query_len=1,
            gate=None,
        ):
            fp8_cache = getattr(kv_cache, "dtype", None) in modern._fp8_cache_dtypes()
            scales_ok = (
                (k_scale is not None and v_scale is not None)
                if fp8_cache
                else (k_scale is None and v_scale is None)
            )
            if scales_ok and _can_fused_select_and_prepare(
                query,
                kv_cache,
                scores,
                current,
                topk,
                block_table,
                positions,
                active,
                out,
                query_len,
            ):
                import torch

                from vllm_sail import _custom_ops

                kind = modern.decode_op_kind(query.device, kv_cache.shape[2])
                op = modern.compiled_op(kind)
                select_prep = _custom_ops.step5_dsa_decode_select_and_prepare_op()
                if kind == "decode_wide":
                    select_prep = getattr(select_prep, "wide", None)
                if op is not None and select_prep is not None:
                    packed = torch.empty(
                        (query.shape[0], topk + 1),
                        dtype=torch.int64,
                        device=scores.device,
                    )
                    scale_kw = (
                        {"k_scale": k_scale, "v_scale": v_scale} if fp8_cache else {}
                    )
                    reason = modern.decode_reason(
                        query,
                        kv_cache,
                        packed,
                        block_table,
                        positions,
                        active,
                        out,
                        scale,
                        query_len,
                        gate,
                        **scale_kw,
                    )
                    if reason is None:
                        select_prep(
                            scores,
                            current,
                            kv_cache,
                            block_table,
                            positions,
                            active,
                            packed,
                            query_len,
                        )
                        submit_kw = (
                            {
                                **scale_kw,
                                "fp8_mma": (
                                    envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA
                                ),
                            }
                            if fp8_cache
                            else scale_kw
                        )
                        op(
                            query,
                            kv_cache,
                            packed,
                            block_table,
                            positions,
                            active,
                            out,
                            scale,
                            query_len,
                            clear_inactive or gate is not None,
                            gate,
                            True,
                            True,
                            **submit_kw,
                        )
                        return
            return orig_select_and_run(
                self,
                query,
                kv_cache,
                scores,
                current,
                topk,
                block_table,
                positions,
                active,
                out,
                scale,
                topk_lengths=topk_lengths,
                clear_inactive=clear_inactive,
                k_scale=k_scale,
                v_scale=v_scale,
                query_len=query_len,
                gate=gate,
            )

        patch(
            _ADAPTER,
            "Step5FlashInferSparse.select_and_run_decode_attention",
            reason="Fuse decode top-k selection with prepare_decode_regions packing in one CTA before native stream_attention.",
            affected_versions=_AFFECTED,
            remove_when="Upstream fuses decode region selection and native decode region preparation.",
        )(fused_select_and_run)


def _install_native_update_verify():
    summary_mod_name = "vllm.models.step5.nvidia.ops.summary_update"
    try:
        summary_module = importlib.import_module(summary_mod_name)
    except ModuleNotFoundError:
        return
    original_update_verify = getattr(summary_module, "update_verify", None)
    if original_update_verify is None:
        return
    if _custom_ops.step5_dsa_update_verify_op() is None:
        return

    @functools.wraps(original_update_verify)
    def native_update_verify(
        key, z, slots, query_start_loc, seq_lens, ring_base, mean, ring, capacity
    ):
        if _SKIP_UPDATE_VERIFY.get():
            return
        if (
            current_platform.is_ppu()
            and key.is_cuda
            and key.dtype == torch.bfloat16
            and z.dtype == torch.bfloat16
            and ring.dtype == torch.bfloat16
            and mean.dtype == torch.uint8
            and key.dim() == 3
            and z.dim() == 3
            and key.size(2) == 256
            and z.size(2) == 256
            and key.stride(2) == 1
            and z.stride(2) == 1
            and (key.stride(0) & 7) == 0
            and (z.stride(0) & 7) == 0
            and (key.data_ptr() & 15) == 0
            and (z.data_ptr() & 15) == 0
            and (ring.data_ptr() & 15) == 0
            and mean.dim() == 3
            and mean.size(2) == 256
            and mean.stride(1) == 256
            and mean.stride(2) == 1
            and ring.dim() == 2
            and ring.size(1) == 512
            and ring.is_contiguous()
            and slots.dtype == torch.int64
            and slots.is_contiguous()
            and ring_base.dtype == torch.int64
            and ring_base.is_contiguous()
            and query_start_loc.dtype == torch.int32
            and query_start_loc.is_contiguous()
            and seq_lens.dtype == torch.int32
            and seq_lens.is_contiguous()
            and capacity > 0
        ):
            if seq_lens.numel() > 0:
                _custom_ops.step5_dsa_update_verify(
                    key,
                    z,
                    slots,
                    query_start_loc,
                    seq_lens,
                    ring_base,
                    mean,
                    ring,
                    int(capacity),
                )
            return
        return original_update_verify(
            key, z, slots, query_start_loc, seq_lens, ring_base, mean, ring, capacity
        )

    patch(
        summary_mod_name,
        "update_verify",
        reason="Replace serial Triton _update_verify with 8-warp parallel native HGGC CSA summary update on PPU.",
        affected_versions=_AFFECTED,
        remove_when="Upstream replaces serial _update_verify with a parallel native kernel.",
    )(native_update_verify)
    global _update_verify_patched
    _update_verify_patched = True

    original_update_prefill = getattr(summary_module, "update_prefill", None)
    if (
        original_update_prefill is not None
        and _custom_ops.step5_dsa_update_prefill_op() is not None
    ):

        @functools.wraps(original_update_prefill)
        def native_update_prefill(
            key, z, metadata, positions, ring_base, ring_slots, mean, ring, capacity
        ):
            if (
                current_platform.is_ppu()
                and key.is_cuda
                and z.is_cuda
                and metadata.is_cuda
                and positions.is_cuda
                and ring_base.is_cuda
                and ring_slots.is_cuda
                and mean.is_cuda
                and ring.is_cuda
                and key.dtype == torch.bfloat16
                and z.dtype == torch.bfloat16
                and ring.dtype == torch.bfloat16
                and mean.dtype == torch.uint8
                and key.dim() == 3
                and z.dim() == 3
                and key.size(2) == 256
                and z.size(2) == 256
                and key.stride(2) == 1
                and z.stride(2) == 1
                and (key.stride(0) & 7) == 0
                and (z.stride(0) & 7) == 0
                and (key.data_ptr() & 15) == 0
                and (z.data_ptr() & 15) == 0
                and (ring.data_ptr() & 15) == 0
                and mean.dim() == 3
                and mean.size(2) == 256
                and mean.stride(1) == 256
                and mean.stride(2) == 1
                and (mean.stride(0) & 7) == 0
                and (mean.data_ptr() & 7) == 0
                and ring.dim() == 2
                and ring.size(1) == 512
                and ring.is_contiguous()
                and metadata.dim() == 2
                and metadata.size(1) == 10
                and metadata.dtype == torch.int64
                and metadata.is_contiguous()
                and positions.dtype in (torch.int64, torch.int32)
                and ring_base.dtype == torch.int64
                and ring_base.is_contiguous()
                and ring_slots.dim() == 1
                and ring_slots.dtype == torch.int64
                and ring_slots.is_contiguous()
                and capacity > 0
            ):
                if metadata.size(0) > 0:
                    _custom_ops.step5_dsa_update_prefill(
                        key,
                        z,
                        metadata,
                        positions,
                        ring_base,
                        ring_slots,
                        mean,
                        ring,
                        int(capacity),
                    )
                return
            return original_update_prefill(
                key, z, metadata, positions, ring_base, ring_slots, mean, ring, capacity
            )

        patch(
            summary_mod_name,
            "update_prefill",
            reason="Replace Triton _update_prefill + _write_ring with warp-ballot native HGGC CSA prefill update on PPU.",
            affected_versions=_AFFECTED,
            remove_when="Upstream replaces Triton _update_prefill/_write_ring with a native kernel.",
        )(native_update_prefill)


def _try_fused_score_select_decode(
    self,
    query,
    kv_cache,
    metadata,
    output,
    proxy_query,
    proxy_key,
    proxy_weights,
    proxy_z,
    *,
    summary_updated=False,
    defer_inactive_clear=False,
    kv_scales=(None, None),
    query_len=1,
    gate=None,
):
    if (
        query_len != 4
        or getattr(self, "sparse_topk", 0) != 512
        or not envs.VLLM_SAIL_STEP5_DSA_SELECTOR_PPU
        or not envs.VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT
        or envs.VLLM_SAIL_STEP5_DSA_SCORE_DECODE != "v2"
        or backend() != "native"
        or not current_platform.is_ppu()
        or not current_platform.has_device_capability(89)
    ):
        return False
    n = proxy_key.shape[0]
    if n < 32 or (n % 4) != 0:
        return False
    requests = n // 4
    if requests > 39:
        return False
    dev = query.device
    mean = self.summary_cache.mean
    fp8_cache = kv_cache.dtype in modern._fp8_cache_dtypes()
    fp8_mma = bool(fp8_cache and envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA)
    extended_prepared = _op_supports_extended_prepared()
    if (not extended_prepared or (fp8_cache and not fp8_mma)) and n > 128:
        return False
    block = kv_cache.shape[2] if kv_cache.ndim == 4 else 0
    if (
        not query.is_cuda
        or not kv_cache.is_cuda
        or not proxy_query.is_cuda
        or not proxy_weights.is_cuda
        or not mean.is_cuda
        or kv_cache.device != dev
        or proxy_query.device != dev
        or proxy_weights.device != dev
        or mean.device != dev
        or query.ndim != 3
        or query.shape[1] != 16
        or kv_cache.ndim != 4
        or kv_cache.shape[0] <= 0
        or kv_cache.shape[1] != 1
        or block < 64
        or (block % 64) != 0
        or kv_cache.stride(2) != 384
        or (kv_cache.stride(0) % 64) != 0
        or kv_cache.dtype not in (torch.bfloat16, *modern._fp8_cache_dtypes())
        or proxy_query.dtype != torch.float8_e4m3fn
        or proxy_weights.dtype != torch.float32
        or mean.dtype != torch.uint8
        or proxy_query.ndim != 4
        or proxy_query.shape != (n, 1, 8, 256)
        or proxy_query.stride(2) != 256
        or proxy_query.stride(3) != 1
        or (proxy_query.data_ptr() % 16) != 0
        or (proxy_query.stride(0) % 16) != 0
        or proxy_weights.ndim != 3
        or proxy_weights.shape != (n, 1, 8)
        or proxy_weights.stride(2) != 1
        or (mean.data_ptr() % 16) != 0
        or (mean.stride(0) % 16) != 0
        or mean.ndim != 3
        or mean.shape[1] < 8
        or (mean.shape[1] % 8) != 0
        or mean.shape[2] != 256
        or mean.stride(1) != 256
        or mean.stride(2) != 1
        or mean.shape[1] * 8 != block
    ):
        return False
    regions_per_page = block // 8
    min_page_stride = (
        (16 if (fp8_cache and not fp8_mma) else 8) * regions_per_page * 384
    )
    if kv_cache.stride(0) < min_page_stride:
        return False
    last_off = (kv_cache.shape[0] - 1) * kv_cache.stride(0) + (
        (regions_per_page - 1) * 8 * 384
    )
    if (last_off >> 6) > 0xFFFFFFFF:
        return False
    table = metadata.block_table[:requests]
    num_regions = min(self.max_num_regions, table.shape[1] * block // 8)
    # PPU220 roofline A/B (qlen=4, block_size=64/192):
    # - num_regions <= 512 (<=4K): fused 24-warp fast path skips scoring & scores
    #   HBM buffer, winning 1.75x-2.24x (15.8-22.0us -> 9.0-9.8us).
    # - num_regions > 512 (8K-64K): separate score_native (624 CTAs, 32w/SM) +
    #   select_and_prepare (62.2us @ 64K BS=32) outperforms single-CTA SMEM-bound
    #   fusion (103.5us), so fall through to the separate path.
    if num_regions <= 0 or num_regions > 512:
        return False
    k_scale, v_scale = kv_scales
    if fp8_cache and (k_scale is None or v_scale is None):
        return False
    if not fp8_cache and (k_scale is not None or v_scale is not None):
        return False
    score_select_op = _custom_ops.step5_dsa_decode_score_select_prepare_op()
    if score_select_op is None:
        return False
    kind = modern.decode_op_kind(query.device, block)
    if kind == "decode_wide":
        score_select_op = getattr(score_select_op, "wide", None)
        if score_select_op is None:
            return False
    op = modern.compiled_op(kind)
    if op is None:
        return False

    slots = metadata.slot_mapping[:n]
    seq_lens = metadata.seq_lens[:requests]
    if (
        not table.is_cuda
        or not slots.is_cuda
        or not seq_lens.is_cuda
        or table.device != dev
        or slots.device != dev
        or seq_lens.device != dev
        or table.dtype != torch.int32
        or not table.is_contiguous()
        or slots.dtype != torch.int64
        or seq_lens.dtype != torch.int32
    ):
        return False
    active = torch.empty((n,), dtype=torch.bool, device=dev)
    positions = torch.empty((n,), dtype=torch.int64, device=dev)
    current = torch.empty((n,), dtype=torch.int64, device=dev)
    lengths = torch.empty((n,), dtype=torch.int32, device=dev)
    topk_lengths = torch.empty((n,), dtype=torch.int32, device=dev)
    packed = torch.empty((n, 513), dtype=torch.int64, device=dev)

    scale_kw = {"k_scale": k_scale, "v_scale": v_scale} if fp8_cache else {}
    reason = modern.decode_reason(
        query,
        kv_cache,
        packed,
        table,
        positions,
        active,
        output,
        self.scale,
        query_len,
        gate,
        **scale_kw,
    )
    if reason is not None:
        return False

    if self.num_speculative_tokens:
        if not summary_updated:
            self.summary_cache.update_verify(
                proxy_key,
                proxy_z,
                slots,
                metadata.query_start_loc[: requests + 1],
                seq_lens,
                self.csa_ring,
            )
    elif not summary_updated:
        self.summary_cache.update_decode(
            proxy_key, proxy_z, slots, seq_lens - 1, self.csa_ring
        )

    score_select_op(
        proxy_query.view(torch.uint8),
        proxy_weights,
        mean,
        table,
        slots,
        seq_lens,
        kv_cache,
        active,
        positions,
        current,
        lengths,
        topk_lengths,
        packed,
        proxy_query.stride(0),
        proxy_weights.stride(0),
        table.shape[1],
        table.stride(0),
        slots.stride(0),
        seq_lens.stride(0),
        mean.shape[0],
        mean.stride(0),
        num_regions,
        query_len,
    )
    submit_kw = (
        {
            **scale_kw,
            "fp8_mma": envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA,
        }
        if fp8_cache
        else scale_kw
    )
    op(
        query,
        kv_cache,
        packed,
        table,
        positions,
        active,
        output,
        self.scale,
        query_len,
        (not defer_inactive_clear) or gate is not None,
        gate,
        True,
        True,
        **submit_kw,
    )
    return True


def _wrap_decode_summary_updated(fn):
    @functools.wraps(fn, updated=())
    def wrapped(self, *args, **kwargs):
        if len(args) == 8 and _try_fused_score_select_decode(self, *args, **kwargs):
            return args[3]
        if getattr(self, "num_speculative_tokens", 0) and kwargs.get("summary_updated"):
            kwargs = dict(kwargs)
            kwargs["summary_updated"] = False
            token = _SKIP_UPDATE_VERIFY.set(True)
            try:
                return fn(self, *args, **kwargs)
            finally:
                _SKIP_UPDATE_VERIFY.reset(token)
        return fn(self, *args, **kwargs)

    return wrapped


def install():
    global _installed
    if _installed:
        return
    try:
        adapter_module = importlib.import_module(_ADAPTER)
        attention_module = importlib.import_module(_ATTENTION)
    except ModuleNotFoundError as exc:
        if exc.name and any(
            m == exc.name or m.startswith(exc.name + ".")
            for m in (_ADAPTER, _ATTENTION)
        ):
            return
        raise
    original_prepare = adapter_module.Step5FlashInferSparse.prepare_prefill_attention
    original_plan = attention_module.Step5DSAAttentionImpl.plan_prefill_step
    original_forward = attention_module.Step5DSAAttentionImpl._forward_prefill
    original_decode = attention_module.Step5DSAAttentionImpl._forward_decode
    traced_prefill = {
        name: _profile_forward(
            score_pipeline.wrap_packed_forward(original_forward, current_platform),
            "prefill",
            name,
        )
        for name in ("flashinfer", "native")
    }

    @functools.wraps(original_prepare)
    def prepare(
        self,
        query_shape,
        dtype,
        device,
        block_size,
        positions,
        region_count,
        scale,
        *,
        contiguous_query=True,
    ):
        # Accept only the planner's one-shot decision; a fallback replan must not pick
        # native again.
        if _NATIVE_PLAN.get() and not _REFERENCE.get():
            reason = modern.candidate_reason(
                query_shape, dtype, device, block_size, region_count, scale
            )
            if reason is None:
                if envs.VLLM_SAIL_STEP5_DSA_PREFILL_FP8:
                    return modern.NativeFP8Prefill(
                        query_shape,
                        device,
                        positions,
                        region_count,
                        scale,
                        batch_attention=True,
                    )
                return modern.NativePrefill(
                    query_shape,
                    device,
                    positions,
                    region_count,
                    scale,
                    envs.VLLM_SAIL_STEP5_DSA_PREFILL_QUERY_TILE,
                    batch_attention=envs.VLLM_SAIL_STEP5_DSA_PREFILL_BATCH_ATTENTION,
                )
            modern.reject(reason)
        return original_prepare(
            self,
            query_shape,
            dtype,
            device,
            block_size,
            positions,
            region_count,
            scale,
            contiguous_query=contiguous_query,
        )

    @functools.wraps(original_plan)
    def plan(self, attn_metadata, n, lengths, layout, positions=None):
        selected_backend = backend()
        if not enabled():
            reference_call = _REFERENCE.get()
            token = _REFERENCE.set(True)
            try:
                runtime = original_plan(
                    self, attn_metadata, n, lengths, layout, positions
                )
            finally:
                _REFERENCE.reset(token)
            if not reference_call:
                _record_route(
                    attn_metadata,
                    selected_backend,
                    runtime[5] if runtime is not None else None,
                    "plan",
                    "backend_flashinfer"
                    if selected_backend == "flashinfer"
                    else "non_ppu",
                    layout=layout,
                    positions=positions,
                )
            return runtime
        slots = min((int(lengths.max()) + 7) // 8, self.sparse_topk) + 1
        plan_reject = modern.plan_reason(
            attn_metadata, n, lengths, layout, positions, slots, self.scale
        )
        use_native = plan_reject is None
        if plan_reject is not None:
            modern.reject(plan_reject)
        # Wide native FP8 prefill can use the host upper bound for allocation
        # and the exact device positions for masking. The reference cannot
        # plan this geometry from upper bounds, so defer its sync to rejection.
        wide_upper_bound = (
            use_native and positions is not None and layout.block_size > 128
        )
        # If an inexact MRv2 upper bound exceeds the staging budget, the original
        # planner has no sync-free fallback plan. Keep the original behavior then
        # and do not build a native runtime that may not fall back before launch.
        staging_bytes = (
            int(((lengths + layout.block_size - 1) // layout.block_size).sum())
            * layout.block_size
            * layout.head_size
            * 4
        )
        if (
            positions is not None
            and not wide_upper_bound
            and (
                layout.block_size not in (16, 32, 64, 128)
                or (
                    (layout.quantized or layout.groups > 1)
                    and staging_bytes > attention_module._PREFILL_STAGING_BYTES
                )
            )
        ):
            if use_native:
                modern.reject("inexact_reference_budget")
                plan_reject = "inexact_reference_budget"
            use_native = False
        mode = _NATIVE_PLAN.set(use_native)
        reference_mode = _REFERENCE.set(not use_native)
        try:
            runtime = original_plan(
                self,
                attn_metadata,
                n,
                lengths,
                layout._replace(quantized=False, groups=1) if use_native else layout,
                positions,
            )
        finally:
            _REFERENCE.reset(reference_mode)
            _NATIVE_PLAN.reset(mode)
        if runtime is not None and isinstance(runtime[5], modern.NativePrefill):
            paged = runtime[5]
            paged.fixup_positions(runtime[1])
            paged.owners = runtime[0].reshape(-1).contiguous()
            paged.chunk_rows = tuple(meta.current.numel() for meta in runtime[4])
            # Do not capture metadata, avoiding a reference cycle between the runtime
            # and the scheduler metadata.
            saved_lengths = lengths.copy()
            exact_lengths = None

            def reference(impl, metadata):
                nonlocal exact_lengths
                token = _REFERENCE.set(True)
                try:
                    if wide_upper_bound:
                        if exact_lengths is None:
                            exact_lengths = (
                                metadata.seq_lens[: metadata.num_actual_reqs]
                                .cpu()
                                .numpy()
                            )
                        return original_plan(impl, metadata, n, exact_lengths, layout)
                    return original_plan(
                        impl, metadata, n, saved_lengths, layout, positions
                    )
                finally:
                    _REFERENCE.reset(token)

            paged.reference = reference
        paged = runtime[5] if runtime is not None else None
        if use_native and not isinstance(paged, modern.NativePrefill):
            plan_reject = "planner_runtime_mismatch"
        _record_route(
            attn_metadata,
            selected_backend,
            paged,
            "plan",
            plan_reject,
            layout=layout,
            positions=positions,
        )
        return runtime

    @functools.wraps(original_forward)
    def forward(
        self,
        query,
        kv_cache,
        attn_metadata,
        output,
        dsa_proxy_query,
        dsa_proxy_key,
        dsa_proxy_weights,
        dsa_proxy_z,
        *,
        summary_updated=False,
        kv_scales=(None, None),
    ):
        runtime = attn_metadata.step5_runtime
        paged = runtime[5] if runtime is not None else None
        args = (
            self,
            query,
            kv_cache,
            attn_metadata,
            output,
            dsa_proxy_query,
            dsa_proxy_key,
            dsa_proxy_weights,
            dsa_proxy_z,
        )
        kwargs = dict(summary_updated=summary_updated, kv_scales=kv_scales)
        if not isinstance(paged, modern.NativePrefill):
            route = getattr(attn_metadata, _ROUTE_ATTRIBUTE, None)
            requested = backend()
            if requested == "native":
                if route is None:
                    _record_route(
                        attn_metadata, requested, paged, "forward", "untracked_runtime"
                    )
                elif route["requested"] != requested:
                    _record_route(
                        attn_metadata,
                        requested,
                        paged,
                        "forward",
                        "backend_changed_after_plan",
                    )
                elif route["effective"] != "flashinfer" or route[
                    "runtime_type"
                ] != _runtime_type(paged):
                    _record_route(
                        attn_metadata, requested, paged, "forward", "runtime_replaced"
                    )
            return traced_prefill["flashinfer"](*args, **kwargs)
        count = attn_metadata.num_actual_reqs
        starts = attn_metadata.query_start_loc_cpu[: count + 1].tolist()
        gate_box = modern._PREFILL_GATE.get()
        bind_kw = (
            {"gate": gate_box[0]}
            if gate_box is not None and isinstance(paged, modern.NativePrefill)
            else {}
        )
        try:
            reason = paged.bind(
                query,
                kv_cache,
                attn_metadata.block_table[:count],
                starts,
                output,
                *kv_scales,
                **bind_kw,
            )
        except BaseException:
            paged.release()
            raise
        if reason is not None:
            paged.release()
            modern.reject(reason)
            reference = paged.reference(self, attn_metadata)
            if reference is None:
                raise RuntimeError(
                    "Step5 plugin prefill has no usable fallback plan for the original path"
                )
            attn_metadata.step5_runtime = reference
            _record_route(
                attn_metadata, "native", reference[5], "bind", reason, cache=kv_cache
            )
            try:
                return traced_prefill["flashinfer"](*args, **kwargs)
            finally:
                attn_metadata.step5_runtime = runtime
        _record_route(attn_metadata, "native", paged, "forward", cache=kv_cache)
        try:
            # Real kernel execution errors must propagate; never fall back after
            # output was partially written.
            result = traced_prefill["native"](*args, **kwargs)
            if gate_box is not None and getattr(paged, "_gate_applied", False):
                gate_box[1] = True
            return result
        finally:
            paged.release()

    for module, name, replacement in (
        (_ADAPTER, "Step5FlashInferSparse.prepare_prefill_attention", prepare),
        (
            _ATTENTION,
            "Step5DSAAttentionImpl.plan_prefill_step",
            score_pipeline.wrap_packed_plan(plan, current_platform),
        ),
        (_ATTENTION, "Step5DSAAttentionImpl._forward_prefill", forward),
    ):
        forward_entry = name.endswith("._forward_prefill")
        packed_entry = module == _ATTENTION
        patch(
            module,
            name,
            reason=_REASON
            + (" " + _PROFILE_REASON if forward_entry else "")
            + (" " + score_pipeline.PACKED_REASON if packed_entry else ""),
            affected_versions=_AFFECTED,
            remove_when=_REMOVE_WHEN
            + (" " + _PROFILE_REMOVE if forward_entry else "")
            + (" " + score_pipeline.PACKED_REMOVE_WHEN if packed_entry else ""),
        )(replacement)
    _install_native_decode(adapter_module)
    _install_native_update_verify()
    patch(
        _ATTENTION,
        "Step5DSAAttentionImpl._forward_decode",
        reason=_PROFILE_REASON
        + " Also skip duplicate CSA update_verify when fused in decode preparation.",
        affected_versions=_AFFECTED,
        remove_when=_PROFILE_REMOVE,
    )(_profile_forward(_wrap_decode_summary_updated(original_decode), "decode"))
    _installed = True


install()
