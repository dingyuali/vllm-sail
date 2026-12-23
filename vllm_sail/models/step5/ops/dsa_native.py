# SPDX-License-Identifier: Apache-2.0
"""20261110 BF16 paged DSA: prebuilt ops only, no device reads and no JIT."""

from __future__ import annotations

import contextvars
import functools
import logging
import math
import sys
from collections import Counter

import torch

from vllm_sail.step5_sparse_cases import profiled

_REJECTS = Counter()
_SUBMISSIONS = Counter()
_ROUTE_LOGGED = set()
logger = logging.getLogger(__name__)
_INT_MAX = 2147483647
_PREFILL_GATE = contextvars.ContextVar("step5_prefill_gate", default=None)


def wrap_prefill_gate(original, attention_module, platform):
    """Pass prefill ``dsa_gate`` into NativePrefill / NativeFP8Prefill for fused gating."""

    @functools.wraps(original, updated=())
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
        dsa_proxy_query=None,
        dsa_proxy_key=None,
        dsa_proxy_weights=None,
        dsa_proxy_z=None,
        dsa_summary_updated=False,
        defer_inactive_clear=False,
        dsa_gate=None,
    ):
        from vllm_sail import envs

        if (
            dsa_gate is not None
            and attn_metadata is not None
            and output_scale is None
            and output_block_scale is None
            and kv_cache.ndim >= 2
            and kv_cache.shape[1] == 1
            and platform.is_ppu()
            and (
                envs.VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND == "native"
                or (
                    not envs.is_set("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND")
                    and envs.VLLM_SAIL_STEP5_DSA_PREFILL_PPU
                )
            )
        ):
            n = attn_metadata.num_actual_tokens
            query_len = attn_metadata.max_query_len
            is_decode = n == attn_metadata.num_actual_reqs * query_len and (
                query_len <= self.num_speculative_tokens + 1
            )
            if (
                n
                and not is_decode
                and not (dsa_summary_updated or defer_inactive_clear)
            ):
                gate_box = [dsa_gate[:n], False]
                token = _PREFILL_GATE.set(gate_box)
                try:
                    result = original(
                        self,
                        layer,
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata,
                        output=output,
                        output_scale=output_scale,
                        output_block_scale=output_block_scale,
                        dsa_proxy_query=dsa_proxy_query,
                        dsa_proxy_key=dsa_proxy_key,
                        dsa_proxy_weights=dsa_proxy_weights,
                        dsa_proxy_z=dsa_proxy_z,
                        dsa_summary_updated=dsa_summary_updated,
                        defer_inactive_clear=defer_inactive_clear,
                        dsa_gate=None,
                    )
                finally:
                    _PREFILL_GATE.reset(token)
                if not gate_box[1]:
                    gated = attention_module.headwise_sigmoid_gate(
                        result[:n].flatten(1), dsa_gate[:n]
                    )
                    if gated.data_ptr() != result[:n].data_ptr():
                        result[:n].copy_(gated.view_as(result[:n]))
                return result
        return original(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output=output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
            dsa_proxy_query=dsa_proxy_query,
            dsa_proxy_key=dsa_proxy_key,
            dsa_proxy_weights=dsa_proxy_weights,
            dsa_proxy_z=dsa_proxy_z,
            dsa_summary_updated=dsa_summary_updated,
            defer_inactive_clear=defer_inactive_clear,
            dsa_gate=dsa_gate,
        )

    return forward


def compiled_op(kind):
    if kind in ("prefill_sm80", "decode_sm80"):
        # Zhenwu 810E runs the SM80 launchers linked into _C, not a torch op.
        from .dsa_sm80 import compiled_op as sm80_op

        return sm80_op(kind)
    # torch.ops._ppu_C is reached only through _custom_ops (its extension import
    # registers the namespace).
    from vllm_sail import _custom_ops

    if kind == "prefill_fp8":
        return _custom_ops.step5_dsa_fp8_prefill_op()
    if kind == "decode_wide":
        return getattr(_custom_ops.step5_dsa_native_op("decode"), "wide", None)
    return _custom_ops.step5_dsa_native_op(kind)


def _submit_attention(op, kind, *args, **kwargs):
    from vllm_sail import envs

    if not envs.VLLM_SAIL_NVTX_PROFILE:
        return op(*args, **kwargs)
    from vllm_sail.profiling.step5_sparse import trace_call

    decode = kind.startswith("decode")
    names = (
        (
            "query",
            "kv_cache",
            "indices",
            "block_table",
            "positions",
            "active",
            "output",
            "scale",
            "query_len",
            "clear_inactive",
            "gate",
        )
        if decode
        else (
            "query",
            "kv_cache",
            "indices",
            "block_table",
            "owners",
            "positions",
            "tiles",
            "output",
            "max_seq_len",
            "scale",
            "query_tile",
        )
    )
    values = dict(zip(names, args, strict=False))
    if kwargs:
        values.update(kwargs)
    impl = "step5_dsa_native_" + kind
    sm80 = kind.endswith("_sm80")
    branch = "native_sm80" if sm80 else "native_20261110"
    phase = "prefill" if kind.startswith("prefill") else "decode"
    return trace_call(
        "attention",
        impl,
        branch,
        values,
        lambda: trace_call(
            "attention",
            impl,
            branch,
            values,
            lambda: op(*args, **kwargs),
            scope="kernel",
            pd_type=phase,
        ),
        pd_type=phase,
    )


def reject(reason):
    _REJECTS[reason] += 1


def stats():
    return {
        "implementation": "native_20261110",
        "rejects": dict(_REJECTS),
        "submissions": dict(_SUBMISSIONS),
        "counter_scope": "host submissions only, not device hits",
    }


def cache_context(cache):
    """Read host geometry only; offsets are in BF16 elements, not bytes."""
    context = {
        "cache_shape": tuple(cache.shape),
        "cache_stride": tuple(cache.stride(i) for i in range(cache.ndim)),
        "cache_dtype": str(cache.dtype),
    }
    if cache.ndim == 4:
        last = (
            (cache.shape[0] - 1) * cache.stride(0)
            + (cache.shape[1] - 1) * cache.stride(1)
            + (cache.shape[2] - 8) * cache.stride(2)
        )
        context.update(
            max_region_offset_elements=last,
            r10_offset_limit_elements=2**34,
            physical_regions=cache.shape[0] * cache.shape[2] // 8,
            physical_region_limit=2**28,
            address_encoding="physical_region_28b_int64_stride",
        )
    return context


def record_submission(kind):
    """Count only after the op returns.

    Async device completion and actual kernel hits still need a trace to confirm.
    """
    _SUBMISSIONS[kind] += 1


def record_route(kind, branch, reason, stage, context=None):
    """Log each decision once; no device reads, and config is never a device hit."""
    key = (kind, branch, reason, stage)
    if key in _ROUTE_LOGGED:
        return
    _ROUTE_LOGGED.add(key)
    package = sys.modules.get("vllm_sail")
    extension = sys.modules.get("vllm_sail._C")
    route = dict(context or {})
    route.update(
        kind=kind,
        requested="native",
        branch=branch,
        reason=reason,
        stage=stage,
        implementation="native_20261110",
        source=__file__,
        version=getattr(package, "__version__", None),
        extension=getattr(extension, "__file__", None),
        counter_scope="host routing only, not device hits",
    )
    emit = (
        logger.info if branch in ("native_20261110", "native_sm80") else logger.warning
    )
    emit("Step5 DSA native route (not a device hit): %s", route)


def prefill_op_kind(device):
    return (
        "prefill_sm80"
        if tuple(torch.cuda.get_device_capability(device)) == (8, 0)
        else "prefill"
    )


def decode_op_kind(device, block=0):
    if tuple(torch.cuda.get_device_capability(device)) == (8, 0):
        return "decode_sm80"
    return "decode_wide" if block > 128 else "decode"


def prefill_dispatch_kind(device, fp8):
    """Op kind dispatched by prefill: FP8 when enabled, else BF16/SM80."""
    return "prefill_fp8" if fp8 else prefill_op_kind(device)


def device_reason(device, *, prefill=False):
    """Admit both phases on cap (8, 0) and (8, 9); ``prefill`` only names the caller."""
    if torch.device(device).type != "cuda":
        return "device"
    try:
        capability = tuple(torch.cuda.get_device_capability(device))
        if capability in ((8, 0), (8, 9)):
            return None
        return "unsupported_capability"
    except (RuntimeError, AssertionError):
        return "device_properties"


def valid_scale(scale):
    return (
        math.isfinite(float(scale)) and 2**-150 < float(scale) <= 3.4028234663852886e38
    )


def request_spans(starts, begin, end):
    for request, (left, right) in enumerate(zip(starts, starts[1:], strict=False)):
        left, right = max(begin, left), min(end, right)
        if left < right:
            yield request, left, right


def candidate_reason(shape, dtype, device, block, width, scale):
    if (
        len(shape) != 3
        or shape[0] < 0
        or shape[1] not in (8, 16)
        or shape[2] != 192
        or shape[0] * shape[1] * 32 > _INT_MAX
        or (block not in (16, 32) and (block < 64 or block % 64 != 0))
        or not 1 <= width <= 513
    ):
        return "geometry"
    if dtype != torch.bfloat16:
        return "bf16"
    if not valid_scale(scale):
        return "scale"
    reason = device_reason(device, prefill=True)
    if reason is not None:
        return reason
    kind = prefill_op_kind(device)
    if kind == "prefill_sm80":
        from vllm_sail import envs

        if envs.VLLM_SAIL_STEP5_DSA_PREFILL_FP8:
            return "sm80_fp8_prefill"
    elif kind == "prefill":
        from vllm_sail import envs

        if envs.VLLM_SAIL_STEP5_DSA_PREFILL_FP8:
            kind = prefill_dispatch_kind(device, True)
    # The FP8 staging kernel addresses physical pages with their actual size.
    if block not in (16, 32, 64, 128) and kind != "prefill_fp8":
        return "geometry"
    return "missing_op" if compiled_op(kind) is None else None


def _op_supports_fp8_scales(op) -> bool:
    if op is None:
        return False
    schema = getattr(op, "_schema", None)
    if schema is None:
        default_overload = getattr(op, "default", None)
        schema = getattr(default_overload, "_schema", None)
    if schema is None:
        return False
    names = {arg.name for arg in schema.arguments}
    return "k_scale" in names and "v_scale" in names


def plan_reason(metadata, n, lengths, layout, positions, slots, scale):
    starts = metadata.query_start_loc_cpu[: metadata.num_actual_reqs + 1].tolist()
    if (
        not starts
        or starts[0] != 0
        or starts[-1] != n
        or len(starts) != len(lengths) + 1
        or any(b < a for a, b in zip(starts, starts[1:], strict=False))
    ):
        return "request_starts"
    if layout.groups < 1:
        return "layout"
    if layout.quantized:
        from vllm_sail import envs

        if not envs.VLLM_SAIL_STEP5_DSA_PREFILL_FP8:
            dev = metadata.slot_mapping.device
            dev_reason = device_reason(dev, prefill=True)
            if dev_reason is not None:
                return dev_reason
            if prefill_op_kind(dev) != "prefill" or not _op_supports_fp8_scales(
                compiled_op("prefill")
            ):
                return "layout"
    if any(
        not b - a <= int(seq) <= _INT_MAX - 8
        for a, b, seq in zip(starts, starts[1:], lengths, strict=False)
    ):
        return "context_capacity"
    return candidate_reason(
        (n, layout.heads_per_group, layout.head_size),
        layout.dtype,
        metadata.slot_mapping.device,
        layout.block_size,
        slots,
        scale,
    )


def _tensor_reason(t, q, dtype, rank, name):
    """Check the named input contract first so shape/stride never index a bad rank."""
    if not t.is_cuda or t.device != q.device:
        return name + "_device"
    if t.ndim != rank:
        return name + "_rank"
    if isinstance(dtype, tuple):
        if t.dtype not in dtype:
            return name + "_dtype"
    elif t.dtype != dtype:
        return name + "_dtype"
    if t.layout != torch.strided:
        return name + "_layout"
    return None


def _tensor_capacity_reason(t, name):
    """int64 address checks added by the port; not in the reference dtype/rank table."""
    span = 1
    for axis, size in enumerate(t.shape):
        stride = t.stride(axis)
        if (
            size > _INT_MAX
            or stride < 0
            or stride > (2**63 - 1) // 2
            or (size > 1 and stride <= 0)
        ):
            return name + "_stride_capacity"
        span += max(0, size - 1) * stride
    return name + "_address_capacity" if span > (2**63 - 1) // 8 else None


def _fp8_cache_dtypes():
    return tuple(
        dt
        for name in ("uint8", "float8_e4m3fn")
        if (dt := getattr(torch, name, None)) is not None
    )


def reference_reason(
    q,
    cache,
    regions,
    table,
    out,
    *,
    width=None,
    prefill=False,
    allow_fp8_cache=False,
    allow_wide_blocks=False,
):
    """Mirror _supports_inputs/supports_paged_attention of 20261110/ppu_sparse.py.

    positions is not in the reference public input table; regions=None is only for
    the bind precheck before the selector. Strided CUDA tensors are a precondition
    of the current prebuilt ops; the FP8 Triton fallback is not native support.
    """
    cache_dtype = (
        (torch.bfloat16, *_fp8_cache_dtypes()) if allow_fp8_cache else torch.bfloat16
    )
    tensors = [
        ("query", q, torch.bfloat16, 3),
        ("output", out, torch.bfloat16, 3),
        ("cache", cache, cache_dtype, 4),
        ("table", table, torch.int32, 2),
    ]
    if regions is not None:
        tensors.append(("regions", regions, torch.int64, 2))
    for name, t, dtype, rank in tensors:
        reason = _tensor_reason(t, q, dtype, rank, name)
        if reason:
            return reason
    rows, heads, dim = q.shape
    if dim != 192 or heads not in (8, 16) or out.shape != q.shape:
        return "head_output_shape"
    block = cache.shape[2]
    if (
        cache.shape[0] < 1
        or cache.shape[1] < 1
        or cache.shape[3] != 384
        or (
            block not in (16, 32, 64, 128)
            and not (allow_wide_blocks and block >= 64 and block % 64 == 0)
        )
    ):
        return "cache_shape"
    if regions is not None:
        width = regions.shape[1]
        if regions.shape[0] != rows or regions.stride(1) != 1:
            return "regions"
    if width is None or not 1 <= width <= 513:
        return "region_width"
    if table.stride(1) != 1:
        return "table_capacity"
    if (
        cache.data_ptr() % 128
        or cache.stride(3) != 1
        or any(cache.stride(i) % 64 for i in range(3))
    ):
        return "cache_alignment"
    if cache.shape[0] * cache.shape[2] // 8 >= 2**28:
        return "offset_capacity"
    for t in (q, out):
        if t.stride(2) != 1 or t.stride(0) % 2 or t.stride(1) % 2 or t.data_ptr() % 4:
            return "query_output_alignment"
    return device_reason(q.device, prefill=prefill)


def common_reason(
    q,
    cache,
    regions,
    table,
    pos,
    out,
    scale,
    *,
    width=None,
    prefill=False,
    allow_fp8_cache=False,
    allow_wide_blocks=False,
):
    """Rejection model: reference admission contract + normalized positions +
    current kernel safety checks.
    """
    reason = reference_reason(
        q,
        cache,
        regions,
        table,
        out,
        width=width,
        prefill=prefill,
        allow_fp8_cache=allow_fp8_cache,
        allow_wide_blocks=allow_wide_blocks,
    )
    if reason:
        return reason
    # The reference prefill converts to int64/contiguous before launch; this
    # adapter's fixup_positions already did. Decode, like the reference
    # try_decode_attention, requires int64/contiguous directly.
    reason = _tensor_reason(pos, q, torch.int64, 1, "positions")
    if reason:
        return reason
    tensors = [
        ("query", q),
        ("output", out),
        ("cache", cache),
        ("table", table),
        ("positions", pos),
    ]
    if regions is not None:
        tensors.append(("regions", regions))
    for name, t in tensors:
        reason = _tensor_capacity_reason(t, name)
        if reason:
            return reason
    rows, heads, _ = q.shape
    if pos.numel() != rows or not pos.is_contiguous():
        return "positions"
    if (
        table.shape[0] < 1
        or table.shape[1] < 1
        or table.stride(0) < table.shape[1]
        or table.shape[1] * cache.shape[2] > _INT_MAX - 8
    ):
        return "table_capacity"
    # A single group's stride is not used for addressing; for LBNHC/BLNHC that
    # stride may be just 384.
    if (
        cache.stride(2) < 384
        or (cache.shape[1] > 1 and cache.stride(1) < cache.shape[2] * cache.stride(2))
        or cache.stride(0)
        < (cache.shape[1] - 1) * cache.stride(1) + cache.shape[2] * cache.stride(2)
    ):
        return "cache_overlap"
    # Tags store the physical region and addresses are rebuilt from the int64
    # stride; the capacity check does not restore the old 2**34 offset limit.
    if out.numel() and (
        out.stride(1) < 192 or out.stride(0) < (heads - 1) * out.stride(1) + 192
    ):
        return "output_overlap"
    inputs = (q, cache, table, pos) + ((regions,) if regions is not None else ())
    if any(torch._C._overlaps(out, t) for t in inputs):
        return "output_alias"
    if rows * heads * 32 > _INT_MAX or not valid_scale(scale):
        return "launch_scale"
    return None


def prefill_reason(
    q,
    cache,
    regions,
    table,
    owners,
    pos,
    tiles,
    out,
    logical_regions,
    scale,
    query_tile=0,
    *,
    width=None,
    allow_fp8_cache=False,
    allow_wide_blocks=False,
    k_scale=None,
    v_scale=None,
    require_fp8_scales=False,
    gate=None,
):
    reason = common_reason(
        q,
        cache,
        regions,
        table,
        pos,
        out,
        scale,
        width=width,
        prefill=True,
        allow_fp8_cache=allow_fp8_cache,
        allow_wide_blocks=allow_wide_blocks,
    )
    if reason:
        return reason
    if gate is not None:
        reason = _tensor_reason(
            gate, q, torch.bfloat16, 2, "gate"
        ) or _tensor_capacity_reason(gate, "gate")
        if reason:
            return reason
        if gate.shape != (q.shape[0], q.shape[1]):
            return "gate_shape"
        if torch._C._overlaps(out, gate):
            return "output_alias"
    if require_fp8_scales and getattr(cache, "dtype", None) in _fp8_cache_dtypes():
        if not (
            _valid_fp8_decode_scale(k_scale, q.device)
            and _valid_fp8_decode_scale(v_scale, q.device)
        ):
            return "fp8_kv_scale"
        if torch._C._overlaps(out, k_scale) or torch._C._overlaps(out, v_scale):
            return "output_alias"
    if (
        cache.shape[1] != 1
        or q.stride(1) != 192
        or q.stride(0) % 64
        or q.data_ptr() % 128
    ):
        return "prefill_layout"
    for name, t, dtype, rank in (
        ("owners", owners, torch.int64, 1),
        ("tiles", tiles, torch.int32, 2),
    ):
        reason = _tensor_reason(t, q, dtype, rank, name) or _tensor_capacity_reason(
            t, name
        )
        if reason:
            return reason
        if torch._C._overlaps(out, t):
            return "output_alias"
    if (
        owners.numel() != q.shape[0]
        or not owners.is_contiguous()
        or tiles.shape[0] != 2
        or not tiles.is_contiguous()
        or not 0 <= tiles.shape[1] <= q.shape[0]
        or (q.shape[0] and tiles.shape[1] == 0)
    ):
        return "owners_tiles"
    if (
        not 1 <= logical_regions <= _INT_MAX // 8
        or type(query_tile) is not int
        or query_tile not in (0, 1, 2, 4, 8)
    ):
        return "prefill_capacity"
    return None


def _valid_fp8_decode_scale(scale, device):
    return (
        isinstance(scale, torch.Tensor)
        and scale.is_cuda
        and scale.device == device
        and scale.layout == torch.strided
        and scale.dtype == torch.float32
        and scale.numel() == 1
    )


def decode_reason(
    q,
    cache,
    regions,
    table,
    pos,
    active,
    out,
    scale,
    query_len=1,
    gate=None,
    k_scale=None,
    v_scale=None,
):
    fp8_cache = getattr(cache, "dtype", None) in _fp8_cache_dtypes()
    wide_cache = cache.ndim == 4 and cache.shape[2] > 128
    allow_modern = False
    if fp8_cache or wide_cache:
        reason = device_reason(q.device)
        if reason is not None:
            return reason
        allow_modern = decode_op_kind(q.device) == "decode"
    reason = common_reason(
        q,
        cache,
        regions,
        table,
        pos,
        out,
        scale,
        allow_fp8_cache=fp8_cache and allow_modern,
        allow_wide_blocks=wide_cache and allow_modern,
    )
    if reason:
        return reason
    if fp8_cache and (
        not _valid_fp8_decode_scale(k_scale, q.device)
        or not _valid_fp8_decode_scale(v_scale, q.device)
    ):
        return "fp8_kv_scale"
    reason = _tensor_reason(
        active, q, torch.bool, 1, "active"
    ) or _tensor_capacity_reason(active, "active")
    if reason:
        return reason
    groups = cache.shape[1]
    if (
        type(query_len) is not int
        or not 1 <= query_len <= _INT_MAX // groups
        or q.shape[0] % (query_len * groups)
        or table.shape[0] < q.shape[0] // (query_len * groups)
        or active.numel() != q.shape[0]
        or not active.is_contiguous()
    ):
        return "decode_requests"
    if torch._C._overlaps(out, active):
        return "output_alias"
    if gate is not None:
        reason = _tensor_reason(
            gate, q, torch.bfloat16, 2, "gate"
        ) or _tensor_capacity_reason(gate, "gate")
        if reason:
            return reason
        if gate.shape != (q.shape[0] // groups, groups * q.shape[1]):
            return "gate_shape"
        if torch._C._overlaps(out, gate):
            return "output_alias"
    return None


def request_tiles(starts, begin, end, group_rows=16):
    """Return chunk-local bounds; each tile has at most 16 rows within one request."""
    if group_rows not in (8, 16) or not 0 <= begin <= end <= starts[-1]:
        raise ValueError("invalid chunk/tile boundaries")
    lefts, rights = [], []
    for _, left, right in request_spans(starts, begin, end):
        for first in range(left, right, group_rows):
            lefts.append(first - begin)
            rights.append(min(right, first + group_rows) - begin)
    return [lefts, rights]


def _upload_tiles(rows, device):
    # Pinned async upload mirrors the per-step metadata path; a pageable
    # torch.tensor(..., device=cuda) would copy synchronously and stall the
    # stream every layer.
    return (
        torch.tensor(rows, dtype=torch.int32).pin_memory().to(device, non_blocking=True)
    )


class NativePrefill:
    """Prebuilt consumer keeping upstream's nine-field runtime adapter protocol."""

    query_buffer = True
    dispatches_fp8 = False

    def __init__(
        self,
        query_shape,
        device,
        host_positions,
        region_count,
        scale,
        query_tile=0,
        *,
        batch_attention=False,
    ):
        if type(query_tile) is not int or query_tile not in (0, 1, 2, 4, 8):
            raise ValueError("query_tile must be one of 0/1/2/4/8")
        self.query_tile = query_tile
        self.query_shape = tuple(query_shape)
        self.device = device
        self.region_count = region_count
        self.scale = float(scale)
        self.host_positions = tuple(int(x) for x in host_positions)
        self.positions = None
        self.reference = None
        self.batch_attention = bool(batch_attention)
        self._bound = None
        self._batch = None
        self._finished = False
        self._tile_cache = None
        self._kv_scales = None
        self._gate = None
        self._gate_applied = False

    def page_metadata(self, *args, **kwargs):
        return None

    def release(self):
        self._bound = None
        self._batch = None
        self._next_start = 0
        self._finished = False
        self._kv_scales = None
        self._gate = None
        self._gate_applied = False

    def _tile_tables(self, starts, n, group_rows, chunks, device):
        """Layer-invariant tile bounds, built and uploaded once per step.

        ``starts``/``n``/``group_rows``/``chunks`` are identical across the DSA
        layers of a step (this instance is the per-step plan's consumer), so the
        host build and the pinned H2D run once and the device tables are reused
        by every later layer's bind.
        """
        key = (tuple(starts), n, group_rows, tuple(chunks))
        if self._tile_cache is not None and self._tile_cache[0] == key:
            return self._tile_cache[1]
        all_tiles = _upload_tiles(request_tiles(starts, 0, n, group_rows), device)
        chunk_tiles = []
        begin = 0
        for size in chunks:
            end = begin + size
            tiles = (
                None
                if self.batch_attention
                else _upload_tiles(
                    request_tiles(starts, begin, end, group_rows), device
                )
            )
            chunk_tiles.append((begin, end, tiles))
            begin = end
        tables = (all_tiles, chunk_tiles)
        self._tile_cache = (key, tables)
        return tables

    def fixup_positions(self, positions):
        """Same pre-launch conversion as the reference prefill.

        No device values are read, and int64 inputs are not copied again.
        """
        self.positions = positions.reshape(-1).to(torch.int64).contiguous()

    def bind(self, query, cache, table, starts, output, k_scale, v_scale, *, gate=None):
        if self._bound is not None:
            raise RuntimeError("native prefill cannot be bound twice")
        self._gate = None
        self._gate_applied = False
        reason = device_reason(query.device, prefill=True)
        if reason is not None:
            return reason
        op_kind = prefill_dispatch_kind(query.device, self.dispatches_fp8)
        op = compiled_op(op_kind)
        if op is None:
            return "missing_op"
        n = self.query_shape[0]
        if (
            tuple(query.shape) != self.query_shape
            or self.positions is None
            or len(self.host_positions) != n
            or output.ndim != 3
            or output.shape[0] < n
        ):
            return "query_shape"
        if (
            not starts
            or starts[0] != 0
            or starts[-1] != n
            or any(b < a for a, b in zip(starts, starts[1:], strict=False))
            or table.ndim != 2
            or table.shape[0] != len(starts) - 1
        ):
            return "request_starts"
        chunks = tuple(getattr(self, "chunk_rows", (n,)))
        if any(size <= 0 for size in chunks) or sum(chunks) != n:
            return "chunk_rows"
        owners = getattr(self, "owners", None)
        if owners is None:
            return "owners"
        allow_fp8 = bool(
            getattr(self, "dispatches_fp8", False)
            or (op_kind == "prefill" and _op_supports_fp8_scales(op))
        )
        fp8_cache = getattr(cache, "dtype", None) in _fp8_cache_dtypes()
        if fp8_cache and not getattr(self, "dispatches_fp8", False):
            if not allow_fp8:
                return "cache_dtype"
            # BF16 prefill reads device k_scale/v_scale pointers directly
            # without host-device sync (matching decode's tensor-only contract);
            # positive finite values are guaranteed by the caller.
            if not (
                _valid_fp8_decode_scale(k_scale, query.device)
                and _valid_fp8_decode_scale(v_scale, query.device)
            ):
                return "fp8_kv_scale"
        fp8_kw = {"allow_fp8_cache": True} if allow_fp8 else {}
        reason = common_reason(
            query,
            cache,
            None,
            table,
            self.positions,
            output[:n],
            self.scale,
            width=self.region_count,
            prefill=True,
            allow_wide_blocks=self.dispatches_fp8,
            **fp8_kw,
        )
        if reason:
            return reason
        logical = max(1, (max(self.host_positions, default=-1) + 8) // 8)
        if any(p < 0 or p > _INT_MAX - 8 for p in self.host_positions):
            return "context_capacity"
        if max(self.host_positions, default=-1) >= table.shape[1] * cache.shape[2]:
            return "table_capacity"
        # The SM80 launcher pairs its own 8-row tiles, so 810E keeps 16-row groups.
        group_rows = (
            8
            if prefill_op_kind(query.device) != "prefill_sm80"
            and n >= 8192
            and query.shape[1] == 16
            else 16
        )
        # Check the whole group before summary/selector; only a few host tiles are
        # uploaded and query/KV are never moved.
        all_tiles, chunk_tiles = self._tile_tables(
            starts, n, group_rows, chunks, query.device
        )
        prefill_scale_kw = (
            {
                "k_scale": k_scale,
                "v_scale": v_scale,
                "require_fp8_scales": True,
            }
            if fp8_cache and not getattr(self, "dispatches_fp8", False)
            else {}
        )
        reason = prefill_reason(
            query,
            cache,
            None,
            table,
            owners,
            self.positions,
            all_tiles,
            output[:n],
            logical,
            self.scale,
            self.query_tile,
            width=self.region_count,
            allow_wide_blocks=self.dispatches_fp8,
            **fp8_kw,
            **prefill_scale_kw,
        )
        if reason:
            return reason
        tiled = {begin: (end, tiles) for begin, end, tiles in chunk_tiles}
        # Cache only the selections, not query/KV; separate storage keeps the reused
        # selector buffer from overwriting the previous chunk.
        batch = None
        if self.batch_attention:
            regions = torch.empty(
                (n, self.region_count), dtype=torch.int64, device=query.device
            )
            batch = (query, cache, table, owners, regions, all_tiles)
        self._bound = (output[:n], tiled, logical)
        self._batch = batch
        self._next_start = 0
        self._finished = False
        self._kv_scales = (
            (k_scale, v_scale)
            if fp8_cache and not getattr(self, "dispatches_fp8", False)
            else None
        )
        if (
            gate is not None
            and not getattr(self, "dispatches_fp8", False)
            and op_kind == "prefill"
            and _op_supports_gate(op)
            and _tensor_reason(gate, query, torch.bfloat16, 2, "gate") is None
            and _tensor_capacity_reason(gate, "gate") is None
            and gate.shape == (n, query.shape[1])
            and not _same_storage_or_overlaps(output[:n], gate)
        ):
            self._gate = gate
        return None

    @staticmethod
    def _same_view(actual, expected):
        return (
            actual.data_ptr() == expected.data_ptr()
            and actual.shape == expected.shape
            and actual.dtype == expected.dtype
            and actual.device == expected.device
            and tuple(actual.stride(i) for i in range(actual.ndim))
            == tuple(expected.stride(i) for i in range(expected.ndim))
        )

    def prepare_chunk(self, start, query, cache, regions, table, owners):
        if (
            self._bound is None
            or self._finished
            or start != self._next_start
            or start not in self._bound[1]
        ):
            raise RuntimeError("native chunk lifecycle error")
        output, tiled, logical = self._bound
        end, tiles = tiled[start]
        if query.shape[0] != end - start or regions.shape != (
            end - start,
            self.region_count,
        ):
            raise ValueError("native chunk geometry mismatch")
        if self.batch_attention:
            full_query, full_cache, full_table, full_owners, selected, _ = self._batch
            # bind already validated the full prefill; a chunk must be a raw view of the
            # same batch.
            if not all(
                self._same_view(actual, expected)
                for actual, expected in (
                    (query, full_query[start:end]),
                    (cache, full_cache),
                    (table, full_table),
                    (owners, full_owners[start:end]),
                )
            ):
                raise ValueError("native chunk inputs do not belong to the bound batch")
            kv_scales = getattr(self, "_kv_scales", None)
            allow_fp8 = bool(
                getattr(self, "dispatches_fp8", False) or kv_scales is not None
            )
            fp8_kw = {"allow_fp8_cache": True} if allow_fp8 else {}
            reason = common_reason(
                query,
                cache,
                regions,
                table,
                self.positions[start:end],
                output[start:end],
                self.scale,
                prefill=True,
                allow_wide_blocks=self.dispatches_fp8,
                **fp8_kw,
            )
            if reason:
                raise ValueError("native selection contract failed: " + reason)
            selected[start:end].copy_(regions)
            self._next_start = end
            return
        kv_scales = getattr(self, "_kv_scales", None)
        gate = getattr(self, "_gate", None)
        gate_chunk = gate[start:end] if gate is not None else None
        fp8_kw = (
            {
                "allow_fp8_cache": True,
                "k_scale": kv_scales[0],
                "v_scale": kv_scales[1],
                "require_fp8_scales": True,
            }
            if kv_scales is not None
            else {}
        )
        if gate_chunk is not None:
            fp8_kw["gate"] = gate_chunk
        reason = prefill_reason(
            query,
            cache,
            regions,
            table,
            owners,
            self.positions[start:end],
            tiles,
            output[start:end],
            logical,
            self.scale,
            self.query_tile,
            **fp8_kw,
        )
        if reason:
            raise ValueError("native launch contract failed: " + reason)
        op = compiled_op(prefill_op_kind(query.device))
        if op is None:
            raise RuntimeError("native op became unavailable after binding")
        extra_kw = (
            {"k_scale": kv_scales[0], "v_scale": kv_scales[1]}
            if kv_scales is not None
            else {}
        )
        if gate_chunk is not None:
            extra_kw["gate"] = gate_chunk
        _submit_attention(
            op,
            prefill_op_kind(query.device),
            query,
            cache,
            regions,
            table,
            owners,
            self.positions[start:end],
            tiles,
            output[start:end],
            logical,
            self.scale,
            self.query_tile,
            **extra_kw,
        )
        record_submission("prefill")
        self._next_start = end
        if gate_chunk is not None and end == self.query_shape[0]:
            self._gate_applied = True

    def finish(self, query, cache, out):
        if (
            self._bound is None
            or self._finished
            or self._next_start != self.query_shape[0]
            or out.data_ptr() != self._bound[0].data_ptr()
            or tuple(query.shape) != self.query_shape
        ):
            raise RuntimeError("native chunks are incomplete or already finished")
        if self.batch_attention:
            full_query, full_cache, table, owners, regions, tiles = self._batch
            if not all(
                self._same_view(actual, expected)
                for actual, expected in (
                    (query, full_query),
                    (cache, full_cache),
                    (out, self._bound[0]),
                )
            ):
                raise ValueError(
                    "native finish inputs do not belong to the bound batch"
                )
            logical = self._bound[2]
            kv_scales = getattr(self, "_kv_scales", None)
            gate = (
                None
                if getattr(self, "dispatches_fp8", False)
                else getattr(self, "_gate", None)
            )
            allow_fp8 = bool(
                getattr(self, "dispatches_fp8", False) or kv_scales is not None
            )
            fp8_kw = {"allow_fp8_cache": True} if allow_fp8 else {}
            if kv_scales is not None:
                fp8_kw.update(
                    k_scale=kv_scales[0],
                    v_scale=kv_scales[1],
                    require_fp8_scales=True,
                )
            if gate is not None:
                fp8_kw["gate"] = gate
            reason = prefill_reason(
                query,
                cache,
                regions,
                table,
                owners,
                self.positions,
                tiles,
                out,
                logical,
                self.scale,
                self.query_tile,
                allow_wide_blocks=self.dispatches_fp8,
                **fp8_kw,
            )
            if reason:
                raise ValueError("native batched launch contract failed: " + reason)
            op = compiled_op(prefill_dispatch_kind(query.device, self.dispatches_fp8))
            if op is None:
                raise RuntimeError("native op became unavailable after binding")
            # Never resubmit, even after a failed launch; the outer finally releases.
            self._finished = True
            self._submit_batched(
                op, query, cache, regions, table, owners, tiles, out, logical
            )
            record_submission("prefill")
        self._finished = True

    def _submit_batched(
        self, op, query, cache, regions, table, owners, tiles, out, logical
    ):
        kv_scales = getattr(self, "_kv_scales", None)
        gate = getattr(self, "_gate", None)
        extra_kw = (
            {"k_scale": kv_scales[0], "v_scale": kv_scales[1]}
            if kv_scales is not None
            else {}
        )
        if gate is not None:
            extra_kw["gate"] = gate
        result = _submit_attention(
            op,
            prefill_op_kind(query.device),
            query,
            cache,
            regions,
            table,
            owners,
            self.positions,
            tiles,
            out,
            logical,
            self.scale,
            self.query_tile,
            **extra_kw,
        )
        if gate is not None:
            self._gate_applied = True
        return result


def _tensor_version(tensor):
    try:
        return tensor._version
    except (AttributeError, RuntimeError):
        return None


def _resolve_fp8_kv_scale(scale):
    """Extract a positive finite float scale from a scalar tensor or number.

    Static 1-element CUDA scale tensors with version tracking are cached by
    ``_version`` on the tensor object so repeated prefill calls avoid a
    per-layer ``.item()`` DtoH sync. Inference-mode tensors (no ``_version``)
    bypass caching safely.
    """
    if isinstance(scale, torch.Tensor):
        if scale.numel() != 1 or scale.dtype != torch.float32:
            return None
        version = _tensor_version(scale)
        if version is not None:
            cached = getattr(scale, "_sail_fp8_scale_cache", None)
            if cached is not None and cached[0] == version:
                return cached[1]
        value = float(scale.item())
        if not valid_scale(value) or not valid_scale(1.0 / value):
            return None
        if version is not None:
            try:
                scale._sail_fp8_scale_cache = (version, value)
            except Exception:
                pass
        return value
    if isinstance(scale, int | float) and not isinstance(scale, bool):
        value = float(scale)
    else:
        return None
    if not valid_scale(value) or not valid_scale(1.0 / value):
        return None
    return value


def _same_storage_or_overlaps(a, b) -> bool:
    if hasattr(a, "untyped_storage") and hasattr(b, "untyped_storage"):
        try:
            if a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr():
                return True
        except Exception:
            pass
    if hasattr(getattr(torch, "_C", None), "_overlaps"):
        return bool(torch._C._overlaps(a, b))
    return a.data_ptr() == b.data_ptr()


def _op_supports_gate(op) -> bool:
    schema = getattr(op, "_schema", None)
    if schema is None:
        default_overload = getattr(op, "default", None)
        schema = getattr(default_overload, "_schema", None)
    return schema is not None and any(arg.name == "gate" for arg in schema.arguments)


def fp8_prefill_request(
    query,
    cache,
    regions,
    pages,
    positions,
    kv_len,
    scale,
    out,
    *,
    k_scale=1.0,
    v_scale=1.0,
    gate=None,
):
    """Run FP8 prefill for one request, reading paged FP8 KV directly when eligible."""
    from vllm_sail import _custom_ops

    # Short queries benefit from avoiding the full KV gather; at up to 64K
    # history (width <= 513), 128 rows also use direct paged Q4 reuse faster
    # than gather+dense across tested block sizes (64/128/192/640). Use gather
    # for more rows when its staging cost can be amortized.
    width = regions.shape[1] if regions.ndim == 2 else 0
    if kv_len >= 131072 and width <= 513:
        max_paged_rows = 512
    elif kv_len > 65536:
        max_paged_rows = 128
    elif kv_len >= 57344 and width <= 513:
        max_paged_rows = 128
    elif kv_len >= 16384:
        max_paged_rows = 32
    elif kv_len >= 8192:
        max_paged_rows = 16
    else:
        max_paged_rows = 8
    block = cache.shape[2] if cache.ndim == 4 else 0
    fp8_cache = cache.dtype in _fp8_cache_dtypes()
    paged_align = 16 if fp8_cache else 8
    paged_geom_ok = (
        cache.ndim == 4
        and cache.shape[1] == 1
        and block >= 8
        and ((block & (block - 1)) == 0 or block % 64 == 0)
        and cache.shape[3] == 384
        and cache.stride(3) == 1
        and cache.stride(0) % paged_align == 0
        and cache.stride(1) % paged_align == 0
        and cache.stride(2) % paged_align == 0
        and cache.data_ptr() % 16 == 0
        and pages.ndim == 1
        and pages.dtype == torch.int32
        and regions.ndim == 2
        and regions.dtype in (torch.int32, torch.int64)
        and width <= 1024
        and regions.stride(1) == 1
    )
    if fp8_cache and query.shape[0] <= max_paged_rows and paged_geom_ok:
        paged_op = _custom_ops.step5_dsa_fp8_prefill_paged_op()
        if block & (block - 1):
            paged_op = getattr(paged_op, "wide", None)
        if paged_op is not None and (gate is None or _op_supports_gate(paged_op)):
            gate_args = (gate,) if gate is not None else ()
            return paged_op(
                query,
                cache,
                pages,
                regions.unsqueeze(1),
                positions,
                8,
                kv_len,
                scale,
                1.0,
                k_scale,
                v_scale,
                out,
                *gate_args,
            )

    if (fp8_cache or cache.dtype == torch.bfloat16) and paged_geom_ok:
        from_paged_op = _custom_ops.step5_dsa_fp8_prefill_from_paged_op()
        if from_paged_op is not None and (
            gate is None or _op_supports_gate(from_paged_op)
        ):
            gate_args = (gate,) if gate is not None else ()
            return from_paged_op(
                query,
                cache,
                pages,
                regions.unsqueeze(1),
                positions,
                8,
                kv_len,
                scale,
                1.0,
                k_scale,
                v_scale,
                out,
                *gate_args,
            )

    from .fp8_prefill_inputs import prepare_fp8_prefill_inputs

    op = _custom_ops.step5_dsa_fp8_prefill_op()
    if op is None:
        raise RuntimeError("Step5 FP8 prefill requires rebuilt SAIL kernels")
    if gate is not None and not _op_supports_gate(op):
        raise ValueError(
            "Step5 FP8 prefill op does not support fused gate; rebuild SAIL kernels"
        )
    key, value, slots = prepare_fp8_prefill_inputs(cache, pages, regions, kv_len)
    gate_args = (gate,) if gate is not None else ()
    return op(
        query,
        key,
        value,
        slots,
        positions,
        8,
        kv_len,
        scale,
        1.0,
        k_scale,
        v_scale,
        out,
        *gate_args,
    )


class NativeFP8Prefill(NativePrefill):
    """Opt-in native FP8 consumer for BF16 D192 input and BF16/FP8 paged KV."""

    dispatches_fp8 = True

    def release(self):
        self._gate = None
        self._gate_applied = False
        super().release()

    def bind(self, query, cache, table, starts, output, k_scale, v_scale, *, gate=None):
        self._gate = None
        self._gate_applied = False
        if not output.is_contiguous():
            return "fp8_prefill_output"
        fp8_cache = getattr(cache, "dtype", None) in _fp8_cache_dtypes()
        if fp8_cache:
            k_val = _resolve_fp8_kv_scale(k_scale)
            v_val = _resolve_fp8_kv_scale(v_scale)
            if (
                k_val is None
                or v_val is None
                or not valid_scale(self.scale * k_val * 1.4426950408889634)
            ):
                return "fp8_kv_scale"
        else:
            k_val, v_val = 1.0, 1.0
        reason = super().bind(query, cache, table, starts, output, k_scale, v_scale)
        if reason is None:
            self._request_starts = tuple(starts)
            self._k_scale = k_val
            self._v_scale = v_val
            op = compiled_op(prefill_dispatch_kind(query.device, True))
            if (
                gate is not None
                and op is not None
                and _op_supports_gate(op)
                and gate.is_cuda
                and gate.device == query.device
                and gate.dtype == torch.bfloat16
                and gate.ndim == 2
                and gate.shape == (query.shape[0], query.shape[1])
                and gate.stride(0) >= 0
                and gate.stride(1) >= 0
                and not _same_storage_or_overlaps(output, gate)
            ):
                self._gate = gate
        return reason

    def _submit_batched(
        self, op, query, cache, regions, table, owners, tiles, out, logical
    ):
        starts = self._request_starts
        k_scale = getattr(self, "_k_scale", 1.0)
        v_scale = getattr(self, "_v_scale", 1.0)
        gate = getattr(self, "_gate", None)
        for request, (start, end) in enumerate(
            zip(starts[:-1], starts[1:], strict=True)
        ):
            if start == end:
                continue
            kv_len = max(self.host_positions[start:end]) + 1
            extra_kw = {}
            if k_scale != 1.0 or v_scale != 1.0:
                extra_kw["k_scale"] = k_scale
                extra_kw["v_scale"] = v_scale
            if gate is not None:
                extra_kw["gate"] = gate[start:end]
            fp8_prefill_request(
                query[start:end],
                cache,
                regions[start:end],
                table[request],
                self.positions[start:end],
                kv_len,
                self.scale,
                out[start:end],
                **extra_kw,
            )
        if gate is not None:
            self._gate_applied = True


def wrap_decode(original, backend, platform):
    reference = profiled("attention", backend="upstream_triton", pd_type="decode")(
        original
    )

    def sparse_decode_attention(
        query,
        cache,
        regions,
        block_table,
        positions,
        active,
        output,
        *,
        scale,
        query_len=1,
        splits,
        clear_inactive=True,
        k_scale=None,
        v_scale=None,
        gate=None,
    ):
        if backend() == "native":
            fp8_cache = getattr(cache, "dtype", None) in _fp8_cache_dtypes()
            scale_kw = {"k_scale": k_scale, "v_scale": v_scale} if fp8_cache else {}
            reason = (
                decode_reason(
                    query,
                    cache,
                    regions,
                    block_table,
                    positions,
                    active,
                    output,
                    scale,
                    query_len,
                    gate,
                    **scale_kw,
                )
                if platform.is_ppu()
                else "non_ppu"
            )
            kind = (
                decode_op_kind(query.device, cache.shape[2]) if reason is None else None
            )
            op = compiled_op(kind) if reason is None else None
            if reason is None and op is None:
                reason = "missing_op"
            if reason is None:
                from vllm_sail import envs

                record_route(
                    "decode",
                    "native_sm80" if kind == "decode_sm80" else "native_20261110",
                    None,
                    "dispatch",
                )
                submit_kw = (
                    {
                        **scale_kw,
                        "fp8_mma": envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA,
                    }
                    if fp8_cache
                    else scale_kw
                )
                _submit_attention(
                    op,
                    kind,
                    query,
                    cache,
                    regions,
                    block_table,
                    positions,
                    active,
                    output,
                    scale,
                    query_len,
                    clear_inactive,
                    gate,
                    **submit_kw,
                )
                record_submission("decode")
                return None
            reject("decode:" + reason)
            record_route("decode", "upstream", reason, "dispatch", cache_context(cache))
        return reference(
            query,
            cache,
            regions,
            block_table,
            positions,
            active,
            output,
            scale=scale,
            query_len=query_len,
            splits=splits,
            clear_inactive=clear_inactive,
            k_scale=k_scale,
            v_scale=v_scale,
            gate=gate,
        )

    return profiled("attention", pd_type="decode")(sparse_decode_attention)
