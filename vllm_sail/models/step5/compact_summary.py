# SPDX-License-Identifier: Apache-2.0
"""KV placement for a contiguous Step-5 DSA summary cache on each layer.

The upstream BLNHC planner packs each group from offset zero in tensor order.
Keep the original placement if this packing contract is not met.
"""

from dataclasses import replace
from math import lcm, prod

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
    compute_layer_kv_cache_shape_bytes,
)

logger = init_logger(__name__)
_SUMMARY_SUFFIX = ".attn.sparse_summary_cache"


def _compact_summary_tensors(config: KVCacheConfig) -> list[KVCacheTensor] | None:
    tensors = config.kv_cache_tensors
    if any(not tensor.layers for tensor in tensors):
        return None
    if any(tensor.size != tensors[0].size for tensor in tensors):
        return None
    summaries = [
        tensor for tensor in tensors if tensor.layers[0].endswith(_SUMMARY_SUFFIX)
    ]
    if not summaries:
        return None

    # Groups share the pool by block ID. Keep that aliasing in both regions
    # by using one common main stride and one common summary stride.
    summary_page = summaries[0].layer_stride
    if any(t.layer_stride != summary_page for t in summaries):
        return None

    group_ids = {
        layer: group_id
        for group_id, group in enumerate(config.kv_cache_groups)
        for layer in group.layer_names
    }
    group_count = len(config.kv_cache_groups)
    main_ends = [0] * group_count
    summary_counts = [0] * group_count
    main_placements = []
    summary_placements = []
    main_copy_spans: dict[int, int] = {}
    alignment = 256

    for tensor in tensors:
        first = tensor.layers[0]
        group_id = group_ids.get(first)
        if group_id is None or any(
            group_ids.get(layer) != group_id for layer in tensor.layers
        ):
            return None
        group_spec = config.kv_cache_groups[group_id].kv_cache_spec
        spec = (
            group_spec.kv_cache_specs[first]
            if isinstance(group_spec, UniformTypeKVCacheSpecs)
            else group_spec
        )
        if not spec.has_layer_views or tensor.layer_stride != spec.page_size_bytes:
            return None
        stride_alignment = spec.get_block_stride_alignment()
        layer_count = len(tensor.layers)
        # Removing preceding summaries is valid only when the original group
        # has no gaps, overlaps, or out-of-order tensor placements.
        if (
            tensor.offset
            != main_ends[group_id] + summary_counts[group_id] * summary_page
        ):
            return None
        is_summary = first.endswith(_SUMMARY_SUFFIX)
        if any(
            layer.endswith(_SUMMARY_SUFFIX) != is_summary for layer in tensor.layers
        ):
            return None
        if is_summary:
            if summary_page % stride_alignment:
                return None
            alignment = lcm(alignment, stride_alignment)
            summary_placements.append((tensor, summary_counts[group_id]))
            summary_counts[group_id] += layer_count
        else:
            alignment = lcm(alignment, stride_alignment)
            offset = tensor.offset - summary_counts[group_id] * summary_page
            # Upstream CoW deduplicates per-layer copies by data_ptr when the
            # backing pool does not have one common block stride. Equal base
            # addresses must therefore cover equal logical page spans, even
            # when the physical pages have the same padded size.
            for layer_idx, layer_name in enumerate(tensor.layers):
                layer_spec = (
                    group_spec.kv_cache_specs[layer_name]
                    if isinstance(group_spec, UniformTypeKVCacheSpecs)
                    else group_spec
                )
                copy_span = prod(compute_layer_kv_cache_shape_bytes(layer_spec, 1)[1:])
                address = offset + layer_idx * tensor.layer_stride
                if main_copy_spans.setdefault(address, copy_span) != copy_span:
                    return None
            main_placements.append((tensor, offset))
            main_ends[group_id] = offset + layer_count * tensor.layer_stride

    main_stride = ((max(main_ends) + alignment - 1) // alignment) * alignment
    summary_start = config.num_blocks * main_stride
    size = summary_start + config.num_blocks * max(summary_counts) * summary_page
    # The largest main group and largest summary group may differ (including
    # after projecting groups onto a PP rank). Do not spend additional bytes
    # per block and reduce the scheduler's cache capacity.
    if size > tensors[0].size:
        return None
    placements = {
        tensor.layers[0]: replace(
            tensor, size=size, offset=offset, block_stride=main_stride
        )
        for tensor, offset in main_placements
    }
    placements.update(
        {
            tensor.layers[0]: replace(
                tensor,
                size=size,
                offset=summary_start + start_layer * config.num_blocks * summary_page,
                block_stride=summary_page,
                layer_stride=config.num_blocks * summary_page,
            )
            for tensor, start_layer in summary_placements
        }
    )
    return [placements[tensor.layers[0]] for tensor in tensors]


class Step5CompactSummaryKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        num_blocks: int,
    ) -> KVCacheConfig:
        config = super().get_kv_cache_config_from_groups(
            vllm_config, kv_cache_groups, num_blocks
        )
        cache = vllm_config.cache_config
        # KV transfer, offloading, and retained-prefix block copies can depend
        # on one physical stride for the entire pool. Keep upstream placement
        # until those paths support the separate summary region.
        if (
            vllm_config.kv_transfer_config is not None
            or vllm_config.attention_config.hisparse_config is not None
            or cache.kv_offloading_size is not None
            or cache.prefix_cache_retention_interval != 0
            or getattr(cache, "enable_extensible_kv_cache", False)
            or cache.get_resolved_kv_cache_layout().name != "BLNHC"
        ):
            return config
        tensors = _compact_summary_tensors(config)
        if tensors is not None:
            config.kv_cache_tensors = tensors
            logger.info_once("Using contiguous Step-5 DSA K summary pages.")
        return config
