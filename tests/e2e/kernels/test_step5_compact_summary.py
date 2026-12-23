# SPDX-License-Identifier: Apache-2.0
"""Exercise Step-5 summary placement through vLLM's KV cache allocator."""

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]

_SUMMARY_LAYERS = (
    "model.layers.0.attn.sparse_summary_cache",
    "model.layers.1.attn.sparse_summary_cache",
)
_MAIN_LAYERS = ("model.layers.0.attn", "model.layers.1.attn")
_RING_LAYER = "model.layers.0.attn.csa_tail_ring"


def _placement(
    block_size,
    num_blocks,
    compact,
    connector=None,
    extra_group=False,
    fp8=False,
    extra_dtype=None,
    extra_page_size=None,
    retention_interval=0,
    offload=None,
    ring=None,
    platform_builder=False,
):
    import torch
    from vllm.config import CacheConfig
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheGroupSpec,
        UniformTypeKVCacheSpecs,
    )

    from vllm_sail.models.step5.compact_summary import (
        Step5CompactSummaryKVCacheConfigBuilder,
    )

    main = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=192,
        dtype=torch.uint8 if fp8 else torch.bfloat16,
    )
    summary = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.uint8,
        tokens_per_state=8,
    )
    specs = dict.fromkeys(_SUMMARY_LAYERS, summary) | dict.fromkeys(_MAIN_LAYERS, main)
    group = KVCacheGroupSpec(
        list(specs),
        UniformTypeKVCacheSpecs(block_size=block_size, kv_cache_specs=specs),
    )
    groups = [group]
    if extra_group:
        extra_spec = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=192,
            dtype=extra_dtype or main.dtype,
            page_size_padded=extra_page_size,
        )
        groups.append(
            KVCacheGroupSpec(
                [f"model.layers.{i + 2}.attn" for i in range(int(extra_group))],
                extra_spec,
            )
        )
    cache_config = CacheConfig(
        block_size=block_size,
        prefix_cache_retention_interval=retention_interval,
        kv_offloading_size=offload,
    )
    cache_config.kv_cache_layout = "BLNHC"
    config = SimpleNamespace(
        cache_config=cache_config,
        kv_transfer_config=connector,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    if ring is not None:
        ring._static_forward_context[_MAIN_LAYERS[0]] = SimpleNamespace(
            get_kv_cache_spec=lambda _: main
        )
        groups.append(KVCacheGroupSpec([_RING_LAYER], ring.get_kv_cache_spec(config)))
    if platform_builder:
        from vllm.utils.import_utils import resolve_obj_by_qualname

        from vllm_sail.platform import PPUPlatform

        builder = resolve_obj_by_qualname(
            PPUPlatform.get_kv_cache_config_builder_cls(config)
        )()
        return builder.get_kv_cache_config_from_groups(config, groups, num_blocks)
    builder = (
        Step5CompactSummaryKVCacheConfigBuilder()
        if compact
        else DefaultKVCacheConfigBuilder()
    )
    return builder.get_kv_cache_config_from_groups(config, groups, num_blocks)


@pytest.mark.parametrize("block_size", [64, 192, 512, 1024])
@pytest.mark.parametrize("extra_group", [False, True])
def test_compact_summary_placement(block_size, extra_group):
    import torch
    from vllm.models.step5.nvidia.sparse_summary_cache import (
        Step5SparseSummaryCacheLayer,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    base = _placement(block_size, 5, False, extra_group=extra_group)
    compact = _placement(block_size, 5, True, extra_group=extra_group)
    transferred = _placement(
        block_size, 5, True, connector=object(), extra_group=extra_group
    )
    assert transferred.kv_cache_tensors == base.kv_cache_tensors
    assert compact.num_blocks == base.num_blocks
    assert compact.kv_cache_tensors[0].size == base.kv_cache_tensors[0].size

    caches = allocate_kv_cache(compact, torch.device("cpu"), KVCacheLayout.BLNHC)
    means = []
    forward_context = {}
    for name in _SUMMARY_LAYERS:
        impl = SimpleNamespace()
        layer = Step5SparseSummaryCacheLayer(
            prefix=name, target_impl=impl, static_forward_context=forward_context
        )
        layer.bind_kv_cache(caches[name])
        means.append(impl.summary_cache.mean)
    mean0, mean1 = means
    assert mean0.stride() == mean1.stride() == (block_size // 8 * 256, 256, 1)
    assert mean1.data_ptr() - mean0.data_ptr() == mean0.numel()
    for page in range(5):
        mean0[page].fill_(page + 1)
        mean1[page].fill_(page + 101)
    for page in range(5):
        assert (mean0[page] == page + 1).all()
        assert (mean1[page] == page + 101).all()
    for name in _MAIN_LAYERS:
        assert caches[name].count_nonzero().item() == 0
        assert caches[name].stride(0) == 2 * caches[name][0].numel()
    if extra_group:
        other_main = caches["model.layers.2.attn"]
        assert other_main.count_nonzero().item() == 0
        assert other_main[2].data_ptr() == caches[_MAIN_LAYERS[0]][2].data_ptr()


@pytest.mark.parametrize("mode", ["local", "connector", "offload", "both"])
def test_compact_summary_runtime_layout_fallback(monkeypatch, mode):
    import torch
    from vllm.config import KVTransferConfig
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    kwargs = {
        "connector": KVTransferConfig(
            kv_connector="MooncakeConnector", kv_role="kv_both"
        )
        if mode in ("connector", "both")
        else None,
        "offload": 1.0 if mode in ("offload", "both") else None,
        "platform_builder": True,
    }
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", "0")
    base = _placement(64, 5, False, **kwargs)
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", "1")
    actual = _placement(64, 5, True, **kwargs)
    assert actual.num_blocks == base.num_blocks
    assert (actual.kv_cache_tensors != base.kv_cache_tensors) == (mode == "local")
    caches = allocate_kv_cache(actual, torch.device("cpu"), KVCacheLayout.BLNHC)
    assert caches[_SUMMARY_LAYERS[0]][:, 0].is_contiguous() == (mode == "local")


def _tail_ring():
    from vllm.models.step5.nvidia.csa_tail_ring import Step5CSATailRing

    return Step5CSATailRing(
        prefix=_RING_LAYER,
        main_layer_name=_MAIN_LAYERS[0],
        num_speculative_tokens=3,
        static_forward_context={},
    )


@pytest.mark.parametrize("compact", [False, True])
def test_compact_summary_recycled_blocks(compact):
    import torch
    from vllm.v1.kv_cache_interface import KVCacheLayout, UniformTypeKVCacheSpecs
    from vllm.v1.worker.utils import KVBlockZeroer, allocate_kv_cache

    device = torch.device("cuda")
    ring = _tail_ring()
    config = _placement(64, 5, compact, ring=ring)
    caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
    ring.bind_kv_cache(caches[_RING_LAYER])
    groups = []
    for group_id, group in enumerate(config.kv_cache_groups):
        for name in group.layer_names:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            groups.append(
                SimpleNamespace(
                    kv_cache_spec=spec,
                    kv_cache_group_id=group_id,
                    layer_names=[name],
                    kernel_block_stride=0,
                )
            )
    context = {name: SimpleNamespace(kv_cache=cache) for name, cache in caches.items()}
    zeroer = KVBlockZeroer(
        device, groups, [64] * len(config.kv_cache_groups), context, 5
    )
    for cache in caches.values():
        cache.view(torch.uint8).fill_(17)
    zeroer.zero_block_ids([2])
    for cache in caches.values():
        assert not cache[2].count_nonzero()
        assert (cache[1].view(torch.uint8) == 17).all()
        assert (cache[3].view(torch.uint8) == 17).all()
    ring.rows[2 * ring.rows_per_block].fill_(1)
    assert (caches[_RING_LAYER][2].flatten()[:512] == 1).all()
    assert (caches[_RING_LAYER][3].view(torch.uint8) == 17).all()


@pytest.mark.parametrize("case", ["reordered", "gap", "overlap"])
def test_compact_summary_unexpected_placement_uses_original(monkeypatch, case):
    from dataclasses import replace

    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder

    base = _placement(64, 5, False, extra_group=True)
    tensors = base.kv_cache_tensors
    assert tensors[0].offset == 0
    assert tensors[1].offset == len(tensors[0].layers) * tensors[0].layer_stride
    if case == "reordered":
        tensors[0], tensors[1] = tensors[1], tensors[0]
    else:
        delta = 256 if case == "gap" else -256
        tensors[1] = replace(tensors[1], offset=tensors[1].offset + delta)
    expected = list(tensors)
    monkeypatch.setattr(
        DefaultKVCacheConfigBuilder,
        "get_kv_cache_config_from_groups",
        lambda *args: base,
    )
    actual = _placement(64, 5, True, extra_group=True)
    assert actual is base
    assert actual.kv_cache_tensors == expected


@pytest.mark.parametrize("blocks", [1, 5])
def test_compact_summary_preserves_pool_capacity(blocks):
    # Three main pages in the other group win over the two main + two
    # summary pages in the DSA group. Compacting would add both summaries
    # to that maximum and reduce the block count for a fixed memory budget.
    base = _placement(64, blocks, False, extra_group=3)
    compact = _placement(64, blocks, True, extra_group=3)
    assert compact.num_blocks == base.num_blocks == blocks
    assert compact.kv_cache_tensors == base.kv_cache_tensors


@pytest.mark.parametrize("interval", [None, 64])
def test_compact_summary_retained_prefix_uses_original_placement(interval):
    base = _placement(64, 5, False, retention_interval=interval)
    compact = _placement(64, 5, True, retention_interval=interval)
    assert compact.kv_cache_tensors == base.kv_cache_tensors


@pytest.mark.parametrize("case", ["uniform", "mixed", "padded"])
def test_compact_summary_cow_preserves_overlapping_pages(case):
    import torch
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache, copy_kv_cache_blocks_inplace

    kwargs = {"extra_group": True}
    if case == "mixed":
        # The smaller FP8 view aliases the beginning of a BF16 page.
        kwargs.update(fp8=True, extra_dtype=torch.bfloat16)
    elif case == "padded":
        # Physical page sizes match, but the FP8 view covers fewer bytes.
        kwargs.update(extra_dtype=torch.uint8, extra_page_size=64 * 384 * 2)

    base = _placement(64, 5, False, **kwargs)
    compact = _placement(64, 5, True, **kwargs)
    assert compact.num_blocks == base.num_blocks
    assert compact.kv_cache_tensors[0].size == base.kv_cache_tensors[0].size
    assert (compact.kv_cache_tensors != base.kv_cache_tensors) == (case == "uniform")

    caches = allocate_kv_cache(compact, torch.device("cpu"), KVCacheLayout.BLNHC)
    # Force the smaller view to precede the larger overlapping view, the
    # ordering that would drop the unvisited tail in the per-view copy path.
    views = sorted(
        caches.values(), key=lambda cache: cache[0].numel() * cache.element_size()
    )
    for i, cache in enumerate(views):
        cache[1].view(torch.uint8).fill_(i + 1)
        cache[2].view(torch.uint8).fill_(i + 11)
    expected = [cache[1].view(torch.uint8).clone() for cache in views]
    untouched = [cache[2].view(torch.uint8).clone() for cache in views]
    copy_kv_cache_blocks_inplace(views, 5, [KVCacheBlockCopy(1, 3)])
    for cache, src, other in zip(views, expected, untouched, strict=True):
        torch.testing.assert_close(cache[3].view(torch.uint8), src, atol=0, rtol=0)
        torch.testing.assert_close(cache[1].view(torch.uint8), src, atol=0, rtol=0)
        torch.testing.assert_close(cache[2].view(torch.uint8), other, atol=0, rtol=0)


def test_compact_summary_verify_writes_feed_decode_scores(monkeypatch):
    import torch
    from vllm.models.step5.nvidia.csa_tail_ring import _ring_metadata_kernel
    from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse
    from vllm.models.step5.nvidia.ops.summary_update import update_verify
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_sail.patch.enhancement.models.step5_indexer_fp16 import _decode_logits

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v0")
    torch.manual_seed(91)
    rows, requests, pages = 64, 16, 1041
    device = torch.device("cuda")
    targets = 0.5 + torch.arange(requests, device=device) / 16
    key = (
        (2 * targets - 0.5)
        .repeat_interleave(4)[:, None, None]
        .expand(rows, 1, 256)
        .to(torch.bfloat16)
        .contiguous()
    )
    z = torch.zeros_like(key)
    query = torch.full((rows, 1, 8, 256), 0.125, device=device).to(torch.float8_e4m3fn)
    weights = torch.ones(rows, 1, 8, device=device)
    # Close the penultimate logical block; each request maps it to a distinct
    # physical page. The next verify batch must read that just-closed region.
    table = (
        torch.arange(1024, device=device, dtype=torch.int32)[None, :]
        + torch.arange(requests, device=device, dtype=torch.int32)[:, None]
        + 2
    ) % 1024 + 1
    closed_pages = table[:, -2].long()
    slots = (closed_pages[:, None] * 64 + torch.arange(60, 64, device=device)).flatten()
    next_slots = (
        table[:, -1, None].long() * 64 + torch.arange(4, device=device)
    ).flatten()
    starts = torch.arange(0, rows + 1, 4, dtype=torch.int32, device=device)
    seq_lens = torch.full((requests,), 65472, dtype=torch.int32, device=device)
    ring_ids = torch.arange(1025, pages, device=device)
    adapter = Step5FlashInferSparse.__new__(Step5FlashInferSparse)
    adapter._num_sms = torch.cuda.get_device_properties(device).multi_processor_count

    def run(compact):
        ring = _tail_ring()
        config = _placement(64, pages, compact, ring=ring)
        caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
        ring.bind_kv_cache(caches[_RING_LAYER])
        mean = caches[_SUMMARY_LAYERS[0]][:, 0]
        assert mean.is_contiguous() is compact
        ring_base = torch.empty(rows, dtype=torch.int64, device=device)
        ring_slots = torch.empty_like(ring_base)
        positions = torch.arange(65468, 65472, device=device).repeat(requests)
        owners = torch.arange(
            requests, dtype=torch.int32, device=device
        ).repeat_interleave(4)
        _ring_metadata_kernel[(1,)](
            ring_base,
            ring_slots,
            ring_ids[:, None],
            1,
            owners,
            positions,
            seq_lens,
            starts,
            requests,
            rows,
            rows,
            CAPACITY=ring.capacity,
            ROWS_PER_BLOCK=ring.rows_per_block,
            BLOCK=256,
        )
        assert torch.equal(
            ring_base, (ring_ids * ring.rows_per_block).repeat_interleave(4)
        )
        assert torch.equal(ring_slots, ring_base + positions % ring.capacity)
        past_rows = (
            ring_ids[:, None] * ring.rows_per_block
            + torch.arange(65464, 65468, device=device) % ring.capacity
        )
        ring.rows[past_rows, :256] = 0.5
        ring.rows[past_rows, 256:] = 0

        def score():
            return _decode_logits(
                adapter,
                query,
                weights,
                mean,
                table,
                8192,
                next_slots,
                seq_lens + 4,
                query_len=4,
            )

        region = 65472 // 8 - 1
        before, _ = score()
        assert not before[:, region].count_nonzero()
        update_verify(
            key, z, slots, starts, seq_lens, ring_base, mean, ring.rows, ring.capacity
        )
        expected = targets[:, None].expand(requests, 256).to(torch.float8_e4m3fn)
        assert torch.equal(mean[closed_pages, 7], expected.view(torch.uint8))
        assert mean.count_nonzero().item() == requests * 256
        scores, meta = score()
        assert (meta.lengths > region).all()
        torch.testing.assert_close(
            scores[:, region],
            expected[:, 0].float().repeat_interleave(4) * 256,
            atol=0,
            rtol=0,
        )
        return mean, scores, meta.lengths, ring.rows_per_block

    base_mean, base_scores, base_lengths, base_stride = run(False)
    compact_mean, compact_scores, compact_lengths, compact_stride = run(True)
    assert compact_stride < base_stride
    assert torch.equal(base_mean, compact_mean)
    assert torch.equal(base_lengths, compact_lengths)
    written = torch.arange(8192, device=device) < base_lengths[:, None]
    torch.testing.assert_close(
        base_scores[written], compact_scores[written], atol=0, rtol=0
    )


@pytest.mark.parametrize("requests", [16, 32, 48])
def test_compact_summary_preserves_mtp_swa(monkeypatch, requests):
    import torch

    import vllm_sail

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_SWA_DECODE", "1")
    vllm_sail.register_out_of_tree()
    from vllm.models.step5.nvidia.ops.swa_decode import (
        swa_decode_gated,
        swa_decode_plan,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_sail.models.step5.ops.swa_decode import _native_swa_op

    assert _native_swa_op() is not None, "native SWA decode is unavailable"
    torch.manual_seed(217)
    device = torch.device("cuda")
    query_len = 4
    rows = requests * query_len
    pages = 64
    history = pages * 64
    query = torch.randn(rows, 16, 192, device=device, dtype=torch.bfloat16)
    gate = torch.randn(rows, 16, device=device, dtype=torch.bfloat16)
    lengths = history - torch.arange(requests, device=device, dtype=torch.int32) % 5
    table = torch.stack(
        [
            torch.randperm(pages, device=device, dtype=torch.int32)
            for _ in range(requests)
        ]
    )
    data = torch.randn(pages, 1, 64, 384, device=device, dtype=torch.bfloat16)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    pack, splits = swa_decode_plan(rows, 1, 16, query_len, sms, 512)
    outputs = []
    strides = []
    for compact in (False, True):
        config = _placement(64, pages, compact)
        caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
        cache = caches[_MAIN_LAYERS[0]]
        cache.copy_(data)
        strides.append(cache.stride(0))
        k, v = cache.transpose(1, 2).split(192, dim=-1)
        out = torch.empty_like(query)
        swa_decode_gated(
            query,
            k,
            v,
            table,
            lengths,
            gate,
            out,
            scale=192**-0.5,
            window=512,
            query_len=query_len,
            splits=splits,
            pack=pack,
        )
        outputs.append(out)

    assert strides[0] > strides[1]
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def test_compact_summary_non_mtp_score_dispatch(monkeypatch):
    import torch
    from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse

    from vllm_sail.models.step5.ops.soft_fp8 import DirectScoresLaunch

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORES", "v0")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SCORE_DECODE", "v2")
    device = torch.device("cuda")
    adapter = Step5FlashInferSparse(device)
    if adapter._num_sms != 39:
        pytest.skip("requires the 39-SM score launch configuration")
    torch.manual_seed(217)
    pages, rows, regions = 1024, 32, 8192
    query = (torch.randn(rows, 1, 8, 256, device=device) / 8).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 1, 8, device=device)
    logical = (
        (torch.randn(pages, 8, 256, device=device) / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    table = torch.randperm(pages, device=device, dtype=torch.int32).repeat(rows, 1)
    seq = torch.linspace(2048, 65536, rows, device=device).to(torch.int32)
    slots = torch.arange(rows, device=device)
    launches = []
    submit = DirectScoresLaunch._submit

    def record(call, args, kwargs, backend, source_args=None):
        launches.append((backend, args[27]))
        return submit(call, args, kwargs, backend, source_args)

    monkeypatch.setattr(DirectScoresLaunch, "_submit", staticmethod(record))
    strided = torch.empty_strided(
        logical.shape, (1179648, 256, 1), dtype=torch.uint8, device=device
    )
    strided.copy_(logical)
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", "0")
    base, base_meta = adapter.decode_logits(
        query, weights, strided, table, regions, slots, seq, query_len=1
    )
    disabled, disabled_meta = adapter.decode_logits(
        query, weights, logical, table, regions, slots, seq, query_len=1
    )
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", "1")
    enabled_strided, enabled_strided_meta = adapter.decode_logits(
        query, weights, strided, table, regions, slots, seq, query_len=1
    )
    actual, meta = adapter.decode_logits(
        query, weights, logical, table, regions, slots, seq, query_len=1
    )
    assert launches == [("direct_baseline", 3)] * 3 + [("direct_baseline", 4)]
    written = torch.arange(regions, device=device) < base_meta.lengths[:, None]
    for scores, metadata in (
        (disabled, disabled_meta),
        (enabled_strided, enabled_strided_meta),
        (actual, meta),
    ):
        torch.testing.assert_close(metadata.lengths, base_meta.lengths, atol=0, rtol=0)
        torch.testing.assert_close(scores[written], base[written], atol=0, rtol=0)


def test_compact_summary_fp8_single_query_fused_selection(monkeypatch):
    import torch

    import vllm_sail

    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SELECTOR_PPU", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND", "native")
    vllm_sail.register_out_of_tree()
    from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_sail import _custom_ops
    from vllm_sail.patch.performance import step5_dsa_prefill

    assert step5_dsa_prefill._op_supports_extended_prepared(), (
        "prepared single-query decode is not compiled"
    )
    selector = _custom_ops.step5_dsa_decode_select_and_prepare_op()
    assert selector is not None
    torch.manual_seed(217)
    device = torch.device("cuda")
    rows, pages = 32, 1024
    query = torch.randn(rows, 16, 192, device=device, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(rows, 16, device=device, dtype=torch.bfloat16)
    values = (
        (torch.randn(pages, 1, 64, 384, device=device) / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    table = torch.stack(
        [torch.randperm(pages, device=device, dtype=torch.int32) for _ in range(rows)]
    )
    positions = torch.linspace(7, 65535, rows, device=device).long()
    active = torch.ones(rows, dtype=torch.bool, device=device)
    active[::7] = False
    positions[~active] = 0
    current = positions // 8
    scores = torch.rand(rows, 131072, device=device)
    scales = {
        "k_scale": torch.tensor(0.75, device=device),
        "v_scale": torch.tensor(1.25, device=device),
    }
    adapter = Step5FlashInferSparse(device)
    calls = []

    def record(*args):
        calls.append(True)
        return selector(*args)

    monkeypatch.setattr(
        _custom_ops, "step5_dsa_decode_select_and_prepare_op", lambda: record
    )

    def run(compact):
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", str(int(compact)))
        config = _placement(64, pages, compact, fp8=True)
        caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
        kv = caches[_MAIN_LAYERS[0]]
        kv.copy_(values)
        out = torch.empty_like(query)
        adapter.select_and_run_decode_attention(
            query,
            kv,
            scores,
            current,
            512,
            table,
            positions,
            active,
            out,
            192**-0.5,
            query_len=1,
            gate=gate,
            **scales,
        )
        return out

    expected, actual = run(False), run(True)
    assert calls == [True, True]
    assert not actual[~active].count_nonzero()
    torch.testing.assert_close(actual, expected, atol=0.00025, rtol=0.01)


@pytest.mark.parametrize("rows", list(range(32, 42)))
def test_compact_summary_single_query_swa(monkeypatch, rows):
    import torch

    import vllm_sail

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_SWA_DECODE", "1")
    vllm_sail.register_out_of_tree()
    from vllm.models.step5.nvidia.ops.swa_decode import (
        swa_decode_gated,
        swa_decode_plan,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_sail.models.step5.ops import swa_decode

    native = swa_decode._native_swa_op()
    split5 = getattr(native, "split5", None)
    assert split5 is not None, "five-way SWA split is unavailable"
    torch.manual_seed(217)
    device = torch.device("cuda")
    pages = 4096
    query = torch.randn(rows, 16, 192, device=device, dtype=torch.bfloat16) / 2
    gate = torch.randn(rows, 16, device=device, dtype=torch.bfloat16)
    lengths = torch.tensor(
        [0, 1, 63, 64, 65, 128, 511, 512, 513, 65536],
        device=device,
        dtype=torch.int32,
    ).repeat((rows + 9) // 10)[:rows]
    table = torch.stack(
        [
            torch.randperm(pages, device=device, dtype=torch.int32)[:1024]
            for _ in range(rows)
        ]
    )
    table.masked_fill_(
        torch.arange(1024, device=device)[None, :] * 64 >= lengths[:, None], -1
    )
    data = torch.randn(pages, 1, 64, 384, device=device, dtype=torch.bfloat16) / 8
    calls = []

    def record(*args):
        calls.append(args[9:11])
        return split5(*args)

    monkeypatch.setattr(
        swa_decode, "_native_swa_op", lambda: SimpleNamespace(split5=record)
    )
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    pack, splits = swa_decode_plan(rows, 1, 16, 1, sms, 512)
    outputs = []
    for compact in (False, True):
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", str(int(compact)))
        config = _placement(64, pages, compact)
        caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
        cache = caches[_MAIN_LAYERS[0]]
        cache.copy_(data)
        k, v = cache.transpose(1, 2).split(192, dim=-1)
        out = torch.empty_like(query)
        swa_decode_gated(
            query,
            k,
            v,
            table,
            lengths,
            gate,
            out,
            scale=192**-0.5,
            window=512,
            query_len=1,
            splits=splits,
            pack=pack,
        )
        outputs.append(out)
    assert calls == [(1, 5)]
    assert not outputs[1][lengths == 0].count_nonzero()
    torch.testing.assert_close(outputs[0], outputs[1], atol=0.00390625, rtol=0)


@pytest.mark.parametrize("query_len", [1, 2])
def test_compact_summary_swa_scaled_offsets(query_len):
    import torch
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_sail.models.step5.ops.swa_decode import _swa_decode_mtp

    torch.manual_seed(217)
    device = torch.device("cuda")
    rows, pages = (44 if query_len == 1 else 38), 64
    requests = rows // query_len
    query = torch.randn(rows, 16, 192, device=device, dtype=torch.bfloat16)
    gate = torch.randn(rows, 16, device=device, dtype=torch.bfloat16)
    lengths = torch.arange(requests, device=device, dtype=torch.int32) * 91
    table = torch.stack(
        [
            torch.randperm(pages, device=device, dtype=torch.int32)
            for _ in range(requests)
        ]
    )
    table.masked_fill_(
        torch.arange(pages, device=device)[None, :] * 64 >= lengths[:, None], -1
    )
    config = _placement(64, pages, True)
    caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
    cache = caches[_MAIN_LAYERS[0]]
    cache.normal_()
    key, value = cache.transpose(1, 2).split(192, dim=-1)
    expected, actual = torch.empty_like(query), torch.empty_like(query)
    for out, reuse, shift in ((expected, False, 0), (actual, True, 6)):
        _swa_decode_mtp[(rows,)](
            query,
            key,
            value,
            table,
            lengths,
            gate,
            out,
            192**-0.5,
            *query.stride()[:2],
            *key.stride()[:2],
            *value.stride()[:2],
            table.stride(0),
            lengths.stride(0),
            *gate.stride(),
            *out.stride()[:2],
            query_len,
            64,
            1,
            256,
            reuse,
            False,
            shift,
            num_warps=4,
        )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [32, 34, 36, 38])
def test_compact_summary_small_q2_swa(monkeypatch, rows):
    import torch

    import vllm_sail

    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_SWA_DECODE", "1")
    vllm_sail.register_out_of_tree()
    from vllm.models.step5.nvidia.ops.swa_decode import (
        swa_decode_gated,
        swa_decode_plan,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    from vllm_sail.models.step5.ops import swa_decode

    torch.manual_seed(217)
    device = torch.device("cuda")
    pages, requests = 64, rows // 2
    query = torch.randn(rows, 16, 192, device=device, dtype=torch.bfloat16) / 2
    gate = torch.randn(rows, 16, device=device, dtype=torch.bfloat16)
    lengths = torch.arange(requests, device=device, dtype=torch.int32) * 91 + 2
    table = torch.stack(
        [
            torch.randperm(pages, device=device, dtype=torch.int32)
            for _ in range(requests)
        ]
    )
    table.masked_fill_(
        torch.arange(pages, device=device)[None, :] * 64 >= lengths[:, None], -1
    )
    data = torch.randn(pages, 1, 64, 384, device=device, dtype=torch.bfloat16) / 8
    run = swa_decode.run_mtp_swa
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["pack"])
        return run(*args, **kwargs)

    monkeypatch.setattr(swa_decode, "run_mtp_swa", record)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    pack, splits = swa_decode_plan(rows, 1, 16, 2, sms, 512)
    outputs = []
    for compact in (False, True):
        monkeypatch.setenv("VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY", str(int(compact)))
        config = _placement(64, pages, compact)
        caches = allocate_kv_cache(config, device, KVCacheLayout.BLNHC)
        cache = caches[_MAIN_LAYERS[0]]
        cache.copy_(data)
        k, v = cache.transpose(1, 2).split(192, dim=-1)
        out = torch.empty_like(query)
        swa_decode_gated(
            query,
            k,
            v,
            table,
            lengths,
            gate,
            out,
            scale=192**-0.5,
            window=512,
            query_len=2,
            splits=splits,
            pack=pack,
        )
        outputs.append(out)
    assert calls == [1]
    torch.testing.assert_close(outputs[0], outputs[1], atol=0.00390625, rtol=0)
