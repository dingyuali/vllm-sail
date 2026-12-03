# SPDX-License-Identifier: Apache-2.0
import weakref
from abc import ABC, abstractmethod
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function
from vllm_sail import envs
from vllm_sail.models.step5.expert_layout import (
    build_ep64_layout,
    build_replica_table,
    remap_topk_ids,
)

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rank,first_copy", [(0, 0), (4, 192), (63, 0)])
def test_remap_preserves_logical_experts_and_padding(dtype, rank, first_copy):
    layout = build_ep64_layout()
    table = torch.tensor(build_replica_table(layout))
    ids = torch.tensor([[0, 31, 32, 351, -1]] * 2, dtype=dtype)
    mapped = remap_topk_ids(ids, table, rank)
    assert mapped[:, 0].tolist() == [first_copy, 192 - first_copy]
    assert mapped[:, 2:].tolist() == [[1, 383, -1]] * 2
    assert mapped.dtype == dtype
    assert ids.tolist() == [[0, 31, 32, 351, -1]] * 2
    for row in mapped.tolist():
        assert [layout[x] if x >= 0 else -1 for x in row] == [0, 31, 32, 351, -1]
    assert remap_topk_ids(ids[:0], table, rank).shape == (0, 5)


@pytest.mark.parametrize("tokens_per_dp", [1, 5])
def test_sp_sharded_small_batches_use_both_replicas(
    upstream_source_root, tokens_per_dp
):
    state = NS(tp_rank=0)
    scope = dict(
        torch=torch,
        get_tensor_model_parallel_world_size=lambda: 4,
        get_tensor_model_parallel_rank=lambda: state.tp_rank,
    )
    source = upstream_source_root / "vllm/models/common/ops/sequence_parallel.py"
    shard = function(source, "sp_shard", scope)
    mask = function(source, "sp_padding_mask", scope)
    layout = build_ep64_layout()
    table = torch.tensor(build_replica_table(layout))
    logical = torch.tensor([0, 1, 2, 3, 4, 5, 32, 351])
    routes = logical.repeat(tokens_per_dp, 1)
    selected = []
    for rank in range(64):
        state.tp_rank = rank % 4
        local = shard(routes)
        padding = mask(None, routes)
        local = local.masked_fill(padding[:, None], -1)
        mapped = remap_topk_ids(local, table, rank)
        assert torch.equal(mapped[padding], local[padding])
        selected.extend(mapped[~padding, 0].tolist())
        for row in mapped[~padding].tolist():
            assert [layout[x] for x in row] == logical.tolist()
    assert selected.count(0) == selected.count(192) == 8 * tokens_per_dp


@pytest.mark.ppu
@pytest.mark.cap89
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [1, 257])
def test_ppu_remap_matches_torch_without_intermediate_aten_ops(dtype, rows):
    from torch.utils._python_dispatch import TorchDispatchMode
    from vllm.platforms import current_platform

    assert current_platform.is_ppu()
    table = torch.tensor(build_replica_table(build_ep64_layout()))
    ids = (torch.arange(rows * 8, dtype=dtype).remainder(360) - 8).reshape(rows, 8)
    expected = remap_topk_ids(ids, table, 4)
    device_table = torch.cat((table[:1], table)).to("cuda")[1:]
    device_ids = (
        torch.cat((ids.new_zeros(1), ids.flatten())).to("cuda")[1:].view_as(ids)
    )
    intermediate_ops = []

    class RecordIntermediates(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func not in (
                torch.ops.aten.empty_like.default,
                torch.ops.aten.empty.memory_format,
            ):
                intermediate_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    with RecordIntermediates():
        actual = remap_topk_ids(device_ids, device_table, 4)
    torch.testing.assert_close(actual.cpu(), expected)
    torch.testing.assert_close(device_ids.cpu(), ids)
    assert not intermediate_ops
    torch.testing.assert_close(
        remap_topk_ids(device_ids[:, ::2], device_table, 4).cpu(), expected[:, ::2]
    )
    empty_ids = device_ids[:0]
    with RecordIntermediates():
        empty = remap_topk_ids(empty_ids, device_table, 4)
    assert empty.shape == (0, 8) and empty.dtype == dtype
    assert not intermediate_ops


@pytest.mark.ppu
@pytest.mark.cap89
def test_ppu_remap_replay_reads_new_ids_and_masks_out_of_range():
    from vllm.platforms import current_platform

    assert current_platform.is_ppu()
    table = torch.tensor(build_replica_table(build_ep64_layout()), device="cuda")
    ids = torch.zeros((1, 8), dtype=torch.int64, device="cuda")
    remap_topk_ids(ids, table, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = remap_topk_ids(ids, table, 4)
    ids.copy_(torch.tensor([[0, 31, 32, 351, -7, 352, 383, 2**32 + 1]]))
    graph.replay()
    assert actual.tolist() == [[192, 378, 1, 383, -1, -1, -1, -1]]


def test_router_captures_logical_ids_before_static_mapping(upstream_source_root):
    scope = dict(torch=torch, ABC=ABC, abstractmethod=abstractmethod)
    path = upstream_source_root / "vllm/model_executor/layers/fused_moe/router"
    scope["FusedMoERouter"] = function(
        path / "fused_moe_router.py", "FusedMoERouter", scope
    )
    base = function(path / "base_router.py", "BaseRouter", scope)
    scope.update(BaseRouter=base, remap_topk_ids=remap_topk_ids)
    replica = function(
        "vllm_sail/models/step5/static_experts.py", "Step5StaticReplicaRouter", scope
    )

    class Logical(base):
        @property
        def routing_method_type(self):
            return "simulated"

        @property
        def kernel_routing_method_type(self):
            return "sigmoid"

        def _compute_routing(self, states, logits, indices_type, *, input_ids=None):
            weights, ids = logits.topk(1, dim=1)
            return weights, ids

    router = replica(Logical(top_k=1, global_num_experts=352), 0)
    owner = torch.nn.Module()
    owner.register_buffer(
        "static_replica_table", torch.tensor(build_replica_table(build_ep64_layout()))
    )
    router.experts_ref = weakref.ref(owner)
    captured = []
    router.set_capture_fn(lambda ids: captured.append(ids.clone()))
    logits = torch.zeros(2, 352)
    logits[:, 0] = 1
    weights, ids = router.select_experts(torch.zeros(2, 1), logits, torch.int32)
    assert captured[0].tolist() == [[0], [0]]
    assert ids.tolist() == [[0], [192]] and ids.dtype == torch.int32
    assert weights.tolist() == [[1.0], [1.0]]
    assert not router.supports_monolithic_kernels


@pytest.fixture
def cpu_megamoe(monkeypatch, modules):
    from vllm_sail.utils.deep_gemm_mega import MEGA_MOE_FORMATS

    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "32")
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_MMA_TYPE", "mxf4xmxf4")

    class Mxfp4:
        pass

    modules("vllm.model_executor.layers.quantization.mxfp4", Mxfp4Config=Mxfp4)
    modules(
        "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
        CompressedTensorsConfig=type("CompressedTensorsConfig", (), {}),
    )
    modules(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe",
        MEGA_MOE_MXFP4="MXFP4",
    )
    scope = dict(
        torch=torch,
        envs=envs,
        sail_envs=envs,
        _FP8_CHANNELWISE="fp8_channelwise",
        _INT8_CHANNELWISE="int8_channelwise",
        DeepGemmMegaMoEExperts=torch.nn.Module,
        MEGA_MOE_MXFP4="MXFP4",
        MEGA_MOE_FORMATS=MEGA_MOE_FORMATS,
        EplbLayerState=NS,
        set_weight_attrs=lambda p, attrs: p.__dict__.update(attrs),
        check_mega_moe_supported=lambda *args: None,
        SimpleNamespace=NS,
        get_ep_group=lambda: NS(device_group=NS(size=lambda: 64, rank=lambda: 63)),
        _MegaMoEMethod=NS,
        build_ep64_layout=build_ep64_layout,
        build_replica_table=build_replica_table,
        remap_topk_ids=remap_topk_ids,
    )
    scope["PPUDeepGemmMegaMoEExperts"] = function(
        "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_mega_moe.py",
        "PPUDeepGemmMegaMoEExperts",
        scope,
    )
    cls = function(
        "vllm_sail/models/step5/mega_moe.py", "PPUStep5MegaMoEExperts", scope
    )
    config = NS(
        parallel_config=NS(
            enable_expert_parallel=True,
            enable_eplb=False,
            eplb_config=NS(num_redundant_experts=0),
            enable_dbo=False,
            data_parallel_size=16,
            tensor_parallel_size=4,
        ),
        scheduler_config=NS(max_num_batched_tokens=32),
        compilation_config=NS(static_forward_context={}),
        kv_transfer_config=None,
        speculative_config=None,
    )
    return cls(
        config,
        num_experts=352,
        top_k=8,
        hidden_size=64,
        intermediate_size=64,
        quant_config=Mxfp4(),
        activation="swiglustep",
        activation_clamp=7.0,
        prefix="model.layers.3.moe.experts",
    )


def test_megamoe_full_logical_bank_loads_rank63_weights_and_scales(cpu_megamoe):
    layer = cpu_megamoe
    assert (layer.num_experts, layer.num_local_experts, layer.num_logical_experts) == (
        384,
        6,
        352,
    )
    w13 = (
        torch.arange(352)
        .remainder(256)
        .to(torch.uint8)[:, None, None]
        .expand(352, 128, 32)
        .clone()
    )
    s13 = (
        torch.arange(352)
        .remainder(7)
        .add(120)
        .to(torch.uint8)[:, None, None]
        .expand(352, 128, 2)
        .clone()
    )
    for name, bank, shape in (
        ("w13_weight", w13, (128, 32)),
        ("w2_weight", w13[:, :64].clone(), (64, 32)),
        ("w13_weight_scale", s13, (128, 2)),
        ("w2_weight_scale", s13[:, :64].clone(), (64, 2)),
    ):
        layer.weight_loader(getattr(layer, name), bank)
        for local, logical in enumerate((31, 347, 348, 349, 350, 351)):
            actual = (
                getattr(layer, name)[local].flatten().view(torch.uint8).reshape(shape)
            )
            assert torch.equal(actual, bank[logical])
    with pytest.raises(ValueError, match="logical"):
        layer.weight_loader(layer.w13_weight, w13[:6])
