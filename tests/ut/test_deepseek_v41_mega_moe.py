# SPDX-License-Identifier: Apache-2.0
"""V4.1 integration contracts; CPU tests never import torch or vLLM."""

import ast
import importlib
import inspect
import json
import sys
from types import SimpleNamespace

import pytest

from tests.support.modules import load_patch
from tests.support.source import ROOT, definition, function

_MEGAMOE_IMPL_MODULE = (
    "vllm_sail.model_executor.layers.fused_moe.experts.deep_gemm_mega_moe"
)
_MEGAMOE_IMPL = ROOT / (_MEGAMOE_IMPL_MODULE.replace(".", "/") + ".py")
_MEGAMOE_PATCH = ROOT / "vllm_sail/patch/enhancement/mega_moe.py"
_MEGAMOE_API = ROOT / "vllm_sail/utils/deep_gemm_mega.py"
_MEGAMOE_MODEL = "vllm.models.deepseek_v4.nvidia.model"
_MEGAMOE_PROVIDER = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
_MEGAMOE_EXPERTS = _MEGAMOE_PROVIDER.replace(".", "/") + ".py"
_MEGAMOE_GATE_PROVIDER = "vllm.utils.deep_gemm"
_KIMI_MODEL = "vllm.models.kimi_k3.nvidia.model"
_MINIMAX_MODEL = "vllm.models.minimax_m3.nvidia.model"
_MEGAMOE_CLASS = "PPUDeepGemmMegaMoEExperts"
_MEGAMOE_COMMON_APIS = (
    "get_symm_buffer_for_mega_moe",
    "mega_moe_pre_dispatch",
)
_MEGAMOE_MODE_APIS = {
    "mxf4xmxf4": ("fp4_fp4_mega_moe",),
    "fp8xmxfp4": ("fp8_fp4_mega_moe", "transform_weights_for_w4a8_mega_moe"),
    "bf16xmxfp4": ("bf16_fp4_mega_moe", "transform_weights_for_w4a16_mega_moe"),
}


@pytest.fixture
def megamoe_patch(modules):
    class NativeExperts:
        pass

    class PPUExperts(NativeExperts):
        pass

    class MoE:
        def forward(self):
            return "native forward"

        def _init_mega_moe_experts(self):
            self.experts = model.DeepGemmMegaMoEExperts()

    def native_gate(*args, **kwargs):
        return "native gate"

    platform = SimpleNamespace(ppu=True)
    platform.is_ppu = lambda: platform.ppu
    platform.is_device_capability = lambda capability: capability == 89
    modules("vllm.platforms", current_platform=platform)
    provider = modules(_MEGAMOE_PROVIDER, DeepGemmMegaMoEExperts=NativeExperts)
    gate_provider = modules(_MEGAMOE_GATE_PROVIDER, bf16_mega_gate=native_gate)
    model = modules(
        _MEGAMOE_MODEL,
        DeepseekV4MoE=MoE,
        DeepGemmMegaMoEExperts=NativeExperts,
        bf16_mega_gate=native_gate,
    )
    modules(_MEGAMOE_IMPL_MODULE, PPUDeepGemmMegaMoEExperts=PPUExperts)
    from contextlib import nullcontext

    class Mxfp4Config:
        ignored_layers = []
        packed_modules_mapping = {}

    class Step5MoE:
        def __init__(self, config, **kwargs):
            self.config, self.kwargs = config, kwargs

    def fused_factory(**kwargs):
        return SimpleNamespace(fallback=True, kwargs=kwargs)

    modules("vllm.config", set_current_vllm_config=nullcontext)
    modules("vllm.model_executor.layers.fused_moe", FusedMoEFactory=fused_factory)
    modules("vllm.model_executor.layers.quantization.mxfp4", Mxfp4Config=Mxfp4Config)
    modules(
        "vllm.model_executor.layers.quantization.utils.quant_utils",
        is_layer_skipped=lambda prefix, ignored_layers, fused_mapping: any(
            name.startswith(prefix + ".") for name in ignored_layers
        ),
    )
    step5 = modules(
        "vllm.models.step5.nvidia.mega_moe",
        Step5MegaMoE=Step5MoE,
        Step5MegaMoEExperts=NativeExperts,
    )

    class Step5Outer:
        def __init__(self, vllm_config, prefix=""):
            self.ep_size = getattr(vllm_config, "ep_size", 32)
            self.experts = getattr(vllm_config, "experts", None)
            self.n_logical_experts = self.n_routed_experts = 352
            self.n_physical_experts = 352
            self.n_local_physical_experts = 352 // self.ep_size
            self.n_redundant_experts = 0
            self.enable_eplb = False

    class Step5Model:
        def load_weights(self, weights):
            return set(weights)

    step5_model = modules(
        "vllm.models.step5.nvidia.model",
        _step5_use_sequence_parallel=lambda config: False,
        Step5MoE=Step5Outer,
        Step5Model=Step5Model,
    )
    modules("torch", float32="fp32")
    modules(
        "vllm_sail.models.step5.mega_moe",
        PPUStep5MegaMoEExperts=PPUExperts,
        PPUStep5BF16MoERunner=Step5MoE,
    )
    return SimpleNamespace(
        step5=step5,
        step5_model=step5_model,
        quant_cls=Mxfp4Config,
        platform=platform,
        model=model,
        native=NativeExperts,
        ppu=PPUExperts,
        provider=provider,
        gate_provider=gate_provider,
        native_gate=native_gate,
        original_init=MoE._init_mega_moe_experts,
        original_forward=MoE.forward,
        patch=load_patch(_MEGAMOE_PATCH),
    )


def test_megamoe_redirects_provider_and_preloaded_models(megamoe_patch, modules):
    harness = megamoe_patch
    kimi = modules(_KIMI_MODEL, DeepGemmMegaMoEExperts=harness.native)
    minimax = modules(_MINIMAX_MODEL, DeepGemmMegaMoEExperts=harness.native)
    harness.patch.install()
    harness.patch.install()

    for owner in (harness.provider, harness.model, kimi, minimax):
        assert owner.DeepGemmMegaMoEExperts is harness.ppu
    assert harness.model.DeepseekV4MoE._init_mega_moe_experts is harness.original_init
    assert harness.model.DeepseekV4MoE.forward is harness.original_forward
    moe = harness.model.DeepseekV4MoE()
    moe._init_mega_moe_experts()
    assert type(moe.experts) is harness.ppu
    assert moe.forward() == "native forward"


@pytest.mark.parametrize("pp", [1, 2])
def test_step5_megamoe_enables_stage_local_sp_with_pp(megamoe_patch, pp):
    """PP boundaries pass full tensors; SP runs per stage, PP=1 no longer required."""
    h = megamoe_patch
    h.patch.install()
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            tensor_parallel_size=4,
            enable_expert_parallel=True,
        ),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
    )
    target = "vllm.models.step5.nvidia.mega_moe.Step5MegaMoEExperts"
    assert h.step5.Step5MegaMoEExperts is h.ppu
    assert h.ppu.__vllm_sail_patch__[target] is h.native
    h.patch.install()
    with pytest.raises(RuntimeError, match="already patched"):
        h.patch._install_step5()
    assert h.step5_model._step5_use_sequence_parallel(config)
    config.kernel_config.moe_backend = "auto"
    assert not h.step5_model._step5_use_sequence_parallel(config)


@pytest.mark.parametrize(
    "backend,model_sp,supported_sp,moe_sp",
    [
        ("deepep_low_latency", True, True, True),
        ("deepep_low_latency", False, True, False),
        ("deepep_low_latency", True, False, False),
        ("allgather_reducescatter", True, True, False),
        ("deepep_high_throughput", True, True, False),
    ],
)
def test_step5_megamoe_preserves_bf16_tail_and_parameter_prefix(
    megamoe_patch, backend, model_sp, supported_sp, moe_sp
):
    """Only supported LL tails retain their input shards; other backends stay replicated."""
    h = megamoe_patch
    h.patch.install()
    quant = h.quant_cls()
    quant.ignored_layers = ["model.layers.88.moe.experts.w13_weight"]
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        parallel_config=SimpleNamespace(
            all2all_backend=backend, use_sequence_parallel_moe=supported_sp
        ),
    )
    kwargs = dict(
        num_experts=256,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2048,
        quant_config=quant,
        prefix="model.layers.88.moe.experts",
        sequence_parallel=model_sp,
        activation="swiglustep",
        activation_clamp=7.0,
        renormalize=True,
        scoring_func="sigmoid",
        e_score_correction_bias=object(),
        routed_scaling_factor=2.5,
    )
    result = h.step5.Step5MegaMoE(config, **kwargs)
    assert result.fallback
    assert result.kwargs["prefix"] == kwargs["prefix"]
    assert result.kwargs["quant_config"] is None
    assert result.kwargs["is_sequence_parallel"] is moe_sp
    assert result.kwargs["runner_args"] == {"sequence_parallel": model_sp}
    assert result.kwargs["reduce_results"]
    assert result.kwargs["router_logits_dtype"] == "fp32"
    assert result.kwargs["skip_padding"] is False
    assert result.kwargs["runner_cls"] is not None
    for name, value in kwargs.items():
        if name not in {"quant_config", "activation_clamp", "sequence_parallel"}:
            assert result.kwargs[name] is value
    assert config.kernel_config.moe_backend == "deep_gemm_mega_moe"
    kwargs["prefix"] = "model.layers.3.moe.experts"
    result = h.step5.Step5MegaMoE(config, **kwargs)
    assert result.kwargs == kwargs


@pytest.mark.parametrize(
    "static,capability,overlap,ultra,fuse_router",
    [
        (0, 80, True, False, True),
        (0, 89, False, False, False),
        (0, 89, True, False, False),
        (32, 89, False, True, True),
    ],
)
def test_step5_enhancement_and_performance_install_together(
    megamoe_patch, modules, monkeypatch, static, capability, overlap, ultra, fuse_router
):
    h = megamoe_patch
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", str(static))
    monkeypatch.setenv("VLLM_SAIL_STEP5_MEGA_MOE_OVERLAP", str(int(overlap)))
    monkeypatch.setenv("VLLM_SAIL_MEGA_MOE_ULTRA_EP", str(int(ultra)))
    monkeypatch.setenv("VLLM_SAIL_STEP5_FUSED_ROUTER", str(int(fuse_router)))
    h.platform.is_device_capability = lambda requested: requested == capability
    modules("vllm.envs", VLLM_BATCH_INVARIANT=False, VLLM_MOE_SKIP_PADDING=False)
    modules(
        "vllm.model_executor.layers.fused_moe.router.routing_simulator_router",
        RoutingSimulatorRouter=type("RoutingSimulatorRouter", (), {}),
    )
    modules(
        "vllm.forward_context",
        get_forward_context=lambda: None,
        is_forward_context_available=lambda: False,
    )
    modules(
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
        vllm_topk_sigmoid=lambda *args, **kwargs: None,
    )
    modules(
        "vllm_sail.models.step5.ops.fused_router",
        _reduce_router_kernel=object(),
        register_ops=lambda: None,
    )
    modules("vllm_sail.models.step5.mega_moe_dispatch", register_ops=lambda: None)

    class Target:
        def load_weights(self, weights):
            return set(weights)

    class Shared:
        pass

    monkeypatch.setattr(h.step5_model, "Step5ForCausalLM", Target, raising=False)
    original_init = h.step5_model.Step5MoE.__init__

    def init(self, config, prefix=""):
        original_init(self, config, prefix)
        self.share_expert = Shared()
        self.use_sequence_parallel = True

    monkeypatch.setattr(h.step5_model.Step5MoE, "__init__", init)
    monkeypatch.setattr(
        h.step5_model.Step5MoE, "forward", lambda *args: "original", raising=False
    )
    h.patch.install()
    constructor = h.step5_model.Step5MoE.__init__
    performance = load_patch("vllm_sail/patch/performance/step5_fused_router.py")
    performance.install()
    assert h.step5_model.Step5MoE.__init__ is constructor
    routed = h.ppu()
    routed.num_experts = 384 if static else 352
    routed.num_logical_experts = 352
    routed.num_local_experts = 6 if static else 11
    outer = h.step5_model.Step5MoE(
        SimpleNamespace(
            ep_size=64 if static else 32,
            experts=SimpleNamespace(routed_experts=routed),
        )
    )
    if capability == 89 and (overlap or ultra):
        assert routed._sail_shared_expert() is outer.share_expert
        assert routed._sail_sequence_parallel is True
    else:
        assert not hasattr(routed, "_sail_shared_expert")
    assert (
        outer.n_physical_experts,
        outer.n_local_physical_experts,
        outer.n_redundant_experts,
    ) == ((384, 6, 32) if static else (352, 11, 0))


def test_static_bf16_factory_receives_physical_allocation_and_logical_router(
    megamoe_patch,
    modules,
    monkeypatch,
):
    monkeypatch.setenv("VLLM_SAIL_STEP5_STATIC_REDUNDANT_EXPERTS", "32")
    h = megamoe_patch
    h.patch.install()
    router = object()
    bound = []

    def static_kwargs(kwargs):
        assert kwargs["num_experts"] == 352
        return dict(num_experts=384, router=router)

    modules(
        "vllm_sail.models.step5.static_experts",
        static_bf16_kwargs=static_kwargs,
        bind_static_router=lambda runner: bound.append(runner) or runner,
    )
    quant = h.quant_cls()
    quant.ignored_layers = ["model.layers.88.moe.experts.w13_weight"]
    result = h.step5.Step5MegaMoE(
        SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
            parallel_config=SimpleNamespace(
                all2all_backend="deepep_low_latency", use_sequence_parallel_moe=True
            ),
        ),
        num_experts=352,
        quant_config=quant,
        prefix="model.layers.88.moe.experts",
        sequence_parallel=True,
        activation_clamp=7.0,
    )
    assert result.kwargs["num_experts"] == 384
    assert result.kwargs["router"] is router
    assert bound == [result]
    assert result.kwargs["is_sequence_parallel"] is True


class _TailRows:
    dtype = "bf16"

    def __init__(self, values):
        self.values = list(values)
        self.shape = (len(self.values), 1)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index = index[0]
        return _TailRows(self.values[index])

    def to(self, dtype):
        return self

    def flatten(self):
        return self

    def bool(self):
        return self

    def masked_fill(self, mask, value):
        return _TailRows(
            value if padded else row
            for row, padded in zip(self.values, mask.values, strict=True)
        )


@pytest.mark.parametrize(
    "moe_sp,with_padding,raises,counts",
    [
        (True, True, False, (1, 6)),
        (False, True, False, (1, 6)),
        (True, False, True, (96, 96)),
        (False, True, True, (1, 6)),
        (True, True, False, (0, 0)),
        (False, False, False, (0, 0)),
    ],
)
def test_step5_bf16_runner_keeps_ll_shards_and_restores_context(
    moe_sp, with_padding, raises, counts
):
    """SP skips the layout round-trip and routes only its local mask and DP counts."""
    from contextlib import contextmanager, nullcontext
    from copy import copy

    import numpy as np

    rows = (counts[1] + 3) // 4
    hidden = _TailRows(range(rows))
    mask = _TailRows(i == rows - 1 for i in range(rows))
    metadata = SimpleNamespace(
        num_tokens_across_dp_cpu=np.array(counts), local_sizes=None
    )
    original = SimpleNamespace(is_padding=_TailRows([True] * 96), dp_metadata=metadata)
    state = {"context": original}
    calls = []

    @contextmanager
    def override(context):
        old = state["context"]
        state["context"] = context
        try:
            yield
        finally:
            state["context"] = old

    def gather(x):
        calls.append("gather")
        return _TailRows(x.values * 4)

    def shard(x):
        calls.append("shard")
        return _TailRows(x.values[rows : 2 * rows])

    class Runner:
        def __init__(self, *, moe_config, router):
            self.moe_config = moe_config
            self.router = router

        def forward(self, x, logits):
            current = state["context"]
            assert x.shape == logits.shape
            assert x.shape[0] == (rows if moe_sp else rows * 4)
            if moe_sp:
                assert x is hidden and logits is hidden
                assert current.dp_metadata is metadata
                assert current.is_padding is (mask if with_padding else None)
            else:
                aligned = [((c + 3) // 4) * 4 for c in counts]
                assert current.dp_metadata.num_tokens_across_dp_cpu.tolist() == aligned
                assert current.dp_metadata is not metadata
                if with_padding:
                    assert current.is_padding.values == mask.values * 4
                else:
                    assert current.is_padding is None
            if raises:
                raise RuntimeError("tail compute failed")
            return _TailRows(v + 10 for v in x.values)

    namespace = dict(
        MoERunner=Runner,
        RoutingSimulatorRouter=type("RoutingSimulatorRouter", (), {}),
        copy=copy,
        nullcontext=nullcontext,
        get_forward_context=lambda: state["context"],
        is_forward_context_available=lambda: True,
        override_forward_context=override,
        get_tensor_model_parallel_world_size=lambda: 4,
        sp_all_gather=gather,
        sp_shard=shard,
    )
    cls = function(
        "vllm_sail/models/step5/mega_moe.py", "PPUStep5BF16MoERunner", namespace
    )
    runner = cls(
        sequence_parallel=True,
        moe_config=SimpleNamespace(is_sequence_parallel=moe_sp),
        router=object(),
    )
    if raises:
        with pytest.raises(RuntimeError, match="tail compute failed"):
            runner.forward(hidden, hidden, padding=mask if with_padding else None)
    else:
        output = runner.forward(hidden, hidden, padding=mask if with_padding else None)
        expected = [
            0 if with_padding and i == rows - 1 else i + 10 for i in range(rows)
        ]
        assert output.values == expected
    assert state["context"] is original
    assert original.is_padding.values == [True] * 96
    assert metadata.num_tokens_across_dp_cpu.tolist() == list(counts)
    assert metadata.local_sizes is None
    assert calls == (
        []
        if moe_sp
        else ["gather"] * (3 if with_padding else 2) + ([] if raises else ["shard"])
    )


def test_megamoe_redirects_late_imports_and_preserves_other_bindings(
    megamoe_patch, modules
):
    harness = megamoe_patch
    other_experts = object()
    kimi = modules(_KIMI_MODEL, DeepGemmMegaMoEExperts=other_experts)
    harness.patch.install()

    minimax = modules(_MINIMAX_MODEL)
    exec(f"from {_MEGAMOE_PROVIDER} import DeepGemmMegaMoEExperts", vars(minimax))
    assert minimax.DeepGemmMegaMoEExperts is harness.ppu
    assert kimi.DeepGemmMegaMoEExperts is other_experts


def test_megamoe_leaves_native_gate_unmodified(megamoe_patch):
    harness = megamoe_patch
    harness.patch.install()

    assert harness.gate_provider.bf16_mega_gate is harness.native_gate
    assert harness.model.bf16_mega_gate is harness.native_gate


def test_megamoe_leaves_non_ppu_unmodified(megamoe_patch, monkeypatch):
    harness = megamoe_patch
    harness.platform.ppu = False
    monkeypatch.setitem(sys.modules, _MEGAMOE_IMPL_MODULE, None)
    harness.patch.install()

    assert harness.provider.DeepGemmMegaMoEExperts is harness.native
    assert harness.model.DeepGemmMegaMoEExperts is harness.native
    assert harness.gate_provider.bf16_mega_gate is harness.native_gate
    assert harness.model.bf16_mega_gate is harness.native_gate


def test_megamoe_inherits_native_expert_mapping_and_eplb_interfaces():
    local = definition(_MEGAMOE_IMPL, _MEGAMOE_CLASS)
    assert [ast.unparse(base) for base in local.bases] == ["DeepGemmMegaMoEExperts"]
    local_methods = {
        node.name for node in local.body if isinstance(node, ast.FunctionDef)
    }
    assert not local_methods.intersection(
        {
            "_map_global_expert_id",
            "set_eplb_state",
            "get_expert_weights",
            "update_expert_map",
            "has_fused_shared_experts",
            "layer_id",
        }
    )


@pytest.mark.upstream_source
def test_megamoe_targets_and_inherited_interfaces_exist_in_main(upstream_source_root):
    upstream_model = upstream_source_root / "vllm/models/deepseek_v4/nvidia/model.py"
    for name in (
        "_map_global_expert_id",
        "set_eplb_state",
        "get_expert_weights",
        "update_expert_map",
        "has_fused_shared_experts",
        "layer_id",
    ):
        definition(
            upstream_source_root / _MEGAMOE_EXPERTS, f"DeepGemmMegaMoEExperts.{name}"
        )
    definition(upstream_model, "DeepseekV4MoE._init_mega_moe_experts")


@pytest.mark.upstream_source
@pytest.mark.parametrize("method", ["__init__", "forward", "weight_loader"])
def test_megamoe_signatures_accept_upstream_keywords(upstream_source_root, method):
    upstream = function(
        upstream_source_root / _MEGAMOE_EXPERTS,
        f"DeepGemmMegaMoEExperts.{method}",
        {},
    )
    local = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.{method}", {})
    offered = inspect.signature(upstream)
    accepted = inspect.signature(local)
    keyword_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    for include_defaults in (False, True):
        kwargs = {
            name: object()
            for name, param in offered.parameters.items()
            if param.kind in keyword_kinds
            and (include_defaults or param.default is inspect.Parameter.empty)
        }
        accepted.bind(**kwargs)
    for kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        if any(param.kind == kind for param in offered.parameters.values()):
            assert any(param.kind == kind for param in accepted.parameters.values())


@pytest.fixture
def megamoe_loader():
    loader = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.weight_loader", {})

    def prepare(local_ids):
        mapped, indexed, loaded = [], [], []
        slots = {slot: object() for slot in local_ids}

        class Data:
            def __getitem__(self, slot):
                indexed.append(slot)
                return slots[slot]

        def map_expert(expert_id):
            mapped.append(expert_id)
            return local_ids

        expert = SimpleNamespace(
            _map_global_expert_id=map_expert,
            _load_weight=lambda *args: loaded.append(args),
        )
        return SimpleNamespace(
            loader=loader,
            expert=expert,
            param=SimpleNamespace(data=Data()),
            mapped=mapped,
            indexed=indexed,
            loaded=loaded,
            slots=slots,
        )

    return prepare


@pytest.mark.parametrize("shard_id", ["w1", "w3", "w2"])
@pytest.mark.parametrize("is_scale", [False, True])
@pytest.mark.parametrize("local_ids", [(0, 4), ()], ids=["replicas", "nonlocal"])
@pytest.mark.parametrize("return_success", [False, None, True])
def test_megamoe_weight_loader_routes_replicas_and_skips_nonlocal(
    megamoe_loader, shard_id, is_scale, local_ids, return_success
):
    harness = megamoe_loader(local_ids)
    bank = "w2" if shard_id == "w2" else "w13"
    weight_name = f"model.layers.3.ffn.experts.{bank}_weight"
    if is_scale:
        weight_name += "_scale"
    source = object()
    result = harness.loader(
        harness.expert,
        param=harness.param,
        loaded_weight=source,
        weight_name=weight_name,
        shard_id=shard_id,
        expert_id=2,
        return_success=return_success,
    )
    assert result is (bool(local_ids) if return_success else None)
    assert harness.mapped == [2]
    assert harness.indexed == list(local_ids)
    assert harness.loaded == [
        (harness.slots[slot], source, shard_id, is_scale) for slot in local_ids
    ]


@pytest.mark.parametrize(
    "shard_id,wrong_bank", [("w1", "w2"), ("w3", "w2"), ("w2", "w13")]
)
@pytest.mark.parametrize("return_success", [False, True])
def test_megamoe_weight_loader_skips_mismatched_parameter_bank(
    megamoe_loader, shard_id, wrong_bank, return_success
):
    harness = megamoe_loader((0, 4))
    result = harness.loader(
        harness.expert,
        harness.param,
        object(),
        f"{wrong_bank}_weight",
        shard_id,
        2,
        return_success=return_success,
    )
    assert result is (False if return_success else None)
    assert harness.indexed == harness.loaded == []


def test_megamoe_weight_loader_defaults_to_none_and_rejects_unknown_shards(
    megamoe_loader,
):
    harness = megamoe_loader((0,))
    result = harness.loader(
        harness.expert, harness.param, object(), "w2_weight", "w2", 2
    )
    assert result is None
    assert harness.indexed == [0]
    harness.indexed.clear()
    harness.loaded.clear()
    with pytest.raises(ValueError, match="Unsupported expert shard id"):
        harness.loader(harness.expert, harness.param, object(), "w13_weight", "w9", 2)
    assert harness.indexed == harness.loaded == []


@pytest.mark.upstream_source
@pytest.mark.parametrize(
    "start,end,logical_id,local_ids",
    [(6, 12, 2, (0, 4)), (6, 12, 0, (2,)), (8, 10, 2, ())],
    ids=["redundant-replicas", "offset-slot", "nonlocal"],
)
def test_megamoe_weight_loader_uses_upstream_logical_to_physical_map(
    megamoe_loader, upstream_source_root, start, end, logical_id, local_ids
):
    harness = megamoe_loader(local_ids)
    mapping = function(
        upstream_source_root / _MEGAMOE_EXPERTS,
        "DeepGemmMegaMoEExperts._map_global_expert_id",
        {},
    )
    harness.expert.__dict__.update(
        experts_start_idx=start, experts_end_idx=end, num_logical_experts=4
    )
    harness.expert._map_global_expert_id = lambda expert_id: mapping(
        harness.expert, expert_id
    )
    source = object()
    result = harness.loader(
        harness.expert,
        harness.param,
        source,
        "w13_weight",
        "w1",
        logical_id,
        return_success=True,
    )
    assert result is bool(local_ids)
    assert harness.indexed == list(local_ids)
    assert harness.loaded == [
        (harness.slots[slot], source, "w1", False) for slot in local_ids
    ]


@pytest.fixture
def megamoe_api_module(monkeypatch):
    calls = []
    original_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name == "deep_gemm.mega":
            calls.append(name)
            raise ImportError("DeepGEMM is not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    for name in ("deep_gemm", "torch", "vllm"):
        monkeypatch.setitem(sys.modules, name, None)
    module = load_patch(_MEGAMOE_API)
    assert calls == []
    return module, calls


def test_megamoe_api_import_is_lazy_and_reports_missing_package(megamoe_api_module):
    module, calls = megamoe_api_module
    with pytest.raises(
        RuntimeError, match=r"DeepGEMM-for-sail.*deep_gemm\.mega"
    ) as error:
        module.mega_moe_api("fp8xmxfp4")
    assert isinstance(error.value.__cause__, ImportError)
    assert calls == ["deep_gemm.mega"]


@pytest.mark.parametrize(
    "mode,missing",
    [
        (mode, api)
        for mode, mode_apis in _MEGAMOE_MODE_APIS.items()
        for api in (*_MEGAMOE_COMMON_APIS, *mode_apis)
    ],
)
@pytest.mark.parametrize("noncallable", [False, True], ids=["absent", "noncallable"])
def test_megamoe_api_reports_missing_required_functions_and_allows_retry(
    megamoe_api_module, monkeypatch, mode, missing, noncallable
):
    module, calls = megamoe_api_module
    required = (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS[mode])
    api = SimpleNamespace(**{name: lambda: None for name in required})
    if noncallable:
        setattr(api, missing, object())
    else:
        delattr(api, missing)

    def import_module(name):
        calls.append(name)
        return api

    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=import_module)
    )
    with pytest.raises(RuntimeError, match=missing):
        module.mega_moe_api(mode)
    setattr(api, missing, lambda: None)
    assert module.mega_moe_api(mode) is api
    assert module.mega_moe_api(mode) is api
    assert calls == ["deep_gemm.mega", "deep_gemm.mega"]


@pytest.mark.parametrize("mode", _MEGAMOE_MODE_APIS)
def test_megamoe_api_reports_all_missing_functions(
    megamoe_api_module, monkeypatch, mode
):
    module, _ = megamoe_api_module
    monkeypatch.setattr(
        module, "importlib", SimpleNamespace(import_module=lambda _: SimpleNamespace())
    )
    with pytest.raises(RuntimeError) as error:
        module.mega_moe_api(mode)
    for name in (*_MEGAMOE_COMMON_APIS, *_MEGAMOE_MODE_APIS[mode]):
        assert name in str(error.value)


@pytest.mark.parametrize(
    "mode,hidden,intermediate,supported",
    [
        ("mxf4xmxf4", 2048, 64, True),
        ("mxf4xmxf4", 2560, 128, True),
        ("mxf4xmxf4", 512, 128, False),
        ("mxf4xmxf4", 2048, 0, False),
        ("mxf4xmxf4", 2048, 96, False),
        ("mxf4xmxf4", 2304, 128, False),
        ("fp8xmxfp4", 2304, 128, True),
        ("fp8xmxfp4", 2048, 64, False),
        ("fp8xmxfp4", 2176, 128, False),
        ("bf16xmxfp4", 2304, 128, True),
        ("bf16xmxfp4", 2048, 0, False),
        ("bf16xmxfp4", 0, 128, False),
        ("mxf4xmxf4", 1, None, True),
        ("fp8xmxfp4", 1, None, True),
        ("bf16xmxfp4", 1, None, True),
    ],
)
def test_megamoe_geometry_matches_wheel_contract(
    modules, monkeypatch, mode, hidden, intermediate, supported
):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: True,
            has_device_capability=lambda capability, device_id: capability == 89,
        ),
    )
    modules("vllm_sail.utils.deep_gemm", is_deep_gemm_supported=lambda: True)
    module = load_patch(_MEGAMOE_API)
    calls = []
    monkeypatch.setattr(module, "mega_moe_api", calls.append)
    device = SimpleNamespace(index=0)
    if supported:
        module.check_mega_moe_supported(device, hidden, intermediate, mode)
        assert calls == [mode]
    else:
        with pytest.raises(ValueError):
            module.check_mega_moe_supported(device, hidden, intermediate, mode)
        assert not calls


@pytest.mark.parametrize("missing", ["ppu", "m890", "deep_gemm", "api"])
def test_megamoe_unknown_geometry_still_checks_hardware_and_api(modules, missing):
    modules(
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_ppu=lambda: missing != "ppu",
            has_device_capability=lambda *args, **kwargs: missing != "m890",
        ),
    )
    modules(
        "vllm_sail.utils.deep_gemm",
        is_deep_gemm_supported=lambda: missing != "deep_gemm",
    )
    modules("deep_gemm.mega")
    module = load_patch(_MEGAMOE_API)
    error = RuntimeError if missing == "api" else NotImplementedError
    match = "API is missing" if missing == "api" else "requires Zhenwu M890"
    with pytest.raises(error, match=match):
        module.check_mega_moe_supported(SimpleNamespace(index=0), 1, None, "fp8xmxfp4")


@pytest.fixture
def megamoe_platform_gate(modules):
    calls = []
    modules("vllm_sail.ops")
    modules(
        "vllm_sail.models.deepseek_v41.config",
        normalize_expert_dtype=lambda config: None,
    )
    envs = modules("vllm_sail.envs", VLLM_SAIL_MEGA_MOE_MMA_TYPE="fp8xmxfp4")
    modules(
        "vllm_sail.utils.deep_gemm_mega",
        check_mega_moe_supported=lambda *args: calls.append(args),
    )
    modules(
        "torch",
        device=lambda kind, index: (kind, index),
        cuda=SimpleNamespace(current_device=lambda: 0),
    )
    gate = function(
        "vllm_sail/platform.py",
        "PPUPlatform.apply_config_platform_defaults",
        {"logger": SimpleNamespace(info_once=lambda *args: None)},
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(),
        parallel_config=SimpleNamespace(enable_eplb=True, use_ubatching=False),
        compilation_config=SimpleNamespace(custom_ops=[]),
        attention_config=SimpleNamespace(),
        speculative_config=None,
    )
    return gate, config, envs, calls


@pytest.mark.parametrize("model_type", ["deepseek_v41", "kimi_k31", "other_moe"])
@pytest.mark.parametrize("mode", _MEGAMOE_MODE_APIS)
@pytest.mark.parametrize("intermediate", [None, 128])
def test_megamoe_platform_gate_accepts_models_and_eplb(
    megamoe_platform_gate, model_type, mode, intermediate
):
    gate, config, envs, calls = megamoe_platform_gate
    text_config = SimpleNamespace(model_type=model_type, hidden_size=2048)
    if intermediate is not None:
        text_config.moe_intermediate_size = intermediate
    config.model_config.hf_text_config = text_config
    envs.VLLM_SAIL_MEGA_MOE_MMA_TYPE = mode
    gate(None, config)
    assert calls == [(("cuda", 0), 2048, intermediate, mode)]


def test_megamoe_platform_gate_rejects_declared_non_fp4_experts(megamoe_platform_gate):
    gate, config, _, calls = megamoe_platform_gate
    config.model_config.hf_text_config = SimpleNamespace(
        model_type="other_moe", hidden_size=2048, expert_dtype="fp8"
    )
    with pytest.raises(ValueError, match="requires MXFP4 experts"):
        gate(None, config)
    assert calls == []


@pytest.mark.parametrize("tokens", [0, 3])
@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize(
    "mode,activation",
    [
        ("mxf4xmxf4", "swiglu"),
        ("fp8xmxfp4", "swiglu"),
        ("mxf4xmxf4", "situ"),
        ("fp8xmxfp4", "situ"),
        ("bf16xmxfp4", "situ"),
    ],
)
def test_expert_forward_uses_sail_dispatch_and_main_shared_contract(
    tokens, with_shared, mode, activation
):
    calls = []

    class Tensor:
        shape = (tokens, 5120)

        def to(self, dtype):
            calls.append(("dtype", dtype))
            return self

        def contiguous(self):
            return self

        def __iadd__(self, other):
            assert other == "shared-output"
            calls.append("add-shared")
            return self

    hidden, ids, weights, output = Tensor(), Tensor(), Tensor(), Tensor()
    buffer = SimpleNamespace(
        x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
    )
    l1, l2 = object(), object()
    kernel_name = _MEGAMOE_MODE_APIS[mode][0]
    expected_kwargs = {"fast_math": False, "activation": activation}
    if activation == "situ":
        expected_kwargs.update(situ_beta=1.7, situ_linear_beta=-0.2)
    else:
        expected_kwargs["activation_clamp"] = 7.0
    if mode == "mxf4xmxf4":
        expected_kwargs["recipe"] = (1, 1, 32)

    def dispatch(
        x,
        routed_ids,
        routed_weights,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        num_tokens,
        group_size=32,
        mma_type="mxf4xmxf4",
    ):
        assert (x, routed_ids, routed_weights) == (hidden, ids, weights)
        assert buf_x is buffer.x
        assert buf_x_sf is buffer.x_sf
        assert buf_topk_idx is buffer.topk_idx
        assert buf_topk_weights is buffer.topk_weights
        assert num_tokens == tokens
        assert group_size == 32 and mma_type == mode
        calls.append("dispatch")

    def kernel(y, first, second, symm, **kwargs):
        assert (y, first, second, symm) == (output, l1, l2, buffer)
        assert kwargs == expected_kwargs
        calls.append("kernel")

    def shared(x):
        assert x is hidden
        calls.append("shared")
        return "shared-output"

    api = SimpleNamespace(mega_moe_pre_dispatch=dispatch, **{kernel_name: kernel})

    def get_api(mma_type):
        assert mma_type == mode
        return api

    def kernel_weights(actual_api):
        assert actual_api is api
        return l1, l2

    ns = {
        "torch": SimpleNamespace(
            int32="i32",
            float32="fp32",
            bfloat16="bf16",
            empty_like=lambda x, dtype: output,
        ),
        "envs": SimpleNamespace(VLLM_MOE_SKIP_PADDING=False),
        "mega_moe_api": get_api,
    }
    forward = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}.forward", ns)
    kernel_kwargs = function(_MEGAMOE_IMPL, f"{_MEGAMOE_CLASS}._kernel_kwargs", {})
    expert = SimpleNamespace(
        max_num_tokens=4,
        _synchronize_first_launch=lambda: calls.append("sync"),
        capture_fn=lambda value: calls.append(("capture", value)),
        eplb_state=SimpleNamespace(logical_to_physical_map=None),
        get_symm_buffer=lambda: buffer,
        mma_type=mode,
        mma_format=SimpleNamespace(
            kernel=kernel_name,
            transform=None if mode == "mxf4xmxf4" else "transform",
        ),
        activation=SimpleNamespace(name=activation, alpha=1.7, beta=-0.2, clamp=7.0),
        fast_math=False,
        _kernel_weights=kernel_weights,
    )
    expert._kernel_kwargs = lambda: kernel_kwargs(expert)
    assert (
        forward(expert, hidden, weights, ids, shared if with_shared else None) is output
    )
    assert calls == [
        "sync",
        ("capture", ids),
        ("dtype", "i32"),
        ("dtype", "fp32"),
        "dispatch",
        "kernel",
    ] + (["shared", "add-shared"] if with_shared else [])
    expert.max_num_tokens = -1
    with pytest.raises(ValueError, match="exceeds capacity"):
        forward(expert, hidden, weights, ids)


@pytest.mark.parametrize(
    "left,right,index",
    [
        ([1, 2], [1, 2], None),
        ([1, 2], [1, 3], 1),
        ([1], [1, 2], 1),
        ([1, 2], [1], 1),
        ([], [1], 0),
    ],
)
def test_step5_validation_locates_first_divergence_including_truncation(
    left, right, index
):
    compare = function(
        "scripts/ci/validate_step5_megamoe_pp.py", "first_difference", {}
    )
    assert compare(left, right) == index


@pytest.mark.parametrize("same_tokens", [False, True])
def test_step5_validation_reports_numeric_drift_before_token_divergence(
    tmp_path, capsys, same_tokens
):
    """Report score drift on the common prefix even while argmax stays unchanged."""
    path = "scripts/ci/validate_step5_megamoe_pp.py"
    namespace = {"json": json}
    function(path, "first_difference", namespace)
    summarize = function(path, "summarize_log", namespace)
    log = tmp_path / "outputs.log"
    records = [
        {
            "round": round_id,
            "prompt": "input",
            "prompt_token_ids": [9],
            "token_ids": [1, 2 if same_tokens or round_id == 1 else 3],
            "logprobs": [
                {"1": {"logprob": -round_id / 2}},
                {"2": {"logprob": -0.5}, "3": {"logprob": -0.6}},
            ],
        }
        for round_id in (1, 2)
    ]
    log.write_text("startup log\n" + "\n".join(json.dumps(row) for row in records))
    summarize(log)
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["same_prompt_tokens"]
    assert summary["token_index"] == (None if same_tokens else 1)
    assert summary["first_logprob_drift"] == {
        "token_index": 0,
        "max_common_logprob_delta": 0.5,
    }


@pytest.mark.parametrize("diverges", [False, True])
@pytest.mark.parametrize("scheduling", ["async", "sync"])
@pytest.mark.parametrize("admission", ["live", "paused"])
def test_step5_validation_keeps_strict_greedy_check_and_logs_candidates(
    modules, monkeypatch, capsys, diverges, scheduling, admission
):
    """Keep two-round evidence; differing tokens fail even when scores are close."""
    import argparse
    import os
    from pathlib import Path

    path = "scripts/ci/validate_step5_megamoe_pp.py"
    namespace = dict(
        argparse=argparse,
        json=json,
        os=os,
        sys=sys,
        Path=Path,
        NATIVE=Path("/native"),
        vllm_sail=SimpleNamespace(__file__="/source"),
    )
    # main() seeds device switches through os.environ.setdefault on the real os
    # module; run against a copy so the process environment is left untouched.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in (
        "serialize_logprobs",
        "first_difference",
        "report_difference",
        "generate_fixed_batch",
        "main",
    ):
        function(path, name, namespace)
    calls = []

    class LLM:
        def __init__(self, **kwargs):
            assert kwargs["async_scheduling"] == (scheduling == "async")
            self.llm_engine = SimpleNamespace(
                engine_core=SimpleNamespace(call_utility=lambda *args: None),
                vllm_config=SimpleNamespace(
                    scheduler_config=SimpleNamespace(
                        async_scheduling=kwargs["async_scheduling"]
                    ),
                    kernel_config=SimpleNamespace(moe_backend=kwargs["moe_backend"]),
                ),
            )

        def enqueue(self, prompts, params, use_tqdm):
            assert not use_tqdm
            self.results = self.generate(prompts, params)
            return [result.request_id for result in self.results]

        def wait_for_completion(self):
            return self.results

        def generate(self, prompts, params):
            assert prompts == ["input"]
            assert params.temperature == 0 and params.logprobs == 5
            token = 3374 if diverges and calls else 10756
            calls.append(token)
            return [
                SimpleNamespace(
                    request_id=str(len(calls)),
                    prompt_token_ids=[9],
                    outputs=[
                        SimpleNamespace(
                            token_ids=[1, token],
                            text="output",
                            finish_reason="length",
                            logprobs=[
                                {},
                                {
                                    token: SimpleNamespace(
                                        logprob=-0.5,
                                        rank=1,
                                        decoded_token="candidate",
                                    )
                                },
                            ],
                        )
                    ],
                )
            ]

    modules("vllm", LLM=LLM, SamplingParams=lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate",
            "--model",
            "/model",
            "--prompt",
            "input",
            "--scheduling",
            scheduling,
            "--admission",
            admission,
            "--logprobs",
            "5",
        ],
    )
    if diverges:
        with pytest.raises(
            AssertionError, match="repeated greedy generations disagree"
        ):
            namespace["main"]()
    else:
        namespace["main"]()
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert [record["round"] for record in records if "round" in record] == [1, 2]
    assert ("STEP5_MEGAMOE_PP2_PASS" in output) is not diverges
    differences = [
        record for record in records if record.get("event") == "first_difference"
    ]
    if diverges:
        assert differences[0]["token_index"] == 1
        assert differences[0]["common_prefix_token_ids"] == [1]
        assert differences[0]["token_ids"] == [10756, 3374]
        assert differences[0]["logprobs"][0]["10756"]["logprob"] == -0.5
    else:
        assert not differences


@pytest.mark.parametrize("enqueue_fails", [False, True])
def test_step5_fixed_admission_resumes_before_wait_and_on_enqueue_error(enqueue_fails):
    generate = function(
        "scripts/ci/validate_step5_megamoe_pp.py", "generate_fixed_batch", {}
    )
    events = []
    results = [SimpleNamespace(request_id="0"), SimpleNamespace(request_id="1")]

    def utility(*args):
        events.append(args)

    def enqueue(prompts, params, use_tqdm):
        assert events == [("pause_generation", "keep", False)]
        assert prompts == ["first", "second"] and params == "greedy"
        assert use_tqdm is False
        if enqueue_fails:
            raise ValueError("enqueue failed")
        events.append("enqueue")
        return ["0-internal", "1-internal"]

    def wait():
        assert events[-1] == ("resume_scheduler",)
        return results

    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(engine_core=SimpleNamespace(call_utility=utility)),
        enqueue=enqueue,
        wait_for_completion=wait,
    )
    if enqueue_fails:
        with pytest.raises(ValueError, match="enqueue failed"):
            generate(llm, ["first", "second"], "greedy")
    else:
        assert generate(llm, ["first", "second"], "greedy") is results
    assert events[-1] == ("resume_scheduler",)


def test_step5_trace_summary_counts_all_replays_not_only_first_changes(
    tmp_path, capsys
):
    summarize = function(
        "scripts/ci/validate_step5_megamoe_pp.py", "summarize_log", {"json": json}
    )
    records = [
        {
            "rank": 0,
            "round": 1,
            "step": 0,
            "module": f"layer-{index}",
            "replay": {"": {"equal": index == 0}},
            "input_mutation": {"x": {"equal": True}},
        }
        for index in range(2)
    ]
    (tmp_path / "rank-0.jsonl").write_text(
        "\n".join(json.dumps(row) for row in records)
    )
    summarize(tmp_path)
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["replay"] == {"checked": 2, "changed": 1}
    assert result["input_mutation"] == {"checked": 2, "changed": 0}
