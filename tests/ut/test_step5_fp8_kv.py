# SPDX-License-Identifier: Apache-2.0
"""CPU merge-gate tests for Step-5 FP8 KV cache gating and scale forwarding."""

import ast

from tests.support.source import PACKAGE_ROOT


def test_swa_decode_init_guards_fp8_kv_cache():
    source = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_swa_decode.py"
    ).read_text()
    swa_ops = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/swa_decode.py").read_text()
    swa_hg = (PACKAGE_ROOT / "csrc/plugin/step5/step5_swa_decode.hg").read_text()
    tree = ast.parse(source)
    assert 'kv_dtype in ("fp8", "fp8_e4m3")' in source
    assert "def forward_with_headwise_gate(" in source
    assert "run_native_fp8_swa" in source
    assert "layer.query_quant" in source
    assert "def run_native_fp8_swa(" in swa_ops
    assert "Tensor? k_scale=None, Tensor? v_scale=None" in swa_hg
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "init"
        for node in ast.walk(tree)
    )


def test_dsa_native_fp8_prefill_source_accepts_quantized_kv_and_scales():
    dsa = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    inputs = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/fp8_prefill_inputs.py"
    ).read_text()
    assert "allow_fp8_cache" in dsa
    assert "def _resolve_fp8_kv_scale(" in dsa
    assert "def _fp8_cache_dtypes(" in dsa
    assert '"k_scale": k_scale' in dsa
    assert "kv[0].view(torch.float8_e4m3fn)" in inputs
    assert "kv[1].view(torch.float8_e4m3fn)" in inputs


def test_dsa_native_bf16_prefill_accepts_fp8_kv_when_fp8_prefill_unset():
    dsa = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    custom_ops = (PACKAGE_ROOT / "vllm_sail/_custom_ops.py").read_text()
    prefill_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_native_prefill.cuh"
    ).read_text()
    checks_h = (PACKAGE_ROOT / "csrc/plugin/step5/step5_native_checks.h").read_text()
    bindings = (PACKAGE_ROOT / "csrc/plugin/step5/step5_native_bindings.hg").read_text()
    assert "def _op_supports_fp8_scales(" in dsa
    assert "self._kv_scales" in dsa
    assert "require_fp8_scales=False" in dsa
    assert "k_scale=None,\n    v_scale=None," in custom_ops
    assert "e4m3x8_to_f16x8" in prefill_cuh
    assert "mma_f16" in prefill_cuh
    assert "copy_fp8_aiu" in prefill_cuh
    assert "dequant_fp8_region_to_kvstage" in prefill_cuh
    assert "dequant_shared_region_fp8" in prefill_cuh
    assert "copy_fp8_warp" not in prefill_cuh
    assert "stage_shared_region_fp8" not in prefill_cuh
    assert (
        "native prefill: FP8 KV cache requires 1-element float32 CUDA k_scale/v_scale"
        in checks_h
    )
    assert "int query_tile=0, Tensor? k_scale=None, Tensor? v_scale=None" in bindings


def test_prefill_fp8_scales_and_plan_reason_behavior(monkeypatch):
    """Exercise _op_supports_fp8_scales and plan_reason without torch."""
    from types import SimpleNamespace

    path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    tree = ast.parse(path.read_text())

    def _schema(*arg_names):
        return SimpleNamespace(
            arguments=[SimpleNamespace(name=name) for name in arg_names]
        )

    op_old = SimpleNamespace(_schema=_schema("query", "cache", "query_tile"))
    op_new = SimpleNamespace(
        _schema=_schema("query", "cache", "query_tile", "k_scale", "v_scale")
    )
    op_packet = SimpleNamespace(default=op_new)
    op_no_schema = SimpleNamespace()

    op_kind = ["prefill"]
    active_op = [op_packet]
    dev_reason_val = [None]

    class _FakeArray:
        def __init__(self, vals):
            self._vals = vals

        def __getitem__(self, sl):
            return _FakeArray(self._vals[sl])

        def tolist(self):
            return list(self._vals)

    def _prefill_op_kind(dev):
        if dev_reason_val[0] is not None:
            raise AssertionError("prefill_op_kind called before device_reason check")
        return op_kind[0]

    ns = {
        "_INT_MAX": 2147483647,
        "prefill_op_kind": _prefill_op_kind,
        "compiled_op": lambda kind: active_op[0] if kind == "prefill" else None,
        "candidate_reason": lambda *a, **kw: None,
        "_tensor_reason": lambda *a, **kw: None,
        "_tensor_capacity_reason": lambda *a, **kw: None,
        "device_reason": lambda dev, prefill=False: dev_reason_val[0],
    }
    for fn_name in ("_op_supports_fp8_scales", "plan_reason"):
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        mod = ast.Module(body=[node], type_ignores=[])
        exec(compile(mod, str(path), "exec"), ns)

    supports = ns["_op_supports_fp8_scales"]
    assert supports(None) is False
    assert supports(op_no_schema) is False
    assert supports(op_old) is False
    assert supports(op_new) is True
    assert supports(op_packet) is True

    monkeypatch.delenv("VLLM_SAIL_STEP5_DSA_PREFILL_FP8", raising=False)
    monkeypatch.delenv("VLLM_PPU_STEP5_DSA_PREFILL_FP8", raising=False)

    md = SimpleNamespace(
        query_start_loc_cpu=_FakeArray([0, 4]),
        num_actual_reqs=1,
        slot_mapping=SimpleNamespace(device="cuda:0"),
        block_table=SimpleNamespace(shape=(1, 8), device="cuda:0"),
    )
    layout = SimpleNamespace(
        groups=1,
        quantized=True,
        heads_per_group=16,
        head_size=192,
        dtype="bf16",
        block_size=64,
    )
    pos = SimpleNamespace(shape=(4,), device="cuda:0")
    slots = SimpleNamespace(shape=(4,), device="cuda:0")

    # sm89 + new op schema + FP8 prefill unset -> allowed (None)
    assert ns["plan_reason"](md, 4, [4], layout, pos, slots, 1.0) is None

    # Old binary without k_scale/v_scale -> rejected ("layout")
    active_op[0] = op_old
    assert ns["plan_reason"](md, 4, [4], layout, pos, slots, 1.0) == "layout"

    # sm80 (prefill_sm80) -> rejected ("layout")
    active_op[0] = op_packet
    op_kind[0] = "prefill_sm80"
    assert ns["plan_reason"](md, 4, [4], layout, pos, slots, 1.0) == "layout"

    # Non-CUDA / unavailable device -> rejected via device_reason without crashing
    op_kind[0] = "prefill"
    dev_reason_val[0] = "device"
    assert ns["plan_reason"](md, 4, [4], layout, pos, slots, 1.0) == "device"


def test_dsa_native_fp8_decode_and_fused_selector_routing_contract():
    dsa = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    prefill_patch = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()
    bindings = (PACKAGE_ROOT / "csrc/plugin/step5/step5_native_bindings.hg").read_text()
    assert "def _valid_fp8_decode_scale(" in dsa
    assert 'return "fp8_kv_scale"' in dsa
    assert "modern._fp8_cache_dtypes()" in prefill_patch
    assert "Tensor? k_scale=None, Tensor? v_scale=None" in bindings


def test_decode_reason_fp8_scale_and_capability_behavior():
    """Exercise decode_reason logic with lightweight mock tensors (no torch needed)."""
    from types import SimpleNamespace

    path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    tree = ast.parse(path.read_text())

    class FakeTensor:
        def __init__(
            self, dtype, device="cuda:0", numel=1, is_cuda=True, layout="strided"
        ):
            self.dtype = dtype
            self.device = device
            self._numel = numel
            self.is_cuda = is_cuda
            self.layout = layout

        def numel(self):
            return self._numel

        @property
        def ndim(self):
            return len(self.shape)

        def is_contiguous(self):
            return True

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        float32="fp32",
        bfloat16="bf16",
        uint8="u8",
        float8_e4m3fn="fp8",
        bool="bool",
        strided="strided",
        _C=SimpleNamespace(_overlaps=lambda a, b: False),
    )

    cap = [(8, 9)]
    ns = {
        "torch": fake_torch,
        "_INT_MAX": 2147483647,
        "device_reason": lambda dev: None,
        "decode_op_kind": lambda dev: "decode_sm80" if cap[0] == (8, 0) else "decode",
        "common_reason": lambda q, cache, *a, allow_fp8_cache=False, **kw: (
            None if (cache.dtype == "bf16" or allow_fp8_cache) else "cache_dtype"
        ),
        "_tensor_reason": lambda *a, **kw: None,
        "_tensor_capacity_reason": lambda *a, **kw: None,
    }
    for fn_name in ("_fp8_cache_dtypes", "_valid_fp8_decode_scale", "decode_reason"):
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)

    decode_reason = ns["decode_reason"]
    q = FakeTensor("bf16")
    q.shape = (32, 16, 192)
    cache_fp8 = FakeTensor("fp8")
    cache_fp8.shape = (64, 1, 128, 384)
    table = FakeTensor("i32")
    table.shape = (16, 64)
    active = FakeTensor("bool", numel=32)
    out = FakeTensor("bf16")
    ok_scale = FakeTensor("fp32", numel=1)
    bad_scale = FakeTensor("bf16", numel=1)
    non_strided_scale = FakeTensor("fp32", numel=1, layout="sparse_coo")

    # SM89 + FP8 cache + valid float32 CUDA scales -> admitted
    assert (
        decode_reason(
            q,
            cache_fp8,
            None,
            table,
            None,
            active,
            out,
            0.1,
            2,
            None,
            ok_scale,
            ok_scale,
        )
        is None
    )
    # SM89 + FP8 cache + missing scale -> rejected with fp8_kv_scale
    assert (
        decode_reason(
            q, cache_fp8, None, table, None, active, out, 0.1, 2, None, None, ok_scale
        )
        == "fp8_kv_scale"
    )
    # SM89 + FP8 cache + wrong dtype scale -> rejected with fp8_kv_scale
    assert (
        decode_reason(
            q,
            cache_fp8,
            None,
            table,
            None,
            active,
            out,
            0.1,
            2,
            None,
            bad_scale,
            ok_scale,
        )
        == "fp8_kv_scale"
    )
    # SM89 + FP8 cache + non-strided scale -> rejected with fp8_kv_scale
    assert (
        decode_reason(
            q,
            cache_fp8,
            None,
            table,
            None,
            active,
            out,
            0.1,
            2,
            None,
            non_strided_scale,
            ok_scale,
        )
        == "fp8_kv_scale"
    )
    # SM80 + FP8 cache -> rejected with cache_dtype (falls back to Triton)
    cap[0] = (8, 0)
    assert (
        decode_reason(
            q,
            cache_fp8,
            None,
            table,
            None,
            active,
            out,
            0.1,
            2,
            None,
            ok_scale,
            ok_scale,
        )
        == "cache_dtype"
    )


def test_qknorm_rope_cache_fp8_kv_support():
    patch_src = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_qknorm_rope_cache.py"
    ).read_text()
    ops_src = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/qknorm_rope_cache.py"
    ).read_text()
    sliding_src = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/sliding_qknorm_rope_cache.py"
    ).read_text()
    assert '("auto", "bfloat16", "fp8", "fp8_e4m3")' in patch_src
    assert "allow_fp8_cache=fp8_kv" in patch_src
    assert "FP8_KV: tl.constexpr = False" in ops_src
    assert "FP8_KV: tl.constexpr = False" in sliding_src
    assert "FP8_Q: tl.constexpr = False" in sliding_src
    assert "tl.float8e4nv" in ops_src
    assert "tl.float8e4nv" in sliding_src
    joint_patch = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_joint_prepare.py"
    ).read_text()
    assert "def maybe_prepare_swa_fp8_prefill(" in joint_patch


def test_step5_fp8_kv_mma_env_var(monkeypatch):
    from vllm_sail import envs

    monkeypatch.delenv("VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", raising=False)
    monkeypatch.delenv("VLLM_PPU_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", raising=False)
    assert envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA is True
    assert envs.VLLM_PPU_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA is True

    monkeypatch.setenv("VLLM_PPU_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", "0")
    assert envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA is False

    monkeypatch.setenv("VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA", "1")
    assert envs.VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA is True

    dsa_src = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    swa_src = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/swa_decode.py").read_text()
    prefill_patch = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()
    assert "VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA" in dsa_src
    assert "VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA" in swa_src
    assert "VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA" in prefill_patch


def test_resolve_fp8_kv_scale_version_cache_and_inference_mode():
    """Verify _resolve_fp8_kv_scale invalidates on _version change and handles inference tensors."""
    import math
    from types import SimpleNamespace

    path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    tree = ast.parse(path.read_text())
    wanted = {"valid_scale", "_tensor_version", "_resolve_fp8_kv_scale"}
    fn_nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]

    class _FakeTensor:
        def __init__(self, val, version=0, inference=False):
            self._val = val
            self._ver = version
            self._inference = inference
            self.dtype = "f32"
            self.item_calls = 0

        def numel(self):
            return 1

        @property
        def _version(self):
            if self._inference:
                raise RuntimeError("Inference tensors do not track version counter")
            return self._ver

        def item(self):
            self.item_calls += 1
            return self._val

    ns = {"math": math, "torch": SimpleNamespace(Tensor=_FakeTensor, float32="f32")}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), str(path), "exec"), ns)
    resolve = ns["_resolve_fp8_kv_scale"]

    # Normal tensor: cached while _version is unchanged, invalidated on in-place update.
    t = _FakeTensor(0.5, version=0)
    assert resolve(t) == 0.5
    assert resolve(t) == 0.5
    assert t.item_calls == 1
    t._val = 1.25
    t._ver = 1
    assert resolve(t) == 1.25
    assert t.item_calls == 2

    # Inference-mode tensor: _version raises RuntimeError, handled cleanly without caching.
    inf_t = _FakeTensor(0.75, inference=True)
    assert resolve(inf_t) == 0.75
    inf_t._val = 2.0
    assert resolve(inf_t) == 2.0
    assert inf_t.item_calls == 2


def test_cached_inv_scale_version_cache_and_graph_capture():
    """Verify cached_inv_scale respects _version, inference_mode, and CUDA graph capture."""
    from types import SimpleNamespace

    path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/qknorm_rope_cache.py"
    tree = ast.parse(path.read_text())
    wanted = {"_tensor_version", "cached_inv_scale"}
    fn_nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    assert len(fn_nodes) == 2

    capturing = [False]
    recip_calls = [0]

    class _FakeTensor:
        def __init__(self, val, version=0, inference=False, device="cuda:0"):
            self._val = val
            self._ver = version
            self._inference = inference
            self.device = device
            self.is_cuda = device.startswith("cuda")

        @property
        def _version(self):
            if self._inference:
                raise RuntimeError("Inference tensors do not track version counter")
            return self._ver

    def _reciprocal(t):
        recip_calls[0] += 1
        return _FakeTensor(1.0 / t._val, device=t.device)

    ns = {
        "torch": SimpleNamespace(
            Tensor=_FakeTensor,
            reciprocal=_reciprocal,
            cuda=SimpleNamespace(is_current_stream_capturing=lambda: capturing[0]),
        )
    }
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), str(path), "exec"), ns)
    cached_inv_scale = ns["cached_inv_scale"]

    assert cached_inv_scale(None) == (None, False)

    # Normal tensor: caches on first call, reuses on second, refreshes on _version bump.
    t = _FakeTensor(0.5, version=0)
    inv, ok = cached_inv_scale(t)
    assert ok and inv._val == 2.0 and recip_calls[0] == 1
    inv2, ok2 = cached_inv_scale(t)
    assert ok2 and inv2 is inv and recip_calls[0] == 1

    # During CUDA graph capture: cache hit still succeeds without allocating.
    capturing[0] = True
    inv3, ok3 = cached_inv_scale(t)
    assert ok3 and inv3 is inv and recip_calls[0] == 1

    # During CUDA graph capture: cache miss safely falls back without calling reciprocal.
    t_miss = _FakeTensor(0.25, version=0)
    out_miss, ok_miss = cached_inv_scale(t_miss)
    assert not ok_miss and out_miss is t_miss and recip_calls[0] == 1

    # Version bump outside capture invalidates and recomputes.
    capturing[0] = False
    t._val = 0.25
    t._ver = 1
    inv4, ok4 = cached_inv_scale(t)
    assert ok4 and inv4._val == 4.0 and recip_calls[0] == 2

    # Inference-mode tensor safely bypasses cache.
    inf_t = _FakeTensor(0.5, inference=True)
    out_inf, ok_inf = cached_inv_scale(inf_t)
    assert not ok_inf and out_inf is inf_t and recip_calls[0] == 2


def test_fp8_prefill_paged_op_and_routing_symbols():
    """Verify paged FP8 prefill op registration and routing exist."""
    ops_src = (PACKAGE_ROOT / "vllm_sail/_custom_ops.py").read_text()
    dsa_src = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    hg_src = (PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_fp8_prefill.hg").read_text()

    assert "def step5_dsa_fp8_prefill_paged_op" in ops_src
    assert "step5_dsa_fp8_prefill_paged_op()" in dsa_src
    assert "step5_dsa_fp8_prefill_paged" in hg_src
    assert "preprocess_fp8_joint" in hg_src
    assert "preprocess_fp8_paged_joint" in hg_src


def test_dsa_large_batch_fp8_decode_symbols():
    """Verify large-batch FP8 DSA decode routing and 39-SM splits contracts."""
    prepared_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_native_decode_prepared.cuh"
    ).read_text()
    decode_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_native_decode.cuh"
    ).read_text()
    decode_fp8_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_native_decode_fp8.cuh"
    ).read_text()
    patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()

    assert "inline bool can_prepare_fp8(" in prepared_cuh
    assert "p.rows <= 512" in prepared_cuh
    assert "can_prepare_fp8(p, query_len)" in decode_cuh
    assert "preprepared regions require Prepared stream path" in decode_cuh
    assert "if constexpr (Splits == 1)" in decode_fp8_cuh
    assert "stream_attention_fp8_tc<Layout, 1, 2>" in decode_fp8_cuh
    assert "stream_attention_fp8_tc<Layout, 2, 2>" in decode_fp8_cuh
    assert "stream_attention_fp8_tc<Layout, 3, 2>" in decode_fp8_cuh
    assert "32 <= rows <= 512" in patch_py


def test_swa_fp8_decode_plan_thresholds(monkeypatch):
    """Verify SWA FP8 decode plan boundaries across small and large batches."""
    import sys
    from types import SimpleNamespace

    path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/swa_decode.py"
    tree = ast.parse(path.read_text())
    node_bf16 = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_select_native_plan"
    )
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_select_native_fp8_plan"
    )

    class _FakeTensor:
        def __init__(self, shape, dtype="bf16", ptr=16, strides=(3072, 192, 1)):
            self.shape = shape
            self.dtype = dtype
            self._ptr = ptr
            self._strides = strides

        def data_ptr(self):
            return self._ptr

        def stride(self, dim):
            return self._strides[dim]

    fake_torch = SimpleNamespace(bfloat16="bf16", int32="i32")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    ns = {"torch": fake_torch}
    exec(
        compile(ast.Module(body=[node_bf16, node], type_ignores=[]), str(path), "exec"),
        ns,
    )
    select_bf16 = ns["_select_native_plan"]
    select = ns["_select_native_fp8_plan"]

    def plan(tokens, qlen, fn=select):
        q = _FakeTensor((tokens, 16, 192), "bf16")
        g = _FakeTensor((tokens, 16), "bf16", strides=(16, 1))
        t = _FakeTensor((tokens // qlen, 64), "i32", strides=(64, 1))
        lengths = _FakeTensor((tokens // qlen,), "i32", strides=(1,))
        return fn(q, g, t, lengths, qlen, q)

    # FP8 qlen=4: (2,4) <=23, (4,4) 24..39, (2,2) 40..78 (156 CTAs = 1 wave), (4,1) >78
    assert plan(16 * 4, 4) == (2, 4)
    assert plan(23 * 4, 4) == (2, 4)
    assert plan(24 * 4, 4) == (4, 4)
    assert plan(39 * 4, 4) == (4, 4)
    assert plan(40 * 4, 4) == (2, 2)
    assert plan(64 * 4, 4) == (2, 2)
    assert plan(78 * 4, 4) == (2, 2)
    assert plan(79 * 4, 4) == (4, 1)
    assert plan(128 * 4, 4) == (4, 1)
    # FP8 qlen=2: (1,4) <=39, (2,4) 40..78, (2,2) 79..117, (2,1) >117
    assert plan(32 * 2, 2) == (1, 4)
    assert plan(39 * 2, 2) == (1, 4)
    assert plan(40 * 2, 2) == (2, 4)
    assert plan(78 * 2, 2) == (2, 4)
    assert plan(79 * 2, 2) == (2, 2)
    assert plan(117 * 2, 2) == (2, 2)
    assert plan(118 * 2, 2) == (2, 1)
    # FP8 qlen=1/3: (1,4) <=78, (1,2) 79..156, (1,1) >156
    assert plan(64, 1) == (1, 4)
    assert plan(78, 1) == (1, 4)
    assert plan(79, 1) == (1, 2)
    assert plan(156, 1) == (1, 2)
    assert plan(157, 1) == (1, 1)
    assert plan(256, 1) == (1, 1)
    assert plan(78, 3) == (1, 4)
    assert plan(81, 3) == (1, 2)
    assert plan(159, 3) == (1, 1)

    # BF16 native plan boundaries (including BS=39 single-wave & large-batch)
    assert plan(16 * 4, 4, select_bf16) == (2, 4)
    assert plan(32 * 4, 4, select_bf16) == (4, 4)
    assert plan(39 * 4, 4, select_bf16) == (4, 4)
    assert plan(40 * 4, 4, select_bf16) == (4, 1)
    assert plan(78 * 4, 4, select_bf16) == (4, 1)
    assert plan(79 * 4, 4, select_bf16) == (4, 2)
    assert plan(128 * 4, 4, select_bf16) == (4, 2)
    assert plan(39 * 2, 2, select_bf16) == (2, 4)
    assert plan(128 * 2, 2, select_bf16) == (2, 2)
    assert plan(64, 1, select_bf16) == (1, 2)

    swa_hg = (PACKAGE_ROOT / "csrc/plugin/step5/step5_swa_decode.hg").read_text()
    assert "resolve_page64(" in swa_hg
    assert "sub_pages_per_block" in swa_hg
    assert "swa_aiu_split_fp8_kernel<2, 2>" in swa_hg
    assert "swa_aiu_split_kernel<2, 2>" in swa_hg

    swa_patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_swa_decode.py"
    ).read_text()
    assert "if gated.data_ptr() != output.data_ptr():" in swa_patch_py


def test_dsa_prefill_gate_fusion_symbols():
    """Verify DSA prefill fused gate contracts and single-patch composition."""
    prefill_hg = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_fp8_prefill.hg"
    ).read_text()
    dsa_py = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    dsa_patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa.py"
    ).read_text()
    prefill_patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()

    assert "gate_sigmoid(" in prefill_hg
    assert "pack_output_bf16_pair(" in prefill_hg
    assert "Tensor? gate=None" in prefill_hg
    assert "def _op_supports_gate(" in dsa_py
    assert "self._gate_applied" in dsa_py
    assert (
        '_PREFILL_GATE = contextvars.ContextVar("step5_prefill_gate", default=None)'
        in dsa_py
    )
    assert "wrap_prefill_gate" in dsa_patch_py
    assert '"Step5DSAAttentionImpl.forward"' not in prefill_patch_py


def test_bf16_native_prefill_fused_gate_contract():
    """Verify BF16 MMA native prefill gate fusion wiring without torch."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    dsa_src = (root / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    wrap_body = dsa_src.split("\ndef wrap_prefill_gate(")[1].split("\ndef ")[0]
    assert "VLLM_SAIL_STEP5_DSA_PREFILL_FP8" not in wrap_body
    assert "def forward(" in wrap_body
    assert '_tensor_capacity_reason(gate, "gate")' in dsa_src
    assert (
        "def bind(self, query, cache, table, starts, output, k_scale, v_scale, *, gate=None):"
        in dsa_src
    )

    patch_src = (root / "vllm_sail/patch/performance/step5_dsa_prefill.py").read_text()
    assert "isinstance(paged, modern.NativePrefill)" in patch_src

    bindings_src = (root / "csrc/plugin/step5/step5_native_bindings.hg").read_text()
    assert "Tensor? gate=None) -> ()" in bindings_src

    cuh_src = (root / "csrc/plugin/step5/step5_native_prefill.cuh").read_text()
    assert "gate_sigmoid(" in cuh_src
    assert "pack_output_bf16_pair(" in cuh_src


def test_bf16_swa_sliding_paired_tuning():
    """Verify Step-5 SWA sliding_paired Q-grouped decode/prefill launch policy."""
    qknorm_py = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/qknorm_rope_cache.py"
    ).read_text()
    sliding_py = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/sliding_qknorm_rope_cache.py"
    ).read_text()
    joint_patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_joint_prepare.py"
    ).read_text()
    assert "sliding_paired_launch_config" in qknorm_py
    assert "rotary_dim == 192 and rows > 0" in qknorm_py
    assert "def _sliding_paired_grouped(" in sliding_py
    assert "def sliding_paired_launch_config(" in sliding_py
    assert "sliding_paired_launch_config" in joint_patch_py
    # Execute pure-Python launch policy without importing torch/triton.
    ns = {}
    start = sliding_py.index("def sliding_paired_launch_config(")
    end = sliding_py.index("\n\ndef sliding_paired(")
    exec(sliding_py[start:end], ns)
    cfg = ns["sliding_paired_launch_config"]
    assert cfg(32, 16) == (1, 1, 2)
    assert cfg(128, 16) == (1, 1, 2)
    assert cfg(256, 16) == (4, 2, 2)
    assert cfg(512, 8) == (4, 2, 2)
    assert cfg(4096, 16) == (4, 2, 4)
    assert cfg(12288, 8) == (4, 2, 4)
    assert cfg(64, 1) == (1, 1, 1)


def test_prefill_fused_selector_contracts():
    """Verify P0-2 single-pass SM89 prefill selector contracts."""
    selector_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa/step5_dsa_decode_fused_selector.cuh"
    ).read_text()
    selector_bindings = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_selector_v2_bindings.cpp"
    ).read_text()
    assert "int const sort_length = static_cast<int>(" in selector_cuh
    assert "int const pad_total = kTopK - target_valid;" in selector_cuh
    assert "threads == 0 && fused_aligned" in selector_bindings


def test_prefill_from_paged_contracts():
    """Verify P1-1 fused paged-to-planar prefill symbols and routing."""
    prefill_hg = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_fp8_prefill.hg"
    ).read_text()
    custom_ops_py = (PACKAGE_ROOT / "vllm_sail/_custom_ops.py").read_text()
    dsa_py = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()

    assert "step5_dsa_fp8_prefill_from_paged" in prefill_hg
    assert "preprocess_paged_to_planar_joint" in prefill_hg
    assert "def step5_dsa_fp8_prefill_from_paged_op(" in custom_ops_py
    assert "step5_dsa_fp8_prefill_from_paged_op()" in dsa_py


def test_dsa_decode_joint_prepare_update_contracts():
    """Verify P1-5 1-launch fused DSA decode prepare+update symbols and hooks."""
    cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa/step5_dsa_joint_prepare_update.cuh"
    ).read_text()
    bindings = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_selector_v2_bindings.cpp"
    ).read_text()
    custom_ops_py = (PACKAGE_ROOT / "vllm_sail/_custom_ops.py").read_text()
    joint_ops_py = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/joint_qknorm_rope_cache.py"
    ).read_text()
    joint_patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_joint_prepare.py"
    ).read_text()
    prefill_patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()

    assert "step5_dsa_joint_prepare_update_kernel" in cuh
    assert "step5_dsa_joint_prepare_update" in bindings
    assert "def step5_dsa_joint_prepare_update_op(" in custom_ops_py
    assert "def can_fused_joint_prepare_update(" in joint_ops_py
    assert "def joint_prepare_and_update_verify(" in joint_ops_py
    assert "def maybe_prepare_decode_verify(" in joint_patch_py
    assert "_SKIP_UPDATE_VERIFY" in prefill_patch_py
    assert "def verify_skip_enabled(" in prefill_patch_py
    assert "def _wrap_decode_summary_updated(" in prefill_patch_py


def test_prefill_compacted_fallback_contracts():
    """Verify P2-1 compacted fallback list and persistent grid contracts."""
    prefill_hg = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_fp8_prefill.hg"
    ).read_text()
    assert "int* fallback_count = nullptr" in prefill_hg
    assert "const int* fallback_list = nullptr" in prefill_hg
    assert "fallback_list[atomicAdd(fallback_count, 1)] = group;" in prefill_hg
    assert (
        "if (fallback_list != nullptr && !nan_hit && fb_cnt == 0) return;" in prefill_hg
    )
    assert "dim3(min(tasks, 8 * props->multiProcessorCount), 1, 1)" in prefill_hg
    dsa_py = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    assert 'getattr(op, "default", None)' in dsa_py


def test_bf16_dsa_decode_single_wave_splits_contracts():
    """Verify P1-4 BF16 DSA decode wave-aligned splits and M<=256 routing."""
    prepared_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_native_decode_prepared.cuh"
    ).read_text()
    decode_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_native_decode.cuh"
    ).read_text()
    patch_py = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()

    assert "inline bool can_prepare_bf16(" in prepared_cuh
    assert "p.rows <= 256" in prepared_cuh
    assert "stream_attention<Layout, 1>" in prepared_cuh
    assert "stream_attention<Layout, 2>" in prepared_cuh
    assert "stream_attention<Layout, 3>" in prepared_cuh
    assert "stream_attention<Layout, 4>" in prepared_cuh
    assert "can_prepare_bf16(p, query_len)" in decode_cuh
    assert "32 <= rows <= 256" in patch_py


def test_p2_3_prefill_summary_fusion_contracts():
    """Verify P2-3 native update_prefill and direct pack_summary_pages_h4 contracts."""
    update_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa/step5_dsa_update_prefill.cuh"
    ).read_text()
    score_cuh = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa/step5_dsa_prefill_score_native.cuh"
    ).read_text()
    bindings = (
        PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_selector_v2_bindings.cpp"
    ).read_text()
    custom_ops = (PACKAGE_ROOT / "vllm_sail/_custom_ops.py").read_text()
    prefill_patch = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()
    score_pipe = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/score_pipeline.py"
    ).read_text()
    sparse_opt = (
        PACKAGE_ROOT / "vllm_sail/models/step5/ops/sparse_attention_opt.py"
    ).read_text()

    assert "step5_dsa_update_prefill_8w_kernel" in update_cuh
    assert "step5_dsa_update_prefill_1w_kernel" in update_cuh
    assert "step5_dsa_write_ring_kernel" in update_cuh
    assert "pack_summary_pages_h4_kernel" in score_cuh
    assert "pages.stride(0) == 8192" in score_cuh
    assert "step5_dsa_update_prefill" in bindings
    assert "step5_dsa_pack_summary_pages_h4" in bindings
    assert "def step5_dsa_update_prefill_op(" in custom_ops
    assert "def step5_dsa_pack_summary_pages_h4_op(" in custom_ops
    assert '"update_prefill"' in prefill_patch
    assert "def _can_direct_pack_h4(" in score_pipe
    assert "def materialize_legacy_packed(" in score_pipe
    assert "packed.stride(0) in (8320, 8192)" in sparse_opt


def test_p0_1_swa_native_prefill_contracts_and_routing():
    """Verify P0-1 native HGGC SWA prefill contracts and pure-Python routing guards."""
    import sys
    from types import SimpleNamespace

    prefill_cuh = (PACKAGE_ROOT / "csrc/plugin/step5/step5_swa_prefill.cuh").read_text()
    decode_hg = (PACKAGE_ROOT / "csrc/plugin/step5/step5_swa_decode.hg").read_text()
    swa_ops_path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/swa_decode.py"
    swa_ops = swa_ops_path.read_text()
    swa_patch = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_swa_decode.py"
    ).read_text()

    assert "swa_aiu_prefill_fp8_f16acc_safe_kernel" in prefill_cuh
    assert "swa_aiu_prefill_bf16_kernel" in prefill_cuh
    assert "if (head_sum(d_scaled) > 64.f)" in prefill_cuh
    assert '#include "step5_swa_prefill.cuh"' in decode_hg
    assert "step5_swa_native_prefill(" in decode_hg
    assert "def run_native_swa_prefill(" in swa_ops
    assert "run_native_swa_prefill(" in swa_patch
    assert 'self.kv_cache_dtype in ("fp8", "fp8_e4m3")' in swa_patch

    class FakeTensor:
        def __init__(
            self,
            shape,
            dtype,
            *,
            strides=None,
            ptr=0,
            device="cuda:0",
            is_cuda=True,
            contiguous=True,
        ):
            self.shape = tuple(shape)
            self.dtype = dtype
            self._ptr = ptr
            self.device = device
            self.is_cuda = is_cuda
            self._contiguous = contiguous
            if strides is None:
                st = [1] * len(shape)
                for i in range(len(shape) - 2, -1, -1):
                    st[i] = st[i + 1] * shape[i + 1]
                self._strides = tuple(st)
            else:
                self._strides = tuple(strides)

        def dim(self):
            return len(self.shape)

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def stride(self, i):
            return self._strides[i]

        def data_ptr(self):
            return self._ptr

        def is_contiguous(self):
            return self._contiguous

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        float32="fp32",
        bfloat16="bf16",
        uint8="u8",
        float8_e4m3fn="fp8",
        int32="i32",
    )

    calls = []
    tree = ast.parse(swa_ops)
    ns = {
        "_native_swa_prefill_op": lambda: lambda *args: calls.append(args),
    }
    for fn_name in ("_is_valid_fp8_scale", "run_native_swa_prefill"):
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        exec(
            compile(
                ast.Module(body=[node], type_ignores=[]), str(swa_ops_path), "exec"
            ),
            ns,
        )
    run_prefill = ns["run_native_swa_prefill"]

    prev_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        qs = FakeTensor((1,), "fp32")
        ks = FakeTensor((1,), "fp32")
        vs = FakeTensor((1,), "fp32")
        k_fp8 = FakeTensor((64, 192, 1, 192), "fp8")
        v_fp8 = FakeTensor((64, 192, 1, 192), "fp8")
        k_bf16 = FakeTensor((64, 64, 1, 192), "bf16")
        v_bf16 = FakeTensor((64, 64, 1, 192), "bf16")
        bt = FakeTensor((4, 32), "i32")
        qstart = FakeTensor((5,), "i32")
        slens = FakeTensor((4,), "i32")

        # 1) FP8 + FP8 Q at large M=12288, block_size=192 -> admitted
        q_fp8 = FakeTensor((12288, 16, 192), "fp8")
        g_12k = FakeTensor((12288, 16), "bf16")
        o_12k = FakeTensor((12288, 16, 192), "bf16")
        assert run_prefill(
            q_fp8,
            k_fp8,
            v_fp8,
            bt,
            qstart,
            slens,
            g_12k,
            o_12k,
            0.072,
            3072,
            q_scale=qs,
            k_scale=ks,
            v_scale=vs,
        )
        assert len(calls) == 1 and calls[-1][10] == 8

        # 2) FP8 + BF16 Q at M=1024 -> admitted; at M=4096 -> rejected
        q_bf1k = FakeTensor((1024, 16, 192), "bf16")
        g_1k = FakeTensor((1024, 16), "bf16")
        o_1k = FakeTensor((1024, 16, 192), "bf16")
        assert run_prefill(
            q_bf1k,
            k_fp8,
            v_fp8,
            bt,
            qstart,
            slens,
            g_1k,
            o_1k,
            0.072,
            256,
            k_scale=ks,
            v_scale=vs,
        )
        q_bf4k = FakeTensor((4096, 16, 192), "bf16")
        g_4k = FakeTensor((4096, 16), "bf16")
        o_4k = FakeTensor((4096, 16, 192), "bf16")
        assert not run_prefill(
            q_bf4k,
            k_fp8,
            v_fp8,
            bt,
            qstart,
            slens,
            g_4k,
            o_4k,
            0.072,
            1024,
            k_scale=ks,
            v_scale=vs,
        )

        # 3) BF16 at M=1024 -> admitted; at M=4096 -> rejected
        assert run_prefill(
            q_bf1k, k_bf16, v_bf16, bt, qstart, slens, g_1k, o_1k, 0.072, 256
        )
        assert not run_prefill(
            q_bf4k, k_bf16, v_bf16, bt, qstart, slens, g_4k, o_4k, 0.072, 1024
        )

        # 4) Ultra-skewed mixed batch (1 prefill + 63 decodes) -> rejected
        bt64 = FakeTensor((64, 32), "i32")
        qstart64 = FakeTensor((65,), "i32")
        slens64 = FakeTensor((64,), "i32")
        assert not run_prefill(
            FakeTensor((4159, 16, 192), "fp8"),
            k_fp8,
            v_fp8,
            bt64,
            qstart64,
            slens64,
            FakeTensor((4159, 16), "bf16"),
            FakeTensor((4159, 16, 192), "bf16"),
            0.072,
            4096,
            q_scale=qs,
            k_scale=ks,
            v_scale=vs,
        )

        # 5) Non-64-multiple block_size and misaligned output pointer -> rejected
        k_bad_blk = FakeTensor((64, 48, 1, 192), "fp8")
        v_bad_blk = FakeTensor((64, 48, 1, 192), "fp8")
        assert not run_prefill(
            q_fp8,
            k_bad_blk,
            v_bad_blk,
            bt,
            qstart,
            slens,
            g_12k,
            o_12k,
            0.072,
            3072,
            q_scale=qs,
            k_scale=ks,
            v_scale=vs,
        )
        o_unaligned = FakeTensor((12288, 16, 192), "bf16", ptr=2)
        assert not run_prefill(
            q_fp8,
            k_fp8,
            v_fp8,
            bt,
            qstart,
            slens,
            g_12k,
            o_unaligned,
            0.072,
            3072,
            q_scale=qs,
            k_scale=ks,
            v_scale=vs,
        )
    finally:
        if prev_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_torch


def test_fused_score_select_decode_and_review_fix_contracts():
    """Verify 43cf9ce admission/deadlock contracts and review fixes without torch."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src_cuh = (
        root / "csrc/plugin/step5/step5_dsa/step5_dsa_decode_score_select.cuh"
    ).read_text()
    assert "block >= 64 && block % 64 == 0" in src_cuh
    assert "capacity must be in (0, 8192]" in src_cuh
    assert "step5_dsa::check_devices(" in src_cuh
    assert "bool const nan_fill = need_radix && (valid_total < kTopK);" in src_cuh
    # Ensure neither fast path nor Phase 3 has an early return inside if (live < 128)
    for marker in ("if (live < 128) {",):
        pos = 0
        count = 0
        while True:
            idx = src_cuh.find(marker, pos)
            if idx == -1:
                break
            count += 1
            block = src_cuh[idx : idx + 350]
            assert "return;" not in block.split("} else {")[0]
            pos = idx + len(marker)
        assert count == 2

    src_py = (root / "vllm_sail/patch/performance/step5_dsa_prefill.py").read_text()
    assert "if n < 32 or (n % 4) != 0:" in src_py
    assert (
        "if (not extended_prepared or (fp8_cache and not fp8_mma)) and n > 128:"
        in src_py
    )
    assert "query.shape[1] != 16" in src_py
    assert "kv_cache.stride(2) != 384" in src_py
    assert "(kv_cache.stride(0) % 64) != 0" in src_py
    assert "mean.shape[1] * 8 != block" in src_py
    assert "if (last_off >> 6) > 0xFFFFFFFF:" in src_py

    src_dsa = (root / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    assert 'not envs.is_set("VLLM_SAIL_STEP5_DSA_PREFILL_BACKEND")' in src_dsa

    src_score = (root / "vllm_sail/models/step5/ops/score_pipeline.py").read_text()
    assert "c is not None" in src_score
    assert "_direct_h4_tensor" in src_score
    assert "_legacy_packed" in src_score

    # Round-2 review fixes: bounds/alias checks in score_select, pre-check before
    # sparse_indexer_w GEMM, and extended-prepared capability probe.
    assert "step5_dsa::check_output(active, inputs);" in src_cuh
    assert "at::assert_no_overlap(active, packed_output);" in src_cuh
    assert "active.dim() == 1 && active.size(0) == rows" in src_cuh
    assert "def _op_supports_extended_prepared()" in src_py

    src_jp = (root / "vllm_sail/patch/performance/step5_joint_prepare.py").read_text()
    precheck_idx = src_jp.index("can_fused_joint_prepare_update(")
    proj_idx = src_jp.index("owner.sparse_indexer_w(hidden_states)")
    assert precheck_idx < proj_idx


def test_extended_prepared_probe_fails_closed_without_op():
    """Exercise production _op_supports_extended_prepared & _can_fused_select_and_prepare."""
    import ast
    import sys
    import types
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src_path = root / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    src_text = src_path.read_text()
    tree = ast.parse(src_text)
    wanted = {
        "_op_supports_extended_prepared",
        "_can_fused_select_and_prepare",
    }
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in selected} == wanted
    mod_ast = ast.Module(body=selected, type_ignores=[])

    class _FakeTensor:
        def __init__(self, shape, dtype, strides=None, ptr=0, contiguous=True):
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self._contiguous = contiguous
            self._ptr = ptr
            if strides is None:
                s = [1] * self.ndim
                for i in range(self.ndim - 2, -1, -1):
                    s[i] = s[i + 1] * self.shape[i + 1]
                self._strides = tuple(s)
            else:
                self._strides = tuple(strides)

        def is_contiguous(self):
            return self._contiguous

        def data_ptr(self):
            return self._ptr

        def stride(self, dim):
            return self._strides[dim]

    prev_torch = sys.modules.get("torch")
    try:
        fake_ops = types.SimpleNamespace(_ppu_C=types.SimpleNamespace())
        fake_torch = types.SimpleNamespace(
            ops=fake_ops,
            bfloat16="bf16",
            float32="f32",
            int32="i32",
            int64="i64",
            bool="bool",
            float8_e4m3fn="fp8",
            uint8="u8",
        )
        sys.modules["torch"] = fake_torch

        ns = {
            "modern": types.SimpleNamespace(
                _fp8_cache_dtypes=lambda: ("fp8", "u8"),
            ),
            "envs": types.SimpleNamespace(
                VLLM_SAIL_STEP5_FP8_KV_ATTN_DECODE_USE_FP8_MMA=True,
                VLLM_SAIL_STEP5_DSA_SELECTOR_PPU=True,
                VLLM_SAIL_STEP5_DSA_SELECTOR_FUSED_SORT=True,
            ),
            "backend": lambda: "native",
            "current_platform": types.SimpleNamespace(
                is_ppu=lambda: True,
                has_device_capability=lambda cap: cap == 89,
            ),
        }
        exec(compile(mod_ast, str(src_path), "exec"), ns)
        probe_fn = ns["_op_supports_extended_prepared"]
        can_fn = ns["_can_fused_select_and_prepare"]

        def _check_shape(rows, qlen, kv_dtype, compact_stride):
            block = 64
            s0 = (1 if compact_stride else 2) * block * 384
            kv = _FakeTensor((16, 1, block, 384), kv_dtype, strides=(s0, s0, 384, 1))
            q = _FakeTensor((rows, 16, 192), "bf16")
            out = _FakeTensor((rows, 16, 192), "bf16")
            scores = _FakeTensor((rows, 16388), "f32")
            cur = _FakeTensor((rows,), "i64")
            bt = _FakeTensor((rows // qlen, 16), "i32")
            pos = _FakeTensor((rows,), "i64")
            act = _FakeTensor((rows,), "bool")
            return can_fn(q, kv, scores, cur, 512, bt, pos, act, out, qlen)

        def _raising_probe():
            raise RuntimeError("legacy probe error")

        # 1) Missing probe, False probe, and raising probe all fail closed:
        #    Q1 BF16 compact & M256 Q4 FP8 compact fall back; M128 Q4 BF16 strided passes.
        for probe_val in (None, lambda: False, _raising_probe):
            if probe_val is None:
                if hasattr(
                    fake_ops._ppu_C, "step5_dsa_native_decode_has_extended_prepared"
                ):
                    delattr(
                        fake_ops._ppu_C,
                        "step5_dsa_native_decode_has_extended_prepared",
                    )
            else:
                fake_ops._ppu_C.step5_dsa_native_decode_has_extended_prepared = (
                    probe_val
                )
            assert probe_fn() is False
            assert _check_shape(64, 1, "bf16", compact_stride=True) is False
            assert _check_shape(256, 4, "fp8", compact_stride=True) is False
            assert _check_shape(128, 4, "bf16", compact_stride=False) is True

        # 2) True probe enables all three extended/legacy shapes.
        fake_ops._ppu_C.step5_dsa_native_decode_has_extended_prepared = lambda: True
        assert probe_fn() is True
        assert _check_shape(64, 1, "bf16", compact_stride=True) is True
        assert _check_shape(256, 4, "fp8", compact_stride=True) is True
        assert _check_shape(128, 4, "bf16", compact_stride=False) is True
    finally:
        if prev_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_torch
