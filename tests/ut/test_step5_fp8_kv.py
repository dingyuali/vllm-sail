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


def test_dsa_native_fp8_decode_and_fused_selector_routing_contract():
    dsa = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    prefill_patch = (
        PACKAGE_ROOT / "vllm_sail/patch/performance/step5_dsa_prefill.py"
    ).read_text()
    bindings = (PACKAGE_ROOT / "csrc/plugin/step5/step5_native_bindings.hg").read_text()
    assert "def _valid_fp8_decode_scale(" in dsa
    assert 'return "fp8_kv_scale"' in dsa
    assert 'allow_fp8 = decode_op_kind(q.device) != "decode_sm80"' in dsa
    assert "modern._fp8_cache_dtypes()" in prefill_patch
    assert "Tensor? k_scale=None, Tensor? v_scale=None" in bindings


def test_decode_reason_fp8_scale_and_capability_behavior():
    """Exercise decode_reason logic with lightweight mock tensors (no torch needed)."""
    from types import SimpleNamespace

    path = PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py"
    tree = ast.parse(path.read_text())

    class FakeTensor:
        def __init__(self, dtype, device="cuda:0", numel=1, is_cuda=True):
            self.dtype = dtype
            self.device = device
            self._numel = numel
            self.is_cuda = is_cuda

        def numel(self):
            return self._numel

        def is_contiguous(self):
            return True

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        float32="fp32",
        bfloat16="bf16",
        uint8="u8",
        float8_e4m3fn="fp8",
        bool="bool",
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
    """Verify paged FP8 prefill op registration and q_len<=512 routing exist."""
    ops_src = (PACKAGE_ROOT / "vllm_sail/_custom_ops.py").read_text()
    dsa_src = (PACKAGE_ROOT / "vllm_sail/models/step5/ops/dsa_native.py").read_text()
    hg_src = (PACKAGE_ROOT / "csrc/plugin/step5/step5_dsa_fp8_prefill.hg").read_text()

    assert "def step5_dsa_fp8_prefill_paged_op" in ops_src
    assert "step5_dsa_fp8_prefill_paged_op()" in dsa_src
    assert "query.shape[0] <= 512" in dsa_src
    assert "step5_dsa_fp8_prefill_paged" in hg_src
    assert "preprocess_fp8_joint" in hg_src
    assert "preprocess_fp8_paged_joint" in hg_src
