# SPDX-License-Identifier: Apache-2.0
"""CPU merge-gate tests for Step-5 native HGGC prefill score dispatch."""

import sys
from types import SimpleNamespace

from tests.support.source import PACKAGE_ROOT, function


class _FakeTensor:
    def __init__(
        self, dtype, shape, strides=None, *, contiguous=True, is_cuda=True, ptr=0
    ):
        self.dtype = dtype
        self.shape = shape
        if strides is None:
            strides = []
            acc = 1
            for s in reversed(shape):
                strides.append(acc)
                acc *= s
            strides.reverse()
            strides = tuple(strides)
        self._strides = strides
        self._contiguous = contiguous
        self.is_cuda = is_cuda
        self.device = "cuda:0"
        self._ptr = ptr

    def dim(self):
        return len(self.shape)

    def stride(self, idx):
        return self._strides[idx]

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr


def _load_grouped_paged_logits(monkeypatch, *, capability=(8, 9), has_native_op=True):
    calls = {"native": [], "triton": []}

    fake_torch = SimpleNamespace(
        float8_e4m3fn="fp8",
        float32="fp32",
        uint8="u8",
        int32="i32",
        float16="fp16",
        cuda=SimpleNamespace(get_device_capability=lambda dev: capability),
        empty=lambda shape, dtype, device: _FakeTensor(dtype, shape),
    )
    fake_triton = SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)

    def _submit(kernel, grid, launch_args, config, *args, **kwargs):
        calls["triton"].append((grid, config))

    fake_custom_ops = SimpleNamespace(
        step5_dsa_prefill_score_native_op=lambda: (
            object() if has_native_op else None
        ),
        step5_dsa_prefill_score_native=lambda *a: calls["native"].append(a),
    )
    fake_envs = SimpleNamespace(VLLM_SAIL_NVTX_PROFILE=False)
    fake_pkg = SimpleNamespace(_custom_ops=fake_custom_ops, envs=fake_envs)
    monkeypatch.setitem(sys.modules, "vllm_sail._custom_ops", fake_custom_ops)
    monkeypatch.setitem(sys.modules, "vllm_sail.envs", fake_envs)
    monkeypatch.setitem(sys.modules, "vllm_sail", fake_pkg)

    namespace = dict(
        torch=fake_torch,
        triton=fake_triton,
        profiled=lambda *a, **kw: (lambda fn: fn),
        _submit_scores=_submit,
        _grouped_scores_sm89="triton_sm89",
    )
    fn = function(
        "vllm_sail/models/step5/ops/sparse_attention_opt.py",
        "grouped_paged_logits",
        namespace,
    )
    return fn, calls


def _make_inputs(rows=64, regions=4095, pages=128, next_n=1, query_stride0=1024):
    q = _FakeTensor("fp8", (rows, 1, 4, 256), (query_stride0, 1024, 256, 1))
    w = _FakeTensor("fp32", (rows, 1, 4), (4, 4, 1))
    packed = _FakeTensor("u8", (2 * pages, 32, 1, 260), (8320, 260, 260, 1))
    lengths = _FakeTensor("i32", (rows // next_n,), (1,))
    spans = _FakeTensor("i32", (max(1, rows // 32), 3), (3, 1))
    return q, w, packed, lengths, spans


def test_grouped_paged_logits_uses_native_on_sm89(monkeypatch):
    fn, calls = _load_grouped_paged_logits(
        monkeypatch, capability=(8, 9), has_native_op=True
    )
    q, w, packed, lengths, spans = _make_inputs(rows=64, regions=4095, pages=128, next_n=2)
    out = fn(
        q,
        w,
        packed,
        lengths,
        spans,
        4095,
        128,
        4,
        2,
        group_rows=32,
        unit_scales_h4=True,
    )
    assert out.shape == (64, 4095)
    assert len(calls["native"]) == 1
    assert len(calls["triton"]) == 0
    assert calls["native"][0][-3:] == (4095, 128, 2)


def test_grouped_paged_logits_falls_back_when_ineligible(monkeypatch):
    # Fallback when unit_scales_h4=False
    fn, calls = _load_grouped_paged_logits(
        monkeypatch, capability=(8, 9), has_native_op=True
    )
    q, w, packed, lengths, spans = _make_inputs()
    fn(q, w, packed, lengths, spans, 4095, 128, 4, 1, group_rows=32, unit_scales_h4=False)
    assert len(calls["native"]) == 0
    assert len(calls["triton"]) == 1

    # Fallback when native op is unavailable
    fn2, calls2 = _load_grouped_paged_logits(
        monkeypatch, capability=(8, 9), has_native_op=False
    )
    fn2(q, w, packed, lengths, spans, 4095, 128, 4, 1, group_rows=32, unit_scales_h4=True)
    assert len(calls2["native"]) == 0
    assert len(calls2["triton"]) == 1

    # Fallback when stride-compliant query or weights has unaligned base address
    for field in ("query", "weights", "packed"):
        fn3, calls3 = _load_grouped_paged_logits(
            monkeypatch, capability=(8, 9), has_native_op=True
        )
        q3, w3, p3, l3, s3 = _make_inputs()
        if field == "query":
            q3 = _FakeTensor(q3.dtype, q3.shape, q3._strides, ptr=4)
        elif field == "weights":
            w3 = _FakeTensor(w3.dtype, w3.shape, w3._strides, ptr=4)
        else:
            p3 = _FakeTensor(p3.dtype, p3.shape, p3._strides, ptr=4)
        fn3(
            q3,
            w3,
            p3,
            l3,
            s3,
            4095,
            128,
            4,
            1,
            group_rows=32,
            unit_scales_h4=True,
        )
        assert len(calls3["native"]) == 0
        assert len(calls3["triton"]) == 1


def test_native_prefill_score_source_wiring():
    root = PACKAGE_ROOT
    hg = (root / "csrc/plugin/step5/step5_dsa_selector_v2_1024.hg").read_text()
    bindings = (root / "csrc/plugin/step5/step5_dsa_selector_v2_bindings.cpp").read_text()
    custom_ops = (root / "vllm_sail/_custom_ops.py").read_text()
    assert "step5_dsa_prefill_score_native.cuh" in hg
    assert "step5_dsa_prefill_score_native" in bindings
    assert "def step5_dsa_prefill_score_native(" in custom_ops
