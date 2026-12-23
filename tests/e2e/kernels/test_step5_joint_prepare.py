# SPDX-License-Identifier: Apache-2.0
"""Check Step5 joint dispatch against split preparation on PPU."""

import pytest

from tests.e2e.kernels.test_step5_decode_split_prep import _inputs

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _setup(monkeypatch, half=False):
    import vllm_sail

    monkeypatch.setenv("VLLM_STEP5_INDEXER_FP8_AS_FP16", str(int(half)))
    monkeypatch.setenv("VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV", "1")
    monkeypatch.setenv("VLLM_SAIL_STEP5_INDEXER_PER_TOKEN", "1")
    vllm_sail.register_out_of_tree()


def _assert_equivalent(actual, expected, *, per_token=False, multiwarp_bf16=False):
    import torch

    for x, y in zip(actual, expected, strict=True):
        if per_token and x.dtype == torch.float16:
            x, y = x.to(torch.float8_e4m3fn), y.to(torch.float8_e4m3fn)
        if x.dtype == torch.float8_e4m3fn:
            x, y = x.view(torch.uint8), y.view(torch.uint8)
            if per_token:
                # Q norm's summation layout changes. Adjacent finite codes
                # and either sign of zero are permitted by this specialization.
                x, y = x.to(torch.int16), y.to(torch.int16)
                x = torch.where(x == 128, 0, x)
                y = torch.where(y == 128, 0, y)
                assert (x - y).abs().max().item() <= 1
                assert (x != y).sum().item() <= 32
                continue
        if multiwarp_bf16 and x.dtype == torch.bfloat16:
            # _sliding_paired_grouped uses tile=4, num_warps=2 (2-warp reduction
            # order) vs 1-warp joint_prepare; match test_step5_qknorm_rope_cache
            # tolerance and verify >99.999% bitwise identity.
            torch.testing.assert_close(x, y, atol=0.008, rtol=0.008)
            assert (x != y).sum().item() <= max(4, x.numel() // 100000)
            continue
        torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,csa,half,fp32",
    [
        (4, True, True, True),
        (8, True, False, False),
        (12, True, True, False),
        (16, False, False, False),
        (56, True, True, False),
        (56, True, False, False),
        (96, False, True, True),
        (128, True, False, False),
    ],
)
def test_decode_joint_matches_split(monkeypatch, rows, csa, half, fp32):
    import torch
    from vllm.models.step5.nvidia.ops import qkv_indexer_norm_rope as upstream

    from vllm_sail.models.step5.ops import decode_split_prep, joint_qknorm_rope_cache

    _setup(monkeypatch, half)
    args, main, state = _inputs(rows, half, csa)
    if not fp32:
        args = (*args[:2], args[2].to(torch.bfloat16), *args[3:])
    main = (main[0], main[1].float(), main[2].float(), *main[3:])
    extras = {}
    if state is not None:
        # Prime the ring without executing a closing row concurrently with
        # its predecessors, then restore the same initial state for both runs.
        state.ring.rows.normal_(std=0.1)
        args[7].fill_(7)
        args[7][::2] = 6
        state.ring.rows = state.ring.rows.repeat(rows, 1)
        state.ring.metadata().base.copy_(
            torch.arange(rows, device="cuda") * state.ring.capacity
        )
        state.slots = torch.arange(rows, device="cuda") * 8 + args[7]
        state.cache.mean = state.cache.mean.repeat((rows + 31) // 32, 1, 1)
        extras = dict(
            decode_cache=state.cache,
            decode_ring=state.ring,
            decode_z=state.z,
            decode_slots=state.slots,
        )

    initial_ring = state.ring.rows.clone() if state is not None else None
    expected = decode_split_prep._split_prepare(
        *args,
        False,
        main,
        *(
            extras.get(name)
            for name in ("decode_cache", "decode_ring", "decode_z", "decode_slots")
        ),
    )
    expected_cache = tuple(t.clone() for t in main[5:7])
    expected_state = state.cache.mean.clone() if state is not None else None
    if state is not None:
        expected_ring = state.ring.rows.clone()
        state.ring.rows.copy_(initial_ring)
        state.cache.mean.zero_()
    calls = []
    original = joint_qknorm_rope_cache.joint_prepare

    def record(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(joint_qknorm_rope_cache, "joint_prepare", record)
    actual = upstream.qkv_indexer_norm_rope(*args, main_inputs=main, **extras)
    assert calls == [1]
    _assert_equivalent(actual, expected)
    _assert_equivalent(main[5:7], expected_cache)
    if state is not None:
        _assert_equivalent(
            (state.cache.mean, state.ring.rows), (expected_state, expected_ring)
        )


@pytest.mark.parametrize(
    "rows,half,heads,main_rotary,fp8_kv",
    [
        (8, False, 4, 64, False),
        (128, False, 4, 64, False),
        (32768, False, 4, 64, False),
        (65537, False, 4, 64, False),
        (129, False, 4, 64, False),
        (256, False, 4, 192, False),
        (512, True, 4, 64, False),
        (512, False, 8, 64, False),
        (512, False, 4, 192, False),
        (1023, True, 4, 192, False),
        (4096, True, 8, 64, False),
        (4096, False, 4, 192, False),
        (1023, False, 4, 64, False),
        (1024, True, 4, 64, False),
        (4096, False, 4, 64, False),
        (12288, False, 4, 64, False),
        (12288, True, 4, 64, False),
        (12288, False, 8, 64, False),
        (12288, True, 8, 64, False),
        (129, False, 4, 64, True),
        (512, False, 4, 64, True),
        (1024, False, 4, 64, True),
        (12288, False, 4, 64, True),
        (12288, False, 8, 64, True),
        (12288, True, 4, 64, True),
    ],
)
def test_prefill_joint_model_entry(monkeypatch, rows, half, heads, main_rotary, fp8_kv):
    from types import SimpleNamespace

    import torch
    from vllm import _custom_ops
    from vllm.models.step5.nvidia import model
    from vllm.models.step5.nvidia.ops import indexer_norm_rope

    _setup(monkeypatch, half)
    args, main, _ = _inputs(rows, half, False)
    q_in, k_in, w_in, qw, kw, kb, rope, pos, eps, center = args
    w_in = w_in.to(torch.bfloat16)
    qkv = main[0]
    nq = 16 if heads == 4 else 8
    if heads == 8:
        qkv = torch.cat((qkv[:, : nq * 192], qkv[:, 16 * 192 :]), 1)
        q_in = torch.cat((q_in, q_in), 1)
        w_in = torch.cat((w_in, w_in), 1)
        rope = rope.repeat(1, 2).contiguous()
    qkv_size = (nq + 2) * 192
    fused = torch.cat((qkv, q_in, k_in, k_in, qkv[:, :nq]), dim=1)
    qkv, qkzg = fused[:, :qkv_size], fused[:, qkv_size:]
    q_in, k_in, z, gate = qkzg.split((heads * 256, 256, 256, nq), dim=1)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    slots[-5:] = -1
    cache = torch.zeros(
        ((rows + 63) // 64, 64, 1, 192),
        device="cuda",
        dtype=torch.uint8 if fp8_kv else qkv.dtype,
    )
    vc = torch.zeros_like(cache)
    main_rope = main[3].repeat(1, main_rotary // 64).contiguous()
    q_norm, k_norm = (
        SimpleNamespace(weight=w.float(), variance_epsilon=eps) for w in main[1:3]
    )
    k_scale = torch.tensor(0.6, device="cuda") if fp8_kv else None
    v_scale = torch.tensor(0.75, device="cuda") if fp8_kv else None
    # Bound the split reference's launch grid for the multi-plane test.
    main_chunks = [
        _custom_ops.fused_qknorm_rope_cache(
            qkv_chunk,
            q_norm.weight,
            k_norm.weight,
            main_rope,
            pos_chunk,
            slots_chunk,
            cache,
            vc,
            nq,
            1,
            192,
            main_rotary,
            eps,
            1.0,
            "fp8" if fp8_kv else "auto",
            k_scale,
            v_scale,
        )[:2]
        for qkv_chunk, pos_chunk, slots_chunk in zip(
            qkv.split(65535), pos.split(65535), slots.split(65535), strict=True
        )
    ]
    expected_main = tuple(
        torch.cat(chunks) for chunks in zip(*main_chunks, strict=True)
    )
    expected_index = indexer_norm_rope.indexer_norm_rope(
        q_in,
        k_in,
        w_in,
        qw,
        kw,
        kb,
        rope,
        pos,
        eps,
        center,
    )
    expected_cache = cache.clone(), vc.clone()
    cache.zero_()
    vc.zero_()
    sparse = SimpleNamespace(
        fuse_qkv_preparation=True,
        _indexer_native_rope=False,
        sparse_rotary_emb=SimpleNamespace(cos_sin_cache=rope),
    )

    def check_prepared(_pos, _hidden, q, k, v, *, prepared_indexer, **kwargs):
        assert prepared_indexer is not None
        _assert_equivalent(
            (q, k),
            expected_main,
            multiwarp_bf16=(main_rotary == 192 and rows > 128),
        )
        _assert_equivalent((v,), (qkv[:, (nq + 1) * 192 :],))
        _assert_equivalent(prepared_indexer[:3], expected_index, per_token=rows >= 1024)
        _assert_equivalent(
            (cache, vc),
            expected_cache,
            multiwarp_bf16=(main_rotary == 192 and rows > 128),
        )
        assert not prepared_indexer[-1]
        return q, gate

    sparse.forward = check_prepared
    owner = SimpleNamespace(
        use_dsa_backend=True,
        qkv_indexer_proj=lambda _: (qkv, qkzg),
        fuse_swa_gate=False,
        sparse_attn=sparse,
        attn=SimpleNamespace(
            layer_name="test",
            kv_cache_dtype="fp8" if fp8_kv else "auto",
            impl=SimpleNamespace(
                num_speculative_tokens=0,
                _split_kv_cache=lambda _: (cache, vc),
            ),
            _k_scale=k_scale,
            _v_scale=v_scale,
        ),
        q_norm=q_norm,
        k_norm=k_norm,
        rotary_emb=SimpleNamespace(cos_sin_cache=main_rope),
        zero_centered=center,
        num_heads=nq,
        num_kv_heads=1,
        use_rope=True,
        rotary_dim=main_rotary,
        use_head_wise_attn_gate=False,
        o_proj=lambda x: (x, None),
        sparse_indexer_w=lambda _: (w_in, None),
        sparse_indexer_q_norm=SimpleNamespace(weight=qw, variance_epsilon=eps),
        sparse_indexer_k_norm=SimpleNamespace(weight=kw, bias=kb),
    )
    owner.qkv_indexer_proj.split_indexer = lambda _: (q_in, k_in, z, gate)
    monkeypatch.setattr(
        model, "get_attention_context", lambda _: (None, None, cache, slots)
    )
    monkeypatch.setattr(
        model,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=None),
    )
    monkeypatch.setattr(model, "_can_fuse_decode_aux", lambda *_: False)
    model.Step5Attention.forward(owner, pos, qkv)


@pytest.mark.parametrize("rows", [32, 128])
def test_decode_joint_fp8_main_kv(monkeypatch, rows):
    import torch
    from vllm import _custom_ops
    from vllm.models.step5.nvidia.ops import indexer_norm_rope, qkv_indexer_norm_rope

    from vllm_sail.models.step5.ops import joint_qknorm_rope_cache

    _setup(monkeypatch)
    args, main, _ = _inputs(rows, False, False)
    args = (*args[:2], args[2].bfloat16(), *args[3:])
    qkv, qw, kw, rope, slots = main[:5]
    qw, kw = qw.float(), kw.float()
    kc, vc = (torch.zeros_like(cache, dtype=torch.uint8) for cache in main[5:7])
    ks, vs = (torch.tensor(scale, device="cuda") for scale in (0.6, 0.75))
    main = (qkv, qw, kw, rope, slots, kc, vc, *main[7:12], ks, vs)
    main_reference = _custom_ops.fused_qknorm_rope_cache(
        qkv,
        qw,
        kw,
        rope,
        args[7],
        slots,
        kc,
        vc,
        16,
        1,
        192,
        64,
        args[8],
        1.0,
        "fp8",
        ks,
        vs,
    )
    index_reference = indexer_norm_rope.indexer_norm_rope(*args)
    cache_reference = kc.clone(), vc.clone()
    kc.zero_()
    vc.zero_()
    calls = []
    joint = joint_qknorm_rope_cache.joint_prepare

    def record(*args, **kwargs):
        calls.append(True)
        return joint(*args, **kwargs)

    monkeypatch.setattr(joint_qknorm_rope_cache, "joint_prepare", record)
    actual = qkv_indexer_norm_rope.qkv_indexer_norm_rope(*args, main_inputs=main)
    assert calls == [True]
    _assert_equivalent(actual, (*index_reference, *main_reference))
    _assert_equivalent((kc, vc), cache_reference)
