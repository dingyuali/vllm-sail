# SPDX-License-Identifier: Apache-2.0
"""M890 numerical regressions for Step-5 native CSA summary update (_update_verify)."""

import pytest

pytestmark = [pytest.mark.ppu, pytest.mark.cap89]


def _e4m3_ulp_distance(a_u8, b_u8):
    """Return max ULP distance between two uint8-viewed FP8 E4M3FN tensors."""
    import torch

    a = a_u8.to(torch.int32)
    b = b_u8.to(torch.int32)
    a_nan = (a & 0x7F) == 0x7F
    b_nan = (b & 0x7F) == 0x7F
    assert torch.equal(a_nan, b_nan), "FP8 E4M3 NaN mask mismatch"

    # Map finite E4M3FN codes to a monotonic signed integer line where +0 == -0 == 0.
    def _to_ordered(x):
        mag = x & 0x7F
        neg = (x & 0x80) != 0
        return torch.where(neg, -mag, mag)

    diff = (_to_ordered(a) - _to_ordered(b)).abs()
    diff = torch.where(a_nan, torch.zeros_like(diff), diff)
    return int(diff.max().item()) if diff.numel() > 0 else 0


def _make_update_verify_inputs(
    block_size: int,
    ring_capacity: int,
    count: int,
    device: str = "cuda",
    seed: int = 2026,
):
    import torch

    num_reqs = 12
    total_tokens = num_reqs * count
    regions_per_block = block_size // 8
    num_blocks = num_reqs * 4 + 4
    ring_rows = num_reqs * ring_capacity

    gen = torch.Generator(device="cpu").manual_seed(seed)
    key = (
        torch.randn((total_tokens, 1, 256), generator=gen, dtype=torch.float32) * 2.0
    ).to(dtype=torch.bfloat16, device=device)
    z = (
        torch.randn((total_tokens, 1, 256), generator=gen, dtype=torch.float32) * 1.5
    ).to(dtype=torch.bfloat16, device=device)

    # Request 10: NaN propagation; Request 11: +/- 448 FP8 E4M3 saturation.
    key[10 * count, 0, 7] = float("nan")
    z[10 * count + (count - 1), 0, 19] = float("nan")
    key[11 * count : 12 * count, 0, :64] = 600.0
    key[11 * count : 12 * count, 0, 64:128] = -600.0

    query_start_loc = torch.arange(
        0, (num_reqs + 1) * count, count, dtype=torch.int32, device=device
    )

    # Requests 0..7 cover all 8 seq % 8 phases; 8..11 exercise edge cases.
    seq_vals = [max(24, count + 8) + (r % 8) for r in range(num_reqs)]
    seq_lens = torch.tensor(seq_vals, dtype=torch.int32, device=device)

    slots = torch.empty((total_tokens,), dtype=torch.int64, device=device)
    ring_base = torch.empty((total_tokens,), dtype=torch.int64, device=device)
    for r in range(num_reqs):
        s0 = r * count
        s1 = s0 + count
        if r == 8:
            # Inactive slot (< 0)
            slots[s0:s1] = -1
            ring_base[s0:s1] = r * ring_capacity
        elif r == 9:
            # Negative ring_base (< 0)
            slots[s0:s1] = r * block_size + torch.arange(count, device=device)
            ring_base[s0:s1] = -1
        else:
            # Map each token's position into distinct valid blocks
            first_pos = seq_vals[r] - count
            blk_base = (r * 3) * block_size
            pos_range = torch.arange(
                first_pos, seq_vals[r], dtype=torch.int64, device=device
            )
            slots[s0:s1] = blk_base + (pos_range % (block_size * 2))
            ring_base[s0:s1] = r * ring_capacity

    # Production-like BLNHC mean layout: non-contiguous block stride via view.
    mean_storage = torch.randint(
        0,
        120,
        (num_blocks, regions_per_block + 2, 256),
        dtype=torch.uint8,
        device=device,
    )
    mean = mean_storage[:, :regions_per_block, :]

    ring = (torch.randn((ring_rows, 512), generator=gen, dtype=torch.float32) * 1.5).to(
        dtype=torch.bfloat16, device=device
    )

    return key, z, slots, query_start_loc, seq_lens, ring_base, mean, ring


def _get_unpatched_triton_update_verify():
    import importlib

    mod = importlib.import_module("vllm.models.step5.nvidia.ops.summary_update")
    fn = mod.update_verify
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return mod, fn


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
@pytest.mark.parametrize("ring_capacity", [8, 16])
@pytest.mark.parametrize("count", [1, 2, 4, 8, 12])
def test_native_update_verify_matches_triton_reference(
    block_size, ring_capacity, count
):
    """40 edge-case configs: ring must be bit-exact and mean max_ulp <= 1."""
    import torch

    from vllm_sail import _custom_ops

    if _custom_ops.step5_dsa_update_verify_op() is None:
        pytest.skip("step5_dsa_update_verify op is not compiled")

    _, triton_update_verify = _get_unpatched_triton_update_verify()
    seed = block_size * 100 + ring_capacity * 10 + count
    key, z, slots, qstart, seqlens, ring_base, mean_ref, ring_ref = (
        _make_update_verify_inputs(block_size, ring_capacity, count, seed=seed)
    )
    mean_native = mean_ref.clone()
    ring_native = ring_ref.clone()

    triton_update_verify(
        key, z, slots, qstart, seqlens, ring_base, mean_ref, ring_ref, ring_capacity
    )
    _custom_ops.step5_dsa_update_verify(
        key,
        z,
        slots,
        qstart,
        seqlens,
        ring_base,
        mean_native,
        ring_native,
        ring_capacity,
    )

    assert torch.equal(ring_native.view(torch.uint16), ring_ref.view(torch.uint16)), (
        f"ring mismatch for block_size={block_size}, ring_capacity={ring_capacity}, count={count}"
    )

    max_ulp = _e4m3_ulp_distance(mean_native, mean_ref)
    assert max_ulp <= 1, (
        f"mean max_ulp={max_ulp} > 1 for "
        f"block_size={block_size}, ring_capacity={ring_capacity}, count={count}"
    )


def test_native_update_verify_patched_routing_and_graph_replay(monkeypatch):
    """Verify patched summary_update.update_verify routes eligible inputs & replays in graph."""
    import torch

    import vllm_sail
    from vllm_sail import _custom_ops

    vllm_sail.register_out_of_tree()
    from vllm_sail.patch.performance import step5_dsa_prefill

    if _custom_ops.step5_dsa_update_verify_op() is None:
        pytest.skip("step5_dsa_update_verify op is not compiled")

    step5_dsa_prefill.install()
    summary_mod, triton_update_verify = _get_unpatched_triton_update_verify()

    key, z, slots, qstart, seqlens, ring_base, mean_init, ring_init = (
        _make_update_verify_inputs(block_size=64, ring_capacity=16, count=4, seed=99)
    )

    # 1. Verify eligible inputs hit native op and replay cleanly in a CUDA Graph.
    native_calls = 0
    real_native = _custom_ops.step5_dsa_update_verify

    def _counting_native(*args, **kwargs):
        nonlocal native_calls
        native_calls += 1
        return real_native(*args, **kwargs)

    monkeypatch.setattr(_custom_ops, "step5_dsa_update_verify", _counting_native)

    mean_g = mean_init.clone()
    ring_g = ring_init.clone()
    summary_mod.update_verify(
        key, z, slots, qstart, seqlens, ring_base, mean_g, ring_g, 16
    )
    assert native_calls == 1

    mean_g.copy_(mean_init)
    ring_g.copy_(ring_init)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        summary_mod.update_verify(
            key, z, slots, qstart, seqlens, ring_base, mean_g, ring_g, 16
        )

    mean_ref = mean_init.clone()
    ring_ref = ring_init.clone()
    for _ in range(3):
        mean_g.copy_(mean_init)
        ring_g.copy_(ring_init)
        graph.replay()
        mean_ref.copy_(mean_init)
        ring_ref.copy_(ring_init)
        triton_update_verify(
            key, z, slots, qstart, seqlens, ring_base, mean_ref, ring_ref, 16
        )
        assert torch.equal(ring_g.view(torch.uint16), ring_ref.view(torch.uint16))
        assert _e4m3_ulp_distance(mean_g, mean_ref) <= 1

    # 2. Verify ineligible input (misaligned key stride) falls back to upstream Triton.
    calls_before = native_calls
    bad_key = torch.empty((key.shape[0], 1, 257), dtype=torch.bfloat16, device="cuda")[
        :, :, :256
    ]
    bad_key.copy_(key)
    mean_fb = mean_init.clone()
    ring_fb = ring_init.clone()
    summary_mod.update_verify(
        bad_key, z, slots, qstart, seqlens, ring_base, mean_fb, ring_fb, 16
    )
    assert native_calls == calls_before
    assert torch.equal(ring_fb.view(torch.uint16), ring_ref.view(torch.uint16))


@pytest.mark.parametrize("geometry", [(16, 4, 32), (8, 8, 64)])
@pytest.mark.parametrize("fp8_kv", [False, True])
@pytest.mark.parametrize(
    "block_size,ring_capacity,count", [(64, 8, 4), (192, 16, 4), (64, 16, 12)]
)
def test_fused_joint_prepare_update_matches_separate(
    geometry, fp8_kv, block_size, ring_capacity, count
):
    """Verify 1-launch HGGC joint_prepare_and_update_verify matches separate kernels."""
    import torch

    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.joint_qknorm_rope_cache import (
        can_fused_joint_prepare_update,
        joint_prepare,
        joint_prepare_and_update_verify,
    )

    assert _custom_ops.step5_dsa_joint_prepare_update_op() is not None, (
        "step5_dsa_joint_prepare_update op is not compiled"
    )

    nq, i_heads, i_rot = geometry
    nk, m_rot = 1, 64
    num_reqs = 12
    tokens = num_reqs * count
    seed = nq * 1000 + int(fp8_kv) * 100 + block_size + count
    torch.manual_seed(seed)

    _, z, slots, qstart, seqlens, ring_base, mean_ref, ring_ref = (
        _make_update_verify_inputs(block_size, ring_capacity, count, seed=seed)
    )
    z = z.view(tokens, 256)
    # Remove NaN from z for clean joint_prepare comparison where inputs are finite;
    # keep inactive slot (req 8), negative ring_base (req 9), and wrap-around phases.
    z = torch.nan_to_num(z, nan=0.25)

    iq = torch.randn((tokens, i_heads * 256), device="cuda", dtype=torch.bfloat16)
    ik = torch.randn((tokens, 256), device="cuda", dtype=torch.bfloat16)
    iw = torch.randn((tokens, i_heads), device="cuda", dtype=torch.float32)
    iqw = torch.randn((256,), device="cuda", dtype=torch.bfloat16) * 0.2
    ikw = torch.randn((256,), device="cuda", dtype=torch.bfloat16) * 0.2
    ikb = torch.randn((256,), device="cuda", dtype=torch.bfloat16) * 0.1
    irope = torch.randn((256, i_rot), device="cuda", dtype=torch.bfloat16)
    positions = torch.cat(
        [
            torch.arange(
                int(seqlens[r]) - count,
                int(seqlens[r]),
                device="cuda",
                dtype=torch.int64,
            )
            for r in range(num_reqs)
        ]
    )

    qkv = torch.randn(
        (tokens, (nq + 2 * nk) * 192), device="cuda", dtype=torch.bfloat16
    )
    mqw = torch.randn((192,), device="cuda", dtype=torch.float32) * 0.2
    mkw = torch.randn((192,), device="cuda", dtype=torch.float32) * 0.2
    mrope = torch.randn((256, m_rot), device="cuda", dtype=torch.bfloat16)
    num_blocks = mean_ref.shape[0]
    kv_dt = torch.float8_e4m3fn if fp8_kv else torch.bfloat16
    kc_ref = torch.zeros((num_blocks, block_size, nk, 192), device="cuda", dtype=kv_dt)
    vc_ref = torch.zeros_like(kc_ref)
    kc_got = torch.zeros_like(kc_ref)
    vc_got = torch.zeros_like(kc_ref)
    ks = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    vs = torch.tensor([0.25], device="cuda", dtype=torch.float32)

    main_ref = (
        qkv,
        mqw,
        mkw,
        mrope,
        slots,
        kc_ref,
        vc_ref,
        nq,
        nk,
        m_rot,
        1e-5,
        1.0,
        ks,
        vs,
    )
    main_got = (
        qkv,
        mqw,
        mkw,
        mrope,
        slots,
        kc_got,
        vc_got,
        nq,
        nk,
        m_rot,
        1e-5,
        1.0,
        ks,
        vs,
    )

    mean_got = mean_ref.clone()
    ring_got = ring_ref.clone()

    assert can_fused_joint_prepare_update(
        iq,
        ik,
        iw,
        iqw,
        ikw,
        ikb,
        irope,
        positions,
        1.0,
        main_got,
        z,
        slots,
        qstart,
        seqlens,
        ring_base,
        mean_got,
        ring_got,
        ring_capacity,
    )

    q_ref, k_ref, w_ref, mq_ref, mk_ref, mv_ref = joint_prepare(
        iq, ik, iw, iqw, ikw, ikb, irope, positions, 1e-5, 1.0, False, main_ref
    )
    _custom_ops.step5_dsa_update_verify(
        k_ref,
        z.view(tokens, 1, 256),
        slots,
        qstart,
        seqlens,
        ring_base,
        mean_ref,
        ring_ref,
        ring_capacity,
    )

    q_got, k_got, w_got, mq_got, mk_got, mv_got = joint_prepare_and_update_verify(
        iq,
        ik,
        iw,
        iqw,
        ikw,
        ikb,
        irope,
        positions,
        1e-5,
        1.0,
        False,
        main_got,
        z,
        slots,
        qstart,
        seqlens,
        ring_base,
        mean_got,
        ring_got,
        ring_capacity,
    )

    assert _e4m3_ulp_distance(q_got.view(torch.uint8), q_ref.view(torch.uint8)) <= 1
    torch.testing.assert_close(k_got, k_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w_got, w_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mq_got, mq_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(mk_got, mk_ref, atol=2e-2, rtol=2e-2)
    # Pin all Q/K heads' RoPE channels (dims 0..63) to <= 1 BF16 ULP against
    # split reference so FMA operand-order regressions cannot hide behind 2e-2.
    for got_t, ref_t in (
        (mq_got.view(-1, nq, 192)[..., :64], mq_ref.view(-1, nq, 192)[..., :64]),
        (mk_got.view(-1, nk, 192)[..., :64], mk_ref.view(-1, nk, 192)[..., :64]),
    ):
        g_bits = got_t.contiguous().view(torch.uint16).to(torch.int32)
        r_bits = ref_t.contiguous().view(torch.uint16).to(torch.int32)
        g_ord = torch.where((g_bits & 0x8000) != 0, 0x8000 - g_bits, g_bits)
        r_ord = torch.where((r_bits & 0x8000) != 0, 0x8000 - r_bits, r_bits)
        assert (g_ord - r_ord).abs().max().item() <= 1
    assert mv_got.data_ptr() == mv_ref.data_ptr()
    if fp8_kv:
        assert (
            _e4m3_ulp_distance(kc_got.view(torch.uint8), kc_ref.view(torch.uint8)) <= 1
        )
        assert (
            _e4m3_ulp_distance(vc_got.view(torch.uint8), vc_ref.view(torch.uint8)) <= 1
        )
    else:
        torch.testing.assert_close(kc_got, kc_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(vc_got, vc_ref, atol=0, rtol=0)
    torch.testing.assert_close(ring_got, ring_ref, atol=2e-2, rtol=2e-2)
    assert _e4m3_ulp_distance(mean_got, mean_ref) <= 1


def test_fused_joint_prepare_update_graph_replay_and_skip_hook():
    """Verify CUDA Graph replay of fused op and _SKIP_UPDATE_VERIFY hook."""
    import torch

    import vllm_sail
    from vllm_sail import _custom_ops
    from vllm_sail.models.step5.ops.joint_qknorm_rope_cache import (
        joint_prepare,
        joint_prepare_and_update_verify,
    )

    assert _custom_ops.step5_dsa_joint_prepare_update_op() is not None, (
        "step5_dsa_joint_prepare_update op is not compiled"
    )

    vllm_sail.register_out_of_tree()
    from vllm_sail.patch.performance import step5_dsa_prefill

    step5_dsa_prefill.install()
    assert step5_dsa_prefill.verify_skip_enabled()

    # Check _wrap_decode_summary_updated skips update_verify when summary_updated=True
    summary_mod, _ = _get_unpatched_triton_update_verify()
    key_d, z_d, slots_d, qstart_d, seqlens_d, ring_base_d, mean_d, ring_d = (
        _make_update_verify_inputs(block_size=64, ring_capacity=16, count=4, seed=77)
    )
    mean_orig = mean_d.clone()
    ring_orig = ring_d.clone()

    class _DummyImpl:
        num_speculative_tokens = 3

    def _dummy_decode(self, *, summary_updated=False):
        assert not summary_updated
        summary_mod.update_verify(
            key_d, z_d, slots_d, qstart_d, seqlens_d, ring_base_d, mean_d, ring_d, 16
        )

    wrapped = step5_dsa_prefill._wrap_decode_summary_updated(_dummy_decode)
    wrapped(_DummyImpl(), summary_updated=True)
    assert torch.equal(mean_d, mean_orig)
    assert torch.equal(ring_d, ring_orig)

    # CUDA Graph replay parity
    nq, i_heads, i_rot, nk, m_rot, count, block_size, ring_capacity = (
        16,
        4,
        32,
        1,
        64,
        4,
        192,
        16,
    )
    num_reqs = 12
    tokens = num_reqs * count
    torch.manual_seed(321)
    _, z, slots, qstart, seqlens, ring_base, mean_init, ring_init = (
        _make_update_verify_inputs(block_size, ring_capacity, count, seed=321)
    )
    z = torch.nan_to_num(z.view(tokens, 256), nan=0.1)
    iq = torch.randn((tokens, i_heads * 256), device="cuda", dtype=torch.bfloat16)
    ik = torch.randn((tokens, 256), device="cuda", dtype=torch.bfloat16)
    iw = torch.randn((tokens, i_heads), device="cuda", dtype=torch.float32)
    iqw = torch.randn((256,), device="cuda", dtype=torch.bfloat16) * 0.2
    ikw = torch.randn((256,), device="cuda", dtype=torch.bfloat16) * 0.2
    ikb = torch.randn((256,), device="cuda", dtype=torch.bfloat16) * 0.1
    irope = torch.randn((256, i_rot), device="cuda", dtype=torch.bfloat16)
    positions = torch.cat(
        [
            torch.arange(
                int(seqlens[r]) - count,
                int(seqlens[r]),
                device="cuda",
                dtype=torch.int64,
            )
            for r in range(num_reqs)
        ]
    )
    qkv = torch.randn(
        (tokens, (nq + 2 * nk) * 192), device="cuda", dtype=torch.bfloat16
    )
    mqw = torch.randn((192,), device="cuda", dtype=torch.float32) * 0.2
    mkw = torch.randn((192,), device="cuda", dtype=torch.float32) * 0.2
    mrope = torch.randn((256, m_rot), device="cuda", dtype=torch.bfloat16)
    num_blocks = mean_init.shape[0]
    kc_g = torch.zeros(
        (num_blocks, block_size, nk, 192), device="cuda", dtype=torch.bfloat16
    )
    vc_g = torch.zeros_like(kc_g)
    mean_g = mean_init.clone()
    ring_g = ring_init.clone()
    main_g = (
        qkv,
        mqw,
        mkw,
        mrope,
        slots,
        kc_g,
        vc_g,
        nq,
        nk,
        m_rot,
        1e-5,
        1.0,
        None,
        None,
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = joint_prepare_and_update_verify(
            iq,
            ik,
            iw,
            iqw,
            ikw,
            ikb,
            irope,
            positions,
            1e-5,
            1.0,
            False,
            main_g,
            z,
            slots,
            qstart,
            seqlens,
            ring_base,
            mean_g,
            ring_g,
            ring_capacity,
        )

    for step in (1, 2):
        qkv.add_(0.0625 * step)
        ik.add_(0.0625 * step)
        mean_g.copy_(mean_init)
        ring_g.copy_(ring_init)
        kc_g.zero_()
        vc_g.zero_()
        graph.replay()

        kc_ref = torch.zeros_like(kc_g)
        vc_ref = torch.zeros_like(vc_g)
        mean_ref = mean_init.clone()
        ring_ref = ring_init.clone()
        main_ref = (
            qkv,
            mqw,
            mkw,
            mrope,
            slots,
            kc_ref,
            vc_ref,
            nq,
            nk,
            m_rot,
            1e-5,
            1.0,
            None,
            None,
        )
        q_ref, k_ref, w_ref, mq_ref, mk_ref, _ = joint_prepare(
            iq, ik, iw, iqw, ikw, ikb, irope, positions, 1e-5, 1.0, False, main_ref
        )
        _custom_ops.step5_dsa_update_verify(
            k_ref,
            z.view(tokens, 1, 256),
            slots,
            qstart,
            seqlens,
            ring_base,
            mean_ref,
            ring_ref,
            ring_capacity,
        )
        assert (
            _e4m3_ulp_distance(replayed[0].view(torch.uint8), q_ref.view(torch.uint8))
            <= 1
        )
        torch.testing.assert_close(replayed[1], k_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(replayed[3], mq_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ring_g, ring_ref, atol=2e-2, rtol=2e-2)
        assert _e4m3_ulp_distance(mean_g, mean_ref) <= 1


@pytest.mark.parametrize("block_size", [64, 192])
@pytest.mark.parametrize("pos_dtype_name", ["int64", "int32"])
@pytest.mark.parametrize("large_chunk", [False, True])
def test_step5_update_prefill_matches_upstream(block_size, pos_dtype_name, large_chunk):
    """Verify native HGGC update_prefill matches Triton bit-exactly across 8w/1w paths."""
    import inspect

    import torch
    from vllm.models.step5.nvidia.ops import summary_update

    import vllm_sail
    from vllm_sail import _custom_ops

    vllm_sail.register_out_of_tree()
    assert _custom_ops.step5_dsa_update_prefill_op() is not None, (
        "step5_dsa_update_prefill op is not compiled"
    )

    patched = summary_update.update_prefill
    reference = inspect.unwrap(patched)
    assert patched is not reference

    torch.manual_seed(303 + block_size + int(large_chunk))
    pos_dtype = getattr(torch, pos_dtype_name)
    rpb = block_size // 8
    capacity = 8
    # Mix open heads (first=0,1,3,5,7) and open tails writing back to the same
    # circular Ring slots to exercise read-before-write hazard ordering.
    req_specs = (
        [(0, 2048), (3, 2051), (13, 2053), (17, 2050), (23, 2055)]
        if large_chunk
        else [(0, 64), (3, 67), (13, 125), (17, 130), (23, 19), (7, 257)]
    )
    total_rows = sum(c for _, c in req_specs)
    num_reqs = len(req_specs)
    slots_list, pos_list, owner_list, rbase_list, rslots_list = [], [], [], [], []
    qstarts = [0]
    next_blk = 0
    for req_id, (start_pos, count) in enumerate(req_specs):
        qstarts.append(qstarts[-1] + count)
        base = req_id * capacity
        req_blocks = ((start_pos + count) + block_size - 1) // block_size + 1
        last_pos = start_pos + count - 1
        last_closed_end = ((last_pos + 1) // 8) * 8
        for i in range(count):
            p = start_pos + i
            blk = next_blk + p // block_size
            slots_list.append(blk * block_size + (p % block_size))
            pos_list.append(p)
            owner_list.append(req_id)
            rbase_list.append(base)
            rslots_list.append(base + (p % capacity) if p >= last_closed_end else -1)
        next_blk += req_blocks

    slots = torch.tensor(slots_list, dtype=torch.int64, device="cuda")
    positions = torch.tensor(pos_list, dtype=pos_dtype, device="cuda")
    owners = torch.tensor(owner_list, dtype=torch.int32, device="cuda")
    qstart = torch.tensor(qstarts, dtype=torch.int32, device="cuda")
    ring_base = torch.tensor(rbase_list, dtype=torch.int64, device="cuda")
    ring_slots = torch.tensor(rslots_list, dtype=torch.int64, device="cuda")
    metadata = summary_update.build_prefill_groups(slots, positions, owners, qstart)

    key = torch.randn((total_rows, 1, 256), dtype=torch.bfloat16, device="cuda") * 2.0
    z = torch.randn((total_rows, 1, 256), dtype=torch.bfloat16, device="cuda") * 4.0
    z[10, 0, 5] = float("nan")
    z[20, 0, 17] = 50.0
    z[21, 0, 17] = -50.0

    mean_init = torch.randint(
        0, 255, (next_blk + 8, rpb, 256), dtype=torch.uint8, device="cuda"
    )
    ring_init = torch.randn(
        (num_reqs * capacity, 512), dtype=torch.bfloat16, device="cuda"
    )
    mean_ref, ring_ref = mean_init.clone(), ring_init.clone()
    mean_got, ring_got = mean_init.clone(), ring_init.clone()

    reference(
        key, z, metadata, positions, ring_base, ring_slots, mean_ref, ring_ref, capacity
    )
    patched(
        key, z, metadata, positions, ring_base, ring_slots, mean_got, ring_got, capacity
    )
    torch.cuda.synchronize()
    assert torch.equal(mean_got, mean_ref)
    assert torch.equal(ring_got, ring_ref)


def test_step5_dsa_update_prefill_first_eq_8_boundary():
    """Verify first == 8 metadata does not read m[10] out of bounds in 8w and 1w kernels."""
    import torch

    from vllm_sail import _custom_ops

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires PPU SM89+")

    op = _custom_ops.step5_dsa_update_prefill_op()
    assert op is not None

    # meta_rows <= 8192 dispatches 8w kernel; meta_rows > 8192 dispatches 1w kernel.
    for meta_rows in (4, 8193):
        key = torch.ones((8, 1, 256), dtype=torch.bfloat16, device="cuda")
        z = torch.zeros((8, 1, 256), dtype=torch.bfloat16, device="cuda")
        positions = torch.arange(8, dtype=torch.int64, device="cuda")
        ring_base = torch.zeros((8,), dtype=torch.int64, device="cuda")
        ring_slots = torch.full((8,), -1, dtype=torch.int64, device="cuda")
        metadata = torch.full((meta_rows, 10), -1, dtype=torch.int64, device="cuda")
        # Row 0 has region=0, first=8 (boundary), and m[9]=0 so is_closing=True.
        metadata[0, 0] = 0
        metadata[0, 1] = 8
        metadata[0, 9] = 0
        sentinel = 0x55
        mean = torch.full((4, 8, 256), sentinel, dtype=torch.uint8, device="cuda")
        ring = torch.zeros((16, 512), dtype=torch.bfloat16, device="cuda")
        op(key, z, metadata, positions, ring_base, ring_slots, mean, ring, 8)
        torch.cuda.synchronize()
        # Region 0 must be updated to E4M3(1.0) == 0x38; untouched regions keep sentinel.
        expected_one = torch.ones(
            (256,), dtype=torch.float8_e4m3fn, device="cuda"
        ).view(torch.uint8)
        assert torch.equal(mean[0, 0], expected_one)
        assert (mean[1:] == sentinel).all()
        assert not ring.count_nonzero()
