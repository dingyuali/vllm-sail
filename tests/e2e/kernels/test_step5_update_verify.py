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
    key = (torch.randn((total_tokens, 1, 256), generator=gen, dtype=torch.float32) * 2.0).to(
        dtype=torch.bfloat16, device=device
    )
    z = (torch.randn((total_tokens, 1, 256), generator=gen, dtype=torch.float32) * 1.5).to(
        dtype=torch.bfloat16, device=device
    )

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
            pos_range = torch.arange(first_pos, seq_vals[r], dtype=torch.int64, device=device)
            slots[s0:s1] = blk_base + (pos_range % (block_size * 2))
            ring_base[s0:s1] = r * ring_capacity

    # Production-like BLNHC mean layout: non-contiguous block stride via view.
    mean_storage = torch.randint(
        0, 120, (num_blocks, regions_per_block + 2, 256), dtype=torch.uint8, device=device
    )
    mean = mean_storage[:, :regions_per_block, :]

    ring = (
        torch.randn((ring_rows, 512), generator=gen, dtype=torch.float32) * 1.5
    ).to(dtype=torch.bfloat16, device=device)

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
        key, z, slots, qstart, seqlens, ring_base, mean_native, ring_native, ring_capacity
    )

    assert torch.equal(
        ring_native.view(torch.uint16), ring_ref.view(torch.uint16)
    ), f"ring mismatch for block_size={block_size}, ring_capacity={ring_capacity}, count={count}"

    max_ulp = _e4m3_ulp_distance(mean_native, mean_ref)
    assert max_ulp <= 1, (
        f"mean max_ulp={max_ulp} > 1 for "
        f"block_size={block_size}, ring_capacity={ring_capacity}, count={count}"
    )


def test_native_update_verify_patched_routing_and_graph_replay(monkeypatch):
    """Verify patched summary_update.update_verify routes eligible inputs & replays in graph."""
    import torch

    from vllm_sail import _custom_ops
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
