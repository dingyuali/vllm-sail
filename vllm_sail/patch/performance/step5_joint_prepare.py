# SPDX-License-Identifier: Apache-2.0
"""Select the Step5 joint preparation during prefill on PPU."""

import functools

import torch
from vllm.models.step5.nvidia import model as _model
from vllm.platforms import current_platform

from vllm_sail import envs
from vllm_sail.patch._upstream import step5_joint_prepare as _bodies
from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch


def maybe_prepare_decode_verify(
    owner,
    positions,
    hidden_states,
    qkv,
    qkzg,
    slots,
    key_cache,
    value_cache,
    attn_metadata,
    speculative,
    *,
    fuse_prepare=False,
):
    """Fuse Step-5 DSA decode prepare + CSA update_verify into 1 HGGC launch."""
    sparse = owner.sparse_attn
    rows = qkv.shape[0]
    if (
        sparse is None
        or not sparse.fuse_qkv_preparation
        or not fuse_prepare
        or speculative <= 0
        or attn_metadata is None
        or not envs.VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV
        or not current_platform.has_device_capability(89)
        or not (0 < rows <= 1024)
        or key_cache.dtype not in (torch.bfloat16, torch.uint8, torch.float8_e4m3fn)
        or owner.num_kv_heads != 1
        or owner.num_heads not in (8, 16)
        or not owner.use_rope
        or owner.rotary_dim != 64
        or qkzg is None
        or qkzg.stride(-1) != 1
    ):
        return None
    if key_cache.dtype != torch.bfloat16 and owner.attn.kv_cache_dtype not in (
        "fp8",
        "fp8_e4m3",
    ):
        return None
    n = getattr(attn_metadata, "num_actual_tokens", 0)
    query_len = getattr(attn_metadata, "max_query_len", 0)
    requests = getattr(attn_metadata, "num_actual_reqs", 0)
    if not (
        n == rows
        and query_len > 0
        and n == requests * query_len
        and query_len <= speculative + 1
    ):
        return None

    from vllm_sail.patch.performance.step5_dsa_prefill import verify_skip_enabled

    if not verify_skip_enabled():
        return None

    impl = owner.attn.impl
    summary_cache = getattr(impl, "summary_cache", None)
    csa_ring = getattr(impl, "csa_ring", None)
    if summary_cache is None or csa_ring is None:
        return None

    verify_slots = attn_metadata.slot_mapping[:n]
    qstart_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
    if qstart_cpu is not None:
        if qstart_cpu.numel() < requests + 1:
            return None
        qstart_list = qstart_cpu[: requests + 1].tolist()
        if any(qstart_list[i] != i * query_len for i in range(requests + 1)):
            return None
    query_start_loc = attn_metadata.query_start_loc[: requests + 1]
    seq_lens = attn_metadata.seq_lens[:requests]
    ring_base = csa_ring.metadata().base
    mean = summary_cache.mean
    ring = csa_ring.rows
    ring_capacity = csa_ring.capacity

    from vllm_sail.models.step5.ops.joint_qknorm_rope_cache import (
        can_fused_joint_prepare_update,
        joint_prepare_and_update_verify,
    )

    index_q, index_k, index_z, gate = owner.qkv_indexer_proj.split_indexer(qkzg)
    rope = sparse.sparse_rotary_emb.cos_sin_cache
    positions = positions.reshape(-1)
    main = (
        qkv,
        owner.q_norm.weight,
        owner.k_norm.weight,
        owner.rotary_emb.cos_sin_cache,
        slots,
        key_cache,
        value_cache,
        owner.num_heads,
        owner.num_kv_heads,
        owner.rotary_dim,
        owner.q_norm.variance_epsilon,
        float(owner.zero_centered),
        owner.attn._k_scale,
        owner.attn._v_scale,
    )
    q_norm = owner.sparse_indexer_q_norm
    k_norm = owner.sparse_indexer_k_norm
    # Pre-check eligibility before running the sparse_indexer_w GEMM so
    # ineligible/fallback paths never pay a redundant weight projection.
    if not can_fused_joint_prepare_update(
        index_q,
        index_k,
        None,
        q_norm.weight,
        k_norm.weight,
        k_norm.bias,
        rope,
        positions,
        owner.zero_centered,
        main,
        index_z,
        verify_slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        ring_capacity,
    ):
        return None
    weights, _ = owner.sparse_indexer_w(hidden_states)
    heads = index_q.shape[1] // 256
    if (
        weights.ndim != 2
        or weights.shape != (index_q.shape[0], heads)
        or weights.device != index_q.device
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or weights.stride(1) != 1
    ):
        return None
    index_q, index_k, weights, q, k, v = joint_prepare_and_update_verify(
        index_q,
        index_k,
        weights,
        q_norm.weight,
        k_norm.weight,
        k_norm.bias,
        rope,
        positions,
        q_norm.variance_epsilon,
        owner.zero_centered,
        sparse._indexer_native_rope,
        main,
        index_z,
        verify_slots,
        query_start_loc,
        seq_lens,
        ring_base,
        mean,
        ring,
        ring_capacity,
    )
    return (q, k, v), (index_q, index_k, weights, index_z.view(-1, 1, 256), gate, True)


def maybe_prepare_prefill(
    owner,
    positions,
    hidden_states,
    qkv,
    qkzg,
    slots,
    key_cache,
    value_cache,
    decode_slots,
    *,
    fuse_prepare=False,
):
    sparse = owner.sparse_attn
    rows = qkv.shape[0]
    if (
        sparse is None
        or not sparse.fuse_qkv_preparation
        or decode_slots is not None
        or not envs.VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV
        or not current_platform.has_device_capability(89)
        or rows == 0
        or (rows <= 128 and fuse_prepare)
        or (rows >= 1024 and not envs.VLLM_SAIL_STEP5_INDEXER_PER_TOKEN)
        or key_cache.dtype not in (torch.bfloat16, torch.uint8, torch.float8_e4m3fn)
        or owner.num_kv_heads != 1
        or owner.num_heads not in (8, 16)
        or not owner.use_rope
        or owner.rotary_dim not in (64, 192)
        or qkzg is None
        or qkzg.stride(-1) != 1
    ):
        return None

    if key_cache.dtype != torch.bfloat16 and owner.attn.kv_cache_dtype not in (
        "fp8",
        "fp8_e4m3",
    ):
        return None

    from vllm_sail.models.step5.ops.decode_split_prep import _split_supported
    from vllm_sail.models.step5.ops.joint_qknorm_rope_cache import joint_prepare

    index_q, index_k, index_z, gate = owner.qkv_indexer_proj.split_indexer(qkzg)
    weights, _ = owner.sparse_indexer_w(hidden_states)
    rope = sparse.sparse_rotary_emb.cos_sin_cache
    positions = positions.reshape(-1)
    main = (
        qkv,
        owner.q_norm.weight,
        owner.k_norm.weight,
        owner.rotary_emb.cos_sin_cache,
        slots,
        key_cache,
        value_cache,
        owner.num_heads,
        owner.num_kv_heads,
        owner.rotary_dim,
        owner.q_norm.variance_epsilon,
        float(owner.zero_centered),
        owner.attn._k_scale,
        owner.attn._v_scale,
    )
    q_norm = owner.sparse_indexer_q_norm
    k_norm = owner.sparse_indexer_k_norm
    if not _split_supported(
        index_q,
        index_k,
        weights,
        q_norm.weight,
        k_norm.weight,
        k_norm.bias,
        rope,
        positions,
        owner.zero_centered,
        main,
        None,
        None,
        None,
        None,
        None,
        joint=True,
        prefill=True,
    ):
        return None
    index_q, index_k, weights, q, k, v = joint_prepare(
        index_q,
        index_k,
        weights,
        q_norm.weight,
        k_norm.weight,
        k_norm.bias,
        rope,
        positions,
        q_norm.variance_epsilon,
        owner.zero_centered,
        sparse._indexer_native_rope,
        main,
        per_token=rows >= 1024,
    )
    return (q, k, v), (index_q, index_k, weights, index_z.view(-1, 1, 256), gate, False)


def maybe_prepare_swa_fp8_prefill(
    owner,
    positions,
    qkv,
    slots,
    key_cache,
    value_cache,
    attn_metadata=None,
):
    """Fuse FP8 Q quantization into _sliding_paired for SWA prefill on SM89."""
    if (
        owner.sparse_attn is not None
        or not owner.fuse_swa_gate
        or not envs.VLLM_SAIL_STEP5_QKNORM_ROPE_CACHEKV
        or not current_platform.has_device_capability(89)
        or qkv.shape[0] < 512
        or (
            attn_metadata is not None
            and getattr(attn_metadata, "max_query_len", 5) <= 4
        )
        or not owner.use_rope
        or owner.rotary_dim != 192
        or owner.head_dim != 192
        or (owner.num_heads, owner.num_kv_heads) not in ((16, 1), (8, 2))
        or owner.attn.kv_cache_dtype not in ("fp8", "fp8_e4m3")
        or key_cache.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or getattr(owner.attn, "query_quant", None) is None
        or not getattr(owner.attn.impl, "supports_quant_query_input", False)
    ):
        return None
    q_scale = getattr(owner.attn, "_q_scale", None)
    k_scale = getattr(owner.attn, "_k_scale", None)
    v_scale = getattr(owner.attn, "_v_scale", None)
    if not all(
        isinstance(s, torch.Tensor)
        and s.is_cuda
        and s.device == qkv.device
        and s.dtype == torch.float32
        and s.numel() == 1
        for s in (q_scale, k_scale, v_scale)
    ):
        return None

    from vllm_sail.models.step5.ops.sliding_qknorm_rope_cache import (
        sliding_paired,
        sliding_paired_launch_config,
    )
    from vllm_sail.patch.performance.step5_qknorm_rope_cache import _supported

    if not _supported(
        qkv,
        owner.q_norm.weight,
        owner.k_norm.weight,
        owner.rotary_emb.cos_sin_cache,
        positions,
        slots,
        key_cache,
        value_cache,
        owner.num_heads,
        owner.num_kv_heads,
        owner.head_dim,
        owner.rotary_dim,
        owner.attn.kv_cache_dtype,
        allow_fp8_cache=True,
    ):
        return None
    from vllm_sail.models.step5.ops.qknorm_rope_cache import cached_inv_scale

    inv_q, ok_q = cached_inv_scale(q_scale)
    inv_k, ok_k = cached_inv_scale(k_scale)
    inv_v, ok_v = cached_inv_scale(v_scale)
    if ok_q and ok_k and ok_v:
        qs_arg, ks_arg, vs_arg, scale_is_inv = inv_q, inv_k, inv_v, True
    else:
        qs_arg, ks_arg, vs_arg, scale_is_inv = q_scale, k_scale, v_scale, False

    tile, num_warps, q_group = sliding_paired_launch_config(
        qkv.shape[0], owner.num_heads
    )
    return sliding_paired(
        qkv,
        owner.q_norm.weight,
        owner.k_norm.weight,
        owner.rotary_emb.cos_sin_cache,
        positions,
        slots,
        key_cache,
        value_cache,
        owner.num_heads,
        owner.num_kv_heads,
        owner.head_dim,
        owner.rotary_dim,
        owner.q_norm.variance_epsilon,
        float(owner.zero_centered),
        tile=tile,
        k_scale=ks_arg,
        v_scale=vs_arg,
        q_scale=qs_arg,
        fp8_q=True,
        num_warps=num_warps,
        scale_is_inv=scale_is_inv,
        q_group=q_group,
    )


_upstream_forward = _model.Step5Attention.forward
_forward = bind_body(_bodies.Step5Attention.forward, _model)


@patch(
    "vllm.models.step5.nvidia.model",
    "Step5Attention.forward",
    reason="Use the PPU joint DSA preparation for eligible Step5 prefill batches.",
    affected_versions=">=0.33.0,<0.34.0",
    remove_when="Step5 exposes a platform hook for joint prefill preparation.",
)
@functools.wraps(_upstream_forward)
def forward(self, positions, hidden_states):
    if current_platform.is_ppu() and (
        self.sparse_attn is not None
        or (self.fuse_swa_gate and self.attn.kv_cache_dtype in ("fp8", "fp8_e4m3"))
    ):
        return _forward(self, positions, hidden_states)
    return _upstream_forward(self, positions, hidden_states)
