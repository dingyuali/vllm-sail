# SPDX-License-Identifier: Apache-2.0
"""Enable the upstream Triton gated SWA decode kernel on PPU.

Upstream gates ``fuse_swa_gate`` on device capability 103 and FA version 2.
The kernel itself is portable Triton; M890 fails only those two gates (it
selects FA version 3, whose dispatched kernels are the same sm80-style
cutlass family, and head 192 / BF16 hold). Per-batch fallbacks inside
``forward_with_headwise_gate`` still cover prefill and non-uniform batches.
The fallback gate is also rewritten in place so its follow-up ``copy_`` into
the same output buffer becomes a no-op (prefill otherwise pays one extra
allocation + DtoD per layer).
"""

from vllm_sail import envs

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.platforms import current_platform

    if not current_platform.is_ppu() or not envs.VLLM_SAIL_STEP5_FUSED_SWA_DECODE:
        return

    import functools

    import torch
    from vllm.models.step5.nvidia import model

    from vllm_sail.patch.utils import patch

    original_init = model.Step5Attention.__init__

    @patch(
        model.__name__,
        "Step5Attention.__init__",
        reason="Run the upstream Triton gated SWA decode kernel on M890.",
        affected_versions=">=0.33.0,<0.34.0",
        remove_when="Upstream enables fuse_swa_gate beyond device capability 103.",
    )
    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # PPU MODIFICATION: begin — M890 fails only the capability-103 and
        # FA-version-2 gates; head 192 and the paged KV layout still hold.
        # FP8 KV cache is admitted on SM89 via native HGGC FP8 SWA decode.
        impl = self.attn.impl
        kv_dtype = getattr(self.attn, "kv_cache_dtype", "auto")
        fp8_kv_ok = kv_dtype in ("fp8", "fp8_e4m3") and (
            current_platform.has_device_capability(89)
        )
        if (
            not self.fuse_swa_gate
            and not self.use_dsa_backend
            and self.use_head_wise_attn_gate
            and self.params_dtype == torch.bfloat16
            and (kv_dtype in ("auto", "bfloat16") or fp8_kv_ok)
            and impl.head_size == 192
            and impl.vllm_flash_attn_version in (2, 3)
        ):
            self.fuse_swa_gate = True
        # PPU MODIFICATION: end

    from vllm.models.step5.nvidia import sparse_attention
    from vllm.models.step5.nvidia.ops import attention_gate, swa_decode
    from vllm.triton_utils import triton

    original_swa = swa_decode.swa_decode_gated

    @patch(
        swa_decode.__name__,
        "swa_decode_gated",
        reason="Use a 256-token KV tile for eligible PPU M890 Step5 decode batches.",
        affected_versions=">=0.33.0,<0.34.0",
        remove_when="Upstream tunes the PPU Step5 SWA decode shapes.",
    )
    @functools.wraps(original_swa)
    def swa_decode_gated(
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        gate,
        output,
        *,
        scale,
        window,
        query_len,
        splits,
        pack=1,
    ):
        tokens = query.shape[0]
        # A 256-token tile works best while the unpacked grid stays small.
        unpacked = pack == 1 and (
            32 <= tokens <= 44 and splits in (1, 2)
            if query_len == 1
            else 2 <= query_len <= 4 and 40 <= tokens <= 76 and splits == 1
        )
        # Small Q2 batches otherwise use the upstream split-window kernel.
        compact_q2 = (
            query_len == 2
            and pack == 1
            and splits in (1, 2)
            and 32 <= tokens < 40
            and envs.VLLM_SAIL_STEP5_DSA_COMPACT_SUMMARY
        )
        # For larger verify batches, reuse K/V across four adjacent tokens.
        packed = query_len == pack == 4 and 128 <= tokens <= 256 and splits in (1, 2)
        # Two-token tiles avoid the third MMA tile for a one-token tail and
        # keep medium batches within a single 39-SM wave.
        paired = (
            query_len == 4
            and 56 <= tokens <= 152
            and ((pack == 1 and splits == 1) or packed)
        ) or (
            query_len == 2
            and splits == 1
            and (
                (pack == 1 and 44 <= tokens <= 76)
                or (pack == 2 and 128 <= tokens <= 156)
            )
        )
        if (
            tokens > 0
            and query_len > 0
            and tokens % query_len == 0
            and window == 512
            and query.shape[1:] == (16, 192)
            and len(key_cache.shape) == 4
            and key_cache.shape[1:] == value_cache.shape[1:]
            and key_cache.shape[1] >= 64
            and key_cache.shape[1] % 64 == 0
            and key_cache.shape[2:] == (1, 192)
            and query.dtype
            == key_cache.dtype
            == value_cache.dtype
            == output.dtype
            == torch.bfloat16
            and query.stride(-1)
            == key_cache.stride(-1)
            == value_cache.stride(-1)
            == output.stride(-1)
            == 1
            and block_table.stride(-1) == 1
            and current_platform.has_device_capability(89)
        ):
            from vllm_sail.models.step5.ops import swa_decode as sail_swa

            native_op_fn = getattr(sail_swa, "_native_swa_op", None)
            select_fn = getattr(sail_swa, "_select_native_plan", None)
            native_eligible = (
                native_op_fn is not None
                and select_fn is not None
                and native_op_fn() is not None
                and gate is not None
                and seq_lens is not None
                and select_fn(query, gate, block_table, seq_lens, query_len, out=output)
                is not None
            )
            if unpacked or compact_q2 or packed or paired or native_eligible:
                kernel_pack = 2 if paired else pack
                return sail_swa.run_mtp_swa(
                    query,
                    key_cache,
                    value_cache,
                    block_table,
                    seq_lens,
                    gate,
                    output,
                    scale,
                    query_len,
                    pack=kernel_pack,
                    tile=128 if kernel_pack == 4 else 256,
                    warps=8 if kernel_pack > 1 else 4,
                )
        return original_swa(
            query,
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            gate,
            output,
            scale=scale,
            window=window,
            query_len=query_len,
            splits=splits,
            pack=pack,
        )

    original_gate = attention_gate.headwise_sigmoid_gate

    @patch(
        sparse_attention.__name__,
        "headwise_sigmoid_gate",
        reason="Gate the SWA/DSA fallback output in place; the callers' copy_ back into the same buffer becomes a no-op.",
        affected_versions=">=0.33.0,<0.34.0",
        remove_when="Upstream writes the fallback gate result in place.",
    )
    @functools.wraps(original_gate)
    def headwise_sigmoid_gate(attention, gate, active=None, *, slot_mapping=None):
        # PPU MODIFICATION: begin — alias Output with Attention. Both callers
        # (SWA and DSA fallbacks) copy the result back into this same buffer;
        # torch self-copy_ emits no kernel, so this drops one allocation and
        # one DtoD per layer. Kernel blocks are disjoint and load before
        # store, so the aliasing is numerically exact.
        if active is not None and slot_mapping is not None:
            raise ValueError("Pass either active flags or decode slots")
        mask = active if active is not None else slot_mapping
        head_dim = attention.shape[1] // gate.shape[1]
        attention_gate._headwise_sigmoid_gate[
            (attention.shape[0], triton.cdiv(attention.shape[1], 1024))
        ](
            attention,
            gate,
            attention,
            mask,
            mask.stride(0) if mask is not None else 0,
            mask is not None,
            slot_mapping is not None,
            mask.numel() if mask is not None else 0,
            attention.shape[1],
            head_dim,
            *attention.stride(),
            *gate.stride(),
            1024,
            enable_fp_fusion=False,
        )
        return attention
        # PPU MODIFICATION: end

    orig_fwd_gated = getattr(
        sparse_attention.Step5SplitKVFlashAttentionImpl,
        "forward_with_headwise_gate",
        None,
    )
    if orig_fwd_gated is not None:

        @patch(
            sparse_attention.__name__,
            "Step5SplitKVFlashAttentionImpl.forward_with_headwise_gate",
            reason="Dispatch FP8 KV SWA decode and eligible FP8/BF16 SWA prefill to native HGGC gated kernels.",
            affected_versions=">=0.33.0,<0.34.0",
            remove_when="Upstream supports FP8 KV and fused SWA prefill gating on SM89.",
        )
        @functools.wraps(orig_fwd_gated)
        def forward_with_headwise_gate(
            self, layer, query, key, value, kv_cache, attn_metadata, output, gate
        ):
            # PPU MODIFICATION: begin — route eligible FP8/BF16 SWA prefill and
            # FP8 SWA decode to native HGGC gated kernels on M890 (SM89).
            is_fp8_kv = sparse_attention.is_quantized_kv_cache(self.kv_cache_dtype)
            base_ok = (
                attn_metadata is not None
                and attn_metadata.num_actual_tokens
                and self.dcp_world_size == 1
                and self.attn_type == sparse_attention.AttentionType.DECODER
                and attn_metadata.causal is True
                and gate.dtype == torch.bfloat16
                and attn_metadata.max_num_splits <= 1
                and attn_metadata.max_seq_len > 0
                and not getattr(attn_metadata, "use_cascade", False)
                and getattr(attn_metadata, "mm_prefix_query_range_tensor", None) is None
                and getattr(self, "sinks", None) is None
                and self.alibi_slopes is None
                and self.logits_soft_cap == 0
                and self.sliding_window is not None
                and self.sliding_window[0] == 511
                and self.sliding_window[1] == 0
                and self.head_size == 192
                and self.num_heads == 16
                and self.num_kv_heads == 1
                and current_platform.has_device_capability(89)
            )
            if not is_fp8_kv:
                if (
                    base_ok
                    and query.dtype == torch.bfloat16
                    and (
                        attn_metadata.max_query_len > 4
                        or attn_metadata.num_actual_tokens
                        != attn_metadata.seq_lens.shape[0] * attn_metadata.max_query_len
                    )
                    and getattr(attn_metadata, "query_start_loc", None) is not None
                ):
                    requests = attn_metadata.seq_lens.shape[0]
                    q_start_loc = attn_metadata.query_start_loc
                    if q_start_loc.shape[0] >= requests + 1:
                        from vllm_sail.models.step5.ops.swa_decode import (
                            run_native_swa_prefill,
                        )

                        n = attn_metadata.num_actual_tokens
                        key_cache, value_cache = self._split_kv_cache(kv_cache)
                        if run_native_swa_prefill(
                            query[:n],
                            key_cache,
                            value_cache,
                            attn_metadata.block_table[:requests],
                            q_start_loc[: requests + 1],
                            attn_metadata.seq_lens,
                            gate[:n],
                            output[:n],
                            self.scale,
                            attn_metadata.max_query_len,
                        ):
                            return output
                return orig_fwd_gated(
                    self,
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    gate,
                )

            if base_ok and self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                n = attn_metadata.num_actual_tokens
                requests = attn_metadata.seq_lens.shape[0]
                key_cache, value_cache = self._split_kv_cache(kv_cache)
                if (
                    query.dtype == torch.bfloat16
                    and attn_metadata.max_query_len <= 4
                    and n == requests * attn_metadata.max_query_len
                ):
                    from vllm_sail.models.step5.ops.swa_decode import run_native_fp8_swa

                    if run_native_fp8_swa(
                        query[:n],
                        key_cache,
                        value_cache,
                        attn_metadata.block_table[:requests],
                        attn_metadata.seq_lens,
                        gate[:n],
                        output[:n],
                        self.scale,
                        attn_metadata.max_query_len,
                        layer._k_scale,
                        layer._v_scale,
                    ):
                        return output
                elif getattr(attn_metadata, "query_start_loc", None) is not None:
                    q_start_loc = attn_metadata.query_start_loc
                    if q_start_loc.shape[0] >= requests + 1:
                        from vllm_sail.models.step5.ops.swa_decode import (
                            run_native_swa_prefill,
                        )

                        if run_native_swa_prefill(
                            query[:n],
                            key_cache,
                            value_cache,
                            attn_metadata.block_table[:requests],
                            q_start_loc[: requests + 1],
                            attn_metadata.seq_lens,
                            gate[:n],
                            output[:n],
                            self.scale,
                            attn_metadata.max_query_len,
                            q_scale=getattr(layer, "_q_scale", None),
                            k_scale=layer._k_scale,
                            v_scale=layer._v_scale,
                        ):
                            return output

            q_in = query
            if (
                getattr(layer, "query_quant", None) is not None
                and self.supports_quant_query_input
                and q_in.dtype != current_platform.fp8_dtype()
            ):
                q_fp8, _ = layer.query_quant(
                    q_in.reshape(-1, q_in.shape[-1]), layer._q_scale
                )
                q_in = q_fp8.view_as(q_in)
            self.forward(layer, q_in, key, value, kv_cache, attn_metadata, output)
            gated = sparse_attention.headwise_sigmoid_gate(output.flatten(1), gate)
            if gated.data_ptr() != output.data_ptr():
                output.copy_(gated.view_as(output))
            return output
            # PPU MODIFICATION: end

    _installed = True


install()
