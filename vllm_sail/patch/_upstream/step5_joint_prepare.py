# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: F821

from __future__ import annotations


class Step5Attention:
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_dsa_backend:
            qkv, qkzg = self.qkv_indexer_proj(hidden_states)
            extra_dims = None
        elif self.fuse_qkv_gate:
            qkvg, _ = self.qkvg_proj(hidden_states)
            qkv, extra_dims = qkvg.split(
                [self.q_size + 2 * self.kv_size, self.num_heads], dim=-1
            )
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            qkzg = None
            extra_dims = None

        if self.fuse_swa_gate and extra_dims is None:
            extra_dims, _ = self.g_proj(hidden_states)

        attn_metadata, _, kv_cache, slot_mapping = get_attention_context(
            self.attn.layer_name
        )
        decode_slots = None
        speculative = (
            typing.cast(Any, self.attn.impl).num_speculative_tokens
            if self.sparse_attn is not None
            else 0
        )
        runtime_mode = get_forward_context().cudagraph_runtime_mode
        if (
            self.sparse_attn is not None
            and not speculative
            and _can_fuse_decode_aux(attn_metadata, runtime_mode)
        ):
            decode_slots = attn_metadata.slot_mapping[: attn_metadata.num_actual_tokens]
        # MTP verify fuses the preparation only; its CSA update runs in the
        # attention, one program per request.
        fuse_prepare = decode_slots is not None or (
            speculative > 0
            and _is_uniform_verify(attn_metadata, runtime_mode, speculative)
        )
        kv_cache_dummy_dep = None
        prepared_indexer = None
        if slot_mapping is not None and kv_cache.numel() > 0:
            key_cache, value_cache = typing.cast(Any, self.attn.impl)._split_kv_cache(
                kv_cache
            )
            # PPU MODIFICATION: begin
            from vllm_sail.patch.performance.step5_joint_prepare import (
                maybe_prepare_decode_verify,
                maybe_prepare_prefill,
                maybe_prepare_swa_fp8_prefill,
            )

            joint = (
                maybe_prepare_decode_verify(
                    self,
                    positions,
                    hidden_states,
                    qkv,
                    qkzg,
                    slot_mapping,
                    key_cache,
                    value_cache,
                    attn_metadata,
                    speculative,
                    fuse_prepare=fuse_prepare,
                )
                if self.sparse_attn is not None
                and decode_slots is None
                and speculative > 0
                else None
            )
            if joint is None and self.sparse_attn is not None:
                joint = maybe_prepare_prefill(
                    self,
                    positions,
                    hidden_states,
                    qkv,
                    qkzg,
                    slot_mapping,
                    key_cache,
                    value_cache,
                    decode_slots,
                    fuse_prepare=fuse_prepare,
                )
            if joint is not None:
                (q, k, v), prepared_indexer = joint
            elif (
                # PPU MODIFICATION: end
                self.sparse_attn is not None
                and self.sparse_attn.fuse_qkv_preparation
                and fuse_prepare
                and 0 < qkv.shape[0] <= 128
            ):
                (q, k, v), prepared_indexer = self.sparse_attn.prepare_qkv(
                    positions,
                    hidden_states,
                    qkv,
                    qkzg,
                    slot_mapping,
                    key_cache,
                    value_cache,
                    decode_slots,
                )
            else:
                # PPU MODIFICATION: begin — Fuse FP8 Q quant into _sliding_paired for SWA prefill.
                swa_fp8 = maybe_prepare_swa_fp8_prefill(
                    self,
                    positions,
                    qkv,
                    slot_mapping,
                    key_cache,
                    value_cache,
                    attn_metadata,
                )
                if swa_fp8 is not None:
                    q, k, v = swa_fp8
                else:
                    # PPU MODIFICATION: end
                    q, k, v = ops.fused_qknorm_rope_cache(
                        qkv,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.rotary_emb.cos_sin_cache,
                        positions,
                        slot_mapping,
                        key_cache,
                        value_cache,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        self.rotary_dim if self.use_rope else 0,
                        self.q_norm.variance_epsilon,
                        float(self.zero_centered),
                        self.attn.kv_cache_dtype,
                        self.attn._k_scale,
                        self.attn._v_scale,
                    )
            kv_cache_dummy_dep = q.new_empty(0)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q_by_head = q.view(
                *q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim
            )
            q_by_head = self.q_norm(q_by_head.contiguous())
            q = q_by_head.view(q.shape)

            k_by_head = k.view(
                *k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim
            )
            k_by_head = self.k_norm(k_by_head.contiguous())
            k = k_by_head.view(k.shape)
            if self.use_rope:
                q, k = self.rotary_emb(positions, q, k)
        if self.sparse_attn is not None:
            attn_output, extra_dims = self.sparse_attn.forward(
                positions,
                hidden_states,
                q,
                k,
                v,
                qkzg=qkzg,
                kv_cache_dummy_dep=kv_cache_dummy_dep,
                decode_slots=decode_slots,
                prepared_indexer=prepared_indexer,
            )
        elif self.fuse_swa_gate:
            assert extra_dims is not None
            key = k.view(-1, self.num_kv_heads, self.head_dim)
            value = v.view(-1, self.num_kv_heads, self.head_dim)
            if (
                kv_cache_dummy_dep is None
                and not self.attn.attn_backend.forward_includes_kv_cache_update
                and self.attn.kv_sharing_target_layer_name is None
            ):
                unified_kv_cache_update(key, value, self.attn.layer_name)
            # PPU MODIFICATION: begin — Use qkv.dtype (BF16) since q may be pre-quantized FP8.
            attn_output = torch.empty(
                (q.shape[0], self.num_heads, self.head_dim),
                dtype=qkv.dtype,
                device=q.device,
            )
            # PPU MODIFICATION: end
            step5_swa_attention_with_output(
                q.view(-1, self.num_heads, self.head_dim),
                key,
                value,
                attn_output,
                self.attn.layer_name,
                extra_dims,
            )
            attn_output = attn_output.view(-1, self.q_size)
        elif kv_cache_dummy_dep is not None:
            # The fused prepare already wrote K/V; None keys skip the cache update.
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        if extra_dims is None and self.use_head_wise_attn_gate:
            extra_dims, _ = self.g_proj(hidden_states)

        # SWA (fuse_swa_gate) and DSA attention apply the gate themselves.
        if (
            self.use_head_wise_attn_gate
            and not self.fuse_swa_gate
            and self.sparse_attn is None
        ):
            assert extra_dims is not None
            attn_output = headwise_sigmoid_gate(
                attn_output, extra_dims, slot_mapping=decode_slots
            )
        output, _ = self.o_proj(attn_output)
        return output
