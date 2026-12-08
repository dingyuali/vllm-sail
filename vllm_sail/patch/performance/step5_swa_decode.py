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
        impl = self.attn.impl
        if (
            not self.fuse_swa_gate
            and not self.use_dsa_backend
            and self.use_head_wise_attn_gate
            and self.params_dtype == torch.bfloat16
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
            (unpacked or packed or paired)
            and tokens % query_len == 0
            and window == 512
            and query.shape[1:] == (16, 192)
            and key_cache.shape[1:] == value_cache.shape[1:] == (64, 1, 192)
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
            from vllm_sail.models.step5.ops.swa_decode import run_mtp_swa

            kernel_pack = 2 if paired else pack
            return run_mtp_swa(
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

    _installed = True


install()
