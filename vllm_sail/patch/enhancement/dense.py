# SPDX-License-Identifier: Apache-2.0
"""Optional PPU 1.5 BF16 dense DeepGEMM selection with a compile-safe op."""

from __future__ import annotations

import importlib
import sys
from functools import wraps
from types import MethodType

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers import utils as _utils
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_sail.patch.utils import patch

logger = init_logger(__name__)
_META = dict(
    reason="PPU BF16 dense DeepGEMM needs a platform dispatch hook and fake implementation.",
    affected_versions=">=0.33.0,<0.34.0",
    remove_when="Unquantized dense GEMM supports backend registration.",
)


def ppu_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
):
    # PPU NOTE: when VLLM_PPU_DENSE_BF16_DEEPGEMM is enabled, route K-major
    # BF16 dense GEMMs on PPU 1.5 to DeepGEMM; everything else keeps the
    # default acblas path (F.linear).
    from vllm_sail.utils.deep_gemm import should_use_deepgemm_for_bf16_linear

    if should_use_deepgemm_for_bf16_linear(x, weight, bias):
        return torch.ops.vllm.ppu_bf16_deepgemm_linear(x, weight, bias)
    return torch.nn.functional.linear(x, weight, bias)


def ppu_bf16_deepgemm_linear_impl(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    from vllm_sail.utils.deep_gemm import bf16_dense_linear

    logger.info_once("Using PPU DeepGEMM for unquantized BF16 dense GEMM")
    return bf16_dense_linear(x, weight, bias)


def ppu_bf16_deepgemm_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="ppu_bf16_deepgemm_linear",
    op_func=ppu_bf16_deepgemm_linear_impl,
    fake_impl=ppu_bf16_deepgemm_linear_fake,
)
_original = _utils.dispatch_unquantized_gemm


@patch(_utils.__name__, "dispatch_unquantized_gemm", **_META)
def dispatch_unquantized_gemm(linear_backend: str = "auto"):
    if current_platform.is_ppu():
        return ppu_unquantized_gemm
    return _original(linear_backend)


_CONSUMERS = [
    "vllm.model_executor.layers.linear",
    "vllm.model_executor.layers.vocab_parallel_embedding",
    "vllm.model_executor.layers.quantization.compressed_tensors.transform.module",
]
for _name in _CONSUMERS:
    _consumer = sys.modules.get(_name)
    if (
        _consumer is not None
        and getattr(_consumer, "dispatch_unquantized_gemm", None) is _original
    ):
        patch(_name, "dispatch_unquantized_gemm", **_META)(dispatch_unquantized_gemm)


_STEP5_META = dict(
    reason="Step5 custom BF16 projections bypass unquantized GEMM dispatch.",
    affected_versions=">=0.33.0,<0.34.0",
    remove_when="Step5 QKV/indexer and MTP eh_proj use unquantized GEMM dispatch.",
)


def _step5_qkv_forward(self, hidden_states):
    # PPU MODIFICATION: begin
    combined = ppu_unquantized_gemm(self, hidden_states, self.weight)
    # PPU MODIFICATION: end
    return combined[..., : self.qkv_size], combined[..., self.qkv_size :]


def _step5_index_forward(self, input_):
    return ppu_unquantized_gemm(self, input_, self.weight), None


def _step5_eh_forward(self, input):
    return ppu_unquantized_gemm(self, input, self.weight, self.bias)


def _step5_mtp_init(original):
    @wraps(original)
    def __init__(self, vllm_config, prefix):
        original(self, vllm_config=vllm_config, prefix=prefix)
        if current_platform.is_ppu():
            self.eh_proj.forward = MethodType(_step5_eh_forward, self.eh_proj)

    __init__._sail_step5_dense_eh = True
    return __init__


def install_step5_dense():
    for module_name, targets in (
        (
            "vllm.models.step5.nvidia.model",
            (
                ("Step5FusedQKVIndexerLinear.forward", _step5_qkv_forward),
                ("Step5SparseIndexerIndexTPLinear.forward", _step5_index_forward),
            ),
        ),
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and (
                module_name == exc.name or module_name.startswith(exc.name + ".")
            ):
                continue
            raise
        for target, replacement in targets:
            cls_name, attribute = target.split(".")
            cls = getattr(module, cls_name, None)
            if cls is not None and getattr(cls, attribute) is not replacement:
                patch(module_name, target, **_STEP5_META)(replacement)
    mtp_name = "vllm.models.step5.nvidia.mtp"
    try:
        mtp = importlib.import_module(mtp_name)
    except ModuleNotFoundError as exc:
        if exc.name and (mtp_name == exc.name or mtp_name.startswith(exc.name + ".")):
            return
        raise
    cls = getattr(mtp, "Step5MultiTokenPredictorLayer", None)
    if cls is None or getattr(cls.__init__, "_sail_step5_dense_eh", False):
        return
    replacement = _step5_mtp_init(cls.__init__)
    patch(
        "vllm.models.step5.nvidia.mtp",
        "Step5MultiTokenPredictorLayer.__init__",
        **_STEP5_META,
    )(replacement)


install_step5_dense()
