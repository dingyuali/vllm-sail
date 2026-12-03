# SPDX-License-Identifier: Apache-2.0
"""Supported PPU MegaMoE formats and lazy access to DeepGEMM."""

from __future__ import annotations

import functools
import importlib
from typing import NamedTuple


class MegaMoEFormat(NamedTuple):
    kernel: str
    transform: str | None
    activations: tuple[str, ...]
    min_hidden: int
    hidden_multiple: int
    intermediate_multiple: int
    weight_dtype: str = "uint8"
    device_capability: tuple[int, int] = (8, 9)

    @property
    def is_int8(self) -> bool:
        return self.weight_dtype == "int8"


def is_int8_w8a8_scheme(scheme) -> bool:
    """Require static symmetric channel weights and dynamic symmetric token inputs."""
    if not scheme:
        return False
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    if weight is None or activation is None:
        return False

    def field(args, name):
        return args.get(name) if isinstance(args, dict) else getattr(args, name, None)

    return (
        field(weight, "type") == field(activation, "type") == "int"
        and field(weight, "num_bits") == field(activation, "num_bits") == 8
        and field(weight, "symmetric") is True
        and field(activation, "symmetric") is True
        and field(weight, "dynamic") is False
        and field(activation, "dynamic") is True
        and field(weight, "strategy") == "channel"
        and field(activation, "strategy") == "token"
    )


def step5_uses_int8_w8a8(vllm_config) -> bool:
    """Identify Step5 W8A8 for the early gate; each expert validates its own scheme."""
    hf = vllm_config.model_config.hf_text_config
    if getattr(hf, "model_type", None) != "step5":
        return False
    quant = getattr(vllm_config, "quant_config", None)
    if (
        quant is None
        or quant.get_name() != "compressed-tensors"
        or quant.quant_format != "int-quantized"
    ):
        return False
    return any(is_int8_w8a8_scheme(s) for s in quant.target_scheme_map.values())


MEGA_MOE_FORMATS = {
    "int8xint8": MegaMoEFormat(
        "int8_int8_mega_moe",
        "transform_weights_for_mega_moe",
        ("swiglu", "swiglu_step", "situ", "swiglu_oai"),
        2048,
        512,
        256,
        weight_dtype="int8",
        device_capability=(8, 0),
    ),
    "fp8xfp8": MegaMoEFormat(
        "fp8_fp8_mega_moe",
        "transform_weights_for_fp8_mega_moe",
        ("swiglu",),
        256,
        256,
        128,
    ),
    "mxf4xmxf4": MegaMoEFormat(
        "fp4_fp4_mega_moe", None, ("swiglu", "situ"), 2048, 512, 64
    ),
    "fp8xmxfp4": MegaMoEFormat(
        "fp8_fp4_mega_moe",
        "transform_weights_for_w4a8_mega_moe",
        ("swiglu", "situ"),
        256,
        256,
        128,
    ),
    "bf16xmxfp4": MegaMoEFormat(
        "bf16_fp4_mega_moe",
        "transform_weights_for_w4a16_mega_moe",
        ("situ",),
        256,
        256,
        128,
    ),
}


DEEP_GEMM_MMA_TYPES = {
    "int8xint8": "int8xint8",
    "fp8xfp8": "fp8xfp8",
    "mxf4xmxf4": "fp4xfp4",
    "fp8xmxfp4": "fp8xfp4",
    "bf16xmxfp4": "bf16xfp4",
}


class _Int8MegaMoEAPI:
    """Keep token-wise INT8 dispatch separate from the MXFP4 group-size default."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def mega_moe_pre_dispatch(self, *args, **kwargs):
        kwargs.setdefault("group_size", 0)
        return self._module.mega_moe_pre_dispatch(*args, **kwargs)


@functools.cache
def mega_moe_api(mma_type: str):
    """Resolve only the DeepGEMM API required by the selected mode."""
    fmt = MEGA_MOE_FORMATS[mma_type]
    try:
        module = importlib.import_module("deep_gemm.mega")
    except ImportError as exc:
        raise RuntimeError(
            "PPU MegaMoE requires DeepGEMM-for-sail with deep_gemm.mega support."
        ) from exc
    required = ["get_symm_buffer_for_mega_moe", "mega_moe_pre_dispatch", fmt.kernel]
    if fmt.transform is not None:
        required.append(fmt.transform)
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        raise RuntimeError(
            f"PPU MegaMoE API is missing for {mma_type}: {', '.join(missing)}"
        )
    return _Int8MegaMoEAPI(module) if fmt.is_int8 else module


def check_mega_moe_supported(
    device, hidden_size: int, intermediate_size: int | None, mma_type: str
):
    from vllm.platforms import current_platform

    from vllm_sail.utils.deep_gemm import is_deep_gemm_supported

    fmt = MEGA_MOE_FORMATS[mma_type]
    device_id = device.index or 0
    if fmt.is_int8:
        capability = current_platform.get_device_capability(device_id=device_id)
        current = None if capability is None else (capability.major, capability.minor)
        supported = current == fmt.device_capability
        required_device = "Zhenwu 810E (SM80)"
    else:
        supported = current_platform.has_device_capability(89, device_id=device_id)
        required_device = "Zhenwu M890"
    if not (current_platform.is_ppu() and supported and is_deep_gemm_supported()):
        raise NotImplementedError(
            f"SAIL MegaMoE requires {required_device} and DeepGEMM ({mma_type})."
        )
    if intermediate_size is not None and (
        hidden_size < fmt.min_hidden
        or hidden_size % fmt.hidden_multiple
        or intermediate_size <= 0
        or intermediate_size % fmt.intermediate_multiple
    ):
        raise ValueError(
            f"SAIL MegaMoE {mma_type} requires H >= {fmt.min_hidden} divisible by "
            f"{fmt.hidden_multiple} and positive I divisible by {fmt.intermediate_multiple}."
        )
    mega_moe_api(mma_type)
