# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from tests.support.source import function
from vllm_sail.models.step5.expert_layout import build_ep64_layout


class LocalWeights:
    def __init__(self, *args, **kwargs):
        self.rank = kwargs["rank"]
        self.loaded = {}
        self.moe_config = NS(device="cpu", num_local_experts=6)

    def register_buffer(self, name, value, **kwargs):
        setattr(self, name, value)

    def weight_loader(
        self, param, weight, name, shard_id, expert_id, return_success=False
    ):
        local = expert_id - self.rank * 6
        if not 0 <= local < 6:
            return False if return_success else None
        self.loaded[local, shard_id] = weight
        return True if return_success else None


def bf16_class():
    return function(
        "vllm_sail/models/step5/static_experts.py",
        "Step5StaticReplicaRoutedExperts",
        dict(
            RoutedExperts=LocalWeights,
            build_ep64_layout=build_ep64_layout,
            build_replica_table=lambda layout: layout,
            torch=NS(tensor=lambda data, **kwargs: data, int64="i64"),
        ),
    )


def test_bf16_copies_logical_rows_into_all_local_physical_slots():
    cls = bf16_class()
    for rank in (0, 31, 32, 63):
        layer = cls(rank=rank, ep_rank=rank)
        for logical in range(352):
            for shard in ("w1", "w2", "w3"):
                layer.weight_loader(None, logical, "weight", shard, logical)
        assert [layer.loaded[i, "w1"] for i in range(6)] == {
            0: [0, 32, 33, 34, 35, 36],
            31: [31, 187, 188, 189, 190, 191],
            32: [0, 192, 193, 194, 195, 196],
            63: [31, 347, 348, 349, 350, 351],
        }[rank]
        layer.validate_loaded_weights()


def test_bf16_missing_gate_is_rejected_even_if_up_was_loaded():
    layer = bf16_class()(rank=63, ep_rank=63)
    for logical in (31, 347, 348, 349, 350, 351):
        for shard in ("w2", "w3"):
            assert layer.weight_loader(None, logical, "weight", shard, logical, True)
    with pytest.raises(ValueError, match="incomplete"):
        layer.validate_loaded_weights()
    for logical in (31, 347, 348, 349, 350, 351):
        layer.weight_loader(None, logical, "weight", "w1", logical)
    layer.validate_loaded_weights()


def test_bf16_does_not_mark_nonlocal_rows_as_loaded():
    layer = bf16_class()(rank=63, ep_rank=63)
    assert layer.weight_loader(None, 0, "weight", "w1", 0, True) is False
    with pytest.raises(ValueError):
        layer.validate_loaded_weights()


@pytest.mark.parametrize(
    "rank,logical,slots",
    [
        (0, 0, [0]),
        (32, 0, [0]),
        (63, 31, [0]),
        (63, 351, [5]),
        (63, 350, [4]),
        (63, 0, []),
    ],
)
def test_megamoe_static_loader_uses_logical_not_physical_ids(rank, logical, slots):
    mapper = function(
        "vllm_sail/models/step5/mega_moe.py",
        "PPUStep5MegaMoEExperts._map_global_expert_id",
        {},
    )
    owner = NS(static_expert_ids=build_ep64_layout()[rank * 6 : (rank + 1) * 6])
    assert mapper(owner, logical) == slots
