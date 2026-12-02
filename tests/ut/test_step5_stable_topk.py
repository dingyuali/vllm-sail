# SPDX-License-Identifier: Apache-2.0
"""CPU merge-gate tests for Step-5 stable Top-K dispatch."""

import pytest

from vllm_sail.models.step5.ops import selector_v2


@pytest.mark.parametrize(
    ("rows", "regions", "k", "sort", "paged_prefill", "expected"),
    [
        (64, 131072, 512, False, None, True),
        (128, 16385, 512, False, None, True),
        (129, 16385, 512, False, None, False),
        (128, 16384, 512, False, None, False),
        (64, 131072, 511, False, None, False),
        (64, 131072, 512, True, None, False),
        (64, 131072, 512, False, object(), False),
    ],
)
def test_stable_topk_decode_dispatch(rows, regions, k, sort, paged_prefill, expected):
    assert (
        selector_v2._use_decode_stabilization(rows, regions, k, sort, paged_prefill)
        is expected
    )
