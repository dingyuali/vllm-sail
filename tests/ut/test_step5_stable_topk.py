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


@pytest.mark.parametrize(
    ("rows", "regions", "k", "paged_prefill", "fused_sort", "is_sm89", "expected"),
    [
        (64, 131072, 512, None, True, True, True),
        (128, 16388, 512, None, True, True, True),
        (128, 16385, 512, None, True, True, False),
        (129, 16388, 512, None, True, True, False),
        (128, 16384, 512, None, True, True, False),
        (64, 131072, 511, None, True, True, False),
        (64, 131072, 512, object(), True, True, False),
        (64, 131072, 512, None, False, True, False),
        (64, 131072, 512, None, True, False, False),
    ],
)
def test_decode_fused_select_dispatch(
    rows, regions, k, paged_prefill, fused_sort, is_sm89, expected
):
    assert (
        selector_v2._use_decode_fused_select(
            rows, regions, k, paged_prefill, fused_sort, is_sm89
        )
        is expected
    )


@pytest.mark.parametrize(
    (
        "rows",
        "regions",
        "k",
        "paged_prefill",
        "fused_sort",
        "is_sm89",
        "threads",
        "expected",
    ),
    [
        (4096, 8192, 512, None, True, True, 0, True),
        (3072, 16384, 512, None, True, True, 0, True),
        (1, 516, 512, None, True, True, 0, True),
        (4096, 512, 512, None, True, True, 0, False),
        (4096, 16388, 512, None, True, True, 0, False),
        (4096, 8194, 512, None, True, True, 0, False),
        (4096, 8192, 511, None, True, True, 0, False),
        (4096, 8192, 512, object(), True, True, 0, False),
        (4096, 8192, 512, None, False, True, 0, False),
        (4096, 8192, 512, None, True, False, 0, False),
        (4096, 8192, 512, None, True, True, 256, False),
        (4096, 8192, 512, None, True, True, 1024, False),
    ],
)
def test_prefill_fused_select_dispatch(
    rows, regions, k, paged_prefill, fused_sort, is_sm89, threads, expected
):
    assert (
        selector_v2._use_prefill_fused_select(
            rows, regions, k, paged_prefill, fused_sort, is_sm89, threads
        )
        is expected
    )
