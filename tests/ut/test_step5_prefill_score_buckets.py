# SPDX-License-Identifier: Apache-2.0
"""Host-side geometry for Step-5 rectangular prefill score buckets."""

from vllm_sail.models.step5.ops.prefill_score_buckets import bucket_layout


def test_buckets_merge_adjacent_requests_with_same_pitch():
    starts = (0, 32, 64, 96, 128)
    spans = [(first, 32, owner) for owner, first in enumerate(starts[:-1])]
    assert bucket_layout(starts, (1024, 4096, 8192, 65536), spans, 8192) == (
        (0, 96, 0, 3, 1024),
        (96, 128, 3, 4, 8192),
    )


def test_near_full_score_width_keeps_dense_route():
    assert not bucket_layout(
        (0, 32, 64, 96, 128),
        (4096, 65536, 65536, 65536),
        ((0, 32, 0), (32, 32, 1), (64, 32, 2), (96, 32, 3)),
        8192,
    )


def test_unsupported_lengths_keep_dense_route():
    starts = (0, 32, 64)
    spans = ((0, 32, 0), (32, 32, 1))
    assert not bucket_layout(starts, (31, 65536), spans, 8192)
    assert not bucket_layout(starts, (32, 65537), spans, 8192)
    assert not bucket_layout(starts, (32, 65536), spans, 16384)
