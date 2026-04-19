"""Synthetic tests for exact CCL segmentation."""

from __future__ import annotations

import unittest

import numpy as np

from src.segment import connected_component_labeling, ensure_uint16_compatible
from src.validator import bfs_connected_components, partitions_equivalent, validate_mask


class SegmentTests(unittest.TestCase):
    def assert_segments(self, image: np.ndarray, expected_count: int) -> None:
        result = connected_component_labeling(image)
        self.assertEqual(result.segment_count, expected_count)
        validation = validate_mask(image, result.labels)
        self.assertTrue(validation.ok, validation.message)

    def test_single_pixel(self) -> None:
        self.assert_segments(np.array([[100]], dtype=np.uint8), 1)

    def test_all_same_is_one_segment(self) -> None:
        self.assert_segments(np.full((2, 2), 80, dtype=np.uint8), 1)

    def test_difference_15_connects(self) -> None:
        self.assert_segments(np.array([[100, 115]], dtype=np.uint8), 1)

    def test_difference_16_does_not_connect(self) -> None:
        self.assert_segments(np.array([[100, 116]], dtype=np.uint8), 2)

    def test_diagonal_does_not_connect(self) -> None:
        image = np.array([[10, 100], [100, 10]], dtype=np.uint8)
        self.assert_segments(image, 4)

    def test_chain_connection_is_local(self) -> None:
        self.assert_segments(np.array([[10, 25, 40]], dtype=np.uint8), 1)

    def test_uint8_overflow_guard(self) -> None:
        self.assert_segments(np.array([[0, 255]], dtype=np.uint8), 2)

    def test_equivalence_merge_case(self) -> None:
        image = np.array([[10, 100, 25], [25, 25, 25]], dtype=np.uint8)
        self.assert_segments(image, 2)

    def test_bfs_partition_equivalence(self) -> None:
        image = np.array([[10, 25, 100], [20, 35, 101]], dtype=np.uint8)
        ccl = connected_component_labeling(image).labels
        bfs = bfs_connected_components(image, threshold=15)
        self.assertTrue(partitions_equivalent(ccl, bfs))

    def test_uint16_guard_rejects_overflow(self) -> None:
        labels = np.array([[0, 65536]], dtype=np.uint32)
        with self.assertRaises(OverflowError):
            ensure_uint16_compatible(labels)


if __name__ == "__main__":
    unittest.main()

