"""Independent validation for generated segmentation masks.

The main Project uses Union-Find. This module deliberately validates
with a separate BFS implementation so a bug in the main path is less
likely to be repeated in the proof path.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ValidationResult:
    """Result returned by ``validate_mask``."""

    ok: bool
    message: str
    segment_count: int
    max_label: int
    split_valid_edges: int


def _basic_label_checks(labels: np.ndarray) -> tuple[bool, str, int, int]:
    """Check label shape, dtype, non-negativity, and compact ID range."""
    
    if labels.ndim != 2:
        return False, f"labels must be 2D, got shape {labels.shape}", 0, -1
    if labels.size == 0:
        return False, "labels are empty", 0, -1
    if not np.issubdtype(labels.dtype, np.integer):
        return False, f"labels must have integer dtype, got {labels.dtype}", 0, -1
    if int(labels.min()) < 0:
        return False, "labels contain negative values", 0, int(labels.max())

    unique = np.unique(labels)
    expected = np.arange(unique.size, dtype=unique.dtype)
    if not np.array_equal(unique, expected):
        return (
            False,
            "labels must be compact consecutive IDs starting at 0",
            int(unique.size),
            int(labels.max()),
        )
    return True, "ok", int(unique.size), int(labels.max())


def count_split_valid_edges(
    image: np.ndarray, labels: np.ndarray, threshold: int
) -> int:
    """Count valid 4-neighbor graph edges split across different labels."""

    image_i16 = image.astype(np.int16, copy=False)

    valid_right = np.abs(image_i16[:, :-1] - image_i16[:, 1:]) <= threshold
    split_right = valid_right & (labels[:, :-1] != labels[:, 1:])

    valid_down = np.abs(image_i16[:-1, :] - image_i16[1:, :]) <= threshold
    split_down = valid_down & (labels[:-1, :] != labels[1:, :])

    return int(split_right.sum() + split_down.sum())


def bfs_connected_components(image: np.ndarray, threshold: int) -> np.ndarray:
    """Independently recompute exact segmentation with iterative BFS."""

    if image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")

    image_i16 = image.astype(np.int16, copy=False)
    height, width = image_i16.shape
    labels = np.full((height, width), -1, dtype=np.int32)
    current_label = 0
    queue: deque[tuple[int, int]] = deque()

    for start_row in range(height):
        for start_col in range(width):
            if labels[start_row, start_col] != -1:
                continue

            labels[start_row, start_col] = current_label
            queue.append((start_row, start_col))

            while queue:
                row, col = queue.popleft()
                current_intensity = int(image_i16[row, col])

                if col > 0 and labels[row, col - 1] == -1:
                    if (
                        abs(current_intensity - int(image_i16[row, col - 1]))
                        <= threshold
                    ):
                        labels[row, col - 1] = current_label
                        queue.append((row, col - 1))

                if col + 1 < width and labels[row, col + 1] == -1:
                    if (
                        abs(current_intensity - int(image_i16[row, col + 1]))
                        <= threshold
                    ):
                        labels[row, col + 1] = current_label
                        queue.append((row, col + 1))

                if row > 0 and labels[row - 1, col] == -1:
                    if (
                        abs(current_intensity - int(image_i16[row - 1, col]))
                        <= threshold
                    ):
                        labels[row - 1, col] = current_label
                        queue.append((row - 1, col))

                if row + 1 < height and labels[row + 1, col] == -1:
                    if (
                        abs(current_intensity - int(image_i16[row + 1, col]))
                        <= threshold
                    ):
                        labels[row + 1, col] = current_label
                        queue.append((row + 1, col))

            current_label += 1

    return labels


def partitions_equivalent(labels_a: np.ndarray, labels_b: np.ndarray) -> bool:
    """Compare segment groupings while ignoring the numeric names of labels."""

    if labels_a.shape != labels_b.shape:
        return False

    a_to_b: dict[int, int] = {}
    b_to_a: dict[int, int] = {}

    for raw_a, raw_b in zip(labels_a.ravel(), labels_b.ravel(), strict=True):
        a = int(raw_a)
        b = int(raw_b)

        mapped_b = a_to_b.get(a)
        if mapped_b is not None and mapped_b != b:
            return False

        mapped_a = b_to_a.get(b)
        if mapped_a is not None and mapped_a != a:
            return False

        a_to_b[a] = b
        b_to_a[b] = a

    return True


def validate_mask(
    image: np.ndarray,
    labels: np.ndarray,
    threshold: int = 15,
    check_global: bool = True,
) -> ValidationResult:
    """Validate one generated mask against the image and threshold."""

    if image.ndim != 2:
        return ValidationResult(False, "image must be 2D grayscale", 0, -1, 0)
    if labels.ndim != 2:
        return ValidationResult(False, "labels must be 2D", 0, -1, 0)
    if image.shape != labels.shape:
        return ValidationResult(
            False,
            f"shape mismatch: image={image.shape}, labels={labels.shape}",
            0,
            -1,
            0,
        )

    ok, message, segment_count, max_label = _basic_label_checks(labels)
    if not ok:
        return ValidationResult(False, message, segment_count, max_label, 0)

    split_edges = count_split_valid_edges(image, labels, threshold)
    if split_edges:
        return ValidationResult(
            False,
            f"found {split_edges} valid neighbor edges split across labels",
            segment_count,
            max_label,
            split_edges,
        )

    if check_global:
        bfs_labels = bfs_connected_components(image, threshold)
        if not partitions_equivalent(labels, bfs_labels):
            return ValidationResult(
                False,
                "mask does not match independently recomputed BFS components",
                segment_count,
                max_label,
                split_edges,
            )

    return ValidationResult(
        True,
        "mask passed local safety and global maximality validation",
        segment_count,
        max_label,
        split_edges,
    )
