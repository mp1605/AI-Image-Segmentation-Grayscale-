""" Exact two-pass connected-component labeling for grayscale images. """

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .union_find import UnionFind


DEFAULT_THRESHOLD = 15
UINT16_MAX_LABEL = np.iinfo(np.uint16).max


@dataclass(frozen=True)
class SegmentationResult:
    """Final label image and number of connected components."""

    labels: np.ndarray
    segment_count: int


def ensure_grayscale_2d(image: np.ndarray) -> np.ndarray:
    """Return a 2D int16 image so intensity subtraction cannot overflow."""
    
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}")
    return image.astype(np.int16, copy=False)


def connected_component_labeling(
    image: np.ndarray, threshold: int = DEFAULT_THRESHOLD
) -> SegmentationResult:
    """Compute exact 4-connected components under ``abs(I1 - I2) <= threshold``."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative")

    image_i16 = ensure_grayscale_2d(image)
    height, width = image_i16.shape
    provisional = np.full((height, width), -1, dtype=np.int32)
    union_find = UnionFind()

    for row in range(height):
        for col in range(width):
            current_intensity = int(image_i16[row, col])
            valid_labels: list[int] = []

            """ LEFT and UP are enough: right/down will be handled later in scan. """
            if (col > 0 and abs(current_intensity - int(image_i16[row, col - 1]))<= threshold):
                valid_labels.append(int(provisional[row, col - 1]))

            if (row > 0 and abs(current_intensity - int(image_i16[row - 1, col]))<= threshold):
                valid_labels.append(int(provisional[row - 1, col]))

            if not valid_labels:
                provisional[row, col] = union_find.make_set()
                continue

            chosen_label = min(valid_labels)
            provisional[row, col] = chosen_label
            for label in valid_labels:
                if label != chosen_label:
                    union_find.union(chosen_label, label)

    root_to_compact: dict[int, int] = {}
    labels = np.empty((height, width), dtype=np.uint32)
    next_label = 0

    for row in range(height):
        for col in range(width):
            root = union_find.find(int(provisional[row, col]))
            compact = root_to_compact.get(root)
            if compact is None:
                compact = next_label
                root_to_compact[root] = compact
                next_label += 1
            labels[row, col] = compact

    return SegmentationResult(labels=labels, segment_count=next_label)


def ensure_uint16_compatible(labels: np.ndarray) -> None:
    """Raise if labels cannot be written exactly as a raw uint16 PNG."""

    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels, got shape {labels.shape}")
    if labels.size == 0:
        raise ValueError("Cannot save an empty label mask")
    min_label = int(labels.min())
    max_label = int(labels.max())
    if min_label < 0:
        raise ValueError("Labels must be non-negative")
    if max_label > UINT16_MAX_LABEL:
        raise OverflowError(
            f"Label value {max_label} exceeds uint16 maximum {UINT16_MAX_LABEL}; "
            "refusing to write a truncated official mask."
        )
