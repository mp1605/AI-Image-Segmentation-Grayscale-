"""Input and output helpers for grayscale images and raw label masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_grayscale(path: Path) -> np.ndarray:
    """Load ``path`` as a 2D uint8 grayscale array."""
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8)
    except Exception as exc:  # Pillow raises several exception types.
        raise ValueError(f"Unable to read image {path}: {exc}") from exc


def save_label_png(labels: np.ndarray, path: Path) -> None:
    """Save official segment IDs as a raw uint16 PNG.

    The values are labels, not display brightness values, so this function never
    normalizes or colorizes them.
    """
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels, got shape {labels.shape}")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Pillow writes uint16 arrays as 16-bit grayscale PNGs. The values are raw
    # symbolic IDs, not display intensities.
    Image.fromarray(labels.astype(np.uint16, copy=False)).save(path)


def load_label_mask(path: Path) -> np.ndarray:
    """Load a saved mask while preserving the stored integer labels."""
    try:
        with Image.open(path) as image:
            return np.asarray(image)
    except Exception as exc:
        raise ValueError(f"Unable to read label mask {path}: {exc}") from exc
