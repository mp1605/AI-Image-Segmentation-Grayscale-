"""Demo-only visualization helpers.

Official masks stay raw and uncolored. These helpers are only for reports or
demo videos where we need to see the segmentation structure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def colorize_labels(labels: np.ndarray, seed: int = 2026) -> np.ndarray:
    """Create a deterministic RGB preview for integer segment labels."""
    
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels, got shape {labels.shape}")
    max_label = int(labels.max()) if labels.size else 0
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 256, size=(max_label + 1, 3), dtype=np.uint8)
    # Keep label 0 black so previews have a stable visual anchor.
    palette[0] = np.array([0, 0, 0], dtype=np.uint8)
    return palette[labels.astype(np.int64, copy=False)]


def boundary_mask(labels: np.ndarray) -> np.ndarray:
    """Return True where a pixel touches a different segment."""

    boundaries = np.zeros(labels.shape, dtype=bool)
    boundaries[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    boundaries[1:, :] |= labels[1:, :] != labels[:-1, :]
    return boundaries


def boundary_overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Overlay red boundaries on top of the original grayscale image."""

    gray = image.astype(np.uint8, copy=False)
    rgb = np.stack([gray, gray, gray], axis=-1)
    rgb[boundary_mask(labels)] = np.array([255, 0, 0], dtype=np.uint8)
    return rgb


def save_visualizations(
    image: np.ndarray,
    labels: np.ndarray,
    color_path: Path | None,
    overlay_path: Path | None,
) -> None:
    """Save optional color and boundary previews for demonstration only."""

    if color_path is not None:
        color_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(colorize_labels(labels), mode="RGB").save(color_path)

    if overlay_path is not None:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(boundary_overlay(image, labels), mode="RGB").save(overlay_path)
