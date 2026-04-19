""" Command-line runner for exact ACMSE grayscale image segmentation. """

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

from src.image_io import load_grayscale, save_label_png
from src.segment import (
    DEFAULT_THRESHOLD,
    connected_component_labeling,
    ensure_uint16_compatible,
)
from src.validator import validate_mask
from src.visualize import save_visualizations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Segment grayscale PNGs with exact 4-connected CCL and Union-Find."
        )
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing input PNG images.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory where raw uint16 result masks will be written.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_THRESHOLD,
        help="Maximum allowed adjacent intensity difference; default is 15.",
    )
    parser.add_argument(
        "--summary_csv",
        type=Path,
        default=None,
        help="Optional CSV file for timing, dimensions, and segment counts.",
    )
    parser.add_argument(
        "--preview_dir",
        type=Path,
        default=None,
        help="Optional directory for demo-only color and boundary previews.",
    )
    parser.add_argument(
        "--no_validate",
        action="store_true",
        help="Skip the independent BFS validation step.",
    )
    return parser.parse_args()


def list_pngs(input_dir: Path) -> list[Path]:
    """Return input PNGs in deterministic filename order."""

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    files = sorted(path for path in input_dir.iterdir() if path.suffix.lower() == ".png")
    if not files:
        raise FileNotFoundError(f"No PNG files found in {input_dir}")
    return files


def remove_failed_output(path: Path) -> None:
    """Remove a mask that failed after partial processing, if it exists."""
    if path.exists():
        path.unlink()


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    """Write per-image runtime and segment-count information."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "height",
        "width",
        "segments",
        "max_label",
        "dtype",
        "runtime_seconds",
        "validation",
        "output_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_one(
    image_path: Path,
    output_path: Path,
    threshold: int,
    preview_dir: Path | None,
    validate: bool,
) -> dict[str, object]:
    """Process one image through official, proof, and optional demo paths."""
    
    start = perf_counter()
    image = load_grayscale(image_path)
    result = connected_component_labeling(image, threshold=threshold)
    ensure_uint16_compatible(result.labels)

    validation_status = "skipped"
    if validate:
        validation = validate_mask(
            image,
            result.labels,
            threshold=threshold,
            check_global=True,
        )
        validation_status = "ok" if validation.ok else f"failed: {validation.message}"
        if not validation.ok:
            remove_failed_output(output_path)
            raise ValueError(validation.message)

    save_label_png(result.labels, output_path)

    if preview_dir is not None:
        try:
            stem = image_path.stem
        
            save_visualizations(image, result.labels,
                color_path=preview_dir / "color" / f"{stem}.png",
                overlay_path=preview_dir / "overlay" / f"{stem}.png",
            )
        except Exception as exc:
            print(
                f"WARNING: preview generation failed for {image_path.name}: {exc}",
                file=sys.stderr,
            )

    elapsed = perf_counter() - start
    return {
        "filename": image_path.name,
        "height": image.shape[0],
        "width": image.shape[1],
        "segments": result.segment_count,
        "max_label": result.segment_count - 1,
        "dtype": "uint16",
        "runtime_seconds": round(elapsed, 6),
        "validation": validation_status,
        "output_path": str(output_path),
    }


def main() -> int:
    """Run batch segmentation and return a shell-friendly status code."""
    
    args = parse_args()
    total_start = perf_counter()

    try:
        files = list_pngs(args.input_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Processing {len(files)} image(s)")


    rows: list[dict[str, object]] = []
    for index, image_path in enumerate(files, start=1):
        output_path = args.output_dir / image_path.name
        try:
            row = process_one(
                image_path=image_path,
                output_path=output_path,
                threshold=args.threshold,
                preview_dir=args.preview_dir,
                validate=not args.no_validate,
            )
            rows.append(row)
            print(
                f"[{index:03d}/{len(files):03d}] {image_path.name}: "
                f"{row['segments']} segments, {row['runtime_seconds']:.3f}s, "
                f"validation={row['validation']}"
            )
        except Exception as exc:
            remove_failed_output(output_path)
            print(f"ERROR processing {image_path.name}: {exc}", file=sys.stderr)
            return 1

    if args.summary_csv is not None:
        try:
            write_summary(args.summary_csv, rows)
            print(f"Wrote summary CSV: {args.summary_csv}")
        except Exception as exc:
            print(f"ERROR writing summary CSV: {exc}", file=sys.stderr)
            return 1

    print(f"Completed successfully in {perf_counter() - total_start:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
