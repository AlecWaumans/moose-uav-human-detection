#!/usr/bin/env python3

"""
Inspect the raw NTUT directory and VoTT CSV annotations before conversion.

The script inventories sequences, CSV structure, image references, label statistics and
possible duplicate annotation files. It is intended to establish source-data facts
before any cleaning or split decisions are applied.
"""


from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Optional


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

TIMESTAMP_RE = re.compile(
    r"_t-(?P<timestamp>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest for detecting byte-identical source files."""
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def detect_split(path: Path) -> str:
    """Infer whether a source path belongs to the original NTUT train or test tree."""
    parts = [part.lower() for part in path.parts]

    if any("ntut_drone_train" in part for part in parts):
        return "train"

    if any("ntut_drone_test" in part for part in parts):
        return "test"

    return "unknown"


def find_column(
    fieldnames: list[str],
    candidates: list[str],
) -> Optional[str]:

    """Resolve a CSV column name from a list of accepted aliases."""
    normalized = {
        field.lower().strip(): field
        for field in fieldnames
    }

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    return None


def parse_float(value: str) -> Optional[float]:
    """Convert a CSV value to float while reporting malformed numeric fields clearly."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_timestamp(filename: str) -> Optional[float]:
    """Extract a sortable timestamp/frame token from an NTUT filename when present."""
    match = TIMESTAMP_RE.search(filename)

    if not match:
        return None

    return float(match.group("timestamp"))


def inspect_csv(
    csv_path: Path,
    image_files: list[Path],
) -> dict:

    """Inspect one VoTT CSV against its image files and summarize annotation quality."""
    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        fieldnames = reader.fieldnames or []
        rows = list(reader)

    image_column = find_column(
        fieldnames,
        [
            "image",
            "filename",
            "file",
            "image_name",
            "path",
        ],
    )

    label_column = find_column(
        fieldnames,
        [
            "label",
            "class",
            "tag",
            "category",
            "name",
        ],
    )

    xmin_column = find_column(
        fieldnames,
        ["xmin", "x_min", "left"],
    )

    ymin_column = find_column(
        fieldnames,
        ["ymin", "y_min", "top"],
    )

    xmax_column = find_column(
        fieldnames,
        ["xmax", "x_max", "right"],
    )

    ymax_column = find_column(
        fieldnames,
        ["ymax", "y_max", "bottom"],
    )

    label_counts = Counter()

    referenced_images = set()

    invalid_bbox_count = 0
    non_numeric_bbox_count = 0

    for row in rows:

        if label_column:
            label = row.get(label_column, "").strip()

            if label:
                label_counts[label] += 1

        if image_column:
            image_value = row.get(image_column, "").strip()

            if image_value:
                referenced_images.add(
                    Path(image_value).name
                )

        bbox_columns_present = all(
            [
                xmin_column,
                ymin_column,
                xmax_column,
                ymax_column,
            ]
        )

        if bbox_columns_present:

            xmin = parse_float(row.get(xmin_column, ""))
            ymin = parse_float(row.get(ymin_column, ""))
            xmax = parse_float(row.get(xmax_column, ""))
            ymax = parse_float(row.get(ymax_column, ""))

            values = [xmin, ymin, xmax, ymax]

            if any(value is None for value in values):
                non_numeric_bbox_count += 1
                continue

            if xmax <= xmin or ymax <= ymin:
                invalid_bbox_count += 1

    actual_image_names = {
        image.name
        for image in image_files
    }

    missing_image_references = sorted(
        referenced_images - actual_image_names
    )

    annotated_images = (
        referenced_images & actual_image_names
    )

    unannotated_images = sorted(
        actual_image_names - annotated_images
    )

    timestamps = []

    for image_name in sorted(actual_image_names):
        timestamp = extract_timestamp(image_name)

        if timestamp is not None:
            timestamps.append(timestamp)

    timestamps.sort()

    deltas = []

    for previous, current in zip(
        timestamps,
        timestamps[1:],
    ):
        delta = current - previous

        if delta > 0:
            deltas.append(delta)

    timestamp_info = {
        "count": len(timestamps),
        "minimum": min(timestamps) if timestamps else None,
        "maximum": max(timestamps) if timestamps else None,
        "median_spacing_seconds": (
            statistics.median(deltas)
            if deltas
            else None
        ),
    }

    return {
        "csv": str(csv_path),
        "columns": fieldnames,
        "annotation_rows": len(rows),
        "image_column": image_column,
        "label_column": label_column,
        "bbox_columns": {
            "xmin": xmin_column,
            "ymin": ymin_column,
            "xmax": xmax_column,
            "ymax": ymax_column,
        },
        "labels": dict(label_counts),
        "referenced_image_count": len(referenced_images),
        "actual_image_count": len(actual_image_names),
        "annotated_image_count": len(annotated_images),
        "unannotated_image_count": len(unannotated_images),
        "unannotated_image_examples": unannotated_images[:10],
        "missing_image_reference_count": len(
            missing_image_references
        ),
        "missing_image_reference_examples":
            missing_image_references[:10],
        "invalid_bbox_count": invalid_bbox_count,
        "non_numeric_bbox_count": non_numeric_bbox_count,
        "timestamps": timestamp_info,
        "sample_rows": rows[:3],
    }


def find_sequences(root: Path) -> list[dict]:

    """Discover NTUT source sequences and associated CSV/image resources."""
    sequences = []

    export_dirs = sorted(
        root.rglob("vott-csv-export")
    )

    for export_dir in export_dirs:

        # Ignore any unexpected non-Drone directory
        sequence_dir = export_dir.parent

        if not sequence_dir.name.startswith("Drone_"):
            continue

        csv_files = sorted(
            export_dir.glob("*-export.csv")
        )

        if not csv_files:
            continue

        images = sorted(
            path
            for path in export_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        sequences.append(
            {
                "sequence": sequence_dir.name,
                "split": detect_split(sequence_dir),
                "directory": str(sequence_dir),
                "csv": csv_files[0],
                "images": images,
            }
        )

    return sequences


def compare_duplicate_csvs(
    root: Path,
    sequences: list[dict],
) -> list[dict]:

    """Detect annotation CSV files that are exact duplicates across the source tree."""
    labels_dir = root / "labels"

    if not labels_dir.exists():
        return []

    canonical_by_name = {
        sequence["csv"].name: sequence["csv"]
        for sequence in sequences
    }

    comparisons = []

    for duplicate in sorted(
        labels_dir.glob("*.csv")
    ):

        canonical = canonical_by_name.get(
            duplicate.name
        )

        if canonical is None:

            comparisons.append(
                {
                    "file": duplicate.name,
                    "matching_sequence_csv": None,
                    "identical": None,
                }
            )

            continue

        duplicate_hash = sha256_file(
            duplicate
        )

        canonical_hash = sha256_file(
            canonical
        )

        comparisons.append(
            {
                "file": duplicate.name,
                "matching_sequence_csv": str(
                    canonical
                ),
                "identical":
                    duplicate_hash == canonical_hash,
                "sha256_labels_copy":
                    duplicate_hash,
                "sha256_sequence_csv":
                    canonical_hash,
            }
        )

    return comparisons


def print_sequence_report(
    sequence: dict,
    inspection: dict,
) -> None:

    """Print the inspection summary for one NTUT sequence."""
    print()
    print("=" * 72)

    print(
        f"{sequence['sequence']} "
        f"[{sequence['split'].upper()}]"
    )

    print("=" * 72)

    print(
        f"Images: {inspection['actual_image_count']}"
    )

    print(
        f"Annotation rows: "
        f"{inspection['annotation_rows']}"
    )

    print(
        f"Annotated images: "
        f"{inspection['annotated_image_count']}"
    )

    print(
        f"Unannotated images: "
        f"{inspection['unannotated_image_count']}"
    )

    print()
    print("CSV columns:")

    for column in inspection["columns"]:
        print(f"  - {column}")

    print()
    print("Detected columns:")

    print(
        f"  image: "
        f"{inspection['image_column']}"
    )

    print(
        f"  label: "
        f"{inspection['label_column']}"
    )

    print(
        "  bbox: "
        f"{inspection['bbox_columns']}"
    )

    print()
    print("Classes:")

    labels = inspection["labels"]

    if labels:

        for label, count in sorted(
            labels.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        ):
            print(
                f"  {label:<20} {count:>8}"
            )

    else:
        print(
            "  No label column automatically detected."
        )

    print()
    print(
        "Invalid bounding boxes: "
        f"{inspection['invalid_bbox_count']}"
    )

    print(
        "Non-numeric bounding boxes: "
        f"{inspection['non_numeric_bbox_count']}"
    )

    print(
        "Missing image references: "
        f"{inspection['missing_image_reference_count']}"
    )

    timestamp_info = inspection[
        "timestamps"
    ]

    print()
    print("Temporal information:")

    print(
        f"  Frames with timestamp: "
        f"{timestamp_info['count']}"
    )

    print(
        f"  First timestamp: "
        f"{timestamp_info['minimum']}"
    )

    print(
        f"  Last timestamp: "
        f"{timestamp_info['maximum']}"
    )

    print(
        "  Median frame spacing: "
        f"{timestamp_info['median_spacing_seconds']} s"
    )

    print()
    print("First CSV rows:")

    for row in inspection["sample_rows"]:
        print(f"  {row}")


def main() -> None:

    """Run the complete raw NTUT source-data inspection."""
    parser = argparse.ArgumentParser(
        description=(
            "Inspect the raw NTUT UAV human "
            "detection dataset without modifying it."
        )
    )

    parser.add_argument(
        "root",
        type=Path,
        help="Path to datasets/raw/ntut",
    )

    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional output JSON report",
    )

    args = parser.parse_args()

    root = args.root.expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"NTUT root does not exist: {root}"
        )

    sequences = find_sequences(root)

    if not sequences:
        raise RuntimeError(
            "No Drone_xxx/vott-csv-export "
            "sequences found."
        )

    print()
    print("NTUT RAW DATASET INSPECTION")
    print("=" * 72)

    print(f"Root: {root}")
    print(f"Sequences found: {len(sequences)}")

    results = []

    total_images = 0
    total_annotations = 0
    total_unannotated = 0

    global_labels = Counter()

    split_images = Counter()
    split_annotations = Counter()

    for sequence in sequences:

        inspection = inspect_csv(
            sequence["csv"],
            sequence["images"],
        )

        print_sequence_report(
            sequence,
            inspection,
        )

        total_images += (
            inspection["actual_image_count"]
        )

        total_annotations += (
            inspection["annotation_rows"]
        )

        total_unannotated += (
            inspection["unannotated_image_count"]
        )

        split_images[
            sequence["split"]
        ] += inspection["actual_image_count"]

        split_annotations[
            sequence["split"]
        ] += inspection["annotation_rows"]

        global_labels.update(
            inspection["labels"]
        )

        results.append(
            {
                "sequence": sequence["sequence"],
                "split": sequence["split"],
                "inspection": inspection,
            }
        )

    duplicates = compare_duplicate_csvs(
        root,
        sequences,
    )

    print()
    print()
    print("=" * 72)
    print("GLOBAL SUMMARY")
    print("=" * 72)

    print(
        f"Total images: {total_images}"
    )

    print(
        f"Total annotation rows: "
        f"{total_annotations}"
    )

    print(
        f"Total images without annotations: "
        f"{total_unannotated}"
    )

    print()
    print("Images by original split:")

    for split, count in sorted(
        split_images.items()
    ):
        print(
            f"  {split:<10} {count}"
        )

    print()
    print("Annotations by original split:")

    for split, count in sorted(
        split_annotations.items()
    ):
        print(
            f"  {split:<10} {count}"
        )

    print()
    print("GLOBAL CLASS DISTRIBUTION")

    for label, count in sorted(
        global_labels.items(),
        key=lambda item: (
            -item[1],
            item[0],
        ),
    ):
        print(
            f"  {label:<20} {count:>8}"
        )

    print()
    print("CSV COPIES IN datasets/raw/ntut/labels")

    if not duplicates:
        print("  No labels directory found.")

    for comparison in duplicates:

        print()
        print(
            f"  {comparison['file']}"
        )

        print(
            "    identical to sequence CSV: "
            f"{comparison['identical']}"
        )

    report = {
        "root": str(root),
        "sequence_count": len(sequences),
        "total_images": total_images,
        "total_annotations": total_annotations,
        "total_unannotated_images":
            total_unannotated,
        "images_by_split":
            dict(split_images),
        "annotations_by_split":
            dict(split_annotations),
        "global_class_distribution":
            dict(global_labels),
        "sequences":
            results,
        "duplicate_csv_comparison":
            duplicates,
    }

    if args.json:

        output = args.json.expanduser().resolve()

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                report,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print()
        print(
            f"JSON report written to: {output}"
        )


if __name__ == "__main__":
    main()