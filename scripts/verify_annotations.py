#!/usr/bin/env python3

"""
Perform structural and statistical validation of a processed COCO person-detection
dataset.

The verifier checks category definitions, image/annotation identifiers, file existence,
box geometry, bounds, orphan references and useful distribution statistics. It is a
general validation gate used before considering a converted dataset ready for training.
"""


from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def percentile(values: list[float], p: float) -> float | None:
    """Compute a linearly interpolated percentile used in box-size statistics."""
    if not values:
        return None

    values = sorted(values)

    index = (len(values) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    if lower == upper:
        return values[lower]

    fraction = index - lower

    return (
        values[lower] * (1.0 - fraction)
        + values[upper] * fraction
    )


def verify_split(
    dataset_root: Path,
    split: str,
    image_dir_name: str,
    annotation_file_name: str,
) -> dict:

    """Validate one COCO split and return structural errors, warnings and statistics."""
    annotation_path = (
        dataset_root
        / "annotations"
        / annotation_file_name
    )

    image_dir = (
        dataset_root
        / image_dir_name
    )

    with annotation_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    errors = []
    warnings = []

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    # -------------------------------------------------
    # Categories
    # -------------------------------------------------

    if categories != [
        {
            "id": 1,
            "name": "person",
            "supercategory": "person",
        }
    ]:
        errors.append(
            f"Unexpected categories: {categories}"
        )

    # -------------------------------------------------
    # Images
    # -------------------------------------------------

    image_ids = [
        image["id"]
        for image in images
    ]

    if len(image_ids) != len(set(image_ids)):
        errors.append(
            "Duplicate image IDs detected."
        )

    image_by_id = {
        image["id"]: image
        for image in images
    }

    missing_files = []
    broken_symlinks = []

    sequence_counts = Counter()

    dimensions = Counter()

    for image in images:

        file_name = image["file_name"]

        image_path = (
            image_dir
            / file_name
        )

        if image_path.is_symlink():

            if not image_path.exists():
                broken_symlinks.append(
                    file_name
                )

        elif not image_path.exists():

            missing_files.append(
                file_name
            )

        sequence = image.get(
            "source_sequence",
            "UNKNOWN",
        )

        sequence_counts[
            sequence
        ] += 1

        dimensions[
            (
                image["width"],
                image["height"],
            )
        ] += 1

    # -------------------------------------------------
    # Annotations
    # -------------------------------------------------

    annotation_ids = [
        annotation["id"]
        for annotation in annotations
    ]

    if (
        len(annotation_ids)
        != len(set(annotation_ids))
    ):
        errors.append(
            "Duplicate annotation IDs detected."
        )

    orphan_annotations = []

    invalid_category = []

    invalid_bbox = []

    out_of_bounds = []

    area_mismatch = []

    duplicate_boxes = []

    boxes_per_image = Counter()

    widths = []
    heights = []
    areas = []

    normalized_widths = []
    normalized_heights = []
    normalized_areas = []

    boxes_seen = defaultdict(set)

    source_label_counts = Counter()

    for annotation in annotations:

        annotation_id = annotation["id"]
        image_id = annotation["image_id"]

        if image_id not in image_by_id:

            orphan_annotations.append(
                annotation_id
            )

            continue

        if annotation.get(
            "category_id"
        ) != 1:

            invalid_category.append(
                annotation_id
            )

        bbox = annotation.get("bbox")

        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
        ):

            invalid_bbox.append(
                annotation_id
            )

            continue

        x, y, width, height = bbox

        if (
            width <= 0
            or height <= 0
        ):

            invalid_bbox.append(
                annotation_id
            )

            continue

        image = image_by_id[
            image_id
        ]

        image_width = image["width"]
        image_height = image["height"]

        epsilon = 1e-5

        if (
            x < -epsilon
            or y < -epsilon
            or x + width
            > image_width + epsilon
            or y + height
            > image_height + epsilon
        ):

            out_of_bounds.append(
                {
                    "annotation_id":
                        annotation_id,

                    "image":
                        image["file_name"],

                    "bbox":
                        bbox,

                    "image_size":
                        [
                            image_width,
                            image_height,
                        ],
                }
            )

        calculated_area = (
            width * height
        )

        stored_area = annotation.get(
            "area"
        )

        if stored_area is None:

            area_mismatch.append(
                annotation_id
            )

        else:

            tolerance = max(
                1e-4,
                calculated_area * 1e-6,
            )

            if abs(
                stored_area
                - calculated_area
            ) > tolerance:

                area_mismatch.append(
                    annotation_id
                )

        duplicate_key = (
            round(float(x), 5),
            round(float(y), 5),
            round(float(width), 5),
            round(float(height), 5),
        )

        if duplicate_key in boxes_seen[
            image_id
        ]:

            duplicate_boxes.append(
                annotation_id
            )

        boxes_seen[
            image_id
        ].add(
            duplicate_key
        )

        boxes_per_image[
            image_id
        ] += 1

        widths.append(
            float(width)
        )

        heights.append(
            float(height)
        )

        areas.append(
            float(calculated_area)
        )

        normalized_widths.append(
            float(width)
            / image_width
        )

        normalized_heights.append(
            float(height)
            / image_height
        )

        normalized_areas.append(
            float(calculated_area)
            / (
                image_width
                * image_height
            )
        )

        for source_label in (
            annotation.get(
                "source_labels",
                []
            )
        ):

            source_label_counts[
                source_label
            ] += 1

    # -------------------------------------------------
    # Images without boxes
    # -------------------------------------------------

    zero_box_images = [
        image["file_name"]
        for image in images
        if boxes_per_image[
            image["id"]
        ] == 0
    ]

    # -------------------------------------------------
    # Errors / warnings
    # -------------------------------------------------

    if missing_files:
        errors.append(
            f"{len(missing_files)} "
            "image files missing."
        )

    if broken_symlinks:
        errors.append(
            f"{len(broken_symlinks)} "
            "broken symlinks."
        )

    if orphan_annotations:
        errors.append(
            f"{len(orphan_annotations)} "
            "orphan annotations."
        )

    if invalid_category:
        errors.append(
            f"{len(invalid_category)} "
            "annotations with invalid category."
        )

    if invalid_bbox:
        errors.append(
            f"{len(invalid_bbox)} "
            "invalid bounding boxes."
        )

    if out_of_bounds:
        errors.append(
            f"{len(out_of_bounds)} "
            "bounding boxes outside image bounds."
        )

    if area_mismatch:
        errors.append(
            f"{len(area_mismatch)} "
            "area mismatches."
        )

    if duplicate_boxes:
        errors.append(
            f"{len(duplicate_boxes)} "
            "duplicate bounding boxes."
        )

    if zero_box_images:
        errors.append(
            f"{len(zero_box_images)} "
            "images have zero annotations."
        )

    # -------------------------------------------------
    # Statistics
    # -------------------------------------------------

    statistics_report = {
        "bbox_width_px": {
            "min":
                min(widths)
                if widths else None,

            "median":
                statistics.median(widths)
                if widths else None,

            "p95":
                percentile(
                    widths,
                    0.95,
                ),

            "max":
                max(widths)
                if widths else None,
        },

        "bbox_height_px": {
            "min":
                min(heights)
                if heights else None,

            "median":
                statistics.median(heights)
                if heights else None,

            "p95":
                percentile(
                    heights,
                    0.95,
                ),

            "max":
                max(heights)
                if heights else None,
        },

        "normalized_bbox_area": {
            "min":
                min(normalized_areas)
                if normalized_areas else None,

            "median":
                statistics.median(
                    normalized_areas
                )
                if normalized_areas
                else None,

            "p95":
                percentile(
                    normalized_areas,
                    0.95,
                ),

            "max":
                max(normalized_areas)
                if normalized_areas else None,
        },

        "boxes_per_image": {
            "min":
                min(
                    boxes_per_image.values()
                )
                if boxes_per_image
                else None,

            "median":
                statistics.median(
                    boxes_per_image.values()
                )
                if boxes_per_image
                else None,

            "max":
                max(
                    boxes_per_image.values()
                )
                if boxes_per_image
                else None,
        },
    }

    return {
        "split":
            split,

        "images":
            len(images),

        "annotations":
            len(annotations),

        "sequences":
            dict(sequence_counts),

        "image_dimensions":
            {
                f"{width}x{height}":
                    count

                for (
                    width,
                    height
                ), count
                in dimensions.items()
            },

        "statistics":
            statistics_report,

        "missing_files":
            missing_files[:20],

        "broken_symlinks":
            broken_symlinks[:20],

        "zero_box_images":
            zero_box_images[:20],

        "orphan_annotations":
            orphan_annotations[:20],

        "invalid_bbox":
            invalid_bbox[:20],

        "out_of_bounds":
            out_of_bounds[:20],

        "area_mismatch":
            area_mismatch[:20],

        "duplicate_boxes":
            duplicate_boxes[:20],

        "errors":
            errors,

        "warnings":
            warnings,

        "valid":
            len(errors) == 0,
    }


def main() -> None:

    """Validate the requested processed dataset splits and fail on integrity errors."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify the processed NTUT "
            "mono-class COCO dataset."
        )
    )

    parser.add_argument(
        "root",
        type=Path,
        help=(
            "Path to "
            "datasets/processed/ntut_coco"
        ),
    )

    parser.add_argument(
        "--json",
        type=Path,
        default=Path(
            "results/inspection/"
            "ntut_coco_verification.json"
        ),
    )

    args = parser.parse_args()

    root = (
        args.root
        .expanduser()
        .resolve()
    )

    definitions = [
        (
            "train",
            "train2017",
            "instances_train2017.json",
        ),
        (
            "val",
            "val2017",
            "instances_val2017.json",
        ),
        (
            "test",
            "test2017",
            "instances_test2017.json",
        ),
    ]

    reports = []

    split_sequences = {}

    overall_valid = True

    for (
        split,
        image_dir,
        annotation_file,
    ) in definitions:

        report = verify_split(
            root,
            split,
            image_dir,
            annotation_file,
        )

        reports.append(
            report
        )

        split_sequences[
            split
        ] = set(
            report[
                "sequences"
            ].keys()
        )

        print()
        print("=" * 72)

        print(
            f"{split.upper()} COCO VERIFICATION"
        )

        print("=" * 72)

        print(
            f"Images: "
            f"{report['images']}"
        )

        print(
            f"Annotations: "
            f"{report['annotations']}"
        )

        print(
            f"Sequences: "
            f"{report['sequences']}"
        )

        print()
        print(
            "Image dimensions:"
        )

        for dimension, count in (
            report[
                "image_dimensions"
            ].items()
        ):

            print(
                f"  {dimension}: "
                f"{count}"
            )

        print()
        print(
            "BBox statistics:"
        )

        print(
            "  width px: "
            f"{report['statistics']['bbox_width_px']}"
        )

        print(
            "  height px: "
            f"{report['statistics']['bbox_height_px']}"
        )

        print(
            "  normalized area: "
            f"{report['statistics']['normalized_bbox_area']}"
        )

        print(
            "  boxes/image: "
            f"{report['statistics']['boxes_per_image']}"
        )

        print()

        if report["valid"]:

            print(
                "RESULT: PASS"
            )

        else:

            print(
                "RESULT: FAIL"
            )

            for error in report[
                "errors"
            ]:

                print(
                    f"  ERROR: {error}"
                )

            overall_valid = False

    # -------------------------------------------------
    # Leakage check
    # -------------------------------------------------

    leakage_errors = []

    split_names = [
        "train",
        "val",
        "test",
    ]

    for index, first in enumerate(
        split_names
    ):

        for second in (
            split_names[
                index + 1:
            ]
        ):

            overlap = (
                split_sequences[first]
                & split_sequences[second]
            )

            if overlap:

                leakage_errors.append(
                    {
                        "splits":
                            [
                                first,
                                second,
                            ],

                        "sequences":
                            sorted(overlap),
                    }
                )

    print()
    print("=" * 72)
    print("ANTI-LEAKAGE CHECK")
    print("=" * 72)

    if leakage_errors:

        overall_valid = False

        for error in leakage_errors:

            print(
                f"FAIL: "
                f"{error['splits']} "
                f"share "
                f"{error['sequences']}"
            )

    else:

        print(
            "PASS: no Drone_xxx sequence "
            "is shared across train/val/test."
        )

    final_report = {
        "dataset":
            "NTUT COCO",

        "overall_valid":
            overall_valid,

        "leakage_errors":
            leakage_errors,

        "splits":
            reports,
    }

    output = (
        args.json
        .expanduser()
        .resolve()
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)

    if overall_valid:

        print(
            "FINAL RESULT: COCO DATASET PASS"
        )

    else:

        print(
            "FINAL RESULT: COCO DATASET FAIL"
        )

    print(
        f"Report: {output}"
    )


if __name__ == "__main__":
    main()