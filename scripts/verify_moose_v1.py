#!/usr/bin/env python3

"""
Verify the final unified MOOSE v1 training and validation dataset.

This final gate checks COCO structure, image files, identifier uniqueness, bounding
boxes, source provenance and split-level consistency after NTUT and Small Object data
have been merged.
"""


from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("datasets/processed/moose_v1_coco")

SPLITS = {
    "train": {
        "images": ROOT / "train2017",
        "json": ROOT / "annotations/instances_train2017.json",
    },
    "val": {
        "images": ROOT / "val2017",
        "json": ROOT / "annotations/instances_val2017.json",
    },
}


def verify_split(split_name: str, paths: dict):
    """Validate one unified MOOSE split for COCO, file and provenance consistency."""
    errors = []

    with paths["json"].open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])

    print()
    print("=" * 72)
    print(f"{split_name.upper()} VERIFICATION")
    print("=" * 72)

    # --------------------------------------------------
    # Categories
    # --------------------------------------------------

    expected_categories = [
        {
            "id": 1,
            "name": "person",
            "supercategory": "person",
        }
    ]

    if categories != expected_categories:
        errors.append(
            f"Unexpected categories: {categories}"
        )

    # --------------------------------------------------
    # Image IDs / filenames
    # --------------------------------------------------

    image_ids = [
        image["id"]
        for image in images
    ]

    filenames = [
        image["file_name"]
        for image in images
    ]

    if len(image_ids) != len(set(image_ids)):
        errors.append(
            "Duplicate image IDs"
        )

    if len(filenames) != len(set(filenames)):
        errors.append(
            "Duplicate filenames"
        )

    images_by_id = {
        image["id"]: image
        for image in images
    }

    # --------------------------------------------------
    # Files
    # --------------------------------------------------

    missing_files = []
    broken_symlinks = []

    for image in images:
        path = (
            paths["images"]
            / image["file_name"]
        )

        if path.is_symlink() and not path.exists():
            broken_symlinks.append(
                str(path)
            )

        elif not path.exists():
            missing_files.append(
                str(path)
            )

    if missing_files:
        errors.append(
            f"{len(missing_files)} missing image files"
        )

    if broken_symlinks:
        errors.append(
            f"{len(broken_symlinks)} broken symlinks"
        )

    # --------------------------------------------------
    # Annotation IDs
    # --------------------------------------------------

    annotation_ids = [
        annotation["id"]
        for annotation in annotations
    ]

    if len(annotation_ids) != len(
        set(annotation_ids)
    ):
        errors.append(
            "Duplicate annotation IDs"
        )

    # --------------------------------------------------
    # Bounding boxes
    # --------------------------------------------------

    duplicate_boxes = 0
    invalid_boxes = 0
    outside_boxes = 0
    missing_image_refs = 0
    wrong_categories = 0

    seen_boxes = set()

    boxes_per_image = Counter()

    for annotation in annotations:
        image_id = annotation["image_id"]

        if image_id not in images_by_id:
            missing_image_refs += 1
            continue

        image = images_by_id[
            image_id
        ]

        if annotation.get(
            "category_id"
        ) != 1:
            wrong_categories += 1

        bbox = annotation.get(
            "bbox"
        )

        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
        ):
            invalid_boxes += 1
            continue

        x, y, width, height = map(
            float,
            bbox,
        )

        if width <= 0 or height <= 0:
            invalid_boxes += 1
            continue

        image_width = float(
            image["width"]
        )

        image_height = float(
            image["height"]
        )

        tolerance = 1e-3

        if (
            x < -tolerance
            or y < -tolerance
            or x + width
            > image_width + tolerance
            or y + height
            > image_height + tolerance
        ):
            outside_boxes += 1

        key = (
            image_id,
            1,
            round(x, 4),
            round(y, 4),
            round(width, 4),
            round(height, 4),
        )

        if key in seen_boxes:
            duplicate_boxes += 1
        else:
            seen_boxes.add(
                key
            )

        boxes_per_image[
            image_id
        ] += 1

    if missing_image_refs:
        errors.append(
            f"{missing_image_refs} annotations "
            "reference missing images"
        )

    if wrong_categories:
        errors.append(
            f"{wrong_categories} annotations "
            "have incorrect category_id"
        )

    if invalid_boxes:
        errors.append(
            f"{invalid_boxes} invalid bounding boxes"
        )

    if outside_boxes:
        errors.append(
            f"{outside_boxes} bounding boxes "
            "outside image boundaries"
        )

    if duplicate_boxes:
        errors.append(
            f"{duplicate_boxes} duplicate bounding boxes"
        )

    # --------------------------------------------------
    # Provenance
    # --------------------------------------------------

    datasets = Counter()
    sequences = defaultdict(
        Counter
    )

    missing_provenance = 0

    for image in images:
        dataset = image.get(
            "source_dataset"
        )

        sequence = image.get(
            "source_sequence"
        )

        if dataset is None:
            missing_provenance += 1
            continue

        datasets[
            dataset
        ] += 1

        if sequence is not None:
            sequences[
                dataset
            ][sequence] += 1

    if missing_provenance:
        errors.append(
            f"{missing_provenance} images "
            "without source_dataset"
        )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print(
        "Images      :",
        len(images),
    )

    print(
        "Annotations :",
        len(annotations),
    )

    print(
        "Sources     :",
        dict(datasets),
    )

    print(
        "Missing files        :",
        len(missing_files),
    )

    print(
        "Broken symlinks      :",
        len(broken_symlinks),
    )

    print(
        "Invalid boxes        :",
        invalid_boxes,
    )

    print(
        "Outside boxes        :",
        outside_boxes,
    )

    print(
        "Duplicate boxes      :",
        duplicate_boxes,
    )

    print(
        "Wrong category IDs   :",
        wrong_categories,
    )

    print(
        "Missing image refs   :",
        missing_image_refs,
    )

    print()
    print("Sequences:")

    for dataset, sequence_counts in (
        sequences.items()
    ):
        print(
            f"  {dataset}:"
        )

        for sequence, count in sorted(
            sequence_counts.items()
        ):
            print(
                f"    {sequence:<20} "
                f"{count} images"
            )

    print()

    if errors:
        print("RESULT: FAIL")

        for error in errors:
            print(
                "  ERROR:",
                error,
            )
    else:
        print("RESULT: PASS")

    return {
        "errors": errors,
        "datasets": datasets,
        "sequences": sequences,
        "images": len(images),
        "annotations": len(annotations),
    }


def main():
    """Run the final validation gate over MOOSE v1 training and validation data."""
    results = {}

    for split_name, paths in SPLITS.items():
        results[
            split_name
        ] = verify_split(
            split_name,
            paths,
        )

    print()
    print("=" * 72)
    print("TRAIN / VAL LEAKAGE CHECK")
    print("=" * 72)

    leakage = []

    train_sequences = (
        results["train"][
            "sequences"
        ]
    )

    val_sequences = (
        results["val"][
            "sequences"
        ]
    )

    all_datasets = (
        set(train_sequences)
        | set(val_sequences)
    )

    for dataset in sorted(
        all_datasets
    ):
        train = set(
            train_sequences.get(
                dataset,
                {},
            )
        )

        val = set(
            val_sequences.get(
                dataset,
                {},
            )
        )

        overlap = (
            train & val
        )

        print(
            f"{dataset:<15}: "
            f"{len(overlap)} shared sequences"
        )

        for sequence in sorted(
            overlap
        ):
            print(
                "  SHARED:",
                sequence,
            )

            leakage.append(
                (
                    dataset,
                    sequence,
                )
            )

    print()
    print("=" * 72)

    any_errors = any(
        result["errors"]
        for result in results.values()
    )

    if any_errors or leakage:
        print(
            "FINAL RESULT: MOOSE v1 FAIL"
        )

    else:
        print(
            "FINAL RESULT: MOOSE v1 PASS"
        )

    print("=" * 72)


if __name__ == "__main__":
    main()