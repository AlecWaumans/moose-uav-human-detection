#!/usr/bin/env python3

"""
Build the compact MOOSE v1 dataset package used in the Kaggle training environment.

Only the prepared train/validation data and required COCO annotations are copied. Frozen
test data remains outside the training package so the final evaluation boundary is
preserved.
"""


from __future__ import annotations

import json
import shutil
from pathlib import Path


OUTPUT = Path(
    "datasets/kaggle/moose_v1"
)


MOOSE = Path(
    "datasets/processed/moose_v1_coco"
)

NTUT = Path(
    "datasets/processed/ntut_coco"
)

SMALL_OBJECT = Path(
    "datasets/processed/"
    "small_object_aerial_person_coco"
)


def reset_output():
    """Recreate the Kaggle package directory from a clean state."""
    if OUTPUT.exists():
        print(
            f"Removing existing package: {OUTPUT}"
        )

        shutil.rmtree(
            OUTPUT
        )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )


def copy_images(
    source_directory: Path,
    destination_directory: Path,
) -> int:

    """Copy all prepared images from one split into the package."""
    destination_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    images = sorted(
        path
        for path in source_directory.iterdir()
        if path.suffix.lower()
        in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    )

    total = len(images)

    for index, source in enumerate(
        images,
        start=1,
    ):

        destination = (
            destination_directory
            / source.name
        )

        # copy2 follows symlinks by default,
        # therefore Kaggle receives real files.
        shutil.copy2(
            source,
            destination,
            follow_symlinks=True,
        )

        if (
            index % 250 == 0
            or index == total
        ):
            print(
                f"  {index}/{total}"
            )

    return total


def copy_json(
    source: Path,
    destination: Path,
):
    """Copy one COCO annotation JSON into the package."""
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source,
        destination,
    )


def count_annotations(
    path: Path,
):
    """Return image and annotation counts from a COCO JSON file."""
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    return (
        len(data["images"]),
        len(data["annotations"]),
    )


def main():
    """Assemble and summarize the leakage-safe Kaggle training package."""
    print()
    print("=" * 72)
    print("BUILD KAGGLE PACKAGE - MOOSE v1")
    print("=" * 72)

    reset_output()

    # ==================================================
    # TRAIN
    # ==================================================

    print()
    print("TRAIN")

    train_images = copy_images(
        MOOSE / "train2017",
        OUTPUT / "train2017",
    )

    copy_json(
        MOOSE
        / "annotations"
        / "instances_train2017.json",

        OUTPUT
        / "annotations"
        / "instances_train2017.json",
    )

    # ==================================================
    # VALIDATION
    # ==================================================

    print()
    print("VAL")

    val_images = copy_images(
        MOOSE / "val2017",
        OUTPUT / "val2017",
    )

    copy_json(
        MOOSE
        / "annotations"
        / "instances_val2017.json",

        OUTPUT
        / "annotations"
        / "instances_val2017.json",
    )

    # ==================================================
    # NTUT TEST
    # ==================================================

    print()
    print("NTUT TEST")

    ntut_test_images = copy_images(
        NTUT / "test2017",

        OUTPUT
        / "tests"
        / "ntut"
        / "images",
    )

    copy_json(
        NTUT
        / "annotations"
        / "instances_test2017.json",

        OUTPUT
        / "tests"
        / "ntut"
        / "instances_test2017.json",
    )

    # ==================================================
    # SMALL OBJECT TEST
    # ==================================================

    print()
    print("SMALL OBJECT TEST")

    small_test_images = copy_images(
        SMALL_OBJECT / "test2017",

        OUTPUT
        / "tests"
        / "small_object"
        / "images",
    )

    copy_json(
        SMALL_OBJECT
        / "annotations"
        / "instances_test2017.json",

        OUTPUT
        / "tests"
        / "small_object"
        / "instances_test2017.json",
    )

    # ==================================================
    # VERIFY JSON COUNTS
    # ==================================================

    train_json = (
        OUTPUT
        / "annotations"
        / "instances_train2017.json"
    )

    val_json = (
        OUTPUT
        / "annotations"
        / "instances_val2017.json"
    )

    ntut_json = (
        OUTPUT
        / "tests"
        / "ntut"
        / "instances_test2017.json"
    )

    small_json = (
        OUTPUT
        / "tests"
        / "small_object"
        / "instances_test2017.json"
    )

    train_json_images, train_boxes = (
        count_annotations(
            train_json
        )
    )

    val_json_images, val_boxes = (
        count_annotations(
            val_json
        )
    )

    ntut_json_images, ntut_boxes = (
        count_annotations(
            ntut_json
        )
    )

    small_json_images, small_boxes = (
        count_annotations(
            small_json
        )
    )

    # ==================================================
    # MANIFEST
    # ==================================================

    manifest = {
        "name":
            "MOOSE UAV Human Detection v1",

        "class": {
            "id": 1,
            "name": "person",
        },

        "training": {
            "images":
                train_images,

            "annotations":
                train_boxes,
        },

        "validation": {
            "images":
                val_images,

            "annotations":
                val_boxes,
        },

        "tests": {
            "ntut": {
                "images":
                    ntut_test_images,

                "annotations":
                    ntut_boxes,

                "frozen":
                    True,
            },

            "small_object": {
                "images":
                    small_test_images,

                "annotations":
                    small_boxes,

                "frozen":
                    True,
            },
        },

        "notes": [
            "Train and validation combine NTUT and Small Object datasets.",
            "Test datasets remain independent.",
            "All symbolic links were materialized into real image files.",
            "NTUT license status must be clarified before public redistribution.",
        ],
    }

    manifest_path = (
        OUTPUT
        / "package_manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ==================================================
    # FINAL CHECKS
    # ==================================================

    problems = []

    if train_images != train_json_images:
        problems.append(
            "TRAIN image count mismatch"
        )

    if val_images != val_json_images:
        problems.append(
            "VAL image count mismatch"
        )

    if (
        ntut_test_images
        != ntut_json_images
    ):
        problems.append(
            "NTUT TEST image count mismatch"
        )

    if (
        small_test_images
        != small_json_images
    ):
        problems.append(
            "SMALL TEST image count mismatch"
        )

    symlinks = list(
        OUTPUT.rglob("*")
    )

    symlinks = [
        path
        for path in symlinks
        if path.is_symlink()
    ]

    if symlinks:
        problems.append(
            f"{len(symlinks)} symlinks remain"
        )

    print()
    print("=" * 72)
    print("PACKAGE SUMMARY")
    print("=" * 72)

    print(
        f"TRAIN        "
        f"{train_images} images / "
        f"{train_boxes} boxes"
    )

    print(
        f"VAL          "
        f"{val_images} images / "
        f"{val_boxes} boxes"
    )

    print(
        f"NTUT TEST    "
        f"{ntut_test_images} images / "
        f"{ntut_boxes} boxes"
    )

    print(
        f"SMALL TEST   "
        f"{small_test_images} images / "
        f"{small_boxes} boxes"
    )

    print()
    print(
        "Remaining symlinks:",
        len(symlinks),
    )

    print()

    if problems:
        print("RESULT: FAIL")

        for problem in problems:
            print(
                "  ERROR:",
                problem,
            )

    else:
        print(
            "RESULT: KAGGLE PACKAGE PASS"
        )

    print()
    print(
        "Output:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()