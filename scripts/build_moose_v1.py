#!/usr/bin/env python3

"""
Build the unified MOOSE v1 COCO training/validation dataset from validated source
datasets.

NTUT and Small Object Aerial Person are merged into one single-class person-detection
dataset. Image and annotation identifiers are regenerated to avoid collisions, source
provenance is retained as metadata, and frozen test partitions are deliberately not
merged into the training dataset.
"""


from __future__ import annotations

import json
import shutil
from pathlib import Path


OUTPUT = Path(
    "datasets/processed/moose_v1_coco"
)


SOURCES = {
    "ntut": {
        "root": Path(
            "datasets/processed/ntut_coco"
        ),
        "train": {
            "images": "train2017",
            "annotations":
                "annotations/instances_train2017.json",
        },
        "val": {
            "images": "val2017",
            "annotations":
                "annotations/instances_val2017.json",
        },
    },

    "small_object": {
        "root": Path(
            "datasets/processed/"
            "small_object_aerial_person_coco"
        ),
        "train": {
            "images": "train2017",
            "annotations":
                "annotations/instances_train2017.json",
        },
        "val": {
            "images": "val2017",
            "annotations":
                "annotations/instances_val2017.json",
        },
    },
}


def empty_coco():
    """Create the canonical empty single-class COCO structure used by MOOSE."""
    return {
        "info": {
            "description":
                "MOOSE UAV Human Detection v1",
            "version": "1.0",
        },

        "images": [],

        "annotations": [],

        "categories": [
            {
                "id": 1,
                "name": "person",
                "supercategory": "person",
            }
        ],
    }


def prepare_output():
    """Create a clean output directory tree for the unified dataset."""
    if OUTPUT.exists():
        shutil.rmtree(
            OUTPUT
        )

    (OUTPUT / "annotations").mkdir(
        parents=True,
        exist_ok=True,
    )

    (OUTPUT / "train2017").mkdir(
        parents=True,
        exist_ok=True,
    )

    (OUTPUT / "val2017").mkdir(
        parents=True,
        exist_ok=True,
    )


def process_split(split: str):
    """Merge one logical split from all validated source datasets into MOOSE v1."""
    result = empty_coco()

    next_image_id = 1
    next_annotation_id = 1

    statistics = {}

    for dataset_name, source in (
        SOURCES.items()
    ):
        root = source["root"]

        annotation_path = (
            root
            / source[split][
                "annotations"
            ]
        )

        image_directory = (
            root
            / source[split][
                "images"
            ]
        )

        with annotation_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        annotations_by_image = {}

        for annotation in data[
            "annotations"
        ]:
            annotations_by_image.setdefault(
                annotation["image_id"],
                [],
            ).append(
                annotation
            )

        source_image_count = 0
        source_annotation_count = 0

        for image in data["images"]:
            old_image_id = image["id"]

            source_path = (
                image_directory
                / image["file_name"]
            )

            if not source_path.exists():
                raise FileNotFoundError(
                    source_path
                )

            new_filename = (
                f"{dataset_name}__"
                f"{image['file_name']}"
            )

            destination = (
                OUTPUT
                / f"{split}2017"
                / new_filename
            )

            destination.symlink_to(
                source_path.resolve()
            )

            new_image = dict(
                image
            )

            new_image["id"] = (
                next_image_id
            )

            new_image["file_name"] = (
                new_filename
            )

            new_image["source_dataset"] = (
                dataset_name
            )

            # Preserve original filename too.
            new_image[
                "source_file_name"
            ] = image.get(
                "source_file_name",
                image["file_name"],
            )

            result["images"].append(
                new_image
            )

            for annotation in (
                annotations_by_image.get(
                    old_image_id,
                    [],
                )
            ):
                new_annotation = dict(
                    annotation
                )

                new_annotation["id"] = (
                    next_annotation_id
                )

                new_annotation["image_id"] = (
                    next_image_id
                )

                new_annotation[
                    "category_id"
                ] = 1

                result[
                    "annotations"
                ].append(
                    new_annotation
                )

                next_annotation_id += 1
                source_annotation_count += 1

            next_image_id += 1
            source_image_count += 1

        statistics[
            dataset_name
        ] = {
            "images":
                source_image_count,

            "annotations":
                source_annotation_count,
        }

    return result, statistics


def main():
    """Build train and validation outputs and report final MOOSE v1 counts."""
    prepare_output()

    report = {
        "dataset":
            "MOOSE UAV Human Detection v1",

        "class":
            "person",

        "training_sources": [
            "ntut",
            "small_object",
        ],

        "test_policy": {
            "combined_test":
                False,

            "ntut_test":
                "datasets/processed/"
                "ntut_coco",

            "small_object_test":
                "datasets/processed/"
                "small_object_aerial_person_coco",

            "note":
                "Test datasets remain frozen "
                "and independent.",
        },

        "splits": {},
    }

    for split in [
        "train",
        "val",
    ]:
        data, statistics = (
            process_split(
                split
            )
        )

        output_json = (
            OUTPUT
            / "annotations"
            / f"instances_{split}2017.json"
        )

        with output_json.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
            )

        report["splits"][
            split
        ] = {
            "images":
                len(data["images"]),

            "annotations":
                len(
                    data[
                        "annotations"
                    ]
                ),

            "sources":
                statistics,
        }

    report_path = (
        OUTPUT
        / "build_report.json"
    )

    with report_path.open(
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
    print("=" * 72)
    print(
        "MOOSE UAV HUMAN DETECTION v1"
    )
    print("=" * 72)

    for split in [
        "train",
        "val",
    ]:
        stats = report[
            "splits"
        ][split]

        print()
        print(
            split.upper()
        )

        print(
            "Images      :",
            stats["images"],
        )

        print(
            "Annotations :",
            stats[
                "annotations"
            ],
        )

        for dataset_name, source_stats in (
            stats["sources"].items()
        ):
            print(
                f"  {dataset_name:<14} "
                f"{source_stats['images']} images / "
                f"{source_stats['annotations']} boxes"
            )

    print()
    print(
        "Tests: kept independent and frozen"
    )

    print()
    print(
        "Output:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()