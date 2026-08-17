#!/usr/bin/env python3

"""
Apply manually reviewed NTUT annotation exclusions to an already converted COCO dataset.

The exclusion list comes from the clipping-severity review. Records are matched
conservatively against the processed COCO boxes, backups are created before mutation,
and only explicitly selected visual-review indices are removed. This script is
intentionally separate from automatic conversion so manual decisions remain traceable.
"""


from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ANNOTATION_FILES = {
    "train": "instances_train2017.json",
    "val": "instances_val2017.json",
    "test": "instances_test2017.json",
}


def close_bbox(a, b, tolerance=1e-4):
    """Return whether two COCO boxes are equal within a small numeric tolerance."""
    return all(
        abs(float(x) - float(y)) <= tolerance
        for x, y in zip(a, b)
    )


def original_to_coco_bbox(record):
    """Clip a reviewed original XYXY box to the image and convert it to COCO XYWH."""
    xmin, ymin, xmax, ymax = record["original_bbox"]
    width, height = record["image_size"]

    xmin = max(0.0, min(float(width), xmin))
    ymin = max(0.0, min(float(height), ymin))
    xmax = max(0.0, min(float(width), xmax))
    ymax = max(0.0, min(float(height), ymax))

    return [
        xmin,
        ymin,
        xmax - xmin,
        ymax - ymin,
    ]


def main():
    """Back up COCO annotations and remove only the manually selected NTUT records."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "coco_root",
        type=Path,
    )

    parser.add_argument(
        "severity_report",
        type=Path,
    )

    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        required=True,
        help="1-based visual indices to remove",
    )

    args = parser.parse_args()

    coco_root = args.coco_root.expanduser().resolve()
    severity_path = args.severity_report.expanduser().resolve()

    with severity_path.open("r", encoding="utf-8") as f:
        severity_records = json.load(f)

    datasets = {}

    for split, filename in ANNOTATION_FILES.items():
        path = coco_root / "annotations" / filename

        with path.open("r", encoding="utf-8") as f:
            datasets[split] = {
                "path": path,
                "data": json.load(f),
            }

    backup_dir = coco_root / "manual_exclusion_backup"
    backup_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    removed = []

    for visual_index in args.indices:
        index = visual_index - 1

        if index < 0 or index >= len(severity_records):
            raise ValueError(
                f"Invalid visual index: {visual_index}"
            )

        record = severity_records[index]

        sequence = record["sequence"]
        image_name = record["image"]
        expected_labels = sorted(record["labels"])
        expected_bbox = original_to_coco_bbox(record)

        found = []

        for split, dataset in datasets.items():
            data = dataset["data"]

            matching_images = [
                image
                for image in data["images"]
                if (
                    image.get("source_sequence") == sequence
                    and image.get("source_file_name") == image_name
                )
            ]

            for image in matching_images:
                image_id = image["id"]

                for annotation in data["annotations"]:
                    if annotation["image_id"] != image_id:
                        continue

                    if sorted(
                        annotation.get(
                            "source_labels",
                            []
                        )
                    ) != expected_labels:
                        continue

                    if not close_bbox(
                        annotation["bbox"],
                        expected_bbox,
                    ):
                        continue

                    found.append(
                        (
                            split,
                            annotation,
                            image,
                        )
                    )

        if len(found) != 1:
            raise RuntimeError(
                f"Visual #{visual_index}: "
                f"expected exactly 1 matching annotation, "
                f"found {len(found)}"
            )

        split, annotation, image = found[0]

        datasets[split]["data"]["annotations"] = [
            item
            for item in datasets[split]["data"]["annotations"]
            if item["id"] != annotation["id"]
        ]

        removed.append(
            {
                "visual_index": visual_index,
                "split": split,
                "sequence": sequence,
                "image": image_name,
                "annotation_id": annotation["id"],
                "bbox": annotation["bbox"],
                "source_labels": annotation.get(
                    "source_labels",
                    [],
                ),
            }
        )

    # Backup original JSON files
    for split, dataset in datasets.items():
        original_path = dataset["path"]

        backup_path = (
            backup_dir
            / original_path.name
        )

        if not backup_path.exists():
            shutil.copy2(
                original_path,
                backup_path,
            )

    # Write corrected COCO files
    for split, dataset in datasets.items():
        with dataset["path"].open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                dataset["data"],
                f,
                indent=2,
                ensure_ascii=False,
            )

    report_path = (
        coco_root
        / "manual_exclusions.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            removed,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)
    print("NTUT MANUAL EXCLUSIONS")
    print("=" * 72)

    for item in removed:
        print(
            f"#{item['visual_index']:03d} "
            f"{item['split'].upper()} | "
            f"{item['sequence']} | "
            f"{item['image']}"
        )

    print()
    print(f"Removed annotations: {len(removed)}")

    print()
    print("Current annotation totals:")

    total = 0

    for split in ("train", "val", "test"):
        count = len(
            datasets[split]["data"]["annotations"]
        )

        total += count

        print(
            f"  {split:<5}: {count}"
        )

    print()
    print(f"  TOTAL: {total}")

    print()
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()