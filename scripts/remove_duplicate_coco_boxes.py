#!/usr/bin/env python3

"""
Remove exact duplicate COCO bounding-box annotations from prepared splits.

Duplicates are identified by image ID, category ID and rounded box coordinates. A backup
of each annotation file is created before modification so cleaning remains reversible
and auditable.
"""


from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


FILES = [
    "instances_train2017.json",
    "instances_val2017.json",
    "instances_test2017.json",
]


def bbox_key(annotation: dict) -> tuple:
    """Build a stable identity key from image, category and rounded COCO geometry."""
    return (
        annotation["image_id"],
        annotation["category_id"],
        *[
            round(float(value), 5)
            for value in annotation["bbox"]
        ],
    )


def main() -> None:
    """Back up each COCO split and remove exact duplicate annotation records."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "root",
        type=Path,
        help="Processed COCO dataset root",
    )

    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    annotations_dir = root / "annotations"

    backup_dir = root / "duplicate_backup"
    backup_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_removed = 0

    for filename in FILES:
        path = annotations_dir / filename

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        backup = backup_dir / filename

        if not backup.exists():
            shutil.copy2(
                path,
                backup,
            )

        seen = set()
        kept = []
        removed = []

        for annotation in data["annotations"]:
            key = bbox_key(annotation)

            if key in seen:
                removed.append(annotation)
                continue

            seen.add(key)
            kept.append(annotation)

        data["annotations"] = kept

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
            )

        total_removed += len(removed)

        print(
            f"{filename}: "
            f"removed {len(removed)} duplicates"
        )

    print()
    print(f"TOTAL REMOVED: {total_removed}")


if __name__ == "__main__":
    main()