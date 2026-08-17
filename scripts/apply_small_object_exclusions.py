#!/usr/bin/env python3

"""
Apply the manually validated Small Object Aerial Person clipping exclusions.

The script reconstructs clipped COCO boxes from the original YOLO annotations,
identifies the small set of visual-review records marked invalid, backs up the processed
annotations and removes only matching targets. The goal is to keep human review explicit
and reproducible instead of hiding it inside the converter.
"""


from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from PIL import Image
import yaml


ROOT = Path("datasets/raw/small_object_aerial_person")
CONFIG = Path("configs/small_object_split.yaml")

PROCESSED = Path(
    "datasets/processed/small_object_aerial_person_coco"
)

SOURCE_SPLITS = ["Train", "Valid", "Test"]

# Numéros vus dans results/inspection/small_object_clipping
# Visual-review indices that were manually confirmed invalid.
# Keep these explicit so the human decision remains auditable.
EXCLUDE_INDICES = {1, 2}


def infer_sequence(filename: str) -> str:
    """Infer the underlying source sequence from a Small Object image filename."""
    stem = Path(filename).stem

    stem = re.sub(r"^\d+_", "", stem)
    stem = re.sub(
        r"_crop$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    stem = re.sub(r"_\d+$", "", stem)

    return stem


def yolo_to_clipped_coco_bbox(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    width: int,
    height: int,
):
    """Reconstruct a YOLO box, clip it to the image and describe only clipping cases."""
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height

    original_area = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    clipped_x1 = max(
        0.0,
        min(float(width), x1),
    )

    clipped_y1 = max(
        0.0,
        min(float(height), y1),
    )

    clipped_x2 = max(
        0.0,
        min(float(width), x2),
    )

    clipped_y2 = max(
        0.0,
        min(float(height), y2),
    )

    clipped = (
        clipped_x1 != x1
        or clipped_y1 != y1
        or clipped_x2 != x2
        or clipped_y2 != y2
    )

    if not clipped:
        return None

    clipped_width = (
        clipped_x2 - clipped_x1
    )

    clipped_height = (
        clipped_y2 - clipped_y1
    )

    clipped_area = (
        max(0.0, clipped_width)
        * max(0.0, clipped_height)
    )

    retained = (
        clipped_area / original_area
        if original_area > 0
        else 0.0
    )

    return {
        "bbox": [
            clipped_x1,
            clipped_y1,
            clipped_width,
            clipped_height,
        ],
        "retained": retained,
    }


def bbox_equal(a, b, tolerance=1e-4):
    """Compare two COCO boxes using a small floating-point tolerance."""
    return all(
        abs(float(x) - float(y))
        <= tolerance
        for x, y in zip(a, b)
    )


def main():
    """Apply the pre-reviewed Small Object clipping exclusions to processed COCO files."""
    with CONFIG.open(
        "r",
        encoding="utf-8",
    ) as f:
        config = yaml.safe_load(f)

    sequence_to_split = {}

    for split, data in config[
        "splits"
    ].items():

        for sequence in data[
            "sequences"
        ]:
            sequence_to_split[
                sequence
            ] = split

    clipped = []

    for source_split in SOURCE_SPLITS:

        image_dir = (
            ROOT
            / "Images"
            / source_split
        )

        label_dir = (
            ROOT
            / "Annotations"
            / "Yolo"
            / source_split
        )

        for image_path in sorted(
            image_dir.glob("*.jpg")
        ):

            sequence = infer_sequence(
                image_path.name
            )

            label_path = (
                label_dir
                / f"{image_path.stem}.txt"
            )

            with Image.open(
                image_path
            ) as image:
                width, height = image.size

            for line_number, line in enumerate(
                label_path.read_text(
                    encoding="utf-8"
                ).splitlines(),
                start=1,
            ):

                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 5:
                    continue

                class_id = int(parts[0])

                if class_id != 0:
                    continue

                cx = float(parts[1])
                cy = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])

                result = (
                    yolo_to_clipped_coco_bbox(
                        cx,
                        cy,
                        bw,
                        bh,
                        width,
                        height,
                    )
                )

                if result is None:
                    continue

                clipped.append(
                    {
                        "source_split":
                            source_split,

                        "target_split":
                            sequence_to_split[
                                sequence
                            ],

                        "sequence":
                            sequence,

                        "image_name":
                            image_path.name,

                        "line_number":
                            line_number,

                        "bbox":
                            result["bbox"],

                        "retained":
                            result["retained"],
                    }
                )

    # Same ordering as the previous audit script.
    clipped.sort(
        key=lambda item:
            item["retained"]
    )

    targets = []

    for index, item in enumerate(
        clipped,
        start=1,
    ):

        if index in EXCLUDE_INDICES:
            target = dict(item)
            target[
                "audit_index"
            ] = index

            targets.append(target)

    if len(targets) != len(
        EXCLUDE_INDICES
    ):
        raise RuntimeError(
            "Could not reconstruct all "
            "requested audit indices."
        )

    print()
    print("=" * 72)
    print("MANUAL EXCLUSIONS")
    print("=" * 72)

    for target in targets:
        print(
            f"#{target['audit_index']:02d} "
            f"{target['target_split']:<5} "
            f"{target['sequence']:<15} "
            f"{target['image_name']} "
            f"line={target['line_number']} "
            f"retained="
            f"{target['retained'] * 100:.1f}%"
        )

    annotation_files = {
        "train":
            "instances_train2017.json",
        "val":
            "instances_val2017.json",
        "test":
            "instances_test2017.json",
    }

    backup_dir = (
        PROCESSED
        / "manual_exclusion_backup"
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    removed_report = []

    for split, filename in (
        annotation_files.items()
    ):

        path = (
            PROCESSED
            / "annotations"
            / filename
        )

        backup = (
            backup_dir
            / filename
        )

        if not backup.exists():
            shutil.copy2(
                path,
                backup,
            )

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        images_by_id = {
            image["id"]: image
            for image in data["images"]
        }

        split_targets = [
            target
            for target in targets
            if target[
                "target_split"
            ] == split
        ]

        annotation_ids_to_remove = set()

        for target in split_targets:

            matching_images = [
                image
                for image
                in data["images"]
                if (
                    image.get(
                        "source_file_name"
                    )
                    == target[
                        "image_name"
                    ]
                    and image.get(
                        "source_sequence"
                    )
                    == target[
                        "sequence"
                    ]
                )
            ]

            if len(
                matching_images
            ) != 1:
                raise RuntimeError(
                    "Could not uniquely "
                    "identify image for "
                    f"#{target['audit_index']:02d}"
                )

            image_id = (
                matching_images[0][
                    "id"
                ]
            )

            matching_annotations = [
                annotation
                for annotation
                in data[
                    "annotations"
                ]
                if (
                    annotation[
                        "image_id"
                    ] == image_id
                    and bbox_equal(
                        annotation[
                            "bbox"
                        ],
                        target["bbox"],
                    )
                )
            ]

            if len(
                matching_annotations
            ) != 1:
                raise RuntimeError(
                    "Could not uniquely "
                    "identify annotation "
                    f"#{target['audit_index']:02d}. "
                    "Matches: "
                    f"{len(matching_annotations)}"
                )

            annotation = (
                matching_annotations[0]
            )

            annotation_ids_to_remove.add(
                annotation["id"]
            )

            removed_report.append(
                {
                    **target,
                    "annotation_id":
                        annotation["id"],
                    "image_id":
                        image_id,
                }
            )

        data["annotations"] = [
            annotation
            for annotation
            in data["annotations"]
            if annotation["id"]
            not in annotation_ids_to_remove
        ]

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

        print(
            f"{split.upper():<5}: "
            f"removed "
            f"{len(annotation_ids_to_remove)}"
        )

    report_path = (
        PROCESSED
        / "manual_exclusions.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            removed_report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        "TOTAL REMOVED:",
        len(removed_report),
    )

    print(
        "Report:",
        report_path,
    )


if __name__ == "__main__":
    main()