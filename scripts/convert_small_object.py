#!/usr/bin/env python3

"""
Convert Small Object Aerial Person from YOLO annotations to the MOOSE COCO format.

The authoritative YOLO labels are used because the dataset-provided COCO file names were
found unusable. Images are assigned by inferred source sequence according to the
leakage-safe split configuration, boxes are converted to pixel-space COCO coordinates
and provenance metadata is retained.
"""


from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


SOURCE_SPLITS = ["Train", "Valid", "Test"]


def infer_sequence(filename: str) -> str:
    """Infer the source sequence encoded in a Small Object filename."""
    stem = Path(filename).stem

    stem = re.sub(r"^\d+_", "", stem)
    stem = re.sub(r"_crop$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_\d+$", "", stem)

    return stem


def load_split_config(path: Path) -> dict[str, str]:
    """Load and validate the sequence-aware Small Object split YAML."""
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    mapping = {}

    for split, data in config["splits"].items():
        for sequence in data["sequences"]:

            if sequence in mapping:
                raise RuntimeError(
                    f"Sequence appears twice: {sequence}"
                )

            mapping[sequence] = split

    return mapping


def empty_coco() -> dict:
    """Create the canonical empty one-class COCO annotation structure."""
    return {
        "info": {
            "description":
                "Small Object Aerial Person Detection "
                "converted for MOOSE UAV",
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


def prepare_output(
    output: Path,
    overwrite: bool,
) -> None:

    """Create a clean processed-output directory tree."""
    if output.exists() and any(output.iterdir()):

        if not overwrite:
            raise RuntimeError(
                f"{output} already contains files. "
                "Use --overwrite to replace it."
            )

        shutil.rmtree(output)

    (output / "annotations").mkdir(
        parents=True,
        exist_ok=True,
    )

    for directory in [
        "train2017",
        "val2017",
        "test2017",
    ]:
        (output / directory).mkdir(
            parents=True,
            exist_ok=True,
        )


def create_image(
    source: Path,
    destination: Path,
    mode: str,
) -> None:

    """Materialize a source image in the selected processed split."""
    if mode == "symlink":
        destination.symlink_to(
            source.resolve()
        )

    elif mode == "copy":
        shutil.copy2(
            source,
            destination,
        )

    else:
        raise ValueError(mode)


def convert_yolo_box(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    image_width: int,
    image_height: int,
) -> tuple[list[float], bool] | None:

    """Convert one normalized YOLO box to clipped pixel-space COCO XYWH."""
    xmin = (
        cx - bw / 2.0
    ) * image_width

    ymin = (
        cy - bh / 2.0
    ) * image_height

    xmax = (
        cx + bw / 2.0
    ) * image_width

    ymax = (
        cy + bh / 2.0
    ) * image_height

    original = (
        xmin,
        ymin,
        xmax,
        ymax,
    )

    xmin = max(
        0.0,
        min(float(image_width), xmin),
    )

    ymin = max(
        0.0,
        min(float(image_height), ymin),
    )

    xmax = max(
        0.0,
        min(float(image_width), xmax),
    )

    ymax = max(
        0.0,
        min(float(image_height), ymax),
    )

    clipped = (
        xmin != original[0]
        or ymin != original[1]
        or xmax != original[2]
        or ymax != original[3]
    )

    width = xmax - xmin
    height = ymax - ymin

    if width <= 0 or height <= 0:
        return None

    return [
        xmin,
        ymin,
        width,
        height,
    ], clipped


def main() -> None:

    """Convert authoritative YOLO labels into the configured leakage-safe COCO splits."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "root",
        type=Path,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/small_object_split.yaml"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "datasets/processed/"
            "small_object_aerial_person_coco"
        ),
    )

    parser.add_argument(
        "--image-mode",
        choices=["symlink", "copy"],
        default="symlink",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    config = args.config.expanduser().resolve()

    sequence_mapping = load_split_config(
        config
    )

    prepare_output(
        output,
        args.overwrite,
    )

    coco = {
        "train": empty_coco(),
        "val": empty_coco(),
        "test": empty_coco(),
    }

    output_directories = {
        "train": "train2017",
        "val": "val2017",
        "test": "test2017",
    }

    next_image_id = {
        "train": 1,
        "val": 1,
        "test": 1,
    }

    next_annotation_id = {
        "train": 1,
        "val": 1,
        "test": 1,
    }

    counts = Counter()

    discovered_sequences = set()

    for source_split in SOURCE_SPLITS:

        image_directory = (
            root
            / "Images"
            / source_split
        )

        label_directory = (
            root
            / "Annotations"
            / "Yolo"
            / source_split
        )

        for image_path in sorted(
            image_directory.glob("*.jpg")
        ):

            sequence = infer_sequence(
                image_path.name
            )

            discovered_sequences.add(
                sequence
            )

            if sequence not in sequence_mapping:
                raise RuntimeError(
                    f"Sequence missing from config: "
                    f"{sequence}"
                )

            target_split = (
                sequence_mapping[
                    sequence
                ]
            )

            label_path = (
                label_directory
                / f"{image_path.stem}.txt"
            )

            if not label_path.exists():
                raise FileNotFoundError(
                    label_path
                )

            with Image.open(
                image_path
            ) as image:

                width, height = image.size

            image_id = (
                next_image_id[
                    target_split
                ]
            )

            next_image_id[
                target_split
            ] += 1

            output_name = (
                f"{sequence}__"
                f"{image_path.name}"
            )

            destination = (
                output
                / output_directories[
                    target_split
                ]
                / output_name
            )

            create_image(
                image_path,
                destination,
                args.image_mode,
            )

            coco[
                target_split
            ]["images"].append(
                {
                    "id": image_id,
                    "file_name": output_name,
                    "width": width,
                    "height": height,
                    "source_dataset":
                        "small_object_aerial_person",
                    "source_sequence":
                        sequence,
                    "source_file_name":
                        image_path.name,
                    "original_split":
                        source_split,
                }
            )

            counts[
                f"{target_split}_images"
            ] += 1

            lines = [
                line.strip()
                for line in label_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]

            for line_number, line in enumerate(
                lines,
                start=1,
            ):

                parts = line.split()

                if len(parts) != 5:
                    raise RuntimeError(
                        f"Malformed YOLO row: "
                        f"{label_path}:"
                        f"{line_number}"
                    )

                class_id = int(parts[0])

                if class_id != 0:
                    raise RuntimeError(
                        f"Unexpected class "
                        f"{class_id} in "
                        f"{label_path}"
                    )

                cx = float(parts[1])
                cy = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])

                result = convert_yolo_box(
                    cx,
                    cy,
                    bw,
                    bh,
                    width,
                    height,
                )

                if result is None:

                    counts[
                        "invalid_boxes"
                    ] += 1

                    continue

                bbox, clipped = result

                if clipped:
                    counts[
                        "clipped_boxes"
                    ] += 1

                x, y, box_width, box_height = (
                    bbox
                )

                annotation_id = (
                    next_annotation_id[
                        target_split
                    ]
                )

                next_annotation_id[
                    target_split
                ] += 1

                coco[
                    target_split
                ]["annotations"].append(
                    {
                        "id":
                            annotation_id,

                        "image_id":
                            image_id,

                        "category_id":
                            1,

                        "bbox":
                            bbox,

                        "area":
                            box_width
                            * box_height,

                        "iscrowd":
                            0,

                        "source_class_id":
                            0,
                    }
                )

                counts[
                    f"{target_split}_boxes"
                ] += 1

    configured_sequences = set(
        sequence_mapping.keys()
    )

    if (
        discovered_sequences
        != configured_sequences
    ):

        raise RuntimeError(
            "Configured/discovered sequence "
            "mismatch.\n"
            f"Discovered: "
            f"{sorted(discovered_sequences)}\n"
            f"Configured: "
            f"{sorted(configured_sequences)}"
        )

    annotation_files = {
        "train":
            "instances_train2017.json",

        "val":
            "instances_val2017.json",

        "test":
            "instances_test2017.json",
    }

    for split, filename in (
        annotation_files.items()
    ):

        path = (
            output
            / "annotations"
            / filename
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                coco[split],
                f,
                indent=2,
                ensure_ascii=False,
            )

    report = {
        "dataset":
            "small_object_aerial_person",

        "source_annotations":
            "YOLO",

        "dataset_coco_json_used":
            False,

        "split_policy":
            "source_sequence_grouped",

        "counts":
            dict(counts),

        "sequences": {
            split: sorted(
                sequence
                for sequence, target
                in sequence_mapping.items()
                if target == split
            )
            for split in [
                "train",
                "val",
                "test",
            ]
        },
    }

    report_path = (
        output
        / "conversion_report.json"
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
        "SMALL OBJECT AERIAL PERSON -> COCO"
    )
    print("=" * 72)

    for split in [
        "train",
        "val",
        "test",
    ]:

        print(
            f"{split.upper():<6} "
            f"images = "
            f"{counts[f'{split}_images']:<5} "
            f"boxes = "
            f"{counts[f'{split}_boxes']}"
        )

    print()
    print(
        "Clipped boxes: "
        f"{counts['clipped_boxes']}"
    )

    print(
        "Invalid boxes: "
        f"{counts['invalid_boxes']}"
    )

    print()
    print(
        f"Output: {output}"
    )


if __name__ == "__main__":
    main()