#!/usr/bin/env python3

"""
Convert the raw NTUT UAV dataset into leakage-safe, single-class COCO detection data.

The converter resolves VoTT CSV image references, merges multiple source labels attached
to the same physical bounding box, maps resolved human targets to the canonical person
class, applies the sequence split from configuration and materializes
train/validation/frozen-test images. Source metadata is preserved where useful for
traceability.
"""


from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def bbox_key(
    row: dict,
) -> tuple[float, float, float, float]:

    """Create a conservative rounded key for grouping identical NTUT source boxes."""
    return (
        round(float(row["xmin"]), 6),
        round(float(row["ymin"]), 6),
        round(float(row["xmax"]), 6),
        round(float(row["ymax"]), 6),
    )


def load_config(
    path: Path,
) -> dict:

    """Load and validate the YAML configuration controlling the NTUT split."""
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    return config


def build_split_mapping(
    config: dict,
) -> dict[str, str]:

    """Map every configured Drone_xxx sequence to exactly one target split."""
    mapping = {}

    for split_name, split_data in (
        config["splits"].items()
    ):

        for sequence in (
            split_data["sequences"]
        ):

            if sequence in mapping:
                raise RuntimeError(
                    f"{sequence} occurs in more "
                    f"than one split."
                )

            mapping[sequence] = split_name

    return mapping


def discover_sequences(
    root: Path,
) -> list[dict]:

    """Discover source sequences, image files and VoTT CSV annotations."""
    sequences = []

    for export_dir in sorted(
        root.rglob("vott-csv-export")
    ):

        sequence_dir = export_dir.parent

        if not sequence_dir.name.startswith(
            "Drone_"
        ):
            continue

        csv_files = sorted(
            export_dir.glob("*-export.csv")
        )

        if len(csv_files) != 1:
            raise RuntimeError(
                f"Expected exactly one CSV in "
                f"{export_dir}; found "
                f"{len(csv_files)}"
            )

        images = sorted(
            path
            for path in export_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        )

        sequences.append(
            {
                "name":
                    sequence_dir.name,

                "csv":
                    csv_files[0],

                "images":
                    images,
            }
        )

    return sequences


def build_image_lookup(
    images: list[Path],
) -> dict[str, Path]:

    """Build tolerant filename/stem keys for source-image resolution."""
    lookup = {}

    for image in images:

        # Exact filename.
        lookup[image.name] = image

        # Filename without image extension.
        lookup[image.stem] = image

        # Explicit NTUT handling:
        # some CSV files omit ".jpg".
        if image.suffix.lower() == ".jpg":

            lookup[
                image.name[:-4]
            ] = image

    return lookup


def resolve_image(
    reference: str,
    lookup: dict[str, Path],
) -> tuple[Path | None, bool]:

    """Resolve a VoTT image reference to a concrete source image path."""
    reference = (
        Path(reference.strip()).name
    )

    if reference in lookup:

        image = lookup[reference]

        repaired = (
            reference != image.name
        )

        return image, repaired

    candidate = (
        reference + ".jpg"
    )

    if candidate in lookup:

        return (
            lookup[candidate],
            True,
        )

    return None, False


def load_sequence_annotations(
    sequence: dict,
) -> dict:

    """Load one sequence CSV and group source labels by physical bounding box."""
    image_lookup = build_image_lookup(
        sequence["images"]
    )

    grouped = defaultdict(
        lambda: defaultdict(set)
    )

    raw_rows = 0
    resolved_rows = 0
    unmatched_rows = 0
    repaired_references = 0

    unmatched_examples = []

    with sequence["csv"].open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            raw_rows += 1

            image_path, repaired = (
                resolve_image(
                    row["image"],
                    image_lookup,
                )
            )

            if image_path is None:

                unmatched_rows += 1

                if (
                    len(unmatched_examples)
                    < 10
                ):
                    unmatched_examples.append(
                        row["image"]
                    )

                continue

            resolved_rows += 1

            if repaired:
                repaired_references += 1

            bbox = bbox_key(row)

            label = (
                row["label"]
                .strip()
                .lower()
            )

            grouped[
                image_path.name
            ][bbox].add(label)

    return {
        "annotations":
            grouped,

        "raw_rows":
            raw_rows,

        "resolved_rows":
            resolved_rows,

        "unmatched_rows":
            unmatched_rows,

        "repaired_references":
            repaired_references,

        "unmatched_examples":
            unmatched_examples,
    }


def prepare_output(
    output: Path,
    overwrite: bool,
) -> None:

    """Create the processed COCO directory structure, optionally replacing it."""
    if output.exists():

        has_files = any(
            output.iterdir()
        )

        if has_files and not overwrite:

            raise RuntimeError(
                f"Output directory already "
                f"contains data:\n"
                f"{output}\n\n"
                "Use --overwrite to replace it."
            )

        if overwrite:

            shutil.rmtree(
                output
            )

    (
        output / "annotations"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    for directory in (
        "train2017",
        "val2017",
        "test2017",
    ):

        (
            output / directory
        ).mkdir(
            parents=True,
            exist_ok=True,
        )


def materialize_image(
    source: Path,
    destination: Path,
    mode: str,
) -> None:

    """Copy, hard-link or symlink a source image into the processed split."""
    if destination.exists() or (
        destination.is_symlink()
    ):
        raise RuntimeError(
            f"Destination already exists: "
            f"{destination}"
        )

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

        raise ValueError(
            f"Unknown image mode: {mode}"
        )


def clip_bbox(
    bbox: tuple[
        float,
        float,
        float,
        float,
    ],
    width: int,
    height: int,
) -> tuple[
    list[float],
    bool,
] | None:

    """Clip an XYXY source box to image bounds and return valid COCO geometry."""
    xmin, ymin, xmax, ymax = bbox

    clipped_xmin = max(
        0.0,
        min(
            float(width),
            xmin,
        ),
    )

    clipped_ymin = max(
        0.0,
        min(
            float(height),
            ymin,
        ),
    )

    clipped_xmax = max(
        0.0,
        min(
            float(width),
            xmax,
        ),
    )

    clipped_ymax = max(
        0.0,
        min(
            float(height),
            ymax,
        ),
    )

    bbox_was_clipped = (
        clipped_xmin != xmin
        or clipped_ymin != ymin
        or clipped_xmax != xmax
        or clipped_ymax != ymax
    )

    box_width = (
        clipped_xmax
        - clipped_xmin
    )

    box_height = (
        clipped_ymax
        - clipped_ymin
    )

    if (
        box_width <= 0
        or box_height <= 0
    ):
        return None

    return (
        [
            clipped_xmin,
            clipped_ymin,
            box_width,
            box_height,
        ],
        bbox_was_clipped,
    )


def empty_coco_dataset() -> dict:

    """Create an empty canonical single-class COCO dataset dictionary."""
    return {
        "info": {
            "description":
                "NTUT UAV Human Detection "
                "converted for MOOSE UAV",

            "version":
                "1.0",

            "target_class":
                "person",
        },

        "images": [],

        "annotations": [],

        "categories": [
            {
                "id": 1,
                "name": "person",
                "supercategory":
                    "person",
            }
        ],
    }


def main() -> None:

    """Convert all configured NTUT sequences into leakage-safe COCO splits."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert inspected NTUT annotations "
            "into mono-class COCO person data."
        )
    )

    parser.add_argument(
        "root",
        type=Path,
        help=(
            "Path to datasets/raw/ntut"
        ),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/ntut_split.yaml"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "datasets/processed/ntut_coco"
        ),
    )

    parser.add_argument(
        "--image-mode",
        choices=[
            "symlink",
            "copy",
        ],
        default="symlink",
        help=(
            "symlink avoids duplicating the "
            "27 GB dataset locally."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    root = (
        args.root
        .expanduser()
        .resolve()
    )

    config_path = (
        args.config
        .expanduser()
        .resolve()
    )

    output = (
        args.output
        .expanduser()
        .resolve()
    )

    if not root.exists():

        raise FileNotFoundError(
            root
        )

    config = load_config(
        config_path
    )

    split_mapping = (
        build_split_mapping(
            config
        )
    )

    sequences = (
        discover_sequences(
            root
        )
    )

    discovered_names = {
        sequence["name"]
        for sequence in sequences
    }

    configured_names = set(
        split_mapping.keys()
    )

    missing_from_config = (
        discovered_names
        - configured_names
    )

    missing_from_dataset = (
        configured_names
        - discovered_names
    )

    if missing_from_config:

        raise RuntimeError(
            "Sequences found in dataset but "
            "missing from config: "
            f"{sorted(missing_from_config)}"
        )

    if missing_from_dataset:

        raise RuntimeError(
            "Sequences configured but not "
            "found in dataset: "
            f"{sorted(missing_from_dataset)}"
        )

    prepare_output(
        output,
        overwrite=args.overwrite,
    )

    split_dir_names = {
        "train": "train2017",
        "val": "val2017",
        "test": "test2017",
    }

    coco = {
        split: empty_coco_dataset()
        for split in (
            "train",
            "val",
            "test",
        )
    }

    next_image_id = {
        split: 1
        for split in coco
    }

    next_annotation_id = {
        split: 1
        for split in coco
    }

    report_sequences = []

    totals = Counter()

    for sequence in sequences:

        sequence_name = (
            sequence["name"]
        )

        final_split = (
            split_mapping[
                sequence_name
            ]
        )

        loaded = (
            load_sequence_annotations(
                sequence
            )
        )

        grouped = (
            loaded["annotations"]
        )

        image_lookup = {
            image.name: image
            for image in sequence["images"]
        }

        sequence_output_images = 0
        sequence_output_boxes = 0
        sequence_clipped_boxes = 0
        sequence_invalid_boxes = 0

        unannotated_images = []

        for image in sequence["images"]:

            boxes = grouped.get(
                image.name
            )

            # Important:
            # do NOT treat unannotated images
            # as negatives.
            if not boxes:

                unannotated_images.append(
                    image.name
                )

                continue

            with Image.open(
                image
            ) as pil_image:

                width, height = (
                    pil_image.size
                )

            output_filename = (
                f"{sequence_name}"
                f"__{image.name}"
            )

            destination = (
                output
                / split_dir_names[
                    final_split
                ]
                / output_filename
            )

            materialize_image(
                image,
                destination,
                args.image_mode,
            )

            image_id = (
                next_image_id[
                    final_split
                ]
            )

            next_image_id[
                final_split
            ] += 1

            coco[
                final_split
            ]["images"].append(
                {
                    "id":
                        image_id,

                    "file_name":
                        output_filename,

                    "width":
                        width,

                    "height":
                        height,

                    "source_dataset":
                        "NTUT",

                    "source_sequence":
                        sequence_name,

                    "source_file_name":
                        image.name,
                }
            )

            sequence_output_images += 1

            for (
                original_bbox,
                source_labels
            ) in sorted(
                boxes.items()
            ):

                result = clip_bbox(
                    original_bbox,
                    width,
                    height,
                )

                if result is None:

                    sequence_invalid_boxes += 1
                    continue

                (
                    coco_bbox,
                    was_clipped,
                ) = result

                if was_clipped:
                    sequence_clipped_boxes += 1

                (
                    x,
                    y,
                    box_width,
                    box_height,
                ) = coco_bbox

                annotation_id = (
                    next_annotation_id[
                        final_split
                    ]
                )

                next_annotation_id[
                    final_split
                ] += 1

                coco[
                    final_split
                ]["annotations"].append(
                    {
                        "id":
                            annotation_id,

                        "image_id":
                            image_id,

                        "category_id":
                            1,

                        "bbox": [
                            x,
                            y,
                            box_width,
                            box_height,
                        ],

                        "area":
                            (
                                box_width
                                * box_height
                            ),

                        "iscrowd":
                            0,

                        # Preserved only
                        # for provenance.
                        "source_labels":
                            sorted(
                                source_labels
                            ),
                    }
                )

                sequence_output_boxes += 1

        sequence_report = {
            "sequence":
                sequence_name,

            "split":
                final_split,

            "raw_images":
                len(
                    sequence["images"]
                ),

            "output_images":
                sequence_output_images,

            "excluded_unannotated_images":
                len(
                    unannotated_images
                ),

            "excluded_unannotated_examples":
                unannotated_images[:20],

            "raw_csv_rows":
                loaded["raw_rows"],

            "resolved_csv_rows":
                loaded["resolved_rows"],

            "unmatched_csv_rows":
                loaded["unmatched_rows"],

            "repaired_image_references":
                loaded[
                    "repaired_references"
                ],

            "unique_person_boxes":
                sequence_output_boxes,

            "clipped_boxes":
                sequence_clipped_boxes,

            "invalid_boxes_skipped":
                sequence_invalid_boxes,
        }

        report_sequences.append(
            sequence_report
        )

        totals[
            f"{final_split}_images"
        ] += sequence_output_images

        totals[
            f"{final_split}_boxes"
        ] += sequence_output_boxes

        totals[
            "excluded_unannotated_images"
        ] += len(
            unannotated_images
        )

        totals[
            "unmatched_csv_rows"
        ] += loaded[
            "unmatched_rows"
        ]

        totals[
            "clipped_boxes"
        ] += sequence_clipped_boxes

        totals[
            "invalid_boxes_skipped"
        ] += sequence_invalid_boxes

        print()
        print(
            f"{sequence_name} "
            f"-> {final_split}"
        )

        print(
            f"  images: "
            f"{sequence_output_images}"
        )

        print(
            f"  person boxes: "
            f"{sequence_output_boxes}"
        )

        print(
            f"  excluded unannotated: "
            f"{len(unannotated_images)}"
        )

        print(
            f"  unmatched CSV rows: "
            f"{loaded['unmatched_rows']}"
        )

    annotation_names = {
        "train":
            "instances_train2017.json",

        "val":
            "instances_val2017.json",

        "test":
            "instances_test2017.json",
    }

    for (
        split,
        filename
    ) in annotation_names.items():

        destination = (
            output
            / "annotations"
            / filename
        )

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                coco[split],
                file,
                indent=2,
                ensure_ascii=False,
            )

    report = {
        "dataset":
            "NTUT",

        "target_class":
            "person",

        "image_mode":
            args.image_mode,

        "config":
            str(config_path),

        "output":
            str(output),

        "policy": {
            "unannotated_images":
                "excluded",

            "unmatched_csv_rows":
                "ignored",

            "duplicate_bbox_labels":
                "merged",

            "split_unit":
                "source_video",
        },

        "totals":
            dict(totals),

        "sequences":
            report_sequences,
    }

    report_path = (
        output
        / "conversion_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)
    print("NTUT -> COCO CONVERSION COMPLETE")
    print("=" * 72)

    print()

    for split in (
        "train",
        "val",
        "test",
    ):

        print(
            f"{split.upper():<6} "
            f"images = "
            f"{totals[f'{split}_images']:<5} "
            f"boxes = "
            f"{totals[f'{split}_boxes']}"
        )

    print()

    print(
        "Excluded unannotated images: "
        f"{totals['excluded_unannotated_images']}"
    )

    print(
        "Ignored CSV rows without image: "
        f"{totals['unmatched_csv_rows']}"
    )

    print(
        "Clipped boxes: "
        f"{totals['clipped_boxes']}"
    )

    print(
        "Invalid boxes skipped: "
        f"{totals['invalid_boxes_skipped']}"
    )

    print()

    print(
        f"Output: {output}"
    )

    print(
        f"Report: {report_path}"
    )


if __name__ == "__main__":
    main()