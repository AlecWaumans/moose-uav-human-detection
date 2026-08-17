#!/usr/bin/env python3

"""
Analyze NTUT annotation semantics before conversion to the canonical person class.

The NTUT VoTT CSV can attach behavior, occlusion and identity labels to the same
physical bounding box. This inspection script resolves image references, groups
identical boxes and reports how source labels combine. It is a data-audit tool only: it
does not modify the raw dataset or the processed COCO output.
"""


from __future__ import annotations

import argparse
import csv
import json
import re

from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


IDENTITY_PATTERN = re.compile(
    r"^id_\d+$",
    re.IGNORECASE,
)


HUMAN_BEHAVIOR_LABELS = {
    "walk",
    "stand",
    "riding",
    "sit",
    "push",
    "watchphone",
    "baseball",
    "soccer",
}


OCCLUSION_LABELS = {
    "block25",
    "block50",
    "block75",
}


def detect_split(path: Path) -> str:
    """Infer the original NTUT source partition from a path."""
    lowered = [
        part.lower()
        for part in path.parts
    ]

    if any(
        "ntut_drone_train" in part
        for part in lowered
    ):
        return "train"

    if any(
        "ntut_drone_test" in part
        for part in lowered
    ):
        return "test"

    return "unknown"


def classify_label(label: str) -> str:
    """Map a raw NTUT label to identity, behavior, occlusion or unknown."""
    label = label.strip().lower()

    if IDENTITY_PATTERN.match(label):
        return "identity"

    if label in HUMAN_BEHAVIOR_LABELS:
        return "behavior"

    if label in OCCLUSION_LABELS:
        return "occlusion"

    return "unknown"


def bbox_key(row: dict) -> tuple:
    """
    Create a conservative bbox key.

    We round only floating-point noise.
    Distinct boxes should remain distinct.
    """

    return (
        round(float(row["xmin"]), 6),
        round(float(row["ymin"]), 6),
        round(float(row["xmax"]), 6),
        round(float(row["ymax"]), 6),
    )


def find_sequences(root: Path) -> list[dict]:
    """Discover NTUT sequence directories and their annotation/image resources."""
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
            print(
                f"WARNING: {sequence_dir.name} "
                f"has {len(csv_files)} CSV files"
            )

        if not csv_files:
            continue

        image_files = sorted(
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
                "name": sequence_dir.name,
                "split": detect_split(
                    sequence_dir
                ),
                "csv": csv_files[0],
                "images": image_files,
            }
        )

    return sequences


def create_image_lookup(
    images: list[Path],
) -> dict[str, Path]:

    """Build tolerant filename/stem keys for resolving CSV image references."""
    lookup = {}

    for image in images:

        # Exact filename
        lookup[image.name] = image

        # Filename without final image extension
        lookup[image.stem] = image

        # Explicit handling for .jpg
        if image.name.lower().endswith(
            ".jpg"
        ):
            lookup[
                image.name[:-4]
            ] = image

    return lookup


def resolve_image(
    image_reference: str,
    lookup: dict[str, Path],
) -> Path | None:

    """Resolve a VoTT image reference against the discovered image lookup."""
    reference = Path(
        image_reference.strip()
    ).name

    if reference in lookup:
        return lookup[reference]

    # Some NTUT CSV rows omit ".jpg".
    candidate = reference + ".jpg"

    if candidate in lookup:
        return lookup[candidate]

    return None


def inspect_sequence(
    sequence: dict,
) -> dict:

    """Inspect one NTUT sequence and summarize boxes, labels and resolution quality."""
    image_lookup = create_image_lookup(
        sequence["images"]
    )

    annotations_by_image = defaultdict(
        list
    )

    unmatched_references = []

    labels = Counter()
    label_types = Counter()

    extension_repairs = 0

    with sequence["csv"].open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        rows = list(reader)

    for row in rows:

        raw_reference = (
            row["image"].strip()
        )

        image_path = resolve_image(
            raw_reference,
            image_lookup,
        )

        if image_path is None:

            unmatched_references.append(
                raw_reference
            )

            continue

        if (
            raw_reference
            != image_path.name
        ):
            extension_repairs += 1

        label = (
            row["label"]
            .strip()
            .lower()
        )

        labels[label] += 1

        label_types[
            classify_label(label)
        ] += 1

        annotations_by_image[
            image_path.name
        ].append(
            {
                "bbox": bbox_key(row),
                "label": label,
            }
        )

    all_image_names = {
        image.name
        for image in sequence["images"]
    }

    annotated_image_names = set(
        annotations_by_image.keys()
    )

    unannotated_images = sorted(
        all_image_names
        - annotated_image_names
    )

    unique_boxes = 0

    duplicate_rows_collapsed = 0

    multi_label_boxes = 0

    label_combinations = Counter()

    identity_boxes = 0
    behavior_boxes = 0
    occlusion_boxes = 0

    unknown_boxes = 0

    image_statistics = {}

    for (
        image_name,
        annotations
    ) in annotations_by_image.items():

        grouped_boxes = defaultdict(
            list
        )

        for annotation in annotations:

            grouped_boxes[
                annotation["bbox"]
            ].append(
                annotation["label"]
            )

        image_unique_boxes = len(
            grouped_boxes
        )

        unique_boxes += (
            image_unique_boxes
        )

        duplicate_rows_collapsed += (
            len(annotations)
            - image_unique_boxes
        )

        for (
            bbox,
            box_labels
        ) in grouped_boxes.items():

            unique_labels = sorted(
                set(box_labels)
            )

            if len(unique_labels) > 1:
                multi_label_boxes += 1

                combination = " + ".join(
                    unique_labels
                )

                label_combinations[
                    combination
                ] += 1

            categories = {
                classify_label(label)
                for label in unique_labels
            }

            if "identity" in categories:
                identity_boxes += 1

            if "behavior" in categories:
                behavior_boxes += 1

            if "occlusion" in categories:
                occlusion_boxes += 1

            if "unknown" in categories:
                unknown_boxes += 1

        image_statistics[
            image_name
        ] = {
            "raw_rows": len(
                annotations
            ),
            "unique_boxes": (
                image_unique_boxes
            ),
        }

    return {
        "sequence": sequence["name"],
        "split": sequence["split"],

        "image_count": len(
            sequence["images"]
        ),

        "raw_annotation_rows": len(
            rows
        ),

        "resolved_annotation_rows": (
            len(rows)
            - len(unmatched_references)
        ),

        "extension_repairs": (
            extension_repairs
        ),

        "unmatched_reference_count": len(
            unmatched_references
        ),

        "unmatched_reference_examples":
            unmatched_references[:10],

        "annotated_images": len(
            annotated_image_names
        ),

        "unannotated_images": len(
            unannotated_images
        ),

        "unannotated_image_examples":
            unannotated_images[:10],

        "unique_person_candidate_boxes":
            unique_boxes,

        "duplicate_rows_collapsed":
            duplicate_rows_collapsed,

        "multi_label_boxes":
            multi_label_boxes,

        "identity_boxes":
            identity_boxes,

        "behavior_boxes":
            behavior_boxes,

        "occlusion_boxes":
            occlusion_boxes,

        "unknown_boxes":
            unknown_boxes,

        "label_counts":
            dict(labels),

        "label_type_counts":
            dict(label_types),

        "multi_label_combinations":
            dict(
                label_combinations
                .most_common(30)
            ),
    }


def print_sequence_report(
    result: dict,
) -> None:

    """Print a human-readable summary for one inspected sequence."""
    print()
    print("=" * 72)

    print(
        f"{result['sequence']} "
        f"[{result['split'].upper()}]"
    )

    print("=" * 72)

    print(
        "Images: "
        f"{result['image_count']}"
    )

    print(
        "Raw annotation rows: "
        f"{result['raw_annotation_rows']}"
    )

    print(
        "Image references repaired: "
        f"{result['extension_repairs']}"
    )

    print(
        "Unmatched references: "
        f"{result['unmatched_reference_count']}"
    )

    print(
        "Annotated images: "
        f"{result['annotated_images']}"
    )

    print(
        "Unannotated images: "
        f"{result['unannotated_images']}"
    )

    print()
    print(
        "Unique bbox candidates: "
        f"{result['unique_person_candidate_boxes']}"
    )

    print(
        "Duplicate label rows collapsed: "
        f"{result['duplicate_rows_collapsed']}"
    )

    print(
        "Multi-label boxes: "
        f"{result['multi_label_boxes']}"
    )

    print()
    print("Box semantics:")

    print(
        "  identity: "
        f"{result['identity_boxes']}"
    )

    print(
        "  behavior: "
        f"{result['behavior_boxes']}"
    )

    print(
        "  occlusion: "
        f"{result['occlusion_boxes']}"
    )

    print(
        "  unknown: "
        f"{result['unknown_boxes']}"
    )

    combinations = (
        result[
            "multi_label_combinations"
        ]
    )

    if combinations:

        print()
        print(
            "Most common multi-label boxes:"
        )

        for (
            combination,
            count
        ) in list(
            combinations.items()
        )[:15]:

            print(
                f"  {count:>6}  "
                f"{combination}"
            )


def main() -> None:

    """Run the NTUT entity/label audit and optionally persist the report."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyse NTUT annotations at "
            "person/bounding-box level."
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
        "--json",
        type=Path,
        default=None,
        help=(
            "Optional JSON report output"
        ),
    )

    args = parser.parse_args()

    root = (
        args.root
        .expanduser()
        .resolve()
    )

    if not root.exists():
        raise FileNotFoundError(
            root
        )

    sequences = find_sequences(
        root
    )

    if not sequences:
        raise RuntimeError(
            "No NTUT sequences found."
        )

    results = []

    global_raw_rows = 0
    global_unique_boxes = 0

    global_duplicate_rows = 0

    global_images = 0
    global_annotated_images = 0
    global_unannotated_images = 0

    global_unmatched = 0
    global_extension_repairs = 0

    global_label_counts = Counter()
    global_label_types = Counter()
    global_combinations = Counter()

    split_boxes = Counter()
    split_images = Counter()

    for sequence in sequences:

        result = inspect_sequence(
            sequence
        )

        results.append(result)

        print_sequence_report(
            result
        )

        global_raw_rows += (
            result[
                "raw_annotation_rows"
            ]
        )

        global_unique_boxes += (
            result[
                "unique_person_candidate_boxes"
            ]
        )

        global_duplicate_rows += (
            result[
                "duplicate_rows_collapsed"
            ]
        )

        global_images += (
            result["image_count"]
        )

        global_annotated_images += (
            result["annotated_images"]
        )

        global_unannotated_images += (
            result["unannotated_images"]
        )

        global_unmatched += (
            result[
                "unmatched_reference_count"
            ]
        )

        global_extension_repairs += (
            result[
                "extension_repairs"
            ]
        )

        global_label_counts.update(
            result["label_counts"]
        )

        global_label_types.update(
            result["label_type_counts"]
        )

        global_combinations.update(
            result[
                "multi_label_combinations"
            ]
        )

        split_boxes[
            result["split"]
        ] += result[
            "unique_person_candidate_boxes"
        ]

        split_images[
            result["split"]
        ] += result[
            "image_count"
        ]

    print()
    print()
    print("=" * 72)
    print("GLOBAL ENTITY-LEVEL SUMMARY")
    print("=" * 72)

    print(
        f"Images: "
        f"{global_images}"
    )

    print(
        f"Annotated images: "
        f"{global_annotated_images}"
    )

    print(
        f"Unannotated images: "
        f"{global_unannotated_images}"
    )

    print()
    print(
        f"Raw CSV rows: "
        f"{global_raw_rows}"
    )

    print(
        "Unique bbox candidates: "
        f"{global_unique_boxes}"
    )

    print(
        "Duplicate label rows collapsed: "
        f"{global_duplicate_rows}"
    )

    print()
    print(
        "Repaired image references: "
        f"{global_extension_repairs}"
    )

    print(
        "Unmatched image references: "
        f"{global_unmatched}"
    )

    print()
    print("UNIQUE BOXES BY SPLIT")

    for split, count in sorted(
        split_boxes.items()
    ):
        print(
            f"  {split:<10} "
            f"{count}"
        )

    print()
    print("RAW LABEL TYPES")

    for (
        label_type,
        count
    ) in sorted(
        global_label_types.items()
    ):

        print(
            f"  {label_type:<12} "
            f"{count}"
        )

    print()
    print(
        "TOP MULTI-LABEL COMBINATIONS"
    )

    for (
        combination,
        count
    ) in global_combinations.most_common(
        30
    ):

        print(
            f"  {count:>6}  "
            f"{combination}"
        )

    report = {
        "image_count":
            global_images,

        "annotated_image_count":
            global_annotated_images,

        "unannotated_image_count":
            global_unannotated_images,

        "raw_csv_rows":
            global_raw_rows,

        "unique_bbox_candidates":
            global_unique_boxes,

        "duplicate_label_rows_collapsed":
            global_duplicate_rows,

        "repaired_image_references":
            global_extension_repairs,

        "unmatched_image_references":
            global_unmatched,

        "unique_boxes_by_split":
            dict(split_boxes),

        "images_by_split":
            dict(split_images),

        "raw_label_counts":
            dict(global_label_counts),

        "raw_label_types":
            dict(global_label_types),

        "top_multi_label_combinations":
            dict(
                global_combinations
                .most_common(100)
            ),

        "sequences":
            results,
    }

    if args.json:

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
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print()
        print(
            "Report written to:"
        )

        print(
            f"  {output}"
        )


if __name__ == "__main__":
    main()