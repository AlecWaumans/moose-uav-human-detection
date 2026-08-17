#!/usr/bin/env python3

"""
Render NTUT source annotations for human visual validation.

Rows sharing an identical bounding box are grouped so behavior, identity and occlusion
labels can be inspected as metadata on one physical person target. The generated images
are diagnostic artifacts and are intentionally excluded from the public repository.
"""


from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


IDENTITY_RE = re.compile(
    r"^id_\d+$",
    re.IGNORECASE,
)


def detect_split(path: Path) -> str:
    """Infer the original NTUT source partition from a path."""
    parts = [
        part.lower()
        for part in path.parts
    ]

    if any(
        "ntut_drone_train" in part
        for part in parts
    ):
        return "train"

    if any(
        "ntut_drone_test" in part
        for part in parts
    ):
        return "test"

    return "unknown"


def bbox_key(row: dict) -> tuple[float, float, float, float]:
    """Create a stable key for grouping rows that describe the same physical box."""
    return (
        round(float(row["xmin"]), 6),
        round(float(row["ymin"]), 6),
        round(float(row["xmax"]), 6),
        round(float(row["ymax"]), 6),
    )


def build_image_lookup(
    images: list[Path],
) -> dict[str, Path]:

    """Build tolerant filename keys for resolving annotation image references."""
    lookup = {}

    for image in images:

        lookup[image.name] = image
        lookup[image.stem] = image

        if image.suffix.lower() == ".jpg":
            lookup[
                image.name[:-4]
            ] = image

    return lookup


def resolve_image(
    reference: str,
    lookup: dict[str, Path],
) -> Path | None:

    """Resolve a VoTT image reference to a concrete source image."""
    reference = (
        Path(reference.strip()).name
    )

    if reference in lookup:
        return lookup[reference]

    if reference + ".jpg" in lookup:
        return lookup[
            reference + ".jpg"
        ]

    return None


def discover_sequences(
    root: Path,
) -> list[dict]:

    """Discover NTUT sequences and their image/annotation resources."""
    sequences = []

    for export_dir in sorted(
        root.rglob("vott-csv-export")
    ):

        sequence_dir = export_dir.parent

        if not sequence_dir.name.startswith(
            "Drone_"
        ):
            continue

        csv_files = list(
            export_dir.glob("*-export.csv")
        )

        if not csv_files:
            continue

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

                "split":
                    detect_split(
                        sequence_dir
                    ),

                "csv":
                    csv_files[0],

                "images":
                    images,
            }
        )

    return sequences


def load_annotations(
    sequence: dict,
) -> dict[str, dict]:

    """Load and group one sequence annotations by resolved image and bounding box."""
    lookup = build_image_lookup(
        sequence["images"]
    )

    annotations = defaultdict(
        lambda: defaultdict(set)
    )

    with sequence["csv"].open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            image_path = resolve_image(
                row["image"],
                lookup,
            )

            if image_path is None:
                continue

            bbox = bbox_key(row)

            label = (
                row["label"]
                .strip()
                .lower()
            )

            annotations[
                image_path.name
            ][bbox].add(label)

    return annotations


def describe_labels(
    labels: set[str],
) -> str:

    """Format grouped NTUT behavior, identity and occlusion metadata for display."""
    identities = sorted(
        label
        for label in labels
        if IDENTITY_RE.match(label)
    )

    other_labels = sorted(
        label
        for label in labels
        if not IDENTITY_RE.match(label)
    )

    ordered = (
        other_labels
        + identities
    )

    return " + ".join(ordered)


def draw_annotation(
    image,
    bbox: tuple,
    labels: set[str],
) -> None:

    """Draw one grouped person box and its source-label metadata on an image."""
    height, width = image.shape[:2]

    xmin, ymin, xmax, ymax = bbox

    xmin = max(
        0,
        min(
            width - 1,
            int(round(xmin)),
        ),
    )

    ymin = max(
        0,
        min(
            height - 1,
            int(round(ymin)),
        ),
    )

    xmax = max(
        0,
        min(
            width - 1,
            int(round(xmax)),
        ),
    )

    ymax = max(
        0,
        min(
            height - 1,
            int(round(ymax)),
        ),
    )

    thickness = max(
        2,
        round(
            min(width, height)
            / 900
        ),
    )

    cv2.rectangle(
        image,
        (xmin, ymin),
        (xmax, ymax),
        (0, 255, 0),
        thickness,
    )

    label_text = describe_labels(
        labels
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = max(
        0.5,
        min(width, height)
        / 2200,
    )

    text_thickness = max(
        1,
        thickness - 1,
    )

    (
        text_width,
        text_height,
    ), baseline = cv2.getTextSize(
        label_text,
        font,
        font_scale,
        text_thickness,
    )

    text_x = xmin

    text_y = max(
        text_height + baseline + 4,
        ymin,
    )

    background_top = max(
        0,
        text_y
        - text_height
        - baseline
        - 6,
    )

    background_right = min(
        width - 1,
        text_x
        + text_width
        + 6,
    )

    cv2.rectangle(
        image,
        (
            text_x,
            background_top,
        ),
        (
            background_right,
            text_y + 2,
        ),
        (0, 0, 0),
        -1,
    )

    cv2.putText(
        image,
        label_text,
        (
            text_x + 3,
            text_y - baseline,
        ),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )


def main() -> None:

    """Generate representative visual annotation checks for selected NTUT sequences."""
    parser = argparse.ArgumentParser(
        description=(
            "Create visual inspection images "
            "for grouped NTUT annotations."
        )
    )

    parser.add_argument(
        "root",
        type=Path,
        help="Path to datasets/raw/ntut",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/inspection/ntut_visuals"
        ),
    )

    parser.add_argument(
        "--per-sequence",
        type=int,
        default=3,
        help=(
            "Number of annotated images "
            "to sample from every sequence."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    root = (
        args.root
        .expanduser()
        .resolve()
    )

    output_root = (
        args.output
        .expanduser()
        .resolve()
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = random.Random(
        args.seed
    )

    sequences = discover_sequences(
        root
    )

    manifest = []

    total_saved = 0

    for sequence in sequences:

        annotations = load_annotations(
            sequence
        )

        image_lookup = {
            image.name: image
            for image
            in sequence["images"]
        }

        candidates = sorted(
            annotations.keys()
        )

        if not candidates:
            print(
                f"{sequence['name']}: "
                "no annotated images"
            )

            continue

        sample_count = min(
            args.per_sequence,
            len(candidates),
        )

        selected = rng.sample(
            candidates,
            sample_count,
        )

        sequence_output = (
            output_root
            / sequence["split"]
            / sequence["name"]
        )

        sequence_output.mkdir(
            parents=True,
            exist_ok=True,
        )

        print()
        print(
            f"{sequence['name']} "
            f"[{sequence['split']}]"
        )

        for image_name in sorted(
            selected
        ):

            source_path = image_lookup[
                image_name
            ]

            image = cv2.imread(
                str(source_path)
            )

            if image is None:

                print(
                    f"  ERROR reading "
                    f"{source_path}"
                )

                continue

            grouped_boxes = annotations[
                image_name
            ]

            box_manifest = []

            for (
                bbox,
                labels
            ) in grouped_boxes.items():

                draw_annotation(
                    image,
                    bbox,
                    labels,
                )

                box_manifest.append(
                    {
                        "bbox":
                            list(bbox),

                        "labels":
                            sorted(labels),

                        "future_class":
                            "person",
                    }
                )

            destination = (
                sequence_output
                / image_name
            )

            success = cv2.imwrite(
                str(destination),
                image,
            )

            if not success:
                raise RuntimeError(
                    f"Failed to write: "
                    f"{destination}"
                )

            total_saved += 1

            print(
                f"  {image_name}: "
                f"{len(grouped_boxes)} "
                "unique boxes"
            )

            manifest.append(
                {
                    "sequence":
                        sequence["name"],

                    "split":
                        sequence["split"],

                    "source":
                        str(source_path),

                    "visualization":
                        str(destination),

                    "unique_boxes":
                        len(grouped_boxes),

                    "boxes":
                        box_manifest,
                }
            )

    manifest_path = (
        output_root
        / "manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)

    print(
        f"Visualizations saved: "
        f"{total_saved}"
    )

    print(
        f"Output: "
        f"{output_root}"
    )

    print(
        f"Manifest: "
        f"{manifest_path}"
    )


if __name__ == "__main__":
    main()