#!/usr/bin/env python3

"""
Audit NTUT source annotations for boxes that cross image boundaries.

The script resolves VoTT CSV image references, groups duplicate source rows referring to
the same physical box and records clipping cases for later severity analysis and manual
inspection. It is diagnostic and does not alter annotations.
"""


from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def build_image_lookup(
    images: list[Path],
) -> dict[str, Path]:

    """Build tolerant keys used to resolve NTUT CSV image references."""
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

    """Resolve a source annotation image reference to an existing image file."""
    reference = Path(
        reference.strip()
    ).name

    if reference in lookup:
        return lookup[reference]

    candidate = (
        reference + ".jpg"
    )

    if candidate in lookup:
        return lookup[candidate]

    return None


def bbox_key(
    row: dict,
) -> tuple:

    """Create a stable rounded key for grouping identical source bounding boxes."""
    return (
        round(
            float(row["xmin"]),
            6,
        ),
        round(
            float(row["ymin"]),
            6,
        ),
        round(
            float(row["xmax"]),
            6,
        ),
        round(
            float(row["ymax"]),
            6,
        ),
    )


def discover_sequences(
    root: Path,
) -> list[dict]:

    """Discover NTUT sequences and the files needed for the clipping audit."""
    sequences = []

    for export_dir in sorted(
        root.rglob(
            "vott-csv-export"
        )
    ):

        sequence_dir = (
            export_dir.parent
        )

        if not sequence_dir.name.startswith(
            "Drone_"
        ):
            continue

        csv_files = sorted(
            export_dir.glob(
                "*-export.csv"
            )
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

                "csv":
                    csv_files[0],

                "images":
                    images,
            }
        )

    return sequences


def main() -> None:

    """Audit all resolved NTUT person boxes for image-boundary clipping."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit original NTUT boxes "
            "that extend outside images."
        )
    )

    parser.add_argument(
        "root",
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/inspection/"
            "ntut_clipping"
        ),
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=30,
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

    output = (
        args.output
        .expanduser()
        .resolve()
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    clipping_sides = Counter()

    grouped_by_sequence = Counter()

    for sequence in (
        discover_sequences(root)
    ):

        lookup = build_image_lookup(
            sequence["images"]
        )

        boxes = defaultdict(
            lambda: defaultdict(set)
        )

        with sequence["csv"].open(
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline="",
        ) as file:

            reader = csv.DictReader(
                file
            )

            for row in reader:

                image_path = (
                    resolve_image(
                        row["image"],
                        lookup,
                    )
                )

                if image_path is None:
                    continue

                boxes[
                    image_path.name
                ][
                    bbox_key(row)
                ].add(
                    row["label"]
                    .strip()
                    .lower()
                )

        for (
            image_name,
            image_boxes
        ) in boxes.items():

            image_path = lookup[
                image_name
            ]

            with Image.open(
                image_path
            ) as image:

                width, height = (
                    image.size
                )

            for (
                bbox,
                labels
            ) in image_boxes.items():

                (
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                ) = bbox

                left = max(
                    0.0,
                    -xmin,
                )

                top = max(
                    0.0,
                    -ymin,
                )

                right = max(
                    0.0,
                    xmax - width,
                )

                bottom = max(
                    0.0,
                    ymax - height,
                )

                if (
                    left == 0
                    and top == 0
                    and right == 0
                    and bottom == 0
                ):
                    continue

                if left > 0:
                    clipping_sides[
                        "left"
                    ] += 1

                if top > 0:
                    clipping_sides[
                        "top"
                    ] += 1

                if right > 0:
                    clipping_sides[
                        "right"
                    ] += 1

                if bottom > 0:
                    clipping_sides[
                        "bottom"
                    ] += 1

                grouped_by_sequence[
                    sequence["name"]
                ] += 1

                overshoot_max = max(
                    left,
                    top,
                    right,
                    bottom,
                )

                records.append(
                    {
                        "sequence":
                            sequence["name"],

                        "image":
                            image_name,

                        "image_path":
                            str(image_path),

                        "image_size":
                            [
                                width,
                                height,
                            ],

                        "original_bbox":
                            [
                                xmin,
                                ymin,
                                xmax,
                                ymax,
                            ],

                        "labels":
                            sorted(labels),

                        "overshoot_px": {
                            "left":
                                left,

                            "top":
                                top,

                            "right":
                                right,

                            "bottom":
                                bottom,

                            "max":
                                overshoot_max,
                        },
                    }
                )

    records.sort(
        key=lambda item:
            item[
                "overshoot_px"
            ]["max"],
        reverse=True,
    )

    print()
    print("=" * 72)
    print("NTUT CLIPPING AUDIT")
    print("=" * 72)

    print(
        f"Boxes requiring clipping: "
        f"{len(records)}"
    )

    print()
    print("By sequence:")

    for sequence, count in sorted(
        grouped_by_sequence.items()
    ):

        print(
            f"  {sequence:<12} "
            f"{count}"
        )

    print()
    print("By image boundary:")

    for side, count in (
        clipping_sides.items()
    ):

        print(
            f"  {side:<8} "
            f"{count}"
        )

    if records:

        overshoots = [
            record[
                "overshoot_px"
            ]["max"]
            for record in records
        ]

        print()
        print("Maximum overshoot:")

        print(
            f"  min: "
            f"{min(overshoots):.4f} px"
        )

        print(
            f"  max: "
            f"{max(overshoots):.4f} px"
        )

        print()
        print(
            "Largest clipping cases:"
        )

        for record in records[:20]:

            print(
                f"  "
                f"{record['sequence']} | "
                f"{record['image']} | "
                f"max={record['overshoot_px']['max']:.2f}px | "
                f"{record['labels']}"
            )

    report_path = (
        output
        / "clipping_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -------------------------------------------------
    # Visual samples
    # -------------------------------------------------

    rng = random.Random(
        args.seed
    )

    if records:

        # Half random + half worst cases.
        half = max(
            1,
            args.samples // 2,
        )

        selected = (
            records[:half]
        )

        remaining = (
            records[half:]
        )

        if remaining:

            selected += rng.sample(
                remaining,
                min(
                    args.samples
                    - len(selected),
                    len(remaining),
                ),
            )

        visual_dir = (
            output
            / "visuals"
        )

        visual_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for index, record in enumerate(
            selected,
            start=1,
        ):

            image = cv2.imread(
                record[
                    "image_path"
                ]
            )

            if image is None:
                continue

            height, width = (
                image.shape[:2]
            )

            (
                xmin,
                ymin,
                xmax,
                ymax,
            ) = record[
                "original_bbox"
            ]

            clipped_xmin = max(
                0,
                min(
                    width - 1,
                    int(round(xmin)),
                ),
            )

            clipped_ymin = max(
                0,
                min(
                    height - 1,
                    int(round(ymin)),
                ),
            )

            clipped_xmax = max(
                0,
                min(
                    width - 1,
                    int(round(xmax)),
                ),
            )

            clipped_ymax = max(
                0,
                min(
                    height - 1,
                    int(round(ymax)),
                ),
            )

            cv2.rectangle(
                image,
                (
                    clipped_xmin,
                    clipped_ymin,
                ),
                (
                    clipped_xmax,
                    clipped_ymax,
                ),
                (
                    0,
                    255,
                    0,
                ),
                3,
            )

            text = (
                f"{record['sequence']} "
                f"overshoot="
                f"{record['overshoot_px']['max']:.1f}px"
            )

            cv2.putText(
                image,
                text,
                (
                    20,
                    45,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (
                    255,
                    255,
                    255,
                ),
                2,
                cv2.LINE_AA,
            )

            destination = (
                visual_dir
                / (
                    f"{index:03d}_"
                    f"{record['sequence']}_"
                    f"{record['image']}"
                )
            )

            cv2.imwrite(
                str(destination),
                image,
            )

    print()
    print(
        f"Report: {report_path}"
    )

    print(
        f"Visuals: "
        f"{output / 'visuals'}"
    )


if __name__ == "__main__":
    main()