#!/usr/bin/env python3

"""
Identify NTUT images that do not resolve to any usable annotation.

The script compares sequence images with VoTT CSV references, reports unannotated frames
and can generate contact sheets for manual review. These findings support the explicit
policy of excluding images without target annotations.
"""


from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def detect_split(path: Path) -> str:
    """Infer the original NTUT source partition from a sequence path."""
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


def discover_sequences(root: Path) -> list[dict]:

    """Discover NTUT sequence directories, images and annotation CSV files."""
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
                "name": sequence_dir.name,
                "split": detect_split(
                    sequence_dir
                ),
                "csv": csv_files[0],
                "images": images,
            }
        )

    return sequences


def build_image_lookup(
    images: list[Path],
) -> dict[str, Path]:

    """Build tolerant keys for mapping annotation references to source images."""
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

    """Resolve one source CSV image reference to an existing file."""
    reference = Path(
        reference.strip()
    ).name

    if reference in lookup:
        return lookup[reference]

    candidate = reference + ".jpg"

    if candidate in lookup:
        return lookup[candidate]

    return None


def find_unannotated_images(
    sequence: dict,
) -> list[Path]:

    """Return images in a sequence that are not referenced by usable annotations."""
    lookup = build_image_lookup(
        sequence["images"]
    )

    annotated_images = set()

    with sequence["csv"].open(
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            image = resolve_image(
                row["image"],
                lookup,
            )

            if image is not None:

                annotated_images.add(
                    image.name
                )

    return [
        image
        for image in sequence["images"]
        if image.name
        not in annotated_images
    ]


def create_contact_sheet(
    entries: list[dict],
    destination: Path,
    columns: int = 3,
    thumb_width: int = 600,
    thumb_height: int = 338,
) -> None:

    """Create a compact visual contact sheet for manual review of image entries."""
    label_height = 45

    rows = (
        len(entries)
        + columns
        - 1
    ) // columns

    cell_width = thumb_width

    cell_height = (
        thumb_height
        + label_height
    )

    sheet = Image.new(
        "RGB",
        (
            columns * cell_width,
            rows * cell_height,
        ),
        "black",
    )

    draw = ImageDraw.Draw(
        sheet
    )

    for index, entry in enumerate(
        entries
    ):

        image_path = Path(
            entry["path"]
        )

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            thumbnail = ImageOps.contain(
                image,
                (
                    thumb_width,
                    thumb_height,
                ),
            )

        column = (
            index % columns
        )

        row = (
            index // columns
        )

        x = (
            column
            * cell_width
        )

        y = (
            row
            * cell_height
        )

        offset_x = (
            x
            + (
                thumb_width
                - thumbnail.width
            ) // 2
        )

        offset_y = (
            y
            + (
                thumb_height
                - thumbnail.height
            ) // 2
        )

        sheet.paste(
            thumbnail,
            (
                offset_x,
                offset_y,
            ),
        )

        label = (
            f"{entry['sequence']} | "
            f"{image_path.name}"
        )

        draw.text(
            (
                x + 8,
                y + thumb_height + 10,
            ),
            label,
            fill="white",
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sheet.save(
        destination,
        quality=92,
    )


def main() -> None:

    """Report unannotated NTUT images and optionally create review contact sheets."""
    parser = argparse.ArgumentParser(
        description=(
            "Inspect NTUT images that have "
            "no resolved annotation rows."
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
        "--output",
        type=Path,
        default=Path(
            "results/inspection/"
            "ntut_unannotated"
        ),
    )

    parser.add_argument(
        "--per-sheet",
        type=int,
        default=9,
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

    sequences = discover_sequences(
        root
    )

    entries = []

    counts = Counter()

    for sequence in sequences:

        unannotated = (
            find_unannotated_images(
                sequence
            )
        )

        counts[
            sequence["name"]
        ] = len(
            unannotated
        )

        for image in unannotated:

            entries.append(
                {
                    "sequence":
                        sequence["name"],

                    "split":
                        sequence["split"],

                    "path":
                        str(image),
                }
            )

    print()
    print("=" * 72)
    print("NTUT UNANNOTATED IMAGES")
    print("=" * 72)

    for sequence, count in sorted(
        counts.items()
    ):

        print(
            f"{sequence:<12}: "
            f"{count}"
        )

    print()
    print(
        f"Total: {len(entries)}"
    )

    manifest_path = (
        output
        / "manifest.json"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            entries,
            file,
            indent=2,
            ensure_ascii=False,
        )

    for start in range(
        0,
        len(entries),
        args.per_sheet,
    ):

        page = (
            start
            // args.per_sheet
        ) + 1

        subset = entries[
            start:
            start + args.per_sheet
        ]

        destination = (
            output
            / f"contact_sheet_{page:02d}.jpg"
        )

        create_contact_sheet(
            subset,
            destination,
        )

        print(
            f"Created: {destination}"
        )

    print()
    print(
        f"Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()