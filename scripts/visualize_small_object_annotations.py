#!/usr/bin/env python3

"""
Render Small Object Aerial Person YOLO boxes for visual validation.

Samples are collected by inferred sequence and drawn in pixel space so sequence
assignment and annotation geometry can be checked before or after conversion. Generated
inspection images are not part of the training data.
"""


from __future__ import annotations

import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import yaml


SOURCE_SPLITS = ["Train", "Valid", "Test"]


def infer_sequence(filename: str) -> str:
    """Infer the source sequence encoded in a Small Object filename."""
    stem = Path(filename).stem

    stem = re.sub(r"^\d+_", "", stem)
    stem = re.sub(r"_crop$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_\d+$", "", stem)

    return stem


def load_target_splits(config_path: Path) -> dict[str, str]:
    """Load the configured sequence-to-MOOSE-split mapping."""
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    mapping = {}

    for split, data in config["splits"].items():
        for sequence in data["sequences"]:
            mapping[sequence] = split

    return mapping


def collect_samples(root: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Collect image/YOLO-label pairs grouped by inferred source sequence."""
    sequences = defaultdict(list)

    for source_split in SOURCE_SPLITS:
        image_dir = root / "Images" / source_split
        label_dir = root / "Annotations" / "Yolo" / source_split

        for image_path in sorted(image_dir.glob("*.jpg")):
            sequence = infer_sequence(image_path.name)

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing annotation: {label_path}"
                )

            sequences[sequence].append(
                (image_path, label_path)
            )

    return sequences


def draw_yolo_boxes(image, label_path: Path):
    """Convert normalized YOLO labels to pixels and draw them for visual inspection."""
    height, width = image.shape[:2]

    count = 0

    for line in label_path.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id, cx, cy, bw, bh = parts

        cx = float(cx)
        cy = float(cy)
        bw = float(bw)
        bh = float(bh)

        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)

        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        count += 1

    return count


def main():
    """Generate visual annotation samples across configured Small Object sequences."""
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
            "results/inspection/small_object_visuals"
        ),
    )

    parser.add_argument(
        "--per-sequence",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    target_mapping = load_target_splits(
        args.config
    )

    sequences = collect_samples(
        root
    )

    rng = random.Random(
        args.seed
    )

    total_saved = 0

    for sequence in sorted(sequences):
        items = sequences[sequence]

        target_split = target_mapping.get(
            sequence
        )

        if target_split is None:
            raise RuntimeError(
                f"Sequence missing from config: {sequence}"
            )

        selected = rng.sample(
            items,
            min(args.per_sequence, len(items)),
        )

        destination_dir = (
            output
            / target_split
            / sequence
        )

        destination_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print()
        print(
            f"{sequence} -> {target_split}"
        )

        for image_path, label_path in selected:
            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                raise RuntimeError(
                    f"Cannot read {image_path}"
                )

            boxes = draw_yolo_boxes(
                image,
                label_path,
            )

            destination = (
                destination_dir
                / image_path.name
            )

            cv2.imwrite(
                str(destination),
                image,
            )

            print(
                f"  {image_path.name}: "
                f"{boxes} boxes"
            )

            total_saved += 1

    print()
    print("=" * 72)
    print(
        f"Visualizations saved: {total_saved}"
    )
    print(
        f"Output: {output}"
    )


if __name__ == "__main__":
    main()