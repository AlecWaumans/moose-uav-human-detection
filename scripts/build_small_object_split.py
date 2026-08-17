#!/usr/bin/env python3

"""
Construct a sequence-aware train/validation/test split for Small Object Aerial Person.

The source-provided split is not used because inferred source sequences overlap across
its partitions. This script groups images by sequence, measures image/box counts and
searches for a balanced split while keeping every sequence entirely within one
partition.
"""


from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(
    "datasets/raw/small_object_aerial_person"
)

SOURCE_SPLITS = ["Train", "Valid", "Test"]

TARGET_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def infer_sequence(filename: str) -> str:
    """Infer a stable source-sequence name from a Small Object filename."""
    stem = Path(filename).stem

    # Remove dataset image index
    stem = re.sub(
        r"^\d+_",
        "",
        stem,
    )

    # Remove crop suffix
    stem = re.sub(
        r"_crop$",
        "",
        stem,
        flags=re.IGNORECASE,
    )

    # Remove frame/timestamp at the end
    stem = re.sub(
        r"_\d+$",
        "",
        stem,
    )

    return stem


def count_boxes(label_path: Path) -> int:
    """Count non-empty YOLO annotation rows for one image."""
    lines = [
        line.strip()
        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    return len(lines)


def collect_sequences():
    """Aggregate image and box statistics for every inferred source sequence."""
    sequences = defaultdict(
        lambda: {
            "images": 0,
            "boxes": 0,
            "source_splits": set(),
        }
    )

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

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing label: {label_path}"
                )

            sequences[
                sequence
            ]["images"] += 1

            sequences[
                sequence
            ]["boxes"] += count_boxes(
                label_path
            )

            sequences[
                sequence
            ]["source_splits"].add(
                source_split
            )

    return sequences


def split_score(
    train_sequences,
    val_sequences,
    test_sequences,
    stats,
):
    """Score a candidate sequence split against target size/annotation proportions."""
    groups = {
        "train": train_sequences,
        "val": val_sequences,
        "test": test_sequences,
    }

    total_images = sum(
        item["images"]
        for item in stats.values()
    )

    total_boxes = sum(
        item["boxes"]
        for item in stats.values()
    )

    score = 0.0

    details = {}

    for split_name, sequence_names in groups.items():

        images = sum(
            stats[name]["images"]
            for name in sequence_names
        )

        boxes = sum(
            stats[name]["boxes"]
            for name in sequence_names
        )

        image_ratio = (
            images / total_images
        )

        box_ratio = (
            boxes / total_boxes
        )

        target = TARGET_RATIOS[
            split_name
        ]

        # Balance both number of images
        # and number of person annotations.
        score += (
            abs(image_ratio - target)
            + abs(box_ratio - target)
        )

        details[split_name] = {
            "images": images,
            "boxes": boxes,
            "image_ratio": image_ratio,
            "box_ratio": box_ratio,
        }

    return score, details


def find_best_split(stats):
    """Search candidate sequence assignments and return the best balanced split."""
    names = sorted(stats.keys())

    best = None

    # Each sequence gets:
    # 0 = train
    # 1 = val
    # 2 = test
    #
    # 12 sequences -> 3^12 = 531441 combinations,
    # small enough for this script.

    for assignment in itertools.product(
        range(3),
        repeat=len(names),
    ):

        train = [
            names[i]
            for i, value
            in enumerate(assignment)
            if value == 0
        ]

        val = [
            names[i]
            for i, value
            in enumerate(assignment)
            if value == 1
        ]

        test = [
            names[i]
            for i, value
            in enumerate(assignment)
            if value == 2
        ]

        if not train or not val or not test:
            continue

        score, details = split_score(
            train,
            val,
            test,
            stats,
        )

        if (
            best is None
            or score < best["score"]
        ):

            best = {
                "score": score,
                "train": train,
                "val": val,
                "test": test,
                "details": details,
            }

    return best


def main():
    """Inspect sequence statistics, choose a leakage-safe split and report it."""
    stats = collect_sequences()

    print()
    print("=" * 72)
    print("SEQUENCE STATISTICS")
    print("=" * 72)

    total_images = 0
    total_boxes = 0

    for sequence, data in sorted(
        stats.items(),
        key=lambda item: -item[1]["images"],
    ):

        total_images += data["images"]
        total_boxes += data["boxes"]

        print(
            f"{sequence:<20} "
            f"images={data['images']:>4} "
            f"boxes={data['boxes']:>6}"
        )

    print()
    print(
        f"TOTAL images = {total_images}"
    )

    print(
        f"TOTAL boxes  = {total_boxes}"
    )

    print()
    print("Searching best grouped split...")

    best = find_best_split(
        stats
    )

    print()
    print("=" * 72)
    print("PROPOSED ANTI-LEAKAGE SPLIT")
    print("=" * 72)

    for split_name in (
        "train",
        "val",
        "test",
    ):

        details = best[
            "details"
        ][split_name]

        print()
        print(
            split_name.upper()
        )

        for sequence in best[
            split_name
        ]:
            print(
                f"  - {sequence}"
            )

        print(
            f"Images: {details['images']} "
            f"({details['image_ratio'] * 100:.2f}%)"
        )

        print(
            f"Boxes : {details['boxes']} "
            f"({details['box_ratio'] * 100:.2f}%)"
        )

    output = {
        "dataset":
            "small_object_aerial_person",

        "policy":
            "sequence_grouped_no_leakage",

        "target_ratios":
            TARGET_RATIOS,

        "splits": {
            split: {
                "sequences":
                    best[split],

                **best[
                    "details"
                ][split],
            }

            for split in (
                "train",
                "val",
                "test",
            )
        },

        "sequence_statistics": {
            name: {
                "images":
                    data["images"],

                "boxes":
                    data["boxes"],

                "original_source_splits":
                    sorted(
                        data[
                            "source_splits"
                        ]
                    ),
            }

            for name, data
            in stats.items()
        },
    }

    output_path = Path(
        "results/inspection/"
        "small_object_split_proposal.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"Report: {output_path}"
    )


if __name__ == "__main__":
    main()
