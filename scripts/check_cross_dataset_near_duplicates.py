#!/usr/bin/env python3

"""
Check MOOSE source datasets for visually near-duplicate images across sources.

Perceptual hashes complement the exact SHA-256 audit by detecting images that may have
been re-encoded, resized or lightly modified. Candidate pairs are ranked by Hamming
distance for manual review rather than being removed automatically.
"""


from __future__ import annotations

import json
from pathlib import Path

import cv2


DATASETS = {
    "ntut": {
        "root": Path("datasets/processed/ntut_coco"),
        "splits": {
            "train": "train2017",
            "val": "val2017",
            "test": "test2017",
        },
    },

    "small_object": {
        "root": Path(
            "datasets/processed/small_object_aerial_person_coco"
        ),
        "splits": {
            "train": "train2017",
            "val": "val2017",
            "test": "test2017",
        },
    },
}


OUTPUT = Path(
    "results/inspection/cross_dataset_near_duplicates.json"
)

# pHash Hamming distance:
#
# 0      = virtually identical
# 1-4    = extremely similar
# 5-6    = suspicious / worth visual inspection
#
# We deliberately keep the threshold conservative.
MAX_DISTANCE = 6


def perceptual_hash(path: Path) -> int:
    """Compute a compact perceptual image hash for near-duplicate comparison."""
    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise RuntimeError(
            f"Cannot read image: {path}"
        )

    # Standard perceptual hash preprocessing.
    image = cv2.resize(
        image,
        (32, 32),
        interpolation=cv2.INTER_AREA,
    )

    image = image.astype("float32")

    dct = cv2.dct(image)

    # Keep low frequencies.
    low = dct[:8, :8].flatten()

    # Ignore DC coefficient for median calculation.
    median = float(
        sorted(low[1:])[len(low[1:]) // 2]
    )

    bits = low > median

    value = 0

    for bit in bits:
        value = (
            value << 1
        ) | int(bit)

    return value


def hamming_distance(
    first: int,
    second: int,
) -> int:
    """Return the number of differing bits between two perceptual hashes."""
    return (
        first ^ second
    ).bit_count()


def collect_dataset(
    dataset_name: str,
):
    """Collect image paths and perceptual hashes for one prepared dataset."""
    dataset = DATASETS[
        dataset_name
    ]

    items = []

    for split, directory_name in dataset[
        "splits"
    ].items():

        directory = (
            dataset["root"]
            / directory_name
        )

        images = sorted(
            path
            for path in directory.iterdir()
            if path.suffix.lower()
            in {
                ".jpg",
                ".jpeg",
                ".png",
            }
        )

        print(
            f"{dataset_name:<14} "
            f"{split:<5}: "
            f"{len(images)} images"
        )

        for index, path in enumerate(
            images,
            start=1,
        ):

            image_hash = perceptual_hash(
                path
            )

            items.append(
                {
                    "dataset":
                        dataset_name,

                    "split":
                        split,

                    "path":
                        str(path),

                    "name":
                        path.name,

                    "hash":
                        image_hash,
                }
            )

            if index % 250 == 0:
                print(
                    f"  hashed "
                    f"{index}/{len(images)}"
                )

    return items


def main():
    """Compare source datasets and report the closest visual duplicate candidates."""
    print()
    print("=" * 72)
    print(
        "CROSS-DATASET PERCEPTUAL DUPLICATE CHECK"
    )
    print("=" * 72)

    print()
    print("Computing NTUT hashes...")

    ntut = collect_dataset(
        "ntut"
    )

    print()
    print(
        "Computing Small Object hashes..."
    )

    small = collect_dataset(
        "small_object"
    )

    print()
    print("=" * 72)
    print("COMPARING HASHES")
    print("=" * 72)

    print(
        f"NTUT images        : {len(ntut)}"
    )

    print(
        f"Small Object images: {len(small)}"
    )

    comparisons = (
        len(ntut)
        * len(small)
    )

    print(
        f"Comparisons        : {comparisons:,}"
    )

    candidates = []

    train_test_candidates = []

    distance_counts = {
        str(distance): 0
        for distance in range(
            MAX_DISTANCE + 1
        )
    }

    for index, first in enumerate(
        ntut,
        start=1,
    ):

        for second in small:

            distance = hamming_distance(
                first["hash"],
                second["hash"],
            )

            if distance > MAX_DISTANCE:
                continue

            pair = {
                "distance":
                    distance,

                "first": {
                    "dataset":
                        first["dataset"],

                    "split":
                        first["split"],

                    "file":
                        first["path"],
                },

                "second": {
                    "dataset":
                        second["dataset"],

                    "split":
                        second["split"],

                    "file":
                        second["path"],
                },
            }

            candidates.append(
                pair
            )

            distance_counts[
                str(distance)
            ] += 1

            splits = {
                first["split"],
                second["split"],
            }

            if (
                "train" in splits
                and "test" in splits
            ):
                train_test_candidates.append(
                    pair
                )

        if index % 250 == 0:
            print(
                f"  compared "
                f"{index}/{len(ntut)} "
                f"NTUT images"
            )

    candidates.sort(
        key=lambda item:
            item["distance"]
    )

    train_test_candidates.sort(
        key=lambda item:
            item["distance"]
    )

    report = {
        "method":
            "64-bit perceptual hash",

        "maximum_hamming_distance":
            MAX_DISTANCE,

        "ntut_images":
            len(ntut),

        "small_object_images":
            len(small),

        "comparisons":
            comparisons,

        "candidate_pairs":
            len(candidates),

        "train_test_candidate_pairs":
            len(train_test_candidates),

        "distance_distribution":
            distance_counts,

        "candidates":
            candidates,

        "train_test_candidates":
            train_test_candidates,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open(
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
    print("RESULT")
    print("=" * 72)

    print(
        "Candidate near-duplicate pairs:",
        len(candidates),
    )

    print(
        "TRAIN <-> TEST candidates:",
        len(train_test_candidates),
    )

    print()
    print("Distance distribution:")

    for distance in range(
        MAX_DISTANCE + 1
    ):
        print(
            f"  distance {distance}: "
            f"{distance_counts[str(distance)]}"
        )

    print()
    print(
        "Report:",
        OUTPUT,
    )

    if not candidates:
        print()
        print(
            "RESULT: NO CROSS-DATASET "
            "NEAR-DUPLICATES DETECTED"
        )

    elif not train_test_candidates:
        print()
        print(
            "RESULT: CANDIDATES FOUND, "
            "BUT NO TRAIN/TEST RISK"
        )

    else:
        print()
        print(
            "RESULT: TRAIN/TEST CANDIDATES "
            "REQUIRE VISUAL REVIEW"
        )

        print()
        print(
            "Top TRAIN/TEST candidates:"
        )

        for number, pair in enumerate(
            train_test_candidates[:20],
            start=1,
        ):

            print()
            print(
                f"#{number:02d} "
                f"distance="
                f"{pair['distance']}"
            )

            print(
                "  ",
                pair["first"]["split"],
                pair["first"]["file"],
            )

            print(
                "  ",
                pair["second"]["split"],
                pair["second"]["file"],
            )


if __name__ == "__main__":
    main()