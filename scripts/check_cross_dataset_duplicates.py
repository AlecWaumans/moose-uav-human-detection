#!/usr/bin/env python3

"""
Check MOOSE source datasets for exact cross-dataset image duplicates.

SHA-256 hashes are computed for prepared images and compared between source datasets.
Exact matches would indicate possible train/validation/test contamination when sources
are merged; the final MOOSE v1 audit found none.
"""


from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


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
    "results/inspection/cross_dataset_exact_duplicates.json"
)


def sha256_file(path: Path) -> str:
    """Compute a content hash used to identify byte-identical images."""
    hasher = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def main():
    """Hash both source datasets and report exact cross-dataset duplicate candidates."""
    hashes = defaultdict(list)

    total = 0

    print()
    print("=" * 72)
    print("CROSS-DATASET EXACT DUPLICATE CHECK")
    print("=" * 72)

    for dataset_name, dataset in DATASETS.items():

        for split_name, directory_name in dataset[
            "splits"
        ].items():

            directory = (
                dataset["root"]
                / directory_name
            )

            images = sorted(
                p
                for p in directory.iterdir()
                if p.suffix.lower()
                in {".jpg", ".jpeg", ".png"}
            )

            print(
                f"{dataset_name:<14} "
                f"{split_name:<5} : "
                f"{len(images)} images"
            )

            for index, path in enumerate(
                images,
                start=1,
            ):

                digest = sha256_file(path)

                hashes[digest].append(
                    {
                        "dataset":
                            dataset_name,

                        "split":
                            split_name,

                        "file":
                            str(path),
                    }
                )

                total += 1

                if index % 500 == 0:
                    print(
                        f"  hashed "
                        f"{index}/{len(images)}"
                    )

    exact_groups = [
        items
        for items in hashes.values()
        if len(items) > 1
    ]

    cross_dataset = []

    risky = []

    for group in exact_groups:

        datasets = {
            item["dataset"]
            for item in group
        }

        if len(datasets) < 2:
            continue

        cross_dataset.append(
            group
        )

        has_train = any(
            item["split"] == "train"
            for item in group
        )

        has_test = any(
            item["split"] == "test"
            for item in group
        )

        if has_train and has_test:
            risky.append(
                group
            )

    report = {
        "total_images_scanned":
            total,

        "all_duplicate_hash_groups":
            len(exact_groups),

        "cross_dataset_duplicate_groups":
            len(cross_dataset),

        "train_test_risk_groups":
            len(risky),

        "cross_dataset_duplicates":
            cross_dataset,

        "train_test_risks":
            risky,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT.open(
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
    print("RESULT")
    print("=" * 72)

    print(
        "Images scanned:",
        total,
    )

    print(
        "Duplicate hash groups:",
        len(exact_groups),
    )

    print(
        "Cross-dataset exact duplicates:",
        len(cross_dataset),
    )

    print(
        "TRAIN <-> TEST risk groups:",
        len(risky),
    )

    print()
    print(
        "Report:",
        OUTPUT,
    )

    if cross_dataset:

        print()
        print("CROSS-DATASET DUPLICATES")

        for number, group in enumerate(
            cross_dataset,
            start=1,
        ):

            print()
            print(
                f"Group #{number}"
            )

            for item in group:

                print(
                    f"  "
                    f"{item['dataset']:<14} "
                    f"{item['split']:<5} "
                    f"{item['file']}"
                )

    print()

    if risky:
        print(
            "RESULT: POTENTIAL EXACT DATA LEAKAGE"
        )
    else:
        print(
            "RESULT: NO EXACT CROSS-DATASET "
            "TRAIN/TEST LEAKAGE"
        )


if __name__ == "__main__":
    main()
