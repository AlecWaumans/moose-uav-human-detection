#!/usr/bin/env python3

"""
Inspect sequence identities hidden inside Small Object Aerial Person file names.

The script infers source sequence names, groups images per original Train/Valid/Test
directory and reports overlap. This analysis motivated replacing the source-provided
image split with a sequence-aware MOOSE split.
"""


from pathlib import Path
from collections import Counter, defaultdict
import re


ROOT = Path(
    "datasets/raw/small_object_aerial_person/Images"
)

SPLITS = ["Train", "Valid", "Test"]


def infer_sequence(filename: str) -> str:
    """
    Examples:

    27_people_0050_752.jpg
        -> people_0050

    265_ppl_3_04551_crop.jpg
        -> ppl_3

    223_peoplepegia_2180.jpg
        -> peoplepegia

    461_ppl_03101_crop.jpg
        -> ppl
    """

    stem = Path(filename).stem

    # Remove dataset-specific leading image index.
    stem = re.sub(
        r"^\d+_",
        "",
        stem,
    )

    # Remove "_crop" suffix.
    stem = re.sub(
        r"_crop$",
        "",
        stem,
        flags=re.IGNORECASE,
    )

    # Remove final frame/timestamp number.
    stem = re.sub(
        r"_\d+$",
        "",
        stem,
    )

    return stem


def main():

    """Group each original split by inferred sequence and report cross-split overlap."""
    split_sequences = {}

    print()
    print("=" * 72)
    print("SMALL OBJECT AERIAL PERSON - SEQUENCE INSPECTION")
    print("=" * 72)

    for split in SPLITS:

        directory = ROOT / split

        images = sorted(
            directory.glob("*.jpg")
        )

        groups = defaultdict(list)

        for image in images:

            sequence = infer_sequence(
                image.name
            )

            groups[sequence].append(
                image.name
            )

        split_sequences[split] = set(
            groups.keys()
        )

        print()
        print(f"{split.upper()}")
        print("-" * 72)

        print(
            f"Images: {len(images)}"
        )

        print(
            f"Inferred sequences: {len(groups)}"
        )

        print()

        for sequence, names in sorted(
            groups.items(),
            key=lambda item: (
                -len(item[1]),
                item[0],
            ),
        ):

            print(
                f"  {sequence:<25} "
                f"{len(names):>5} images"
            )

            for example in names[:2]:

                print(
                    f"      {example}"
                )

    print()
    print("=" * 72)
    print("CROSS-SPLIT OVERLAP")
    print("=" * 72)

    pairs = [
        ("Train", "Valid"),
        ("Train", "Test"),
        ("Valid", "Test"),
    ]

    leakage_found = False

    for first, second in pairs:

        overlap = (
            split_sequences[first]
            & split_sequences[second]
        )

        print()
        print(
            f"{first} <-> {second}: "
            f"{len(overlap)} shared sequences"
        )

        if overlap:

            leakage_found = True

            for sequence in sorted(
                overlap
            ):

                print(
                    f"  SHARED: {sequence}"
                )

    print()
    print("=" * 72)

    if leakage_found:

        print(
            "RESULT: POTENTIAL DATA LEAKAGE"
        )

    else:

        print(
            "RESULT: NO SEQUENCE OVERLAP DETECTED"
        )

    print("=" * 72)


if __name__ == "__main__":
    main()