#!/usr/bin/env python3

"""
Measure how severely NTUT bounding boxes are clipped by image boundaries.

Starting from the clipping audit, the script computes the fraction of each original box
retained after clipping, assigns a severity category, produces summary statistics and
can create review visualizations. These outputs support explicit manual exclusion
decisions.
"""


from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import cv2


def percentile(
    values: list[float],
    p: float,
) -> float | None:

    """Compute a linearly interpolated percentile for a list of numeric values."""
    if not values:
        return None

    values = sorted(values)

    index = (
        len(values) - 1
    ) * p

    low = int(index)

    high = min(
        low + 1,
        len(values) - 1,
    )

    if low == high:
        return values[low]

    fraction = (
        index - low
    )

    return (
        values[low]
        * (1 - fraction)
        + values[high]
        * fraction
    )


def calculate_retained_fraction(
    bbox: list[float],
    image_size: list[int],
) -> dict:

    """Measure how much of a source box remains after clipping to image bounds."""
    xmin, ymin, xmax, ymax = bbox

    width, height = image_size

    original_width = (
        xmax - xmin
    )

    original_height = (
        ymax - ymin
    )

    if (
        original_width <= 0
        or original_height <= 0
    ):
        return {
            "valid": False
        }

    original_area = (
        original_width
        * original_height
    )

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

    clipped_width = max(
        0.0,
        clipped_xmax
        - clipped_xmin,
    )

    clipped_height = max(
        0.0,
        clipped_ymax
        - clipped_ymin,
    )

    clipped_area = (
        clipped_width
        * clipped_height
    )

    retained_fraction = (
        clipped_area
        / original_area
    )

    removed_fraction = (
        1.0
        - retained_fraction
    )

    return {
        "valid": True,

        "original_area":
            original_area,

        "clipped_area":
            clipped_area,

        "retained_fraction":
            retained_fraction,

        "removed_fraction":
            removed_fraction,

        "clipped_bbox_xyxy": [
            clipped_xmin,
            clipped_ymin,
            clipped_xmax,
            clipped_ymax,
        ],
    }


def severity(
    retained_fraction: float,
) -> str:

    """Map retained box fraction to a human-review severity category."""
    if retained_fraction >= 0.90:
        return "minor"

    if retained_fraction >= 0.70:
        return "moderate"

    if retained_fraction >= 0.50:
        return "major"

    return "severe"


def draw_visual(
    record: dict,
    destination: Path,
) -> bool:

    """Render one clipping case as a visual aid for manual validation."""
    image = cv2.imread(
        record["image_path"]
    )

    if image is None:
        return False

    height, width = (
        image.shape[:2]
    )

    (
        xmin,
        ymin,
        xmax,
        ymax,
    ) = record[
        "clipped_bbox_xyxy"
    ]

    x1 = max(
        0,
        min(
            width - 1,
            int(round(xmin)),
        ),
    )

    y1 = max(
        0,
        min(
            height - 1,
            int(round(ymin)),
        ),
    )

    x2 = max(
        0,
        min(
            width - 1,
            int(round(xmax)),
        ),
    )

    y2 = max(
        0,
        min(
            height - 1,
            int(round(ymax)),
        ),
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        4,
    )

    retained_percent = (
        record[
            "retained_fraction"
        ]
        * 100.0
    )

    removed_percent = (
        record[
            "removed_fraction"
        ]
        * 100.0
    )

    lines = [
        (
            f"{record['sequence']} "
            f"{record['severity'].upper()}"
        ),
        (
            f"retained="
            f"{retained_percent:.1f}% "
            f"removed="
            f"{removed_percent:.1f}%"
        ),
        (
            f"overshoot="
            f"{record['overshoot_px']['max']:.1f}px"
        ),
        (
            "labels="
            + ",".join(
                record["labels"]
            )
        ),
    ]

    y = 45

    for text in lines:

        cv2.putText(
            image,
            text,
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

        y += 45

    success = cv2.imwrite(
        str(destination),
        image,
    )

    return success


def main() -> None:

    """Summarize NTUT clipping severity and generate optional review artifacts."""
    parser = argparse.ArgumentParser(
        description=(
            "Measure how much of each "
            "out-of-bounds NTUT bbox remains "
            "after clipping."
        )
    )

    parser.add_argument(
        "clipping_report",
        type=Path,
        help=(
            "Path to clipping_report.json"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/inspection/"
            "ntut_clipping_severity"
        ),
    )

    parser.add_argument(
        "--visuals",
        type=int,
        default=40,
        help=(
            "Number of worst cases "
            "to render."
        ),
    )

    args = parser.parse_args()

    report_path = (
        args.clipping_report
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

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        records = json.load(file)

    analyzed = []

    severity_counts = Counter()
    sequence_counts = Counter()
    severe_by_sequence = Counter()

    retained_values = []

    for record in records:

        result = (
            calculate_retained_fraction(
                record[
                    "original_bbox"
                ],
                record[
                    "image_size"
                ],
            )
        )

        if not result[
            "valid"
        ]:
            continue

        retained = (
            result[
                "retained_fraction"
            ]
        )

        level = severity(
            retained
        )

        enriched = {
            **record,
            **result,
            "severity":
                level,
        }

        analyzed.append(
            enriched
        )

        retained_values.append(
            retained
        )

        severity_counts[
            level
        ] += 1

        sequence_counts[
            record["sequence"]
        ] += 1

        if level == "severe":

            severe_by_sequence[
                record["sequence"]
            ] += 1

    # Worst retained fraction first.
    analyzed.sort(
        key=lambda item:
            item[
                "retained_fraction"
            ]
    )

    print()
    print("=" * 72)
    print(
        "NTUT CLIPPING SEVERITY AUDIT"
    )
    print("=" * 72)

    print(
        f"Clipped boxes analyzed: "
        f"{len(analyzed)}"
    )

    print()
    print("Severity:")

    for level in (
        "minor",
        "moderate",
        "major",
        "severe",
    ):

        count = (
            severity_counts[
                level
            ]
        )

        percentage = (
            100.0
            * count
            / len(analyzed)
            if analyzed
            else 0
        )

        print(
            f"  {level:<10} "
            f"{count:>4} "
            f"({percentage:6.2f}%)"
        )

    if retained_values:

        print()
        print(
            "Retained bbox fraction:"
        )

        print(
            "  minimum: "
            f"{min(retained_values) * 100:.2f}%"
        )

        print(
            "  p05:     "
            f"{percentile(retained_values, 0.05) * 100:.2f}%"
        )

        print(
            "  median:  "
            f"{statistics.median(retained_values) * 100:.2f}%"
        )

        print(
            "  p95:     "
            f"{percentile(retained_values, 0.95) * 100:.2f}%"
        )

    print()
    print(
        "Clipped boxes by sequence:"
    )

    for sequence, count in sorted(
        sequence_counts.items()
    ):

        print(
            f"  {sequence:<12} "
            f"{count}"
        )

    print()
    print(
        "SEVERE boxes "
        "(<50% bbox retained):"
    )

    if not severe_by_sequence:

        print(
            "  none"
        )

    else:

        for sequence, count in sorted(
            severe_by_sequence.items()
        ):

            print(
                f"  {sequence:<12} "
                f"{count}"
            )

    print()
    print(
        "20 worst cases:"
    )

    for record in (
        analyzed[:20]
    ):

        print(
            "  "
            f"{record['sequence']} | "
            f"{record['image']} | "
            f"retained="
            f"{record['retained_fraction'] * 100:.1f}% | "
            f"overshoot="
            f"{record['overshoot_px']['max']:.1f}px | "
            f"{record['labels']}"
        )

    output_report = (
        output
        / "severity_report.json"
    )

    with output_report.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            analyzed,
            file,
            indent=2,
            ensure_ascii=False,
        )

    visual_dir = (
        output
        / "worst_visuals"
    )

    visual_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, record in enumerate(
        analyzed[
            :args.visuals
        ],
        start=1,
    ):

        filename = (
            f"{index:03d}_"
            f"{record['severity']}_"
            f"{record['sequence']}_"
            f"{record['image']}"
        )

        destination = (
            visual_dir
            / filename
        )

        draw_visual(
            record,
            destination,
        )

    print()
    print(
        f"Report: {output_report}"
    )

    print(
        f"Worst visuals: "
        f"{visual_dir}"
    )


if __name__ == "__main__":
    main()