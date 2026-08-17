#!/usr/bin/env python3

"""
Analyze NTUT frozen-test performance sequence by sequence.

This script compares two already-generated COCO prediction files:

1. the official COCO-pretrained YOLOX-S baseline;
2. the fine-tuned MOOSE YOLOX-S EXP01 model.

No neural-network inference is performed here.

Why sequence-level analysis matters
-----------------------------------

A single aggregate test metric can hide large domain differences between
independent UAV sequences.

For NTUT, the frozen test contains sequences such as:

    Drone_004
    Drone_014
    Drone_024
    Drone_050

Each sequence corresponds to a distinct acquisition domain and may differ
in person scale, density, illumination, viewpoint and scene appearance.

The script therefore evaluates each sequence independently with the
official COCO bbox metrics.

This analysis is post-hoc diagnostic work. The frozen test sequences are
not used to select the EXP01 checkpoint or tune training hyperparameters.

Example:

python evaluation/analyze_ntut_sequences.py \
    --annotations path/to/instances_test2017.json \
    --baseline-predictions baseline_predictions.json \
    --finetuned-predictions exp01_predictions.json
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ============================================================
# PROJECT PATHS
# ============================================================

# Resolve output paths relative to the repository rather than the
# current shell directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
)


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    """Parse NTUT sequence-analysis inputs."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline and fine-tuned predictions "
            "for each NTUT source sequence."
        )
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="NTUT COCO ground-truth JSON.",
    )

    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        required=True,
        help="COCO baseline prediction JSON.",
    )

    parser.add_argument(
        "--finetuned-predictions",
        type=Path,
        required=True,
        help="Fine-tuned model prediction JSON.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory.",
    )

    return parser.parse_args()


# ============================================================
# HELPERS
# ============================================================

def resolve(path):
    """Expand '~' and convert a path to an absolute path."""

    return (
        Path(path)
        .expanduser()
        .resolve()
    )


def extract_sequence(file_name):
    """
    Extract the NTUT source-sequence identifier from an image path.

    Expected sequence identifiers follow the form:

        Drone_004
        Drone_014
        ...

    Sequence membership is derived from the original file name rather
    than inferred from image IDs.
    """

    match = re.search(
        r"(Drone_\d+)",
        file_name,
    )

    if match is None:
        raise RuntimeError(
            f"Cannot extract NTUT sequence from:\n"
            f"{file_name}"
        )

    return match.group(1)


def evaluate_subset(
    coco_gt,
    predictions,
    image_ids,
    category_id,
):
    """
    Run official COCO bbox evaluation on one NTUT sequence.

    The global COCO ground-truth object is reused, but `imgIds` limits
    the evaluator to exactly the images belonging to the requested
    source sequence.

    The evaluation is also explicitly restricted to the `person`
    category.

    If a detector produced no predictions for the sequence, operational
    performance is represented here as zero for the selected metrics.
    """

    if not predictions:
        return {
            "AP50_95": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "AR100": 0.0,
        }

    # COCO.loadRes accepts the already-generated prediction list and
    # constructs the corresponding detection-result COCO object.
    coco_dt = coco_gt.loadRes(
        predictions
    )

    evaluator = COCOeval(
        coco_gt,
        coco_dt,
        "bbox",
    )

    # Restrict the otherwise-global COCO object to one source sequence.
    evaluator.params.imgIds = (
        image_ids
    )

    # Only person detections participate in the comparison.
    evaluator.params.catIds = [
        category_id
    ]

    evaluator.evaluate()
    evaluator.accumulate()

    # COCOeval populates `stats` during summarize().
    evaluator.summarize()

    stats = evaluator.stats

    return {
        "AP50_95":
            float(stats[0]),

        "AP50":
            float(stats[1]),

        "AP75":
            float(stats[2]),

        "AR100":
            float(stats[8]),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    """Compare baseline and EXP01 independently for every NTUT sequence."""

    args = parse_args()

    annotations_path = resolve(
        args.annotations
    )

    baseline_path = resolve(
        args.baseline_predictions
    )

    finetuned_path = resolve(
        args.finetuned_predictions
    )

    output_dir = resolve(
        args.output_dir
    )

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

    for path in [
        annotations_path,
        baseline_path,
        finetuned_path,
    ]:
        if not path.exists():
            raise SystemExit(
                f"ERROR: file not found:\n{path}"
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load ground truth and both detector outputs
    # --------------------------------------------------------

    with open(
        annotations_path,
        "r",
        encoding="utf-8",
    ) as file:
        ground_truth = json.load(
            file
        )

    with open(
        baseline_path,
        "r",
        encoding="utf-8",
    ) as file:
        baseline_predictions = json.load(
            file
        )

    with open(
        finetuned_path,
        "r",
        encoding="utf-8",
    ) as file:
        finetuned_predictions = json.load(
            file
        )

    # --------------------------------------------------------
    # Resolve the COCO person category
    # --------------------------------------------------------

    person_categories = [
        category
        for category in ground_truth[
            "categories"
        ]
        if category[
            "name"
        ].lower() == "person"
    ]

    if len(person_categories) != 1:
        raise RuntimeError(
            "Expected exactly one category named 'person'."
        )

    # COCO category IDs belong to the dataset annotation format and
    # must not be confused with the model's zero-based class index.
    category_id = int(
        person_categories[0]["id"]
    )

    # --------------------------------------------------------
    # Build sequence → image-ID mapping
    # --------------------------------------------------------

    images_by_sequence = defaultdict(
        list
    )

    for image in ground_truth[
        "images"
    ]:
        sequence = extract_sequence(
            image[
                "file_name"
            ]
        )

        images_by_sequence[
            sequence
        ].append(
            int(
                image[
                    "id"
                ]
            )
        )

    print("=" * 72)
    print("NTUT TEST SEQUENCES")
    print("=" * 72)

    for sequence in sorted(
        images_by_sequence
    ):
        print(
            f"{sequence:12s}: "
            f"{len(images_by_sequence[sequence]):4d} images"
        )

    # --------------------------------------------------------
    # Prepare COCO ground truth
    # --------------------------------------------------------
    #
    # Some custom COCO annotation files omit optional top-level fields
    # that pycocotools may expect. Add empty defaults without modifying
    # the original source annotation file.

    gt_eval = dict(
        ground_truth
    )

    gt_eval.setdefault(
        "info",
        {},
    )

    gt_eval.setdefault(
        "licenses",
        [],
    )

    # Persist a normalized COCO file because the COCO API loads its
    # ground-truth structure from JSON.
    temporary_gt = (
        output_dir
        / "ntut_sequence_analysis_gt.json"
    )

    with open(
        temporary_gt,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            gt_eval,
            file,
        )

    coco_gt = COCO(
        str(
            temporary_gt
        )
    )

    # --------------------------------------------------------
    # Count ground-truth people per image
    # --------------------------------------------------------
    #
    # This is used only for reporting sequence composition. COCOeval
    # itself still uses the original annotation structure.

    gt_count_by_image = defaultdict(
        int
    )

    for annotation in ground_truth[
        "annotations"
    ]:
        gt_count_by_image[
            int(
                annotation[
                    "image_id"
                ]
            )
        ] += 1

    # --------------------------------------------------------
    # Evaluate each sequence independently
    # --------------------------------------------------------

    rows = []

    for sequence in sorted(
        images_by_sequence
    ):
        image_ids = images_by_sequence[
            sequence
        ]

        # A set makes repeated membership checks efficient while
        # filtering the baseline and EXP01 prediction lists.
        image_id_set = set(
            image_ids
        )

        gt_boxes = sum(
            gt_count_by_image[
                image_id
            ]
            for image_id in image_ids
        )

        # Reuse predictions generated by the generic evaluator.
        # No model inference is repeated in this script.
        baseline_subset = [
            prediction
            for prediction
            in baseline_predictions
            if int(
                prediction[
                    "image_id"
                ]
            ) in image_id_set
        ]

        finetuned_subset = [
            prediction
            for prediction
            in finetuned_predictions
            if int(
                prediction[
                    "image_id"
                ]
            ) in image_id_set
        ]

        print()
        print(
            "=" * 72
        )

        print(
            f"{sequence} — baseline"
        )

        baseline_metrics = (
            evaluate_subset(
                coco_gt=coco_gt,
                predictions=baseline_subset,
                image_ids=image_ids,
                category_id=category_id,
            )
        )

        print()
        print(
            f"{sequence} — fine-tuned"
        )

        finetuned_metrics = (
            evaluate_subset(
                coco_gt=coco_gt,
                predictions=finetuned_subset,
                image_ids=image_ids,
                category_id=category_id,
            )
        )

        # Keep both absolute metrics and deltas. The delta makes it easy
        # to see whether fine-tuning improved or degraded each domain.
        row = {
            "sequence":
                sequence,

            "images":
                len(image_ids),

            "gt_boxes":
                gt_boxes,

            "baseline_AP50_95":
                baseline_metrics[
                    "AP50_95"
                ],

            "finetuned_AP50_95":
                finetuned_metrics[
                    "AP50_95"
                ],

            "baseline_AP50":
                baseline_metrics[
                    "AP50"
                ],

            "finetuned_AP50":
                finetuned_metrics[
                    "AP50"
                ],

            "baseline_AR100":
                baseline_metrics[
                    "AR100"
                ],

            "finetuned_AR100":
                finetuned_metrics[
                    "AR100"
                ],
        }

        row[
            "delta_AP50_95"
        ] = (
            row[
                "finetuned_AP50_95"
            ]
            - row[
                "baseline_AP50_95"
            ]
        )

        row[
            "delta_AP50"
        ] = (
            row[
                "finetuned_AP50"
            ]
            - row[
                "baseline_AP50"
            ]
        )

        row[
            "delta_AR100"
        ] = (
            row[
                "finetuned_AR100"
            ]
            - row[
                "baseline_AR100"
            ]
        )

        rows.append(
            row
        )

    # --------------------------------------------------------
    # Save machine-readable results
    # --------------------------------------------------------

    output_file = (
        output_dir
        / "ntut_test_per_sequence.csv"
    )

    fieldnames = [
        "sequence",
        "images",
        "gt_boxes",
        "baseline_AP50_95",
        "finetuned_AP50_95",
        "baseline_AP50",
        "finetuned_AP50",
        "baseline_AR100",
        "finetuned_AR100",
        "delta_AP50_95",
        "delta_AP50",
        "delta_AR100",
    ]

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # --------------------------------------------------------
    # Human-readable comparison table
    # --------------------------------------------------------

    print()
    print("=" * 128)
    print("NTUT TEST — PER-SEQUENCE ANALYSIS")
    print("=" * 128)

    header = (
        f"{'sequence':10s} "
        f"{'images':>6s} "
        f"{'GT':>7s} "
        f"{'base_AP':>10s} "
        f"{'EXP01_AP':>10s} "
        f"{'base_AP50':>11s} "
        f"{'EXP01_AP50':>12s} "
        f"{'base_AR100':>11s} "
        f"{'EXP01_AR100':>12s}"
    )

    print(
        header
    )

    for row in rows:
        print(
            f"{row['sequence']:10s} "
            f"{row['images']:6d} "
            f"{row['gt_boxes']:7d} "
            f"{row['baseline_AP50_95']:10.4f} "
            f"{row['finetuned_AP50_95']:10.4f} "
            f"{row['baseline_AP50']:11.4f} "
            f"{row['finetuned_AP50']:12.4f} "
            f"{row['baseline_AR100']:11.4f} "
            f"{row['finetuned_AR100']:12.4f}"
        )

    print()
    print(
        "Saved:",
        output_file,
    )


if __name__ == "__main__":
    main()