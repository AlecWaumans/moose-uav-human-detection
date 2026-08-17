#!/usr/bin/env python3

"""
Compute operational Precision / Recall / F1 for person detection.

This script analyzes already-generated COCO-format predictions.
It does NOT run neural-network inference and it does NOT compute COCO AP.

Its purpose is to answer an operational question that AP alone does not:

    At a given confidence threshold, how many real people are detected,
    how many people are missed, and how many false detections remain?

Matching protocol
-----------------

For every image:

1. predictions below the selected confidence threshold are discarded;
2. remaining predictions are processed from highest to lowest confidence;
3. each prediction is matched to the unmatched ground-truth box with the
   highest IoU;
4. a match is accepted only if IoU >= the configured IoU threshold;
5. each ground-truth person can be matched at most once.

This produces:

    TP = correctly matched detections
    FP = unmatched predictions
    FN = unmatched ground-truth people

From these counts:

    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    F1        = harmonic mean of precision and recall

The default MOOSE operational analysis uses IoU >= 0.50 and sweeps
confidence thresholds from 0.01 to 0.50.

Important:
This metric complements COCO AP; it does not replace it.

Example:

python evaluation/precision_recall_sweep.py \
    --annotations path/to/instances_val2017.json \
    --predictions path/to/exp01_predictions.json \
    --name ntut_val
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

# Resolve output paths relative to the repository rather than the
# current shell directory, making the script portable.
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
    """Parse the operational evaluation configuration."""

    parser = argparse.ArgumentParser(
        description=(
            "Compute Precision / Recall / F1 over confidence thresholds."
        )
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="COCO ground-truth annotation JSON.",
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="COCO prediction JSON.",
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Dataset/evaluation name.",
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="IoU matching threshold. Default: 0.50.",
    )

    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[
            0.01,
            0.03,
            0.05,
            0.10,
            0.20,
            0.30,
            0.40,
            0.50,
        ],
        help="Confidence thresholds to evaluate.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory.",
    )

    return parser.parse_args()


# ============================================================
# BOUNDING-BOX HELPERS
# ============================================================

def xywh_to_xyxy(box):
    """
    Convert a COCO bounding box from [x, y, width, height]
    to corner coordinates [x1, y1, x2, y2].

    Using one internal representation simplifies repeated IoU
    computations during the confidence sweep.
    """

    x, y, width, height = box

    return np.array(
        [
            float(x),
            float(y),
            float(x + width),
            float(y + height),
        ],
        dtype=np.float64,
    )


def compute_iou(box_a, box_b):
    """
    Compute Intersection over Union between two XYXY boxes.

    IoU = intersection_area / union_area

    A value of:
        0.0 means no overlap;
        1.0 means identical boxes.
    """

    # Coordinates of the intersection rectangle.
    x1 = max(
        box_a[0],
        box_b[0],
    )

    y1 = max(
        box_a[1],
        box_b[1],
    )

    x2 = min(
        box_a[2],
        box_b[2],
    )

    y2 = min(
        box_a[3],
        box_b[3],
    )

    intersection_width = max(
        0.0,
        x2 - x1,
    )

    intersection_height = max(
        0.0,
        y2 - y1,
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    area_a = max(
        0.0,
        box_a[2] - box_a[0],
    ) * max(
        0.0,
        box_a[3] - box_a[1],
    )

    area_b = max(
        0.0,
        box_b[2] - box_b[0],
    ) * max(
        0.0,
        box_b[3] - box_b[1],
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    # Protect against malformed or zero-area boxes.
    if union <= 0:
        return 0.0

    return (
        intersection
        / union
    )


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

def evaluate_threshold(
    image_ids,
    gt_by_image,
    pred_by_image,
    confidence,
    iou_threshold,
):
    """
    Evaluate one confidence threshold over the complete dataset.

    Matching is performed independently for every image.

    Predictions are processed from highest to lowest confidence.
    Each prediction is greedily assigned to the currently-unmatched
    ground-truth box with the highest IoU.

    Each ground-truth person can therefore produce at most one TP.

    This is intentionally a simple operational matching protocol and
    should not be confused with the multi-IoU COCO AP procedure.
    """

    true_positive = 0
    false_positive = 0
    false_negative = 0

    for image_id in image_ids:
        gt_boxes = gt_by_image[
            image_id
        ]

        # Confidence thresholding is applied before matching.
        predictions = [
            pred
            for pred in pred_by_image[
                image_id
            ]
            if pred["score"] >= confidence
        ]

        # Higher-confidence detections get the first opportunity to
        # claim a ground-truth person.
        predictions.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        # Store GT indices already assigned to a prediction.
        # This prevents multiple detections from being counted as
        # multiple true positives for the same real person.
        matched_gt = set()

        for prediction in predictions:
            best_iou = 0.0
            best_gt_index = None

            # Find the best currently-unmatched GT candidate.
            for gt_index, gt_box in enumerate(
                gt_boxes
            ):
                if gt_index in matched_gt:
                    continue

                current_iou = compute_iou(
                    prediction["box"],
                    gt_box,
                )

                if current_iou > best_iou:
                    best_iou = current_iou
                    best_gt_index = gt_index

            # A prediction becomes a TP only if its best available
            # ground-truth match satisfies the configured IoU threshold.
            if (
                best_gt_index is not None
                and best_iou >= iou_threshold
            ):
                true_positive += 1

                matched_gt.add(
                    best_gt_index
                )

            else:
                # This includes duplicates around an already-matched
                # person as well as detections on background objects.
                false_positive += 1

        # Any ground-truth person left unmatched is a false negative.
        false_negative += (
            len(gt_boxes)
            - len(matched_gt)
        )

    # Precision answers:
    # "Of all detections produced, how many were correct?"
    precision = (
        true_positive
        / (
            true_positive
            + false_positive
        )
        if (
            true_positive
            + false_positive
        ) > 0
        else 0.0
    )

    # Recall answers:
    # "Of all real people present, how many were detected?"
    recall = (
        true_positive
        / (
            true_positive
            + false_negative
        )
        if (
            true_positive
            + false_negative
        ) > 0
        else 0.0
    )

    # F1 summarizes the precision/recall balance using their
    # harmonic mean.
    f1 = (
        2.0
        * precision
        * recall
        / (
            precision
            + recall
        )
        if (
            precision
            + recall
        ) > 0
        else 0.0
    )

    return {
        "confidence":
            confidence,

        "TP":
            true_positive,

        "FP":
            false_positive,

        "FN":
            false_negative,

        "precision":
            precision,

        "recall":
            recall,

        "F1":
            f1,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    """Load COCO data, perform the threshold sweep and save the results."""

    args = parse_args()

    annotations_path = (
        args.annotations
        .expanduser()
        .resolve()
    )

    predictions_path = (
        args.predictions
        .expanduser()
        .resolve()
    )

    output_dir = (
        args.output_dir
        .expanduser()
        .resolve()
    )

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    if not annotations_path.exists():
        raise SystemExit(
            f"ERROR: annotations not found:\n"
            f"{annotations_path}"
        )

    if not predictions_path.exists():
        raise SystemExit(
            f"ERROR: predictions not found:\n"
            f"{predictions_path}"
        )

    if not 0.0 < args.iou <= 1.0:
        raise SystemExit(
            "ERROR: --iou must be in ]0, 1]."
        )

    for threshold in args.thresholds:
        if not 0.0 <= threshold <= 1.0:
            raise SystemExit(
                "ERROR: confidence thresholds "
                "must be between 0 and 1."
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load COCO ground truth and detector predictions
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
        predictions_path,
        "r",
        encoding="utf-8",
    ) as file:
        predictions = json.load(
            file
        )

    # Group data by image once. This avoids repeatedly scanning the
    # complete JSON files for every confidence threshold.
    gt_by_image = defaultdict(
        list
    )

    pred_by_image = defaultdict(
        list
    )

    # The MOOSE evaluation JSON contains person annotations.
    # Convert them to XYXY once so all subsequent IoU operations use
    # the same representation.
    for annotation in ground_truth[
        "annotations"
    ]:
        gt_by_image[
            int(
                annotation[
                    "image_id"
                ]
            )
        ].append(
            xywh_to_xyxy(
                annotation[
                    "bbox"
                ]
            )
        )

    # Predictions generated by evaluate_detector.py have already been
    # filtered to the person class, so only boxes and confidence scores
    # are needed for this operational threshold analysis.
    for prediction in predictions:
        pred_by_image[
            int(
                prediction[
                    "image_id"
                ]
            )
        ].append(
            {
                "box":
                    xywh_to_xyxy(
                        prediction[
                            "bbox"
                        ]
                    ),

                "score":
                    float(
                        prediction[
                            "score"
                        ]
                    ),
            }
        )

    # Evaluate every image listed in the ground-truth COCO file,
    # including images containing no predictions.
    image_ids = [
        int(image["id"])
        for image in ground_truth[
            "images"
        ]
    ]

    total_gt = len(
        ground_truth[
            "annotations"
        ]
    )

    # --------------------------------------------------------
    # Confidence sweep
    # --------------------------------------------------------

    rows = []

    for threshold in args.thresholds:
        metrics = evaluate_threshold(
            image_ids=image_ids,
            gt_by_image=gt_by_image,
            pred_by_image=pred_by_image,
            confidence=threshold,
            iou_threshold=args.iou,
        )

        # Add experiment metadata so the generated CSV remains
        # self-describing when combined with other evaluation results.
        metrics[
            "dataset"
        ] = args.name

        metrics[
            "IoU"
        ] = args.iou

        metrics[
            "GT_persons"
        ] = total_gt

        rows.append(
            metrics
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    output_file = (
        output_dir
        / (
            f"{args.name}_"
            "precision_recall.csv"
        )
    )

    fieldnames = [
        "dataset",
        "confidence",
        "IoU",
        "GT_persons",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "F1",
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
    # Human-readable summary
    # --------------------------------------------------------

    print("=" * 94)
    print(
        f"OPERATIONAL PERSON DETECTION — "
        f"IoU >= {args.iou:.2f}"
    )
    print("=" * 94)

    print(
        f"{'dataset':20s} "
        f"{'conf':>6s} "
        f"{'TP':>7s} "
        f"{'FP':>7s} "
        f"{'FN':>7s} "
        f"{'precision':>10s} "
        f"{'recall':>8s} "
        f"{'F1':>8s}"
    )

    for row in rows:
        print(
            f"{row['dataset']:20s} "
            f"{row['confidence']:6.2f} "
            f"{row['TP']:7d} "
            f"{row['FP']:7d} "
            f"{row['FN']:7d} "
            f"{row['precision'] * 100:9.1f}% "
            f"{row['recall'] * 100:7.1f}% "
            f"{row['F1'] * 100:7.1f}%"
        )

    print()
    print(
        "Saved:",
        output_file,
    )


if __name__ == "__main__":
    main()