#!/usr/bin/env python3

"""
Evaluate a YOLOX detector on a COCO-format person-detection dataset.

This script reproduces the evaluation protocol used for MOOSE EXP01:

- official YOLOX ValTransform preprocessing;
- fixed 640 x 640 inference by default;
- confidence threshold = 0.01;
- NMS IoU threshold = 0.65;
- COCO bounding-box evaluation through pycocotools;
- evaluation of the `person` category only;
- FP32 inference.

The evaluator supports both:

1. the official COCO-pretrained YOLOX-S baseline;
2. the fine-tuned MOOSE YOLOX-S EXP01 detector.

The same evaluation code is deliberately used for both models so that
their reported metrics are directly comparable.

Generated artifacts:

    <name>_predictions.json
    <name>_gt.json
    <name>_metrics.json

Examples
--------

COCO baseline:

python evaluation/evaluate_detector.py \
    --yolox-root ~/YOLOX \
    --images-dir datasets/test/images \
    --annotations datasets/test/instances_test2017.json \
    --checkpoint /path/to/yolox_s_coco.pth \
    --exp-name yolox-s \
    --name baseline_ntut

Fine-tuned model:

python evaluation/evaluate_detector.py \
    --yolox-root ~/YOLOX \
    --images-dir datasets/test/images \
    --annotations datasets/test/instances_test2017.json \
    --checkpoint artifacts/private/yolox_s_moose_exp01_best.pth \
    --exp-file configs/moose_yolox_s_640_exp01.py \
    --name exp01_ntut
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

# Resolve paths from the repository location instead of relying on the
# current working directory. This makes the evaluator portable.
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
    """Parse evaluation configuration from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate YOLOX on a COCO-format person dataset."
        )
    )

    parser.add_argument(
        "--yolox-root",
        type=Path,
        default=os.environ.get("YOLOX_ROOT"),
        help=(
            "Path to the official YOLOX repository. "
            "Can also be set with YOLOX_ROOT."
        ),
    )

    parser.add_argument(
        "--images-dir",
        type=Path,
        required=True,
        help="Directory containing evaluation images.",
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="COCO annotation JSON file.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="YOLOX checkpoint (.pth).",
    )

    parser.add_argument(
        "--exp-file",
        type=Path,
        default=None,
        help=(
            "Custom YOLOX experiment file. "
            "Use this for MOOSE EXP01."
        ),
    )

    parser.add_argument(
        "--exp-name",
        default="yolox-s",
        help=(
            "Built-in YOLOX experiment name. "
            "Used when --exp-file is omitted."
        ),
    )

    parser.add_argument(
        "--person-class-index",
        type=int,
        default=0,
        help=(
            "Model class index corresponding to person. "
            "COCO and MOOSE both use model index 0."
        ),
    )

    parser.add_argument(
        "--test-size",
        type=int,
        default=640,
        help="Square inference resolution.",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.01,
        help="Detection confidence threshold.",
    )

    parser.add_argument(
        "--nms",
        type=float,
        default=0.65,
        help="NMS IoU threshold.",
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Evaluation name used for generated files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for predictions and metrics.",
    )

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "cpu",
            "cuda",
        ],
        default="auto",
        help="Inference device.",
    )

    return parser.parse_args()


# ============================================================
# PATH VALIDATION
# ============================================================

def resolve(path):
    """Expand '~' and convert a path to an absolute path."""

    return Path(path).expanduser().resolve()


def validate_paths(args):
    """
    Resolve and validate all external files required for evaluation.

    Heavy ML dependencies are imported only after this validation so
    obvious path errors fail quickly with a clear message.
    """

    if args.yolox_root is None:
        raise SystemExit(
            "ERROR: YOLOX repository not specified.\n"
            "Use --yolox-root /path/to/YOLOX "
            "or set YOLOX_ROOT."
        )

    args.yolox_root = resolve(
        args.yolox_root
    )

    args.images_dir = resolve(
        args.images_dir
    )

    args.annotations = resolve(
        args.annotations
    )

    args.checkpoint = resolve(
        args.checkpoint
    )

    args.output_dir = resolve(
        args.output_dir
    )

    if args.exp_file is not None:
        args.exp_file = resolve(
            args.exp_file
        )

    if not args.yolox_root.exists():
        raise SystemExit(
            f"ERROR: YOLOX repository not found:\n"
            f"{args.yolox_root}"
        )

    if not args.images_dir.exists():
        raise SystemExit(
            f"ERROR: images directory not found:\n"
            f"{args.images_dir}"
        )

    if not args.annotations.exists():
        raise SystemExit(
            f"ERROR: annotation file not found:\n"
            f"{args.annotations}"
        )

    if not args.checkpoint.exists():
        raise SystemExit(
            f"ERROR: checkpoint not found:\n"
            f"{args.checkpoint}"
        )

    if (
        args.exp_file is not None
        and not args.exp_file.exists()
    ):
        raise SystemExit(
            f"ERROR: experiment file not found:\n"
            f"{args.exp_file}"
        )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    """Run inference, convert predictions to COCO format and evaluate."""

    args = parse_args()

    validate_paths(
        args
    )

    # --------------------------------------------------------
    # Heavy dependencies
    # --------------------------------------------------------
    #
    # These imports are deliberately delayed until path validation.
    # This lets commands fail on simple configuration errors before
    # requiring the full computer-vision environment to be loaded.

    import cv2
    import torch

    from tqdm import tqdm
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # YOLOX is intentionally maintained as an external pinned
    # dependency instead of being copied into this repository.
    if str(args.yolox_root) not in sys.path:
        sys.path.insert(
            0,
            str(args.yolox_root),
        )

    from yolox.exp import get_exp
    from yolox.data.data_augment import ValTransform
    from yolox.utils import postprocess

    # --------------------------------------------------------
    # Inference device
    # --------------------------------------------------------

    if args.device == "auto":
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = torch.device(
            args.device
        )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise SystemExit(
            "ERROR: CUDA requested but unavailable."
        )

    # --------------------------------------------------------
    # YOLOX experiment
    # --------------------------------------------------------
    #
    # The custom experiment is used for the one-class MOOSE model.
    # The built-in experiment is used for the original 80-class
    # COCO YOLOX-S baseline.

    if args.exp_file is not None:
        exp = get_exp(
            str(args.exp_file),
            None,
        )
    else:
        exp = get_exp(
            exp_name=args.exp_name,
        )

    # Explicitly override evaluation settings so both baseline and
    # fine-tuned models are compared under the same protocol.
    exp.test_size = (
        args.test_size,
        args.test_size,
    )

    exp.test_conf = args.conf
    exp.nmsthre = args.nms

    # --------------------------------------------------------
    # Model loading
    # --------------------------------------------------------

    model = exp.get_model()

    # weights_only=False is explicit because the historical YOLOX
    # checkpoint format may contain more than a plain tensor mapping.
    # Checkpoints used here are assumed to come from trusted sources.
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Checkpoint does not contain a 'model' state_dict."
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model.to(
        device
    )

    # Evaluation mode disables training-only behavior such as
    # BatchNorm updates and dropout-like stochastic components.
    model.eval()

    # --------------------------------------------------------
    # COCO ground truth
    # --------------------------------------------------------

    with open(
        args.annotations,
        "r",
        encoding="utf-8",
    ) as file:
        gt_data = json.load(
            file
        )

    # Evaluation is intentionally restricted to the COCO category
    # whose semantic label is exactly "person".
    person_categories = [
        category
        for category in gt_data["categories"]
        if category["name"].lower() == "person"
    ]

    if len(person_categories) != 1:
        raise RuntimeError(
            "Expected exactly one COCO category named 'person'."
        )

    # COCO category IDs are dataset identifiers. They are distinct
    # from the model's zero-based class index.
    person_category_id = int(
        person_categories[0]["id"]
    )

    images = gt_data[
        "images"
    ]

    gt_annotations = gt_data[
        "annotations"
    ]

    # --------------------------------------------------------
    # Output artifacts
    # --------------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions_file = (
        args.output_dir
        / f"{args.name}_predictions.json"
    )

    metrics_file = (
        args.output_dir
        / f"{args.name}_metrics.json"
    )

    gt_file = (
        args.output_dir
        / f"{args.name}_gt.json"
    )

    # Some COCO APIs expect the optional `info` and `licenses`
    # sections even when they are absent from a custom dataset.
    # Add empty defaults without modifying the source annotation file.
    gt_eval = dict(
        gt_data
    )

    gt_eval.setdefault(
        "info",
        {},
    )

    gt_eval.setdefault(
        "licenses",
        [],
    )

    with open(
        gt_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            gt_eval,
            file,
        )

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------
    #
    # ValTransform reproduces the official YOLOX evaluation pipeline:
    # aspect-ratio-preserving resize, padding and tensor preparation.
    # `legacy=False` corresponds to the preprocessing used for EXP01.

    preproc = ValTransform(
        legacy=False
    )

    predictions = []

    # This timer measures network inference + YOLOX postprocess.
    # File loading, OpenCV decoding and preprocessing are deliberately
    # excluded from this specific timing figure.
    total_model_time = 0.0

    # Wall time measures the complete evaluation loop.
    wall_start = time.perf_counter()

    # --------------------------------------------------------
    # Display effective configuration
    # --------------------------------------------------------

    print("=" * 72)
    print("MOOSE YOLOX EVALUATION")
    print("=" * 72)

    print(
        "Name        :",
        args.name,
    )

    print(
        "YOLOX root  :",
        args.yolox_root,
    )

    print(
        "Images      :",
        args.images_dir,
    )

    print(
        "Annotations :",
        args.annotations,
    )

    print(
        "Checkpoint  :",
        args.checkpoint,
    )

    print(
        "Images count:",
        len(images),
    )

    print(
        "GT persons  :",
        len(gt_annotations),
    )

    print(
        "Classes     :",
        exp.num_classes,
    )

    print(
        "Person index:",
        args.person_class_index,
    )

    print(
        "Input       :",
        exp.test_size,
    )

    print(
        "Confidence  :",
        exp.test_conf,
    )

    print(
        "NMS IoU     :",
        exp.nmsthre,
    )

    print(
        "Device      :",
        device,
    )

    print("=" * 72)

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    for img_info in tqdm(
        images,
        desc=args.name,
    ):
        image_id = int(
            img_info["id"]
        )

        image_path = (
            args.images_dir
            / img_info["file_name"]
        )

        # OpenCV loads color images in BGR order, matching the
        # preprocessing convention used by the YOLOX pipeline.
        raw_img = cv2.imread(
            str(image_path)
        )

        if raw_img is None:
            raise RuntimeError(
                f"Unreadable image:\n{image_path}"
            )

        original_h, original_w = (
            raw_img.shape[:2]
        )

        # ValTransform preserves aspect ratio. The same resize ratio
        # is required later to map predicted boxes back from the
        # 640 x 640 padded model space to original image coordinates.
        ratio = min(
            args.test_size
            / original_h,
            args.test_size
            / original_w,
        )

        img, _ = preproc(
            raw_img,
            None,
            (
                args.test_size,
                args.test_size,
            ),
        )

        # EXP01 evaluation uses FP32 input and does not use autocast.
        img = (
            torch
            .from_numpy(img)
            .unsqueeze(0)
            .float()
            .to(device)
        )

        # CUDA execution is asynchronous. Synchronization immediately
        # before and after the timed region is necessary for meaningful
        # GPU inference timing.
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()

        with torch.inference_mode():
            outputs = model(
                img
            )

            # YOLOX postprocess performs confidence filtering,
            # class selection and NMS.
            outputs = postprocess(
                outputs,
                exp.num_classes,
                exp.test_conf,
                exp.nmsthre,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

        total_model_time += (
            time.perf_counter()
            - t0
        )

        output = outputs[0]

        # No prediction survived confidence filtering / NMS.
        if output is None:
            continue

        output = (
            output
            .detach()
            .cpu()
        )

        # YOLOX postprocess returns boxes in the resized/padded input
        # coordinate system. Dividing by the resize ratio maps them
        # back to the original image scale.
        boxes = (
            output[:, 0:4]
            / ratio
        )

        # YOLOX postprocess output stores objectness and selected class
        # confidence separately. Their product is the final score used
        # for the COCO prediction.
        scores = (
            output[:, 4]
            * output[:, 5]
        )

        # Column 6 contains the zero-based predicted model class.
        class_ids = (
            output[:, 6]
            .long()
        )

        # The baseline has 80 COCO classes while EXP01 has one class.
        # Filtering by model class index 0 makes both evaluations
        # explicitly person-only.
        person_mask = (
            class_ids
            == args.person_class_index
        )

        boxes = boxes[
            person_mask
        ]

        scores = scores[
            person_mask
        ]

        for box, score in zip(
            boxes,
            scores,
        ):
            x1, y1, x2, y2 = (
                box.tolist()
            )

            # Clip predictions to valid original-image boundaries
            # before converting them to COCO [x, y, width, height].
            x1 = max(
                0.0,
                min(
                    x1,
                    original_w,
                ),
            )

            x2 = max(
                0.0,
                min(
                    x2,
                    original_w,
                ),
            )

            y1 = max(
                0.0,
                min(
                    y1,
                    original_h,
                ),
            )

            y2 = max(
                0.0,
                min(
                    y2,
                    original_h,
                ),
            )

            width = (
                x2 - x1
            )

            height = (
                y2 - y1
            )

            # Degenerate boxes cannot represent valid COCO detections.
            if (
                width <= 0
                or height <= 0
            ):
                continue

            predictions.append(
                {
                    "image_id":
                        image_id,

                    # Use the dataset's COCO category ID rather than
                    # the model's internal zero-based class index.
                    "category_id":
                        person_category_id,

                    "bbox": [
                        float(x1),
                        float(y1),
                        float(width),
                        float(height),
                    ],

                    "score":
                        float(score),
                }
            )

    wall_time = (
        time.perf_counter()
        - wall_start
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    with open(
        predictions_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            predictions,
            file,
        )

    # --------------------------------------------------------
    # Official COCO evaluation
    # --------------------------------------------------------

    coco_gt = COCO(
        str(gt_file)
    )

    if not predictions:
        raise RuntimeError(
            "Model produced zero predictions. "
            "COCO evaluation cannot continue."
        )

    coco_dt = coco_gt.loadRes(
        str(predictions_file)
    )

    evaluator = COCOeval(
        coco_gt,
        coco_dt,
        "bbox",
    )

    # Explicitly evaluate only the person category and exactly the
    # images listed in the supplied frozen evaluation annotation file.
    evaluator.params.catIds = [
        person_category_id
    ]

    evaluator.params.imgIds = [
        int(img["id"])
        for img in images
    ]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # COCOeval.stats follows the official AP/AR metric ordering.
    stats = evaluator.stats

    # --------------------------------------------------------
    # Persist metrics
    # --------------------------------------------------------

    metrics = {
        "name":
            args.name,

        "images":
            len(images),

        "gt_annotations":
            len(gt_annotations),

        "predictions":
            len(predictions),

        "AP_50_95":
            float(stats[0]),

        "AP50":
            float(stats[1]),

        "AP75":
            float(stats[2]),

        "AP_small":
            float(stats[3]),

        "AP_medium":
            float(stats[4]),

        "AP_large":
            float(stats[5]),

        "AR_1":
            float(stats[6]),

        "AR_10":
            float(stats[7]),

        "AR_100":
            float(stats[8]),

        "AR_small":
            float(stats[9]),

        "AR_medium":
            float(stats[10]),

        "AR_large":
            float(stats[11]),

        # This includes the forward pass and YOLOX postprocess but not
        # disk I/O or preprocessing. It should therefore not be confused
        # with full end-to-end application latency.
        "model_postprocess_ms_per_image":
            (
                total_model_time
                / len(images)
                * 1000.0
            ),

        "wall_time_seconds":
            wall_time,

        "test_size":
            args.test_size,

        "confidence":
            args.conf,

        "nms_iou":
            args.nms,

        "person_class_index":
            args.person_class_index,
    }

    with open(
        metrics_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Human-readable summary
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("EVALUATION COMPLETE ")
    print("=" * 72)

    for key, value in metrics.items():
        if isinstance(
            value,
            float,
        ):
            print(
                f"{key:35s}: "
                f"{value:.6f}"
            )
        else:
            print(
                f"{key:35s}: "
                f"{value}"
            )

    print()
    print(
        "Predictions:",
        predictions_file,
    )

    print(
        "Metrics    :",
        metrics_file,
    )

    print("=" * 72)


if __name__ == "__main__":
    main()