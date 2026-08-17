#!/usr/bin/env python3

"""
YOLOX experiment configuration for MOOSE UAV Human Detection — EXP01.

This file defines the exact model and training configuration used for
the first MOOSE aerial-person fine-tuning experiment.

Main characteristics:

- YOLOX-S architecture;
- one detection class: person;
- fixed 640 x 640 training and evaluation resolution;
- MOOSE v1 COCO-format dataset;
- 300 training epochs;
- YOLOX warm-cosine learning-rate schedule;
- Mosaic and MixUp augmentation;
- final 15-epoch no-augmentation phase;
- EMA enabled;
- COCO evaluation confidence = 0.01;
- NMS IoU threshold = 0.65.

The dataset location is intentionally configurable through MOOSE_DATA_DIR
so this experiment file remains portable across local, Kaggle and other
training environments.

Important reproducibility note:
The original EXP01 run did not explicitly use a fixed random seed.
"""

import os
from pathlib import Path

from yolox.exp import Exp as MyExp


# ============================================================
# PROJECT PATHS
# ============================================================

# Resolve the repository root from this configuration file instead of
# relying on the shell's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default prepared MOOSE v1 COCO dataset location.
DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "moose_v1_coco"
)


class Exp(MyExp):
    """
    YOLOX-S configuration used for the MOOSE EXP01 training run.

    This class extends the official YOLOX experiment configuration and
    overrides only the parameters required by this project.
    """

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Experiment identity
        # ----------------------------------------------------

        self.exp_name = "moose_yolox_s_640_exp01"

        # EXP01 was originally trained without an explicitly fixed
        # random seed. This is preserved here rather than pretending
        # that the historical run was fully deterministic.
        self.seed = None

        # ----------------------------------------------------
        # Model — YOLOX-S
        # ----------------------------------------------------

        # MOOSE is a single-class detector.
        self.num_classes = 1

        # Official YOLOX-S architecture scaling factors.
        self.depth = 0.33
        self.width = 0.50
        self.act = "silu"

        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        # Portable dataset location.
        #
        # Default repository layout:
        #
        # datasets/processed/moose_v1_coco/
        #
        # A different location can be supplied without editing this
        # experiment file:
        #
        # export MOOSE_DATA_DIR=/absolute/path/to/moose_v1_coco
        self.data_dir = os.environ.get(
            "MOOSE_DATA_DIR",
            str(DEFAULT_DATA_DIR),
        )

        # COCO annotation files expected inside data_dir.
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        self.data_num_workers = 4

        # ----------------------------------------------------
        # Input resolution
        # ----------------------------------------------------

        self.input_size = (640, 640)
        self.test_size = (640, 640)

        # EXP01 was trained at a fixed 640 x 640 resolution.
        #
        # Setting this to zero disables the usual YOLOX multi-scale
        # training variation around input_size.
        self.multiscale_range = 0

        # ----------------------------------------------------
        # Data augmentation
        # ----------------------------------------------------

        # Mosaic, MixUp and HSV augmentation were fully enabled during
        # the augmentation phase of EXP01.
        self.mosaic_prob = 1.0
        self.mixup_prob = 1.0
        self.hsv_prob = 1.0

        # Horizontal flipping is applied probabilistically.
        self.flip_prob = 0.5

        # Geometric augmentation parameters.
        self.degrees = 10.0
        self.translate = 0.1

        self.mosaic_scale = (
            0.1,
            2.0,
        )

        self.enable_mixup = True

        self.mixup_scale = (
            0.5,
            1.5,
        )

        self.shear = 2.0

        # ----------------------------------------------------
        # Optimization / training schedule
        # ----------------------------------------------------

        self.warmup_epochs = 5
        self.max_epoch = 300

        self.warmup_lr = 0.0

        # YOLOX scales the effective learning rate from this
        # per-image reference value according to batch size.
        self.basic_lr_per_img = (
            0.01 / 64.0
        )

        self.scheduler = "yoloxwarmcos"

        # The last 15 epochs disable the strongest augmentations.
        # This corresponds to the standard YOLOX no-augmentation phase.
        self.no_aug_epochs = 15

        self.min_lr_ratio = 0.05

        # Exponential Moving Average weights are maintained throughout
        # training and used by the YOLOX training pipeline.
        self.ema = True

        self.weight_decay = 5e-4
        self.momentum = 0.9

        # ----------------------------------------------------
        # Logging / validation cadence
        # ----------------------------------------------------

        self.print_interval = 20
        self.eval_interval = 10

        # Only necessary checkpoints are retained rather than keeping
        # one checkpoint for every historical evaluation.
        self.save_history_ckpt = False

        # ----------------------------------------------------
        # Evaluation protocol
        # ----------------------------------------------------

        # 0.01 is intentionally low because COCO AP evaluation requires
        # a broad set of candidate detections.
        #
        # This must not be interpreted as the recommended operational
        # deployment confidence threshold.
        self.test_conf = 0.01

        # Non-Maximum Suppression IoU threshold used by EXP01 evaluation.
        self.nmsthre = 0.65