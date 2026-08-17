#!/usr/bin/env python3

"""
Portable launcher for MOOSE YOLOX-S training.

This script wraps the official YOLOX training entry point instead of
duplicating the YOLOX training implementation.

Its main purpose is to make the MOOSE EXP01 training procedure portable:
- no hard-coded Kaggle paths;
- configurable YOLOX repository location;
- configurable dataset location;
- reproducible experiment configuration;
- support for checkpoint resume;
- compatibility workaround for newer PyTorch versions.

The actual model architecture, augmentation policy, optimizer schedule,
evaluation parameters and number of epochs are defined in:

    configs/moose_yolox_s_640_exp01.py

Example:

python training/train_yolox.py \
    --yolox-root ~/YOLOX \
    --data-dir datasets/processed/moose_v1_coco \
    --checkpoint /path/to/yolox_s_coco.pth

Resume:

python training/train_yolox.py \
    --yolox-root ~/YOLOX \
    --data-dir datasets/processed/moose_v1_coco \
    --checkpoint artifacts/private/latest_ckpt.pth \
    --resume
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

# Repository root. Using the script location rather than the current
# working directory makes the launcher usable from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXP_FILE = (
    PROJECT_ROOT
    / "configs"
    / "moose_yolox_s_640_exp01.py"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
)


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    """Parse command-line options for the portable YOLOX launcher."""

    parser = argparse.ArgumentParser(
        description=(
            "Train YOLOX-S EXP01 for MOOSE UAV human detection."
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
        "--data-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "datasets"
            / "processed"
            / "moose_v1_coco"
        ),
        help="Path to the prepared MOOSE COCO dataset.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help=(
            "Initial COCO checkpoint or checkpoint used to resume."
        ),
    )

    parser.add_argument(
        "--exp-file",
        type=Path,
        default=DEFAULT_EXP_FILE,
        help="YOLOX experiment configuration.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Training output directory.",
    )

    parser.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Number of GPUs. EXP01 used 1.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Total batch size. EXP01 used 8.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=(
            "Optional override for data workers. "
            "Default is defined in the experiment config."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from --checkpoint.",
    )

    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help=(
            "Disable FP16 training. EXP01 used FP16 on an NVIDIA T4."
        ),
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Disable the YOLOX RAM dataset cache. "
            "EXP01 used RAM caching."
        ),
    )

    parser.add_argument(
        "--logger",
        default="tensorboard",
        choices=[
            "tensorboard",
            "wandb",
        ],
        help="YOLOX logger.",
    )

    return parser.parse_args()


# ============================================================
# PATH VALIDATION
# ============================================================

def resolve_path(path):
    """
    Expand '~' and convert a path to an absolute canonical path.
    """

    return path.expanduser().resolve()


def validate_paths(args):
    """
    Resolve and validate all external files required for training.

    The YOLOX repository is kept outside this project so that this
    repository does not vendor or modify the upstream implementation.
    """

    if args.yolox_root is None:
        raise SystemExit(
            "ERROR: YOLOX repository not specified.\n"
            "Use --yolox-root /path/to/YOLOX "
            "or set YOLOX_ROOT."
        )

    args.yolox_root = resolve_path(
        Path(args.yolox_root)
    )

    args.data_dir = resolve_path(
        args.data_dir
    )

    args.checkpoint = resolve_path(
        args.checkpoint
    )

    args.exp_file = resolve_path(
        args.exp_file
    )

    args.output_dir = resolve_path(
        args.output_dir
    )

    # Reuse the official YOLOX training entry point instead of
    # maintaining a project-specific copy of the trainer.
    train_script = (
        args.yolox_root
        / "tools"
        / "train.py"
    )

    if not train_script.exists():
        raise SystemExit(
            f"ERROR: YOLOX train.py not found:\n"
            f"{train_script}"
        )

    if not args.exp_file.exists():
        raise SystemExit(
            f"ERROR: experiment file not found:\n"
            f"{args.exp_file}"
        )

    if not args.data_dir.exists():
        raise SystemExit(
            f"ERROR: dataset directory not found:\n"
            f"{args.data_dir}"
        )

    if not args.checkpoint.exists():
        raise SystemExit(
            f"ERROR: checkpoint not found:\n"
            f"{args.checkpoint}"
        )

    return train_script


# ============================================================
# YOLOX COMMAND CONSTRUCTION
# ============================================================

def build_command(args, train_script):
    """
    Build the official YOLOX training command for EXP01.

    Parameters that belong to the model experiment itself remain in the
    experiment configuration file. This wrapper only provides runtime
    options such as devices, batch size, checkpoint and output path.
    """

    command = [
        sys.executable,
        "-u",
        str(train_script),

        "-f",
        str(args.exp_file),

        "-d",
        str(args.devices),

        "-b",
        str(args.batch_size),

        "-c",
        str(args.checkpoint),

        "--logger",
        args.logger,
    ]

    # EXP01 was trained with mixed-precision inference/training enabled.
    # It can be disabled explicitly for unsupported hardware.
    if not args.no_fp16:
        command.append(
            "--fp16"
        )

    # The original training run cached the prepared dataset in RAM to
    # reduce repeated disk I/O during the long training campaign.
    if not args.no_cache:
        command.extend(
            [
                "--cache",
                "ram",
            ]
        )

    if args.resume:
        command.append(
            "--resume"
        )

    # YOLOX supports experiment attributes as command-line overrides.
    # Keeping output_dir here avoids embedding machine-specific output
    # locations inside the experiment configuration itself.
    command.extend(
        [
            "output_dir",
            str(args.output_dir),
        ]
    )

    if args.workers is not None:
        command.extend(
            [
                "data_num_workers",
                str(args.workers),
            ]
        )

    return command


# ============================================================
# MAIN
# ============================================================

def main():
    """Validate the environment and launch the official YOLOX trainer."""

    args = parse_args()

    train_script = validate_paths(
        args
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Start from the user's current environment so CUDA, virtual
    # environment and other runtime variables are preserved.
    env = os.environ.copy()

    # The portable EXP01 configuration reads this variable instead of
    # relying on a Kaggle-specific or developer-specific absolute path.
    env["MOOSE_DATA_DIR"] = str(
        args.data_dir
    )

    # Add the external YOLOX source tree to PYTHONPATH. This allows the
    # experiment file to import yolox.* without installing a second copy
    # into this repository.
    current_pythonpath = env.get(
        "PYTHONPATH",
        "",
    )

    env["PYTHONPATH"] = (
        str(args.yolox_root)
        if not current_pythonpath
        else (
            str(args.yolox_root)
            + os.pathsep
            + current_pythonpath
        )
    )

    # The YOLOX revision used for EXP01 predates the PyTorch 2.6 change
    # that made weights_only=True the default for torch.load().
    #
    # EXP01 checkpoints were created by the trusted YOLOX training
    # pipeline, so this compatibility flag restores the legacy loading
    # behavior required to resume those checkpoints.
    env[
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    ] = "1"

    command = build_command(
        args,
        train_script,
    )

    # Print the effective runtime configuration before launching the
    # subprocess. This makes saved terminal logs easier to audit.
    print("=" * 72)
    print("MOOSE YOLOX TRAINING")
    print("=" * 72)

    print(
        "YOLOX root :",
        args.yolox_root,
    )

    print(
        "Experiment :",
        args.exp_file,
    )

    print(
        "Dataset    :",
        args.data_dir,
    )

    print(
        "Checkpoint :",
        args.checkpoint,
    )

    print(
        "Output     :",
        args.output_dir,
    )

    print(
        "GPUs       :",
        args.devices,
    )

    print(
        "Batch size :",
        args.batch_size,
    )

    print(
        "FP16       :",
        not args.no_fp16,
    )

    print(
        "RAM cache  :",
        not args.no_cache,
    )

    print(
        "Resume     :",
        args.resume,
    )

    print()
    print("Command:")

    print(
        " ".join(
            str(part)
            for part in command
        )
    )

    print("=" * 72)

    # check=True propagates a non-zero YOLOX exit status instead of
    # silently reporting a failed training process as successful.
    subprocess.run(
        command,
        cwd=args.yolox_root,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()