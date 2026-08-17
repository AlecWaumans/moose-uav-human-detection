#!/usr/bin/env python3

"""
Export MOOSE YOLOX-S EXP01 from PyTorch to ONNX.

The export intentionally stops at the raw YOLOX network output.

The following operations remain OUTSIDE the ONNX graph:

- YOLOX grid/stride decoding;
- confidence filtering;
- Non-Maximum Suppression (NMS).

This design keeps the exported model close to the neural network itself
and allows downstream runtimes to implement decoding and NMS separately.

EXP01 export contract
---------------------

Input:

    name:   images
    shape:  [1, 3, 640, 640]
    dtype:  float32
    layout: NCHW

Output:

    name:   output
    shape:  [1, 8400, 6]

ONNX opset:

    11

The six raw output values correspond to the one-class YOLOX prediction
representation before external decode/NMS processing.

The script also performs ONNX structural validation after export and
prints the resulting SHA-256 hash.

Example:

python export/export_onnx.py \
    --yolox-root ~/YOLOX \
    --checkpoint artifacts/private/yolox_s_moose_exp01_best.pth \
    --output artifacts/private/yolox_s_moose_exp01_640.onnx
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

# Resolve project-relative defaults from the script location rather
# than the shell working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXP_FILE = (
    PROJECT_ROOT
    / "configs"
    / "moose_yolox_s_640_exp01.py"
)

# Model binaries remain under artifacts/private/ because the trained
# checkpoint and ONNX artifact are intentionally excluded from Git.
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "artifacts"
    / "private"
    / "yolox_s_moose_exp01_640.onnx"
)


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    """Parse the ONNX export configuration."""

    parser = argparse.ArgumentParser(
        description=(
            "Export MOOSE YOLOX-S EXP01 checkpoint to ONNX."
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
        "--checkpoint",
        type=Path,
        required=True,
        help="Fine-tuned YOLOX checkpoint (.pth).",
    )

    parser.add_argument(
        "--exp-file",
        type=Path,
        default=DEFAULT_EXP_FILE,
        help="YOLOX experiment configuration.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination ONNX file.",
    )

    parser.add_argument(
        "--input-size",
        type=int,
        default=640,
        help="Square model input size. EXP01 uses 640.",
    )

    parser.add_argument(
        "--opset",
        type=int,
        default=11,
        help="ONNX opset version. EXP01 uses 11.",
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


def sha256_file(path):
    """
    Compute the SHA-256 digest of an artifact.

    The file is read in chunks so hashing remains memory-efficient even
    for larger future model artifacts.
    """

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            digest.update(
                chunk
            )

    return digest.hexdigest()


def onnx_shape(value_info):
    """
    Extract a human-readable shape from an ONNX ValueInfo object.

    Static dimensions are returned as integers. Symbolic dimensions are
    preserved as strings and unresolved dimensions as None.
    """

    dimensions = []

    tensor_type = (
        value_info
        .type
        .tensor_type
    )

    for dimension in tensor_type.shape.dim:
        if dimension.dim_value:
            dimensions.append(
                int(
                    dimension.dim_value
                )
            )

        elif dimension.dim_param:
            dimensions.append(
                dimension.dim_param
            )

        else:
            dimensions.append(
                None
            )

    return dimensions


# ============================================================
# MAIN
# ============================================================

def main():
    """Load EXP01, export it to ONNX and validate the generated graph."""

    args = parse_args()

    if args.yolox_root is None:
        raise SystemExit(
            "ERROR: YOLOX repository not specified.\n"
            "Use --yolox-root /path/to/YOLOX "
            "or set YOLOX_ROOT."
        )

    yolox_root = resolve(
        args.yolox_root
    )

    checkpoint_path = resolve(
        args.checkpoint
    )

    exp_file = resolve(
        args.exp_file
    )

    output_file = resolve(
        args.output
    )

    # --------------------------------------------------------
    # Validate external dependencies
    # --------------------------------------------------------

    if not yolox_root.exists():
        raise SystemExit(
            f"ERROR: YOLOX repository not found:\n"
            f"{yolox_root}"
        )

    if not checkpoint_path.exists():
        raise SystemExit(
            f"ERROR: checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    if not exp_file.exists():
        raise SystemExit(
            f"ERROR: experiment file not found:\n"
            f"{exp_file}"
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Heavy dependencies
    # --------------------------------------------------------
    #
    # Import these only after basic path validation so configuration
    # errors fail before the ML/ONNX environment has to initialize.

    import onnx
    import torch

    # YOLOX is maintained as an external pinned dependency rather than
    # copied into this repository.
    if str(yolox_root) not in sys.path:
        sys.path.insert(
            0,
            str(yolox_root),
        )

    from yolox.exp import get_exp
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    # --------------------------------------------------------
    # Load experiment and checkpoint
    # --------------------------------------------------------

    exp = get_exp(
        str(exp_file),
        None,
    )

    # EXP01 is intentionally a one-class person detector.
    if exp.num_classes != 1:
        raise RuntimeError(
            f"Expected one class, got {exp.num_classes}."
        )

    model = exp.get_model()

    # weights_only=False is explicit for compatibility with the
    # historical YOLOX checkpoint format used by EXP01.
    # The checkpoint is assumed to come from the trusted training run.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Checkpoint does not contain 'model'."
        )

    # strict=True prevents unnoticed architecture/checkpoint mismatch.
    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model.eval()

    # --------------------------------------------------------
    # Match the YOLOX ONNX export preparation
    # --------------------------------------------------------
    #
    # The normal YOLOX inference path can decode feature-map predictions
    # into box coordinates internally.
    #
    # EXP01 deliberately disables that step in the exported graph so
    # ONNX returns the raw [1, 8400, 6] prediction tensor. Decode and
    # NMS are implemented by the downstream inference pipeline instead.

    model.head.decode_in_inference = False

    # Replace PyTorch's built-in SiLU modules with the YOLOX SiLU
    # implementation used by the traditional YOLOX ONNX export path.
    # This matches the export preparation used for the reference model.
    model = replace_module(
        model,
        torch.nn.SiLU,
        SiLU,
    )

    model.eval()

    # --------------------------------------------------------
    # Dummy export input
    # --------------------------------------------------------
    #
    # torch.onnx.export traces the model with an example tensor.
    # The values themselves are irrelevant to the graph structure;
    # the shape and dtype define the fixed EXP01 input contract.

    dummy_input = torch.randn(
        1,
        3,
        args.input_size,
        args.input_size,
        dtype=torch.float32,
    )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    print("=" * 72)
    print("MOOSE YOLOX → ONNX EXPORT")
    print("=" * 72)

    print(
        "Checkpoint :",
        checkpoint_path,
    )

    print(
        "Experiment :",
        exp_file,
    )

    print(
        "Input size :",
        args.input_size,
    )

    print(
        "Opset      :",
        args.opset,
    )

    print(
        "Output     :",
        output_file,
    )

    print("=" * 72)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_file),

        input_names=[
            "images",
        ],

        output_names=[
            "output",
        ],

        opset_version=args.opset,

        # Fold graph portions that can be evaluated as constants during
        # export rather than leaving unnecessary runtime operations.
        do_constant_folding=True,

        # EXP01 intentionally uses a fixed batch size and spatial size.
        dynamic_axes=None,

        # Use the traditional exporter to reproduce the ONNX artifact
        # generation path used for the reference EXP01 model.
        dynamo=False,
    )

    # --------------------------------------------------------
    # Structural ONNX validation
    # --------------------------------------------------------

    onnx_model = onnx.load(
        str(output_file)
    )

    # This validates the ONNX graph structure and operator consistency.
    # It does not test numerical equivalence with PyTorch; that is the
    # responsibility of verify_onnx.py.
    onnx.checker.check_model(
        onnx_model
    )

    input_info = (
        onnx_model
        .graph
        .input[0]
    )

    output_info = (
        onnx_model
        .graph
        .output[0]
    )

    input_shape = onnx_shape(
        input_info
    )

    output_shape = onnx_shape(
        output_info
    )

    # --------------------------------------------------------
    # Export report
    # --------------------------------------------------------

    print()
    print("=" * 72)
    print("ONNX EXPORT VERIFIED")
    print("=" * 72)

    print(
        "File       :",
        output_file,
    )

    print(
        "Size MB    :",
        round(
            output_file.stat().st_size
            / 1024**2,
            2,
        ),
    )

    # The hash uniquely identifies the produced binary artifact and
    # allows later integrity checks against the documented model.
    print(
        "SHA256     :",
        sha256_file(
            output_file
        ),
    )

    print(
        "Opset      :",
        onnx_model
        .opset_import[0]
        .version,
    )

    print(
        "Input      :",
        input_info.name,
        input_shape,
    )

    print(
        "Output     :",
        output_info.name,
        output_shape,
    )

    print("=" * 72)


if __name__ == "__main__":
    main()