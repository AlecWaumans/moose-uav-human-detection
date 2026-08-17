#!/usr/bin/env python3

"""
Verify numerical equivalence between MOOSE EXP01 in PyTorch and ONNX.

An ONNX file being structurally valid does not guarantee that it produces
the same numerical output as the original PyTorch model.

This script therefore executes both implementations on exactly the same
deterministic input tensor and compares their RAW network outputs.

The comparison deliberately occurs BEFORE:

- YOLOX grid/stride decoding;
- confidence filtering;
- Non-Maximum Suppression (NMS).

This isolates the framework conversion itself. Otherwise, tiny floating
point differences could change thresholding or NMS decisions and obscure
whether a discrepancy originated in the network export or postprocessing.

Expected EXP01 contract:

    input shape:          (1, 3, 640, 640)
    PyTorch output:       (1, 8400, 6)
    ONNX output:          (1, 8400, 6)

Reference EXP01 verification:

    max_abs_error  = 0.0000345707
    mean_abs_error = 0.0000007151
    RMSE           = 0.0000016129
    rtol           = 1e-3
    atol           = 1e-4
    allclose       = True

Example:

python export/verify_onnx.py \
    --yolox-root ~/YOLOX \
    --checkpoint artifacts/private/yolox_s_moose_exp01_best.pth \
    --onnx artifacts/private/yolox_s_moose_exp01_640.onnx
"""

import argparse
import json
import os
import sys
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXP_FILE = (
    PROJECT_ROOT
    / "configs"
    / "moose_yolox_s_640_exp01.py"
)

DEFAULT_ONNX_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "private"
    / "yolox_s_moose_exp01_640.onnx"
)

# The verification result itself contains no model weights and can be
# stored as a small machine-readable experiment artifact.
DEFAULT_REPORT = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "onnx_equivalence.json"
)


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    """Parse PyTorch ↔ ONNX numerical verification settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Verify numerical equivalence between "
            "PyTorch and ONNX MOOSE YOLOX-S models."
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
        "--onnx",
        type=Path,
        default=DEFAULT_ONNX_FILE,
        help="Exported ONNX model.",
    )

    parser.add_argument(
        "--exp-file",
        type=Path,
        default=DEFAULT_EXP_FILE,
        help="YOLOX experiment configuration.",
    )

    parser.add_argument(
        "--input-size",
        type=int,
        default=640,
        help="Square model input resolution.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic test input.",
    )

    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-3,
        help="Relative tolerance for NumPy allclose.",
    )

    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Absolute tolerance for NumPy allclose.",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="JSON report destination.",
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


# ============================================================
# MAIN
# ============================================================

def main():
    """
    Run PyTorch and ONNX Runtime on the same input and compare outputs.
    """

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

    onnx_path = resolve(
        args.onnx
    )

    exp_file = resolve(
        args.exp_file
    )

    report_file = resolve(
        args.report
    )

    # --------------------------------------------------------
    # Validate external files
    # --------------------------------------------------------

    for label, path in [
        (
            "YOLOX repository",
            yolox_root,
        ),
        (
            "checkpoint",
            checkpoint_path,
        ),
        (
            "ONNX model",
            onnx_path,
        ),
        (
            "experiment file",
            exp_file,
        ),
    ]:
        if not path.exists():
            raise SystemExit(
                f"ERROR: {label} not found:\n"
                f"{path}"
            )

    # --------------------------------------------------------
    # Heavy dependencies
    # --------------------------------------------------------

    import numpy as np
    import onnxruntime as ort
    import torch

    # Reuse the pinned external YOLOX source tree.
    if str(yolox_root) not in sys.path:
        sys.path.insert(
            0,
            str(yolox_root),
        )

    from yolox.exp import get_exp
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    # --------------------------------------------------------
    # Deterministic verification input
    # --------------------------------------------------------
    #
    # The numerical equivalence test is not an accuracy benchmark.
    # A synthetic tensor is sufficient because the objective is to
    # compare the mathematical implementations of the same network.
    #
    # A fixed seed guarantees that repeated verification runs use the
    # same random tensor.

    torch.manual_seed(
        args.seed
    )

    np.random.seed(
        args.seed
    )

    test_input = torch.randn(
        1,
        3,
        args.input_size,
        args.input_size,
        dtype=torch.float32,
    )

    # --------------------------------------------------------
    # Reconstruct the PyTorch model
    # --------------------------------------------------------

    exp = get_exp(
        str(exp_file),
        None,
    )

    if exp.num_classes != 1:
        raise RuntimeError(
            f"Expected 1 class, got {exp.num_classes}."
        )

    model = exp.get_model()

    # Match the trusted EXP01 checkpoint loading procedure.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Checkpoint does not contain 'model'."
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    # --------------------------------------------------------
    # Reproduce the exact ONNX export preparation
    # --------------------------------------------------------
    #
    # Numerical comparison is only meaningful if the PyTorch graph here
    # is configured exactly like the model that was exported.

    # Disable internal YOLOX decoding so both frameworks return the same
    # raw prediction representation.
    model.head.decode_in_inference = False

    # Match the SiLU replacement used during export.
    model = replace_module(
        model,
        torch.nn.SiLU,
        SiLU,
    )

    model.eval()

    # --------------------------------------------------------
    # PyTorch reference inference
    # --------------------------------------------------------

    with torch.inference_mode():
        pytorch_output = model(
            test_input
        )

    pytorch_output = (
        pytorch_output
        .detach()
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # ONNX Runtime inference
    # --------------------------------------------------------
    #
    # CPUExecutionProvider is used deliberately here to minimize
    # backend-specific GPU effects when validating the conversion.

    session = ort.InferenceSession(
        str(onnx_path),
        providers=[
            "CPUExecutionProvider",
        ],
    )

    input_name = (
        session
        .get_inputs()[0]
        .name
    )

    # Feed exactly the same tensor values used by PyTorch.
    onnx_output = session.run(
        None,
        {
            input_name:
                test_input.numpy(),
        },
    )[0]

    # --------------------------------------------------------
    # Output-shape verification
    # --------------------------------------------------------
    #
    # Comparing numerical values would be meaningless if both runtimes
    # did not first agree on the tensor structure.

    pytorch_shape = tuple(
        int(value)
        for value in pytorch_output.shape
    )

    onnx_shape = tuple(
        int(value)
        for value in onnx_output.shape
    )

    if pytorch_shape != onnx_shape:
        raise RuntimeError(
            "Output shape mismatch:\n"
            f"PyTorch: {pytorch_shape}\n"
            f"ONNX:    {onnx_shape}"
        )

    # --------------------------------------------------------
    # Numerical comparison
    # --------------------------------------------------------
    #
    # Small floating-point differences between frameworks are normal.
    # We therefore report several complementary error statistics rather
    # than requiring exact bit-for-bit equality.

    difference = np.abs(
        pytorch_output
        - onnx_output
    )

    # Worst individual absolute numerical deviation.
    max_abs_error = float(
        difference.max()
    )

    # Mean absolute deviation over the complete raw output tensor.
    mean_abs_error = float(
        difference.mean()
    )

    # Root Mean Square Error gives larger discrepancies more weight.
    rmse = float(
        np.sqrt(
            np.mean(
                difference ** 2
            )
        )
    )

    # np.allclose checks every corresponding output element using:
    #
    # |a - b| <= atol + rtol * |b|
    #
    # EXP01 uses rtol=1e-3 and atol=1e-4.
    allclose = bool(
        np.allclose(
            pytorch_output,
            onnx_output,
            rtol=args.rtol,
            atol=args.atol,
        )
    )

    # --------------------------------------------------------
    # Persist machine-readable verification report
    # --------------------------------------------------------

    report = {
        "verified":
            allclose,

        "input_shape": [
            1,
            3,
            args.input_size,
            args.input_size,
        ],

        "pytorch_output_shape":
            list(
                pytorch_shape
            ),

        "onnx_output_shape":
            list(
                onnx_shape
            ),

        "seed":
            args.seed,

        "rtol":
            args.rtol,

        "atol":
            args.atol,

        "max_abs_error":
            max_abs_error,

        "mean_abs_error":
            mean_abs_error,

        "rmse":
            rmse,

        "execution_provider":
            "CPUExecutionProvider",
    }

    report_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Human-readable verification summary
    # --------------------------------------------------------

    print("=" * 72)
    print("PYTORCH ↔ ONNX EQUIVALENCE")
    print("=" * 72)

    print(
        "PyTorch shape :",
        pytorch_shape,
    )

    print(
        "ONNX shape    :",
        onnx_shape,
    )

    print(
        "Max abs error :",
        f"{max_abs_error:.10f}",
    )

    print(
        "Mean abs error:",
        f"{mean_abs_error:.10f}",
    )

    print(
        "RMSE          :",
        f"{rmse:.10f}",
    )

    print(
        "rtol          :",
        args.rtol,
    )

    print(
        "atol          :",
        args.atol,
    )

    print(
        "allclose      :",
        allclose,
    )

    print(
        "Report        :",
        report_file,
    )

    print("=" * 72)

    # A failed equivalence check must produce a non-successful process
    # exit so it cannot be silently ignored by an automated pipeline.
    if allclose:
        print(
            "PYTORCH ≈ ONNX : VERIFIED "
        )

    else:
        raise SystemExit(
            "PYTORCH ≈ ONNX : CHECK REQUIRED "
        )


if __name__ == "__main__":
    main()