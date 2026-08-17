#!/usr/bin/env python3

"""
Generate the final MOOSE UAV human-detection figures from saved metrics.

No model inference and no metric recomputation are performed.

This script deliberately separates visualization from model evaluation:
the numerical results are first persisted as CSV files, then plots are
generated from those immutable result tables.

This makes the figures easier to reproduce and audit without requiring
the original GPU environment or model checkpoints.

Generated figures:

- EXP01 validation history;
- frozen-test AP50 comparison;
- frozen-test AP50:95 comparison;
- operational Precision / Recall / F1 curves.

Expected metric files:

    results/metrics/exp01_validation_history.csv
    results/metrics/frozen_test_comparison.csv
    results/metrics/operational_precision_recall.csv

Example:

python evaluation/make_final_figures.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

# Repository-relative paths keep figure generation independent of the
# directory from which the script is launched.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

DEFAULT_FIGURES_DIR = (
    PROJECT_ROOT
    / "figures"
)


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    """Parse locations of the metric tables and generated figures."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate final figures from saved MOOSE experiment metrics."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing metric CSV files.",
    )

    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for generated figures.",
    )

    return parser.parse_args()


# ============================================================
# FILE / FIGURE HELPERS
# ============================================================

def require_file(path):
    """
    Fail early if a metric source file is missing.

    Figures should never be silently generated from incomplete or
    substituted data.
    """

    if not path.exists():
        raise SystemExit(
            f"ERROR: required file not found:\n{path}"
        )

    return path


def save_figure(path):
    """
    Save the currently active Matplotlib figure and release it.

    Closing figures after saving avoids accumulating figure objects when
    several plots are generated in one process.
    """

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# VALIDATION HISTORY
# ============================================================

def make_validation_history(
    csv_file,
    output_file,
):
    """
    Plot validation metrics across training checkpoints.

    AP50:95 is used to identify the best checkpoint because it is the
    primary model-selection metric preserved for EXP01.
    """

    df = pd.read_csv(
        csv_file
    )

    # Validate the input schema rather than assuming that an arbitrary
    # CSV contains the expected experiment history.
    required = {
        "epoch",
        "AP50_95",
        "AP50",
        "AR100",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"Missing columns in {csv_file.name}: "
            f"{sorted(missing)}"
        )

    # Locate the validation checkpoint with maximum AP50:95.
    best_index = (
        df["AP50_95"]
        .idxmax()
    )

    best = df.loc[
        best_index
    ]

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        df["epoch"],
        df["AP50_95"],
        marker="o",
        label="AP50:95",
    )

    plt.plot(
        df["epoch"],
        df["AP50"],
        marker="o",
        label="AP50",
    )

    plt.plot(
        df["epoch"],
        df["AR100"],
        marker="o",
        label="AR100",
    )

    # Highlight the checkpoint actually selected from validation rather
    # than implicitly presenting the final epoch as the best model.
    plt.scatter(
        [best["epoch"]],
        [best["AP50_95"]],
        s=100,
        label=(
            f"Best epoch "
            f"{int(best['epoch'])}"
        ),
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "COCO metric"
    )

    plt.title(
        "YOLOX-S MOOSE EXP01 — Validation"
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    save_figure(
        output_file
    )


# ============================================================
# FROZEN-TEST COMPARISON
# ============================================================

def make_frozen_test_bar(
    csv_file,
    metric,
    title,
    output_file,
):
    """
    Create a baseline-vs-EXP01 bar chart for one frozen-test metric.

    Rows are converted into a dataset × model table so that both models
    are plotted side by side under the same metric definition.
    """

    df = pd.read_csv(
        csv_file
    )

    required = {
        "dataset",
        "model",
        metric,
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"Missing columns in {csv_file.name}: "
            f"{sorted(missing)}"
        )

    # Pivoting converts the long result table:
    #
    # dataset | model | AP50
    #
    # into a comparison matrix indexed by dataset.
    pivot = df.pivot(
        index="dataset",
        columns="model",
        values=metric,
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(9, 6),
    )

    ax.set_title(
        title
    )

    ax.set_ylabel(
        metric
    )

    ax.set_xlabel(
        "Dataset"
    )

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    plt.xticks(
        rotation=0
    )

    save_figure(
        output_file
    )


# ============================================================
# OPERATIONAL PRECISION / RECALL / F1
# ============================================================

def make_operational_curves(
    csv_file,
    output_file,
):
    """
    Plot operational Precision / Recall / F1 versus confidence.

    These curves come from the one-to-one IoU matching analysis in
    precision_recall_sweep.py and should not be confused with COCO AP.
    """

    df = pd.read_csv(
        csv_file
    )

    required = {
        "dataset",
        "confidence",
        "precision",
        "recall",
        "F1",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"Missing columns in {csv_file.name}: "
            f"{sorted(missing)}"
        )

    plt.figure(
        figsize=(10, 6)
    )

    # Plot every dataset independently because the same threshold can
    # produce different precision/recall behavior across domains.
    for dataset in sorted(
        df["dataset"].unique()
    ):
        subset = (
            df[
                df["dataset"]
                == dataset
            ]
            .sort_values(
                "confidence"
            )
        )

        plt.plot(
            subset["confidence"],
            subset["precision"],
            marker="o",
            label=(
                f"{dataset} precision"
            ),
        )

        plt.plot(
            subset["confidence"],
            subset["recall"],
            marker="o",
            label=(
                f"{dataset} recall"
            ),
        )

        plt.plot(
            subset["confidence"],
            subset["F1"],
            marker="o",
            linestyle="--",
            label=(
                f"{dataset} F1"
            ),
        )

    plt.xlabel(
        "Confidence threshold"
    )

    plt.ylabel(
        "Metric"
    )

    plt.title(
        "EXP01 Operational Precision / Recall / F1"
    )

    # Precision, recall and F1 are bounded probability-like metrics.
    plt.ylim(
        0,
        1,
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    save_figure(
        output_file
    )


# ============================================================
# MAIN
# ============================================================

def main():
    """Validate metric inputs and regenerate all public result figures."""

    args = parse_args()

    results_dir = (
        args.results_dir
        .expanduser()
        .resolve()
    )

    figures_dir = (
        args.figures_dir
        .expanduser()
        .resolve()
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Required metric tables
    # --------------------------------------------------------

    validation_csv = require_file(
        results_dir
        / "exp01_validation_history.csv"
    )

    frozen_csv = require_file(
        results_dir
        / "frozen_test_comparison.csv"
    )

    operational_csv = require_file(
        results_dir
        / "operational_precision_recall.csv"
    )

    # --------------------------------------------------------
    # Output figure paths
    # --------------------------------------------------------

    validation_figure = (
        figures_dir
        / "exp01_validation_history.png"
    )

    ap50_figure = (
        figures_dir
        / "frozen_test_AP50_comparison.png"
    )

    ap5095_figure = (
        figures_dir
        / "frozen_test_AP50_95_comparison.png"
    )

    operational_figure = (
        figures_dir
        / "operational_precision_recall.png"
    )

    # --------------------------------------------------------
    # Generate figures
    # --------------------------------------------------------

    make_validation_history(
        validation_csv,
        validation_figure,
    )

    make_frozen_test_bar(
        frozen_csv,
        "AP50",
        "YOLOX-S — Frozen Test AP50",
        ap50_figure,
    )

    make_frozen_test_bar(
        frozen_csv,
        "AP50_95",
        "YOLOX-S — Frozen Test AP50:95",
        ap5095_figure,
    )

    make_operational_curves(
        operational_csv,
        operational_figure,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("=" * 72)
    print("FINAL FIGURES GENERATED ")
    print("=" * 72)

    print(
        "Validation :",
        validation_figure,
    )

    print(
        "AP50       :",
        ap50_figure,
    )

    print(
        "AP50:95    :",
        ap5095_figure,
    )

    print(
        "P/R/F1     :",
        operational_figure,
    )

    print("=" * 72)


if __name__ == "__main__":
    main()