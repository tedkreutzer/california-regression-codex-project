"""Command-line interface for the California Housing regression project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from src.california_regression import OUTPUT_DIR, run_analysis


EXPECTED_OUTPUT_FILES = [
    "model_comparison.csv",
    "cross_validation_results.csv",
    "linear_coefficients.csv",
    "analysis_summary.json",
    "correlation_heatmap.png",
    "medinc_vs_target.png",
    "averooms_vs_target.png",
    "houseage_vs_target.png",
    "latitude_vs_target.png",
    "longitude_vs_target.png",
    "predicted_vs_actual.png",
    "residual_plot.png",
]


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Run the California Housing regression analysis."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory where CSV, JSON, and PNG outputs will be written.",
    )
    parser.add_argument(
        "--print-summary-json",
        action="store_true",
        help="Print the final analysis summary as JSON after the run completes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned output files without running the analysis.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        print("Dry run: the analysis was not executed.")
        print(f"Output directory: {args.output_dir}")
        print("Planned output files:")
        for file_name in EXPECTED_OUTPUT_FILES:
            print(f"- {args.output_dir / file_name}")
        return 0

    summary = run_analysis(output_dir=args.output_dir)

    print(f"\nBest test model: {summary['best_test_model']}")
    print(f"Target: {summary['target']}")
    print(f"Output directory: {args.output_dir}")

    if args.print_summary_json:
        print("\nAnalysis summary JSON:")
        print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
