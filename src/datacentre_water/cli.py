"""Command-line entry point for the synthetic example."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .core import classify_facilities, summarize_campuses, summarize_facilities, summarize_regions

plt.switch_backend("Agg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the public data-centre water classification on a CSV file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/sample/synthetic_facilities.csv"),
        help="Input CSV (default: data/sample/synthetic_facilities.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sample"),
        help="Directory for generated tables and the example figure",
    )
    parser.add_argument("--no-plot", action="store_true", help="Do not draw the example figure")
    return parser


def plot_summary(summary: pd.DataFrame, destination: Path) -> None:
    colors = ["#3E7C78", "#D6A15D", "#7B2D26", "#A9C8C1"]
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    bars = axis.barh(summary["condition"], summary["share_percent"], color=colors)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Share of synthetic facilities (%)")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.bar_label(bars, fmt="%.1f%%", padding=4)
    figure.tight_layout()
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)


def run(input_path: Path, output_dir: Path, make_plot: bool = True) -> dict[str, Path]:
    frame = pd.read_csv(input_path)
    classified = classify_facilities(frame)
    summary = summarize_facilities(classified)
    regions = summarize_regions(classified)
    campuses = summarize_campuses(classified)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "classified": output_dir / "classified_facilities.csv",
        "summary": output_dir / "facility_summary.csv",
        "regions": output_dir / "regional_summary.csv",
        "campuses": output_dir / "campus_summary.csv",
    }
    classified.to_csv(paths["classified"], index=False)
    summary.to_csv(paths["summary"], index=False, float_format="%.4f")
    regions.to_csv(paths["regions"], index=False, float_format="%.4f")
    campuses.to_csv(paths["campuses"], index=False, float_format="%.4f")

    if make_plot:
        paths["figure"] = output_dir / "facility_prevalence.png"
        plot_summary(summary, paths["figure"])
    return paths


def main() -> None:
    arguments = build_parser().parse_args()
    paths = run(arguments.input, arguments.output_dir, make_plot=not arguments.no_plot)
    for label, path in paths.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
