"""Run the public workflow using the repository's synthetic facility table."""

from __future__ import annotations

import argparse
from pathlib import Path

from datacentre_water.cli import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/sample"), help="Output directory"
    )
    arguments = parser.parse_args()
    outputs = run(
        Path("data/sample/synthetic_facilities.csv"), arguments.output_dir, make_plot=True
    )
    print("Synthetic example completed:")
    for label, path in outputs.items():
        print(f"  {label}: {path}")


if __name__ == "__main__":
    main()
