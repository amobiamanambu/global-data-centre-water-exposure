#!/usr/bin/env python3
"""Prepare Supplementary Figure 5 for the storage-first analysis.

The figure retains WaterGAP 2.2e as an independent water-stress model and
combines each stress classification with the same lower-recent-storage
indicator used in the main figures. It does not rerun WaterGAP; it uses the
validated facility-level WaterGAP classifications produced by
``watergap_sensitivity_2026-10-28/scripts/run_watergap_sensitivity.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
STORAGE = (
    ROOT
    / "analysis_outputs"
    / "tables"
    / "storage_first"
    / "storage_first_facility_layer.csv"
)
WATERGAP = (
    ROOT
    / "analysis"
    / "watergap_sensitivity_2026-10-28"
    / "outputs"
    / "watergap_facility_sensitivity.csv"
)
OUTPUT_DIR = ROOT / "analysis" / "watergap_sensitivity_2026-10-28" / "outputs"
FIGURE_CSV = (
    ROOT
    / "analysis_outputs"
    / "figures"
    / "supplementary"
    / "figure_S03_watergap_sensitivity"
    / "figure_S03_watergap_sensitivity.csv"
)

def load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


# The interval is the same 300-km block bootstrap envelope used for every facility
# share in the main figures (analysis/build_storage_first_analysis.py: block_envelope,
# seed 20261024, 5,000 draws, nine block origins, envelope across origins).  The
# Aqueduct row uses exactly the seeds of the primary storage-and-stress estimate, so
# it reproduces the Figure 3 interval.
SF_MODULE = load_module("storage_first_analysis", ROOT / "analysis" / "build_storage_first_analysis.py")
REVIEWER = load_module("reviewer", ROOT / "analysis" / "run_reviewer_robustness.py")
AQUEDUCT_COMPOUND_SEED = SF_MODULE.SEED + 100 * SF_MODULE.GROUPS.index("storage_stress_compound")
WATERGAP_SEED_BASE = SF_MODULE.SEED + 10_000


def nullable_boolean(series: pd.Series) -> pd.Series:
    """Return a pandas nullable-boolean series without treating blanks as false."""
    if str(series.dtype) in {"bool", "boolean"}:
        return series.astype("boolean")
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map(
        {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False,
        }
    )
    return mapped.astype("boolean")


def spatial_block_interval(
    frame: pd.DataFrame, assessed: pd.Series, exposed: pd.Series, seed_base: int
) -> tuple[float, float]:
    """300-km block bootstrap envelope (percent) for the share exposed among assessed."""
    keep = assessed.fillna(False).astype(bool).to_numpy()
    x, y = REVIEWER.spatial_xy(frame)
    values = exposed.fillna(False).astype(float).to_numpy()
    return SF_MODULE.block_envelope(x[keep], y[keep], values[keep], seed_base)


def main() -> None:
    storage = pd.read_csv(STORAGE)
    watergap = pd.read_csv(
        WATERGAP,
        usecols=[
            "entity_id",
            "watergap_basin_assessed_flag",
            "watergap_basin_high_stress_flag",
            "watergap_routed_assessed_flag",
            "watergap_routed_high_stress_flag",
        ],
    )
    frame = storage.merge(watergap, on="entity_id", how="left", validate="one_to_one")
    lower_storage = nullable_boolean(frame["lower_storage"])
    lower_storage_valid = lower_storage.notna()

    methods = [
        (
            "Aqueduct 4.0",
            frame["aqueduct_high_or_extremely_high_water_stress_flag"].notna(),
            nullable_boolean(frame["aqueduct_high_or_extremely_high_water_stress_flag"]),
        ),
        (
            "WaterGAP 2.2e basin",
            nullable_boolean(frame["watergap_basin_assessed_flag"]).fillna(False),
            nullable_boolean(frame["watergap_basin_high_stress_flag"]),
        ),
        (
            "WaterGAP 2.2e routed cell",
            nullable_boolean(frame["watergap_routed_assessed_flag"]).fillna(False),
            nullable_boolean(frame["watergap_routed_high_stress_flag"]),
        ),
    ]

    rows: list[dict[str, object]] = []
    block_rows: list[dict[str, object]] = []
    for method_number, (method, stress_assessed, high_stress) in enumerate(methods):
        stress_assessed = stress_assessed.fillna(False).astype(bool)
        high_stress = high_stress.fillna(False).astype(bool)
        n_stress_assessed = int(stress_assessed.sum())
        n_high = int((stress_assessed & high_stress).sum())
        rows.append(
            {
                "panel": "a",
                "geography": "Global",
                "method": method,
                "outcome": "High stress",
                "n_assessed": n_stress_assessed,
                "n_exposed": n_high,
                "percent": 100.0 * n_high / n_stress_assessed,
                "block_ci_low": np.nan,
                "block_ci_high": np.nan,
            }
        )

        compound_assessed = stress_assessed & lower_storage_valid
        compound = compound_assessed & high_stress & lower_storage.fillna(False).astype(bool)
        seed_base = AQUEDUCT_COMPOUND_SEED if method == "Aqueduct 4.0" else WATERGAP_SEED_BASE + 100 * method_number
        interval_low, interval_high = spatial_block_interval(frame, compound_assessed, compound, seed_base)
        block_rows.append({"method": method, "n_facilities": int(compound_assessed.sum()), "seed_base": seed_base,
                           "interval": "300-km block bootstrap envelope across nine origins",
                           "block_ci_low": interval_low, "block_ci_high": interval_high})
        n_compound_assessed = int(compound_assessed.sum())
        n_compound = int(compound.sum())
        rows.append(
            {
                "panel": "a",
                "geography": "Global",
                "method": method,
                "outcome": "High stress and lower recent storage",
                "n_assessed": n_compound_assessed,
                "n_exposed": n_compound,
                "percent": 100.0 * n_compound / n_compound_assessed,
                "block_ci_low": interval_low,
                "block_ci_high": interval_high,
            }
        )

        for region, region_frame in frame.groupby("continent", sort=False):
            indices = region_frame.index
            assessed_region = compound_assessed.loc[indices]
            exposed_region = compound.loc[indices]
            n_assessed_region = int(assessed_region.sum())
            n_exposed_region = int(exposed_region.sum())
            rows.append(
                {
                    "panel": "b",
                    "geography": region,
                    "method": method,
                    "outcome": "High stress and lower recent storage",
                    "n_assessed": n_assessed_region,
                    "n_exposed": n_exposed_region,
                    "percent": 100.0 * n_exposed_region / n_assessed_region,
                    "block_ci_low": np.nan,
                    "block_ci_high": np.nan,
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(FIGURE_CSV, index=False)
    result.to_csv(OUTPUT_DIR / "watergap_storage_first_prevalence.csv", index=False)
    pd.DataFrame(block_rows).to_csv(
        OUTPUT_DIR / "watergap_storage_first_block_bootstrap.csv", index=False
    )
    print(
        result.loc[
            (result["panel"] == "a")
            & (result["outcome"] == "High stress and lower recent storage"),
            ["method", "n_assessed", "n_exposed", "percent", "block_ci_low", "block_ci_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
