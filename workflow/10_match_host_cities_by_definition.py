#!/usr/bin/env python3
"""Reproduce the preferred host-city match for all four host definitions.

This uses the Mexico/México-harmonized urban-centre controls and the same
seven-covariate, within-country nearest-neighbour match with global
standardization used for the primary 25-km result.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pandas as pd


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_SCRIPT = ROOT / "analysis/run_urban_population_and_matching_audit_2026_10_28.py"
CONTROLS = (
    ROOT
    / "data/raw/facility_sources/enrichment/work"
    / "ghsl_urban_centres_environmental_controls.parquet"
)
OUT = (
    ROOT
    / "analysis_outputs/audits"
    / "urban_population_and_matching_2026-10-28"
    / "host_city_preferred_matching_by_definition.csv"
)

DEFINITIONS = {
    "inside urban-centre polygon": "dc_count_within_urban_center_polygon",
    "nearest same-country centre within 10 km": "dc_count_nearest_within_10km",
    "nearest same-country centre within 25 km": "dc_count_nearest_within_25km",
    "nearest same-country centre within 50 km": "dc_count_nearest_within_50km",
}


def main() -> None:
    spec = importlib.util.spec_from_file_location("urban_audit", AUDIT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    controls = pd.read_parquet(CONTROLS)
    rows = []
    for index, (definition, host_column) in enumerate(DEFINITIONS.items()):
        work = module.prepare_matching_data(controls, host_column=host_column)
        pairs = module.match_within_country(work, "global", None)
        # Preserve the exact seed used for the primary 25-km audit; use stable
        # distinct seeds for the supporting host definitions.
        seed = module.SEED if definition == "nearest same-country centre within 25 km" else module.SEED + 100 + index
        low, high = module.country_bootstrap(pairs, seed)
        reuse = pairs["control_id"].value_counts()
        rows.append(
            {
                "definition": definition,
                "matched_pairs": len(pairs),
                "countries": pairs["country"].nunique(),
                "unique_controls": pairs["control_id"].nunique(),
                "host_high_stress_percent": 100 * float(pairs["host_high"].mean()),
                "control_high_stress_percent": 100 * float(pairs["control_high"].mean()),
                "difference_percentage_points": 100 * float(pairs["outcome_difference"].mean()),
                "country_bootstrap_ci95_low": low,
                "country_bootstrap_ci95_high": high,
                "maximum_control_reuse": int(reuse.max()),
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"WROTE {OUT}")


if __name__ == "__main__":
    main()
