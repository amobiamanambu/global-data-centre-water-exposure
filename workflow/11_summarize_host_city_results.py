#!/usr/bin/env python3
"""Write host-city robustness results for Freeze_updated_v4."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
SOURCE = ROOT / "analysis/run_reviewer_robustness.py"
OUT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4/Freeze_updated_v4_host_city_results.csv"
AUDIT_DIR = ROOT / "analysis_outputs/audits/urban_population_and_matching_2026-10-28"
CORRECTED_MATCHING = AUDIT_DIR / "host_city_matching_sensitivity.csv"
CORRECTED_BALANCED = AUDIT_DIR / "host_city_balanced_matching_by_definition.csv"
CORRECTED_BY_DEFINITION = AUDIT_DIR / "host_city_preferred_matching_by_definition.csv"
TABLE_COPY = ROOT / "analysis_outputs/tables/host_city_results.csv"


def main() -> None:
    spec = importlib.util.spec_from_file_location("reviewer_v4", SOURCE)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    host = module.host_city_robustness()
    rows = []
    for definition in host["definitions"]:
        model = definition["country_fixed_effect_model"]
        rows.append({
            "definition": definition["definition"],
            "analysis": "country fixed effect model",
            "estimate": model["odds_ratio"],
            "ci95_low": model["ci95_low"],
            "ci95_high": model["ci95_high"],
            "p_value": model["p_value"],
            "host_cities": definition["host_cities"],
            "raw_host_high_stress_percent": definition["raw_host_high_stress_percent"],
            "raw_nonhost_high_stress_percent": definition["raw_nonhost_high_stress_percent"],
        })
        for name, result in definition["matching"].items():
            rows.append({
                "definition": definition["definition"],
                "analysis": "matching " + name,
                "estimate": result["difference_percentage_points"],
                "ci95_low": result["country_cluster_bootstrap_ci95_percentage_points"][0],
                "ci95_high": result["country_cluster_bootstrap_ci95_percentage_points"][1],
                "p_value": np.nan,
                "host_cities": definition["host_cities"],
                "raw_host_high_stress_percent": definition["raw_host_high_stress_percent"],
                "raw_nonhost_high_stress_percent": definition["raw_nonhost_high_stress_percent"],
            })
    # The general reviewer-robustness workflow supplies the fixed-effect models
    # and matching specifications for all four host definitions.  The preferred
    # 25-km estimate is replaced with the audited result after harmonizing the
    # Mexico/México country names.  The audit also reports the prespecified
    # balance-restricted sensitivity used in the reported analysis.
    corrected = pd.read_csv(CORRECTED_MATCHING)
    preferred_by_definition = pd.read_csv(CORRECTED_BY_DEFINITION).set_index("definition")
    for row in rows:
        if row["analysis"] == "matching plus climate":
            preferred = preferred_by_definition.loc[row["definition"]]
            row["estimate"] = preferred["difference_percentage_points"]
            row["ci95_low"] = preferred["country_bootstrap_ci95_low"]
            row["ci95_high"] = preferred["country_bootstrap_ci95_high"]
            row["host_cities"] = preferred["matched_pairs"]
            row["raw_host_high_stress_percent"] = preferred["host_high_stress_percent"]
            row["raw_nonhost_high_stress_percent"] = preferred["control_high_stress_percent"]

    balanced_25 = corrected.loc[
        corrected["specification"].eq("within_country_caliper_1p8")
    ].iloc[0]
    rows.append({
        "definition": "nearest same-country centre within 25 km",
        "analysis": "balance-restricted matching plus climate",
        "estimate": balanced_25["difference_percentage_points"],
        "ci95_low": balanced_25["country_bootstrap_ci95_low"],
        "ci95_high": balanced_25["country_bootstrap_ci95_high"],
        "p_value": np.nan,
        "host_cities": balanced_25["matched_pairs"],
        "raw_host_high_stress_percent": balanced_25["host_high_stress_percent"],
        "raw_nonhost_high_stress_percent": balanced_25["control_high_stress_percent"],
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT, index=False)
    result.to_csv(TABLE_COPY, index=False)
    print(f"WROTE {OUT}")
    print(f"WROTE {TABLE_COPY}")


if __name__ == "__main__":
    main()
