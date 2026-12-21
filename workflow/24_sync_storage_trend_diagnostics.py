#!/usr/bin/env python3
"""Synchronize figure inputs with the authoritative land-aware analysis.

The script changes data only.  It intentionally leaves every plotting script,
layout parameter, palette and label position unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PKG = ROOT / "analysis_outputs"
TABLES = PKG / "tables"
FIG = PKG / "figures"
MAP = FIG / "figure_02" / "map_data_package"


def sync_main_map_inputs() -> None:
    facility_columns = [
        "facility_id", "latitude", "longitude", "country", "continent",
        "aqueduct_core_data_available_flag", "ensemble_compound_flag",
        "hydrological_context_code",
    ]
    facilities = pd.read_csv(MAP / "figure_02_facility_points_map_ready.csv", low_memory=False)
    facilities[facility_columns].to_csv(
        FIG / "figure_02" / "data" / "figure_02_facility_points.csv", index=False
    )

    grid_columns = ["latitude", "longitude", "hydrological_context_code"]
    grid = pd.read_csv(MAP / "figure_02_hydrological_context_grid_0p5deg.csv", usecols=grid_columns)
    grid[grid_columns].to_csv(
        FIG / "figure_02" / "data" / "figure_02_context_grid_0p5deg.csv", index=False
    )

    campus_columns = [
        "campus_id", "latitude", "longitude", "country", "continent",
        "compound_flag", "hydrological_context_code",
    ]
    campuses = pd.read_csv(MAP / "figure_02_campus_points_1km.csv", low_memory=False)
    campuses[campus_columns].to_csv(
        FIG / "figure_02" / "data" / "figure_02_campus_points_1km.csv", index=False
    )

    # Figure 7 uses all facilities, not campus-collapsed points.
    facilities[["longitude", "latitude", "ensemble_compound_flag"]].to_csv(
        FIG / "figure_07" / "figure_02_facility_points.csv", index=False
    )


def sync_product_maps() -> None:
    d = pd.read_csv(TABLES / "analysis_entities_with_ensemble_and_campus.csv", low_memory=False)
    high = pd.to_numeric(d["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce")
    columns = [
        "entity_id", "longitude", "latitude", "country", "continent",
        "aqueduct_high_or_extremely_high_water_stress_flag",
        "csr_common_seasonal_hac12_significant_decline_flag",
        "gsfc_common_seasonal_hac12_significant_decline_flag",
        "jpl_common_seasonal_hac12_significant_decline_flag",
    ]
    out = d[columns].copy()
    for product, target in (
        ("csr", "csr_compound_flag"),
        ("gsfc", "goddard_compound_flag"),
        ("jpl", "jpl_compound_flag"),
    ):
        decline = pd.to_numeric(
            d[f"{product}_common_seasonal_hac12_significant_decline_flag"], errors="coerce"
        )
        out[target] = np.where(high.notna() & decline.notna(), (high.eq(1) & decline.eq(1)), np.nan)
    out.to_csv(
        FIG / "supplementary" / "figure_S02_trend_sensitivity"
        / "figure_S02_trend_sensitivity_product_flags.csv",
        index=False,
    )


def sync_robustness() -> None:
    target = (
        FIG / "supplementary" / "figure_S02_trend_sensitivity" / "figure_S02_trend_sensitivity_odds_ratios.csv"
    )
    old = pd.read_csv(target, low_memory=False)
    columns = list(old.columns)

    blocks = pd.read_csv(TABLES / "ensemble_spatial_block_bootstrap.csv")
    blocks.insert(0, "panel", "a")
    blocks.insert(1, "record_type", "block_origin")

    landscape = pd.read_csv(TABLES / "ensemble_landscape_models.csv")
    landscape.insert(0, "panel", "b")
    landscape.insert(1, "record_type", "landscape_model")

    d = pd.read_csv(TABLES / "analysis_entities_with_ensemble_and_campus.csv", low_memory=False)
    coordinate_rows = []
    endpoint_columns = {
        "High stress": "aqueduct_high_or_extremely_high_water_stress_flag",
        "Storage decline": "common_hac12_at_least_two_significant_decline_flag",
        "Compound": "ensemble_compound_flag",
    }
    for spatial_tier, coordinate_class in (
        ("satellite_ready", "Facility-scale"),
        ("site_approximate", "Approximate site"),
    ):
        selected = d.loc[d["spatial_tier"].eq(spatial_tier)]
        for endpoint, column in endpoint_columns.items():
            outcome = pd.to_numeric(selected[column], errors="coerce").dropna()
            n = len(outcome)
            count = int(outcome.eq(1).sum())
            low, high = proportion_confint(count, n, method="wilson")
            coordinate_rows.append(
                {
                    "panel": "c", "record_type": "coordinate_precision",
                    "coordinate_class": coordinate_class, "endpoint": endpoint,
                    "weighting": "Equal facility weight", "estimate_percent": 100 * count / n,
                    "ci95_low": 100 * low, "ci95_high": 100 * high,
                    "n_facilities": n,
                }
            )
    coordinates = pd.DataFrame(coordinate_rows)

    capacity = pd.to_numeric(d["capacity_mw_max_reported"], errors="coerce")
    if "expanded_stored_or_megawattlas_or_dcx_mw" in d:
        expanded = pd.to_numeric(d["expanded_stored_or_megawattlas_or_dcx_mw"], errors="coerce")
        capacity = capacity.where(capacity.notna(), expanded)
    capacity_rows = []
    for endpoint, column in endpoint_columns.items():
        outcome = pd.to_numeric(d[column], errors="coerce")
        valid = capacity.notna() & capacity.gt(0) & outcome.notna()
        n = int(valid.sum())
        count = int(outcome[valid].eq(1).sum())
        low, high = proportion_confint(count, n, method="wilson")
        total_mw = float(capacity[valid].sum())
        weighted = 100 * float(capacity[valid & outcome.eq(1)].sum()) / total_mw
        capacity_rows.extend(
            [
                {
                    "panel": "d", "record_type": "capacity_weighting", "endpoint": endpoint,
                    "weighting": "Facilities with reported capacity", "estimate_percent": 100 * count / n,
                    "ci95_low": 100 * low, "ci95_high": 100 * high,
                    "n_facilities": n, "reported_mw": total_mw,
                },
                {
                    "panel": "d", "record_type": "capacity_weighting", "endpoint": endpoint,
                    "weighting": "Reported-capacity weighted", "estimate_percent": weighted,
                    "n_facilities": n, "reported_mw": total_mw,
                },
            ]
        )
    capacity_frame = pd.DataFrame(capacity_rows)

    parts = [blocks, landscape, coordinates, capacity_frame]
    pd.concat([part.reindex(columns=columns) for part in parts], ignore_index=True).to_csv(
        target, index=False
    )


def sync_watergap() -> None:
    source = ROOT / "analysis" / "watergap_sensitivity_2026-10-28" / "outputs"
    prevalence = pd.read_csv(source / "watergap_prevalence_summary.csv")
    regional = pd.read_csv(source / "watergap_regional_summary.csv")
    block = pd.read_csv(source / "watergap_block_bootstrap.csv")

    indicator_map = {
        "Aqueduct high stress": ("Aqueduct 4.0", "High stress"),
        "Aqueduct + storage decline": ("Aqueduct 4.0", "High stress and storage decline"),
        "WaterGAP basin high stress": ("WaterGAP 2.2e basin", "High stress"),
        "WaterGAP basin + storage decline": ("WaterGAP 2.2e basin", "High stress and storage decline"),
        "WaterGAP routed high stress": ("WaterGAP 2.2e routed cell", "High stress"),
        "WaterGAP routed + storage decline": ("WaterGAP 2.2e routed cell", "High stress and storage decline"),
    }
    rows = []
    for _, row in prevalence.iterrows():
        indicator = str(row["indicator"])
        if indicator not in indicator_map:
            continue
        method, outcome = indicator_map[indicator]
        selected = block[block["indicator"].eq(indicator)]
        rows.append({
            "panel": "a", "geography": "Global", "method": method, "outcome": outcome,
            "n_assessed": int(row["n_assessed"]), "n_exposed": int(row["n_exposed"]),
            "percent": float(row["share_percent"]),
            "block_ci_low": float(selected["ci_low"].median()) if len(selected) else np.nan,
            "block_ci_high": float(selected["ci_high"].median()) if len(selected) else np.nan,
        })
    method_names = {
        "Aqueduct": "Aqueduct 4.0",
        "WaterGAP basin": "WaterGAP 2.2e basin",
        "WaterGAP routed cell": "WaterGAP 2.2e routed cell",
    }
    for _, row in regional.iterrows():
        rows.append({
            "panel": "b", "geography": row["continent"],
            "method": method_names[row["method"]],
            "outcome": "High stress and storage decline",
            "n_assessed": int(row["n_compound_assessed"]),
            "n_exposed": int(row["n_compound"]),
            "percent": float(row["compound_percent"]),
            "block_ci_low": np.nan, "block_ci_high": np.nan,
        })
    result = pd.DataFrame(rows)
    result.to_csv(
        FIG / "supplementary" / "figure_S03_watergap_sensitivity"
        / "figure_S03_watergap_sensitivity.csv",
        index=False,
    )


def main() -> None:
    sync_main_map_inputs()
    sync_product_maps()
    sync_robustness()
    sync_watergap()
    print("Synchronized corrected inputs for Figures 2 and 7 and Supplementary Figures 2, 4 and 5.")


if __name__ == "__main__":
    main()
