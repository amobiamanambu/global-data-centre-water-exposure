#!/usr/bin/env python3
"""Build the current storage-first spatial package used for Figure 2.

The package carries only the storage-first analysis. Columns of the earlier 2002-2026 trend analysis
(legacy OLS, product HAC trends, trend ensemble flags and the old nearest-cell GRACE match) are left out,
except the two trend columns kept on purpose as a labelled sensitivity analysis:
trend_storage_decline and trend_compound.
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box


HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_02/map_data_package"
FIGURE = HERE.parent
PROJECT = FIGURE.parents[2]
MANUSCRIPT = FIGURE.parents[1]
TABLES = MANUSCRIPT / "tables"
STORAGE = TABLES / "storage_first"
CORE = TABLES / "analysis_entities_with_ensemble_and_campus.csv"
SHIFT = (
    PROJECT
    / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4"
    / "storage_level_shift/facility_storage_level_shift.csv"
)


# Earlier trend-analysis columns in the analysis table that the storage-first package must not carry.
LEGACY_PATTERNS = (
    r"^legacy_", r"^grace_tws_", r"^grace_grid_", r"^grace_match_distance_km$", r"^grace_products_significant_decline_count$",
    r"^(csr|gsfc|jpl)_(full|common)_(original_ols|seasonal_hac12|seasonal_hac24)_", r"^common_hac12_",
    r"^compound_high_water_stress_and_significant_tws_decline_flag$", r"^ensemble_compound_flag$",
    r"^analysis_version$", r"^aqueduct_1km_any_change$", r"^aqueduct_5km_any_change$", r"^grace_1km_any_change$",
    r"^grace_5km_any_change$", r"^grace_data_version$",
)


def is_legacy(column: str) -> bool:
    return any(re.search(p, column) for p in LEGACY_PATTERNS)


def merge_facility_data():
    core = pd.read_csv(CORE, low_memory=False)
    core = core[[c for c in core.columns if not is_legacy(c)]]
    layer = pd.read_csv(STORAGE / "storage_first_facility_layer.csv", low_memory=False)
    shift = pd.read_csv(SHIFT, low_memory=False)
    new_layer = ["entity_id"] + [c for c in layer if c not in core.columns]
    new_shift = ["entity_id"] + [
        c for c in shift
        if c not in core.columns and c not in new_layer
    ]
    out = core.merge(layer[new_layer], on="entity_id", how="left", validate="one_to_one")
    out = out.merge(shift[new_shift], on="entity_id", how="left", validate="one_to_one")
    left = [c for c in out.columns if is_legacy(c)]
    if left:
        raise RuntimeError(f"Legacy trend columns remain in the package: {left}")
    return out


def map_ready(full):
    direct = [
        "entity_id", "record_id", "data_center_name", "operator", "owner",
        "facility_status", "country", "country_iso2", "continent", "city",
        "state_region", "latitude", "longitude", "spatial_tier",
        "location_quality", "coordinate_source", "campus_id", "source_names",
        "source_count", "capacity_mw_max_reported", "cooling_type",
        "strict_cooling_class_entity", "strict_water_consumptive_cooling_flag_entity",
        "ai_classification", "year_announced_min", "year_start_min",
        "ghsl_settlement_class_2020", "ghsl_urban_rural_class_2020",
        "climate_annual_mean_temperature_c", "climate_annual_precipitation_mm",
        "lower_storage", "storage_stress_compound", "storage_stress_mismatch",
        "persistent_lower_storage", "persistent_compound", "persistent_mismatch",
        "trend_storage_decline", "trend_compound", "w0_primary_mean_shift_cm",
        "grace_cell_triplet", "glacier_fraction_max_of_products", "gia_region_flag",
    ]
    prefixes = (
        "aqueduct_", "month_", "csr_w0_primary_", "gsfc_w0_primary_",
        "jpl_w0_primary_",
    )
    cols = [c for c in direct if c in full.columns]
    cols += [c for c in full.columns if c.startswith(prefixes) and c not in cols]
    return full[cols].copy()


WINDOW_TEXT = {
    "w0_primary": "primary windows (April 2002 to March 2011 vs April 2021 to March 2026)",
    "w1_equal_five_years": "equal five-year windows",
    "w2_complete_years": "complete calendar years",
    "w3_all_grace_fo": "all GRACE-FO months as the recent window",
    "w4_all_grace_pre2017": "all GRACE months before 2017 as the reference window",
    "w5_drop_last_year": "recent window without its last year",
}
EXACT = {
    "latitude": "Mapped facility (or cell centre) latitude, decimal degrees.",
    "longitude": "Mapped facility (or cell centre) longitude, decimal degrees.",
    "entity_id": "Stable facility identifier.", "record_id": "Stable source-record identifier.", "campus_id": "Stable 1-km campus identifier.",
    "lower_storage": "1 = significantly lower recent storage (at least two of CSR, GSFC and JPL; primary windows); 0 = not lower; blank = indeterminate or unavailable.",
    "storage_stress_compound": "1 = lower recent storage and high or extremely high annual Aqueduct water stress; blank = either input missing.",
    "storage_stress_mismatch": "1 = lower recent storage with no annual high stress, no high-stress month and no high-depletion month; blank = an input missing.",
    "lower_outside_annual_stress": "1 = lower recent storage without high annual water stress (looser variant of the mismatch group).",
    "persistent_lower_storage": "1 = lower storage under the persistence rule (at least 6 of 7 years 2019-2025 below the 2002-2011 reference, at least two products).",
    "persistent_compound": "Persistence-rule version of storage_stress_compound.",
    "persistent_mismatch": "Persistence-rule version of storage_stress_mismatch.",
    "trend_storage_decline": "TREND-BASED SENSITIVITY ONLY: significant 2002-2026 seasonal HAC(12) storage decline in at least two products (earlier definition).",
    "trend_compound": "TREND-BASED SENSITIVITY ONLY: trend_storage_decline and high annual water stress (earlier compound definition).",
    "w0_primary_mean_shift_cm": "Mean over available products of the recent-minus-reference storage shift, primary windows, cm.",
    "grace_cell_triplet": "CSR|GSFC|JPL cell identifiers assigned with the land-aware rule.",
    "glacier_fraction_max_of_products": "Largest glacier fraction in the 3 x 3 degree box around the assigned cells of the three products.",
    "gia_region_flag": "1 = region with strong glacial isostatic adjustment (screened in a sensitivity test).",
    "hydrological_context_code": "Map class: -1 no data, 0 neither, 1 high water stress only, 2 lower recent storage only, 3 both.",
    "high_water_stress_flag": "1 = Aqueduct 4.0 baseline water stress category 3 or 4 at the cell centre.",
    "lower_storage_flag": "Grid cell: 1 = lower recent storage in at least two of three products; blank = indeterminate or unavailable.",
    "aqueduct_baseline_water_stress_cat": "Aqueduct 4.0 baseline water stress category at the cell centre (-1 arid and low water use, 0-4).",
    "products_with_lower_storage": "Number of products (0-3) with significantly lower recent storage.",
    "mean_three_product_storage_shift_cm": "Mean over available products of the recent-minus-reference storage shift, cm.",
    "story_code": "0 other mapped facility, 1 lower storage and high stress, 2 lower storage outside stress screens, 3 other lower storage.",
    "lower_flag": "Campus: 1 = at least one facility with lower recent storage.",
    "compound_flag": "Campus: 1 = at least one facility with lower recent storage and high annual water stress.",
    "mismatch_flag": "Campus: 1 = at least one facility with lower storage outside the stress screens.",
    "lower_mean": "Campus: share of assessed facilities with lower recent storage.",
    "compound_mean": "Campus: share of assessed facilities with lower storage and high stress.",
    "mismatch_mean": "Campus: share of assessed facilities with lower storage outside the stress screens.",
    "facilities": "Number of facilities with both a stress class and a storage result (campus file: facilities on the campus).",
    "facilities_compound": "Facilities with lower recent storage and high annual water stress.",
    "facilities_stress_only": "Facilities with high annual water stress and no lower recent storage.",
    "facilities_lower_storage_only": "Facilities with lower recent storage and no high annual water stress.",
    "facilities_neither": "Facilities with neither condition.",
    "compound_percent": "Share of the country's facilities with lower storage and high stress (%).",
    "stress_only_percent": "Share with high stress only (%).",
    "lower_storage_only_percent": "Share with lower storage only (%).",
    "neither_percent": "Share with neither condition (%).",
    "campuses": "Number of 1-km campuses in the country.",
    "campuses_compound": "Campuses with at least one facility with lower storage and high stress.",
    "country": "Country of the mapped facility.", "continent": "Continent of the mapped facility.",
}


def describe_column(column):
    if column in EXACT:
        return EXACT[column]
    m = re.match(r"^(csr|gsfc|jpl)_(w\d_[a-z0-9_]+?)_(shift_cm|shift_p|lower_flag)$", column)
    if m:
        what = {"shift_cm": "recent-minus-reference storage shift (cm)", "shift_p": "HAC(12) p-value of the shift",
                "lower_flag": "1 = significantly lower recent storage"}[m.group(3)]
        return f"{m.group(1).upper()}: {what}, {WINDOW_TEXT.get(m.group(2), m.group(2))}."
    m = re.match(r"^(w\d_[a-z0-9_]+?)_(lower_storage_flag|mean_shift_cm|compound|mismatch)$", column)
    if m:
        what = {"lower_storage_flag": "ensemble lower-storage flag", "mean_shift_cm": "mean storage shift over products (cm)",
                "compound": "lower storage and high stress", "mismatch": "lower storage outside stress screens"}[m.group(2)]
        return f"Window sensitivity, {WINDOW_TEXT.get(m.group(1), m.group(1))}: {what}."
    m = re.match(r"^(csr|gsfc|jpl)_(lower_storage_flag|storage_shift_cm)$", column)
    if m:
        return f"Grid cell, {m.group(1).upper()}: " + ("1 = significantly lower recent storage." if m.group(2) == "lower_storage_flag" else "recent-minus-reference storage shift, cm.")
    if re.match(r"^(csr|gsfc|jpl)_cell_id$", column):
        return "Assigned GRACE cell identifier for this product (land-aware rule)."
    if re.match(r"^(csr|gsfc|jpl)_years_below_reference_2019_2025$", column):
        return "Number of years 2019-2025 with storage below the 2002-2011 reference."
    if re.match(r"^(csr|gsfc|jpl)_share_months_below_reference_2018_2026$", column):
        return "Share of months 2018-2026 with storage below the 2002-2011 reference."
    if re.match(r"^(csr|gsfc|jpl)_persistent_lower_flag$", column):
        return "1 = lower storage under the persistence rule for this product."
    if re.match(r"^(csr|gsfc|jpl)_glacier_fraction_3deg_box$", column):
        return "Glacier fraction in the 3 x 3 degree box around this product's assigned cell."
    if re.match(r"^(csr|gsfc|jpl)_(coordinate_cell_land|land_assignment|assigned_grid_latitude|assigned_grid_longitude|assignment_distance_km)$", column):
        return "Land-aware GRACE cell assignment for this product (coordinate cell if land, else adjacent land cell)."
    if column.startswith("month_"):
        return "Monthly high or extremely high water-stress indicator (Aqueduct 4.0)."
    if column.startswith("aqueduct_"):
        return "Aqueduct 4.0 water-risk attribute assigned to the facility location."
    return "Facility, campus, source or contextual attribute used in the analysis."


def write_gpkg(facilities, campuses, grid):
    import os
    import tempfile
    final = HERE / "figure_02_map_layers.gpkg"
    # SQLite needs to create and remove journal files, so the GeoPackage is written in a
    # temporary folder first, copied next to the old file and then moved over it.
    work = Path(tempfile.mkdtemp(prefix="figure02_gpkg_"))
    path = work / "figure_02_map_layers.gpkg"
    gpd.GeoDataFrame(
        facilities,
        geometry=gpd.points_from_xy(facilities.longitude, facilities.latitude),
        crs=4326,
    ).to_file(path, layer="facilities", driver="GPKG")
    gpd.GeoDataFrame(
        campuses,
        geometry=gpd.points_from_xy(campuses.longitude, campuses.latitude),
        crs=4326,
    ).to_file(path, layer="campuses_1km", driver="GPKG")
    polygons = [box(x - .25, y - .25, x + .25, y + .25) for x, y in zip(grid.longitude, grid.latitude)]
    gpd.GeoDataFrame(grid, geometry=polygons, crs=4326).to_file(
        path, layer="hydrological_context_grid", driver="GPKG"
    )
    countries = gpd.read_file(FIGURE / "data/figure_02_country_boundaries.gpkg")
    countries.to_file(path, layer="country_boundaries", driver="GPKG")
    staged = HERE / "figure_02_map_layers.new.gpkg"
    shutil.copyfile(path, staged)
    os.replace(staged, final)


def main():
    full = merge_facility_data()
    ready = map_ready(full)
    campuses = pd.read_csv(FIGURE / "data/figure_02_campus_points_1km.csv", low_memory=False)
    grid = pd.read_csv(FIGURE / "data/figure_02_context_grid_0p5deg.csv", low_memory=False)
    countries = pd.read_csv(FIGURE / "figure_02.csv", low_memory=False)

    full.to_csv(HERE / "figure_02_facility_points_full_analysis.csv", index=False)
    ready.to_csv(HERE / "figure_02_facility_points_map_ready.csv", index=False)
    # figure_02.py reads the map-ready table (it needs the Aqueduct columns), so keep its input in step
    ready.to_csv(FIGURE / "data/figure_02_facility_points.csv", index=False)
    campuses.to_csv(HERE / "figure_02_campus_points_1km.csv", index=False)
    grid.to_csv(HERE / "figure_02_hydrological_context_grid_0p5deg.csv", index=False)
    countries.to_csv(HERE / "figure_02_country_spatial_summary.csv", index=False)
    shutil.copy2(
        FIGURE / "data/figure_02_country_boundaries.gpkg",
        HERE / "figure_02_country_boundaries.gpkg",
    )

    data_dictionary = []
    for dataset, frame in (
        ("facility_points_full_analysis", full),
        ("facility_points_map_ready", ready),
        ("campus_points_1km", campuses),
        ("hydrological_context_grid_0p5deg", grid),
        ("country_spatial_summary", countries),
    ):
        for column in frame.columns:
            data_dictionary.append({
                "dataset": dataset,
                "column": column,
                "description": describe_column(column),
            })
    pd.DataFrame(data_dictionary).to_csv(HERE / "figure_02_map_data_dictionary.csv", index=False)

    validation = pd.DataFrame([
        {"measure": "mapped facilities", "value": len(full)},
        {"measure": "facilities with lower recent storage", "value": int(pd.to_numeric(full.lower_storage, errors="coerce").sum())},
        {"measure": "facilities with lower storage and high stress", "value": int(pd.to_numeric(full.storage_stress_compound, errors="coerce").sum())},
        {"measure": "facilities with lower storage outside stress screens", "value": int(pd.to_numeric(full.storage_stress_mismatch, errors="coerce").sum())},
        {"measure": "one-kilometre campuses", "value": len(campuses)},
        {"measure": "lower-storage campuses", "value": int(campuses.lower_flag.sum())},
        {"measure": "lower-storage and high-stress campuses", "value": int(campuses.compound_flag.sum())},
        {"measure": "display-grid cells", "value": len(grid)},
    ])
    validation.to_csv(HERE / "figure_02_map_data_validation.csv", index=False)
    assert validation.set_index("measure").loc["mapped facilities", "value"] == 11_438
    assert validation.set_index("measure").loc["facilities with lower recent storage", "value"] == 5_170
    assert validation.set_index("measure").loc["facilities with lower storage and high stress", "value"] == 2_329  # 2,328 before the 2026-11-06 inventory correction
    assert validation.set_index("measure").loc["facilities with lower storage outside stress screens", "value"] == 2_368

    manifest = pd.DataFrame([
        {"source": "Global data-center inventory", "role": "Facility locations and attributes"},
        {"source": "Aqueduct 4.0", "role": "Annual and monthly water-stress attributes"},
        {"source": "CSR GRACE/GRACE-FO", "role": "Total-water-storage change"},
        {"source": "GSFC GRACE/GRACE-FO", "role": "Total-water-storage change"},
        {"source": "JPL GRACE/GRACE-FO", "role": "Total-water-storage change"},
        {"source": "Natural Earth", "role": "Country boundaries"},
    ])
    manifest.to_csv(HERE / "figure_02_source_manifest.csv", index=False)

    metadata = {
        "analysis": "storage first",
        "early_period": "April 2002 to March 2011",
        "recent_period": "April 2021 to March 2026",
        "primary_storage_rule": "recent storage lower in at least two of three satellite products",
        "water_stress_rule": "Aqueduct high or extremely high baseline water stress",
        "facility_count": 11_438,
        "lower_storage_count": 5_170,
        "lower_storage_and_high_stress_count": 2_329,
        "lower_storage_outside_stress_screens_count": 2_368,
    }
    (HERE / "figure_02_map_data_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_gpkg(ready, campuses, grid)
    zip_path = FIGURE / "figure_02_map_data_package.zip"
    tmp_zip = FIGURE / "figure_02_map_data_package.tmp.zip"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(HERE.iterdir()):
            if f.is_file() and f.suffix in {".csv", ".json", ".gpkg", ".md", ".py"} and ".tmp." not in f.name and ".new." not in f.name:
                z.write(f, arcname=f"figure_02_map_data_package/{f.name}")
    import os
    os.replace(tmp_zip, zip_path)
    print("Built the current Figure 2 spatial data package and", zip_path.name)


if __name__ == "__main__":
    main()
