#!/usr/bin/env python3
"""Prepare the facility and population tables used in the shared workbook."""

import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
MANUSCRIPT = PROJECT_ROOT / "analysis_outputs"
TABLES = MANUSCRIPT / "tables"
STORAGE_TABLES = TABLES / "storage_first"
OUTPUT_DIR = PROJECT_ROOT / "release" / ".work"


def as_indicator(series: pd.Series) -> pd.Series:
    """Return 1/0 for assessed rows and a blank value for unassessed rows."""
    return pd.to_numeric(series, errors="coerce").astype("Float64")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(
        TABLES / "analysis_entities_with_ensemble_and_campus.csv",
        low_memory=False,
    )
    storage = pd.read_csv(
        STORAGE_TABLES / "storage_first_facility_layer.csv",
        low_memory=False,
    )
    level = pd.read_csv(
        PROJECT_ROOT
        / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4/storage_level_shift/facility_storage_level_shift.csv",
        low_memory=False,
    )
    watergap = pd.read_csv(
        PROJECT_ROOT
        / "analysis/watergap_sensitivity_2026-10-28/outputs/watergap_facility_sensitivity.csv",
        low_memory=False,
    )

    if len(inventory) != 11_438 or not inventory["entity_id"].is_unique:
        raise ValueError("The corrected facility inventory must contain 11,438 unique facility identifiers.")
    if set(inventory["entity_id"]) != set(storage["entity_id"]):
        raise ValueError("The facility inventory and current analytical layer do not contain the same facilities.")

    inventory_fields = [
        "entity_id", "data_center_name", "operator", "owner", "country",
        "country_iso2", "continent", "city", "state_region", "latitude",
        "longitude", "facility_status", "capacity_mw_max_reported",
        "cooling_type", "water_use_mgd_max_reported", "ai_classification",
        "year_announced_min", "year_start_min", "source_count", "source_names",
        "aqueduct_string_id", "aqueduct_country_name", "aqueduct_admin1_name",
        "aqueduct_catchment_area_km2", "aqueduct_baseline_water_stress_raw",
        "aqueduct_baseline_water_stress_score", "aqueduct_baseline_water_stress_cat",
        "aqueduct_baseline_water_stress_label", "aqueduct_arid_and_low_water_use_flag",
        "aqueduct_monthly_water_stress_mean_score",
        "aqueduct_monthly_water_stress_maximum_score",
        "aqueduct_monthly_water_stress_minimum_score",
        "aqueduct_monthly_water_stress_score_sd",
        "aqueduct_monthly_water_stress_peak_month",
        "aqueduct_monthly_water_stress_peak_label",
        "aqueduct_months_high_or_extremely_high_water_stress",
        "aqueduct_interannual_variability_raw", "aqueduct_interannual_variability_score",
        "aqueduct_interannual_variability_cat", "aqueduct_interannual_variability_label",
        "aqueduct_drought_risk_raw", "aqueduct_drought_risk_score",
        "aqueduct_drought_risk_cat", "aqueduct_drought_risk_label",
        "climate_annual_mean_temperature_c", "climate_max_temperature_warmest_month_c",
        "climate_annual_precipitation_mm", "climate_precipitation_driest_month_mm",
        "climate_precipitation_seasonality_cv", "ghsl_settlement_class_2020",
        "ghsl_urban_rural_class_2020",
        "csr_common_seasonal_hac12_slope_cm_per_year",
        "csr_common_seasonal_hac12_standard_error_cm_per_year",
        "csr_common_seasonal_hac12_p_value",
        "gsfc_common_seasonal_hac12_slope_cm_per_year",
        "gsfc_common_seasonal_hac12_standard_error_cm_per_year",
        "gsfc_common_seasonal_hac12_p_value",
        "jpl_common_seasonal_hac12_slope_cm_per_year",
        "jpl_common_seasonal_hac12_standard_error_cm_per_year",
        "jpl_common_seasonal_hac12_p_value", "campus_id",
    ]
    facilities = inventory[inventory_fields].copy()
    facilities = facilities.rename(
        columns={
            "entity_id": "facility_id",
            "latitude": "y_latitude",
            "longitude": "x_longitude",
            "source_names": "source",
            "aqueduct_catchment_area_km2": "water_stress_area_km2",
            "aqueduct_arid_and_low_water_use_flag": "aqueduct_arid_and_low_water_use_indicator",
        }
    )

    storage_fields = [
        "entity_id", "aqueduct_high_or_extremely_high_water_stress_flag",
        "w0_primary_mean_shift_cm", "glacier_fraction_max_of_products",
        "gia_region_flag", "grace_cell_triplet", "lower_storage",
        "storage_stress_compound", "storage_stress_mismatch",
        "lower_outside_annual_stress", "persistent_lower_storage",
        "persistent_compound", "persistent_mismatch", "trend_storage_decline",
        "trend_compound", "compound_magnitude_pooled_sd",
        "compound_magnitude_early_sd", "compound_magnitude_robust_mad",
        "mismatch_magnitude_pooled_sd", "mismatch_magnitude_early_sd",
        "mismatch_magnitude_robust_mad",
    ]
    analytical = storage[storage_fields].rename(
        columns={
            "entity_id": "facility_id",
            "aqueduct_high_or_extremely_high_water_stress_flag": "high_annual_water_stress_indicator",
            "w0_primary_mean_shift_cm": "mean_storage_difference_2021_2026_minus_2002_2011_cm",
            "glacier_fraction_max_of_products": "maximum_glacier_fraction_near_storage_cells",
            "gia_region_flag": "glacial_isostatic_adjustment_region_indicator",
            "grace_cell_triplet": "storage_cell_combination",
            "lower_storage": "lower_recent_storage_indicator",
            "storage_stress_compound": "lower_storage_and_high_annual_stress_indicator",
            "storage_stress_mismatch": "lower_storage_outside_high_stress_classifications_indicator",
            "lower_outside_annual_stress": "lower_storage_outside_high_annual_stress_indicator",
            "persistent_lower_storage": "persistent_lower_storage_indicator",
            "persistent_compound": "persistent_lower_storage_and_high_annual_stress_indicator",
            "persistent_mismatch": "persistent_lower_storage_outside_high_stress_classifications_indicator",
            "trend_storage_decline": "significant_linear_storage_decline_indicator",
            "trend_compound": "linear_storage_decline_and_high_annual_stress_indicator",
            "compound_magnitude_pooled_sd": "lower_storage_and_high_stress_pooled_sd_1p5_indicator",
            "compound_magnitude_early_sd": "lower_storage_and_high_stress_early_sd_1p5_indicator",
            "compound_magnitude_robust_mad": "lower_storage_and_high_stress_robust_mad_1p5_indicator",
            "mismatch_magnitude_pooled_sd": "lower_storage_outside_high_stress_pooled_sd_1p5_indicator",
            "mismatch_magnitude_early_sd": "lower_storage_outside_high_stress_early_sd_1p5_indicator",
            "mismatch_magnitude_robust_mad": "lower_storage_outside_high_stress_robust_mad_1p5_indicator",
        }
    )

    level_fields = [
        "entity_id", "csr_w0_primary_shift_cm", "csr_w0_primary_shift_p",
        "csr_w0_primary_lower_flag", "gsfc_w0_primary_shift_cm",
        "gsfc_w0_primary_shift_p", "gsfc_w0_primary_lower_flag",
        "jpl_w0_primary_shift_cm", "jpl_w0_primary_shift_p",
        "jpl_w0_primary_lower_flag", "csr_years_below_reference_2019_2025",
        "gsfc_years_below_reference_2019_2025", "jpl_years_below_reference_2019_2025",
    ]
    level_detail = level[level_fields].rename(
        columns={
            "entity_id": "facility_id",
            "csr_w0_primary_shift_cm": "csr_storage_difference_2021_2026_minus_2002_2011_cm",
            "csr_w0_primary_shift_p": "csr_period_difference_p_value",
            "csr_w0_primary_lower_flag": "csr_lower_recent_storage_indicator",
            "gsfc_w0_primary_shift_cm": "gsfc_storage_difference_2021_2026_minus_2002_2011_cm",
            "gsfc_w0_primary_shift_p": "gsfc_period_difference_p_value",
            "gsfc_w0_primary_lower_flag": "gsfc_lower_recent_storage_indicator",
            "jpl_w0_primary_shift_cm": "jpl_storage_difference_2021_2026_minus_2002_2011_cm",
            "jpl_w0_primary_shift_p": "jpl_period_difference_p_value",
            "jpl_w0_primary_lower_flag": "jpl_lower_recent_storage_indicator",
            "csr_years_below_reference_2019_2025": "csr_years_below_reference_2019_2025",
            "gsfc_years_below_reference_2019_2025": "gsfc_years_below_reference_2019_2025",
            "jpl_years_below_reference_2019_2025": "jpl_years_below_reference_2019_2025",
        }
    )

    watergap_fields = [
        "entity_id", "watergap_match_distance_km", "watergap_grid_latitude",
        "watergap_grid_longitude", "watergap_basin_wsi", "watergap_routed_cell_wsi",
        "watergap_basin_assessed_flag", "watergap_routed_assessed_flag",
        "watergap_basin_high_stress_flag", "watergap_routed_high_stress_flag",
    ]
    watergap_detail = watergap[watergap_fields].rename(
        columns={
            "entity_id": "facility_id",
            "watergap_basin_wsi": "watergap_basin_water_stress_ratio",
            "watergap_routed_cell_wsi": "watergap_routed_cell_water_stress_ratio",
            "watergap_basin_assessed_flag": "watergap_basin_classification_available",
            "watergap_routed_assessed_flag": "watergap_routed_classification_available",
            "watergap_basin_high_stress_flag": "watergap_basin_high_stress_indicator",
            "watergap_routed_high_stress_flag": "watergap_routed_high_stress_indicator",
        }
    )

    facilities = facilities.merge(analytical, on="facility_id", validate="one_to_one")
    facilities = facilities.merge(level_detail, on="facility_id", validate="one_to_one")
    facilities = facilities.merge(watergap_detail, on="facility_id", validate="one_to_one")

    facilities["annual_water_stress_classification_available"] = facilities[
        "high_annual_water_stress_indicator"
    ].notna().astype(int)
    facilities["lower_storage_classification_available"] = facilities[
        "lower_recent_storage_indicator"
    ].notna().astype(int)
    facilities["joint_storage_stress_classification_available"] = (
        facilities["high_annual_water_stress_indicator"].notna()
        & facilities["lower_recent_storage_indicator"].notna()
    ).astype(int)
    facilities["watergap_basin_lower_storage_and_high_stress_indicator"] = np.where(
        facilities["watergap_basin_classification_available"].eq(1)
        & facilities["lower_recent_storage_indicator"].notna(),
        (
            facilities["watergap_basin_high_stress_indicator"].eq(1)
            & facilities["lower_recent_storage_indicator"].eq(1)
        ).astype(int),
        np.nan,
    )
    facilities["watergap_routed_lower_storage_and_high_stress_indicator"] = np.where(
        facilities["watergap_routed_classification_available"].eq(1)
        & facilities["lower_recent_storage_indicator"].notna(),
        (
            facilities["watergap_routed_high_stress_indicator"].eq(1)
            & facilities["lower_recent_storage_indicator"].eq(1)
        ).astype(int),
        np.nan,
    )

    preferred_order = [
        "facility_id", "data_center_name", "operator", "owner", "country",
        "country_iso2", "continent", "city", "state_region", "x_longitude",
        "y_latitude", "facility_status", "capacity_mw_max_reported", "cooling_type",
        "water_use_mgd_max_reported", "ai_classification", "year_announced_min",
        "year_start_min", "source_count", "source", "campus_id",
        "annual_water_stress_classification_available", "high_annual_water_stress_indicator",
        "lower_storage_classification_available", "lower_recent_storage_indicator",
        "joint_storage_stress_classification_available",
        "lower_storage_and_high_annual_stress_indicator",
        "lower_storage_outside_high_stress_classifications_indicator",
        "lower_storage_outside_high_annual_stress_indicator",
        "persistent_lower_storage_indicator",
        "persistent_lower_storage_and_high_annual_stress_indicator",
        "persistent_lower_storage_outside_high_stress_classifications_indicator",
        "mean_storage_difference_2021_2026_minus_2002_2011_cm",
        "csr_storage_difference_2021_2026_minus_2002_2011_cm",
        "csr_period_difference_p_value", "csr_lower_recent_storage_indicator",
        "gsfc_storage_difference_2021_2026_minus_2002_2011_cm",
        "gsfc_period_difference_p_value", "gsfc_lower_recent_storage_indicator",
        "jpl_storage_difference_2021_2026_minus_2002_2011_cm",
        "jpl_period_difference_p_value", "jpl_lower_recent_storage_indicator",
        "csr_years_below_reference_2019_2025",
        "gsfc_years_below_reference_2019_2025",
        "jpl_years_below_reference_2019_2025",
        "lower_storage_and_high_stress_pooled_sd_1p5_indicator",
        "lower_storage_and_high_stress_early_sd_1p5_indicator",
        "lower_storage_and_high_stress_robust_mad_1p5_indicator",
        "lower_storage_outside_high_stress_pooled_sd_1p5_indicator",
        "lower_storage_outside_high_stress_early_sd_1p5_indicator",
        "lower_storage_outside_high_stress_robust_mad_1p5_indicator",
        "maximum_glacier_fraction_near_storage_cells",
        "glacial_isostatic_adjustment_region_indicator", "storage_cell_combination",
        "aqueduct_string_id", "aqueduct_country_name", "aqueduct_admin1_name",
        "water_stress_area_km2", "aqueduct_baseline_water_stress_raw",
        "aqueduct_baseline_water_stress_score", "aqueduct_baseline_water_stress_cat",
        "aqueduct_baseline_water_stress_label", "aqueduct_arid_and_low_water_use_indicator",
        "aqueduct_monthly_water_stress_mean_score",
        "aqueduct_monthly_water_stress_maximum_score",
        "aqueduct_monthly_water_stress_minimum_score",
        "aqueduct_monthly_water_stress_score_sd",
        "aqueduct_monthly_water_stress_peak_month",
        "aqueduct_monthly_water_stress_peak_label",
        "aqueduct_months_high_or_extremely_high_water_stress",
        "aqueduct_interannual_variability_raw", "aqueduct_interannual_variability_score",
        "aqueduct_interannual_variability_cat", "aqueduct_interannual_variability_label",
        "aqueduct_drought_risk_raw", "aqueduct_drought_risk_score",
        "aqueduct_drought_risk_cat", "aqueduct_drought_risk_label",
        "watergap_match_distance_km", "watergap_grid_latitude", "watergap_grid_longitude",
        "watergap_basin_water_stress_ratio", "watergap_routed_cell_water_stress_ratio",
        "watergap_basin_classification_available", "watergap_routed_classification_available",
        "watergap_basin_high_stress_indicator", "watergap_routed_high_stress_indicator",
        "watergap_basin_lower_storage_and_high_stress_indicator",
        "watergap_routed_lower_storage_and_high_stress_indicator",
        "climate_annual_mean_temperature_c", "climate_max_temperature_warmest_month_c",
        "climate_annual_precipitation_mm", "climate_precipitation_driest_month_mm",
        "climate_precipitation_seasonality_cv", "ghsl_settlement_class_2020",
        "ghsl_urban_rural_class_2020",
        "csr_common_seasonal_hac12_slope_cm_per_year",
        "csr_common_seasonal_hac12_standard_error_cm_per_year",
        "csr_common_seasonal_hac12_p_value",
        "gsfc_common_seasonal_hac12_slope_cm_per_year",
        "gsfc_common_seasonal_hac12_standard_error_cm_per_year",
        "gsfc_common_seasonal_hac12_p_value",
        "jpl_common_seasonal_hac12_slope_cm_per_year",
        "jpl_common_seasonal_hac12_standard_error_cm_per_year",
        "jpl_common_seasonal_hac12_p_value",
        "significant_linear_storage_decline_indicator",
        "linear_storage_decline_and_high_annual_stress_indicator",
    ]
    facilities = facilities[preferred_order]

    checks = {
        "facilities": len(facilities),
        "annual_stress_assessed": int(facilities["annual_water_stress_classification_available"].sum()),
        "high_annual_stress": int(facilities["high_annual_water_stress_indicator"].sum(skipna=True)),
        "storage_assessed": int(facilities["lower_storage_classification_available"].sum()),
        "lower_storage": int(facilities["lower_recent_storage_indicator"].sum(skipna=True)),
        "joint_assessed": int(facilities["joint_storage_stress_classification_available"].sum()),
        "both_conditions": int(facilities["lower_storage_and_high_annual_stress_indicator"].sum(skipna=True)),
        "outside_high_stress": int(facilities["lower_storage_outside_high_stress_classifications_indicator"].sum(skipna=True)),
        "campuses": facilities["campus_id"].nunique(),
    }
    expected = {
        "facilities": 11_438,
        "annual_stress_assessed": 11_393,
        "high_annual_stress": 4_280,
        "storage_assessed": 11_336,
        "lower_storage": 5_170,
        "joint_assessed": 11_334,
        "both_conditions": 2_329,
        "outside_high_stress": 2_368,
        "campuses": 6_914,
    }
    if checks != expected:
        raise ValueError(f"Shared dataset validation failed: {checks}")

    facilities.to_csv(OUTPUT_DIR / "Facilities.csv", index=False)

    population_summary = pd.read_csv(STORAGE_TABLES / "storage_first_population_summary.csv")
    group_names = {
        "lower_storage": "Lower recent storage",
        "storage_stress_compound": "Lower storage under high annual water stress",
        "storage_stress_mismatch": "Lower storage outside high-stress classifications",
        "persistent_compound": "Persistent lower storage under high annual water stress",
        "all_facilities": "All mapped facilities",
        "compound_magnitude_pooled_sd": "Both conditions; reduction at least 1.5 pooled annual SD",
        "compound_magnitude_early_sd": "Both conditions; reduction at least 1.5 early-period annual SD",
        "compound_magnitude_robust_mad": "Both conditions; reduction at least 1.5 robust annual MAD",
        "mismatch_magnitude_pooled_sd": "Outside high-stress classifications; reduction at least 1.5 pooled annual SD",
        "mismatch_magnitude_early_sd": "Outside high-stress classifications; reduction at least 1.5 early-period annual SD",
        "mismatch_magnitude_robust_mad": "Outside high-stress classifications; reduction at least 1.5 robust annual MAD",
    }
    population_summary = population_summary[
        population_summary["group"].isin(group_names)
    ].copy()
    population_summary["classification"] = population_summary["group"].map(group_names)
    population_summary["distance"] = population_summary["radius_km"].map(
        lambda value: "Full water-stress area" if pd.isna(value) else f"{int(value)} km"
    )
    population_summary = population_summary[
        ["classification", "distance", "facilities", "campuses", "aqueduct_units", "population_2025"]
    ].rename(
        columns={
            "aqueduct_units": "water_stress_areas",
            "population_2025": "nearby_population_2025",
        }
    )

    area_detail = pd.read_csv(
        STORAGE_TABLES / "storage_first_population_by_unit_25km_storage_stress_compound.csv"
    ).rename(
        columns={
            "aqueduct_string_id": "water_stress_area_id",
            "population_2025": "nearby_population_within_25km_2025",
            "campus_memberships": "campus_area_memberships",
            "representative_country": "country",
            "representative_continent": "continent",
        }
    )
    population_summary.to_csv(OUTPUT_DIR / "Population_summary.csv", index=False)
    area_detail.to_csv(OUTPUT_DIR / "Population_by_area.csv", index=False)

    print(checks)
    print({"population_25km_both_conditions": float(
        population_summary.loc[
            (population_summary["classification"] == "Lower storage under high annual water stress")
            & (population_summary["distance"] == "25 km"),
            "nearby_population_2025",
        ].iloc[0]
    )})


if __name__ == "__main__":
    main()
