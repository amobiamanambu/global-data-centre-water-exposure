#!/usr/bin/env python3
"""Build one analysis-ready global data-center CSV without dropping any facility.

The facility inventory is treated as a single analytical population.  The existing
``spatial_tier`` field is retained only as coordinate metadata.  Environmental
attributes are assigned at the best available source resolution and include
transparent spatial-match fields.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy import stats
import xarray as xr


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
INPUT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/global_data_center_clean_dataset_2026-10-24.csv"
OUTPUT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/global_data_center_analysis_ready_enriched_2026-10-24.csv"
ENRICHMENT = ROOT / "data/raw/facility_sources/enrichment"
AQUEDUCT_GDB = ENRICHMENT / "raw/aqueduct/extracted/Aqueduct40_waterrisk_download_Y2023M07D05/GDB/Aq40_Y2023D07M05.gdb"
WORLDCLIM_DIR = ENRICHMENT / "raw/worldclim/extracted"
GRACE_NC = ENRICHMENT / "raw/grace/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"
GHSL_SMOD = ENRICHMENT / "raw/ghsl/extracted/GHS_SMOD_E2020_GLOBE_R2023A_4326_30ss_V2_0.tif"


AQUEDUCT_INDICATORS = {
    "bws": "baseline_water_stress",
    "bwd": "baseline_water_depletion",
    "iav": "interannual_variability",
    "sev": "seasonal_variability",
    "gtd": "groundwater_table_decline",
    "rfr": "riverine_flood_risk",
    "cfr": "coastal_flood_risk",
    "drr": "drought_risk",
    "ucw": "untreated_connected_wastewater",
    "cep": "coastal_eutrophication_potential",
    "udw": "unimproved_or_no_drinking_water",
    "usa": "unimproved_or_no_sanitation",
    "rri": "peak_reprisk_country_esg_risk",
    "w_awr_def_tot": "overall_water_risk",
}

WORLDCLIM_VARIABLES = {
    1: "climate_annual_mean_temperature_c",
    5: "climate_max_temperature_warmest_month_c",
    10: "climate_mean_temperature_warmest_quarter_c",
    12: "climate_annual_precipitation_mm",
    14: "climate_precipitation_driest_month_mm",
    15: "climate_precipitation_seasonality_cv",
    18: "climate_precipitation_warmest_quarter_mm",
}

GHSL_SMOD_CLASSES = {
    10: "Water grid cell",
    11: "Very low density rural",
    12: "Low density rural",
    13: "Rural cluster",
    21: "Suburban or peri-urban",
    22: "Semi-dense urban cluster",
    23: "Dense urban cluster",
    30: "Urban centre",
}


def haversine_km(lon1, lat1, lon2, lat2):
    """Vectorized great-circle distance."""
    lon1, lat1, lon2, lat2 = map(np.asarray, (lon1, lat1, lon2, lat2))
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.minimum(1, np.sqrt(a)))


def clean_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    for col in frame.select_dtypes(include=["object", "string"]).columns:
        frame[col] = (
            frame[col]
            .astype("string")
            .str.replace(r"[\r\n\t]+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
    return frame


def aqueduct_annual_join(facilities: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_columns = [
        "string_id",
        "aq30_id",
        "pfaf_id",
        "gid_0",
        "name_0",
        "gid_1",
        "name_1",
        "area_km2",
    ]
    for code in AQUEDUCT_INDICATORS:
        source_columns.extend([f"{code}_raw", f"{code}_score", f"{code}_cat", f"{code}_label"])

    aq = gpd.read_file(
        AQUEDUCT_GDB,
        layer="baseline_annual",
        columns=source_columns + ["geometry"],
    )
    aq = aq.loc[~aq.geometry.is_empty & aq.geometry.notna()].copy()
    aq["_aq_area_sort"] = pd.to_numeric(aq["area_km2"], errors="coerce").fillna(np.inf)

    points = gpd.GeoDataFrame(
        facilities[["record_id", "longitude", "latitude"]].copy(),
        geometry=gpd.points_from_xy(facilities["longitude"], facilities["latitude"]),
        crs="EPSG:4326",
    )
    points["_rowid"] = np.arange(len(points))

    joined = gpd.sjoin(points, aq, how="left", predicate="within")
    joined = joined.sort_values(["_rowid", "_aq_area_sort"], na_position="last").drop_duplicates("_rowid")
    joined = joined.set_index("_rowid").reindex(np.arange(len(points)))
    joined["aqueduct_match_method"] = np.where(joined["index_right"].notna(), "point_in_catchment", pd.NA)
    joined["aqueduct_match_distance_km"] = np.where(joined["index_right"].notna(), 0.0, np.nan)

    missing_ids = joined.index[joined["index_right"].isna()].to_numpy()
    if len(missing_ids):
        # Nearest assignment is used only for coastal/offshore coordinate centroids.
        # Web Mercator selects the candidate; geodesic distance is recorded separately.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            near = gpd.sjoin_nearest(
                points.loc[points["_rowid"].isin(missing_ids)].to_crs(3857),
                aq.to_crs(3857),
                how="left",
                distance_col="_distance_m_mercator",
            )
        near = near.sort_values(["_rowid", "_distance_m_mercator"]).drop_duplicates("_rowid").set_index("_rowid")
        aq_wgs = aq.geometry
        for rowid, row in near.iterrows():
            right_idx = row.get("index_right")
            if pd.isna(right_idx):
                continue
            right_idx = int(right_idx)
            point = points.loc[points["_rowid"] == rowid, "geometry"].iloc[0]
            boundary_point = aq_wgs.loc[right_idx].boundary.interpolate(aq_wgs.loc[right_idx].boundary.project(point))
            distance = float(haversine_km(point.x, point.y, boundary_point.x, boundary_point.y))
            for col in source_columns + ["_aq_area_sort"]:
                joined.at[rowid, col] = aq.at[right_idx, col]
            joined.at[rowid, "index_right"] = right_idx
            joined.at[rowid, "aqueduct_match_method"] = "nearest_catchment"
            joined.at[rowid, "aqueduct_match_distance_km"] = distance

    result = pd.DataFrame(index=np.arange(len(facilities)))
    id_renames = {
        "string_id": "aqueduct_string_id",
        "aq30_id": "aqueduct_aq30_id",
        "pfaf_id": "aqueduct_pfaf_id",
        "gid_0": "aqueduct_country_code",
        "name_0": "aqueduct_country_name",
        "gid_1": "aqueduct_admin1_code",
        "name_1": "aqueduct_admin1_name",
        "area_km2": "aqueduct_catchment_area_km2",
    }
    for src, dst in id_renames.items():
        result[dst] = joined[src].to_numpy()
    result["aqueduct_match_method"] = joined["aqueduct_match_method"].to_numpy()
    result["aqueduct_match_distance_km"] = pd.to_numeric(joined["aqueduct_match_distance_km"], errors="coerce").to_numpy()

    for code, full_name in AQUEDUCT_INDICATORS.items():
        for suffix in ("raw", "score", "cat", "label"):
            src = f"{code}_{suffix}"
            dst = f"aqueduct_{full_name}_{suffix}"
            values = joined[src]
            if suffix in {"raw", "score", "cat"}:
                values = pd.to_numeric(values, errors="coerce").mask(lambda x: x <= -9990)
            result[dst] = values.to_numpy()

    stress_cat = pd.to_numeric(result["aqueduct_baseline_water_stress_cat"], errors="coerce")
    stress_available = stress_cat.notna() & result["aqueduct_baseline_water_stress_label"].ne("No Data")
    high_stress_flag = pd.Series(pd.NA, index=result.index, dtype="Int64")
    high_stress_flag.loc[stress_available] = (stress_cat.loc[stress_available] >= 3).astype(int)
    result["aqueduct_high_or_extremely_high_water_stress_flag"] = high_stress_flag
    arid_flag = pd.Series(pd.NA, index=result.index, dtype="Int64")
    arid_flag.loc[stress_available] = result.loc[
        stress_available, "aqueduct_baseline_water_stress_label"
    ].astype("string").str.contains("Arid", case=False, na=False).astype(int)
    result["aqueduct_arid_and_low_water_use_flag"] = arid_flag
    result["aqueduct_core_data_available_flag"] = result[
        "aqueduct_baseline_water_stress_score"
    ].notna().astype("Int64")
    return result, aq


def aqueduct_monthly_features(aqueduct_ids: pd.Series) -> pd.DataFrame:
    columns = ["pfaf_id"]
    for month in range(1, 13):
        mm = f"{month:02d}"
        columns.extend([
            f"bws_{mm}_score", f"bws_{mm}_label",
            f"bwd_{mm}_score", f"bwd_{mm}_label",
        ])
    monthly = gpd.read_file(
        AQUEDUCT_GDB,
        layer="baseline_monthly",
        columns=columns,
        ignore_geometry=True,
    )
    monthly = pd.DataFrame(monthly).drop_duplicates("pfaf_id").copy()
    monthly["_pfaf_key"] = pd.to_numeric(monthly["pfaf_id"], errors="coerce").round().astype("Int64")

    out = pd.DataFrame({"_pfaf_key": monthly["_pfaf_key"]})
    for short, label in (("bws", "water_stress"), ("bwd", "water_depletion")):
        score_cols = [f"{short}_{m:02d}_score" for m in range(1, 13)]
        label_cols = [f"{short}_{m:02d}_label" for m in range(1, 13)]
        scores = monthly[score_cols].apply(pd.to_numeric, errors="coerce").replace({-9999: np.nan}).to_numpy(float)
        valid = np.isfinite(scores)
        safe = np.where(valid, scores, -np.inf)
        peak_index = np.argmax(safe, axis=1)
        no_data = ~valid.any(axis=1)
        peak_month = (peak_index + 1).astype(float)
        peak_month[no_data] = np.nan
        peak_labels = monthly[label_cols].astype("string").to_numpy()[np.arange(len(monthly)), peak_index]
        peak_labels = pd.Series(peak_labels).mask(no_data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out[f"aqueduct_monthly_{label}_mean_score"] = np.nanmean(scores, axis=1)
            out[f"aqueduct_monthly_{label}_maximum_score"] = np.nanmax(scores, axis=1)
            out[f"aqueduct_monthly_{label}_minimum_score"] = np.nanmin(scores, axis=1)
            out[f"aqueduct_monthly_{label}_score_sd"] = np.nanstd(scores, axis=1)
        out[f"aqueduct_monthly_{label}_peak_month"] = peak_month
        out[f"aqueduct_monthly_{label}_peak_label"] = peak_labels.to_numpy()
        out[f"aqueduct_months_high_or_extremely_high_{label}"] = np.where(
            valid.any(axis=1), (scores >= 3).sum(axis=1), np.nan
        )

    key = pd.to_numeric(aqueduct_ids, errors="coerce").round().astype("Int64").rename("_pfaf_key")
    result = key.to_frame().merge(out, how="left", on="_pfaf_key", sort=False).drop(columns="_pfaf_key")
    result.index = np.arange(len(result))
    return result


def nearest_valid_worldclim_coordinate(dataset, lon: float, lat: float) -> tuple[float, float] | None:
    row, col = dataset.index(lon, lat)
    row = int(np.clip(row, 0, dataset.height - 1))
    col = int(np.clip(col, 0, dataset.width - 1))
    for radius in (1, 2, 4, 8, 16, 32, 64, 128):
        row0, row1 = max(0, row - radius), min(dataset.height, row + radius + 1)
        col0, col1 = max(0, col - radius), min(dataset.width, col + radius + 1)
        block = dataset.read(1, window=Window(col0, row0, col1 - col0, row1 - row0), masked=True)
        valid = ~np.ma.getmaskarray(block)
        if valid.any():
            rr, cc = np.where(valid)
            global_rr, global_cc = rr + row0, cc + col0
            best = np.argmin((global_rr - row) ** 2 + (global_cc - col) ** 2)
            x, y = dataset.xy(int(global_rr[best]), int(global_cc[best]))
            return float(x), float(y)
    return None


def worldclim_features(facilities: pd.DataFrame) -> pd.DataFrame:
    original = list(zip(facilities["longitude"].astype(float), facilities["latitude"].astype(float)))
    reference_path = WORLDCLIM_DIR / "wc2.1_5m_bio_1.tif"
    with rasterio.open(reference_path) as ref:
        initial = np.array([v[0] for v in ref.sample(original, masked=True)], dtype=float)
        invalid = ~np.isfinite(initial) | (initial <= -1e20)
        adjusted = original.copy()
        methods = np.where(invalid, "nearest_valid_land_cell", "coordinate_cell").astype(object)
        sampled_lons = facilities["longitude"].astype(float).to_numpy(copy=True)
        sampled_lats = facilities["latitude"].astype(float).to_numpy(copy=True)
        for idx in np.where(invalid)[0]:
            replacement = nearest_valid_worldclim_coordinate(ref, *original[idx])
            if replacement is None:
                methods[idx] = "unavailable"
                continue
            adjusted[idx] = replacement
            sampled_lons[idx], sampled_lats[idx] = replacement

    result = pd.DataFrame(index=np.arange(len(facilities)))
    result["worldclim_match_method"] = methods
    result["worldclim_sampled_longitude"] = sampled_lons
    result["worldclim_sampled_latitude"] = sampled_lats
    result["worldclim_match_distance_km"] = haversine_km(
        facilities["longitude"].to_numpy(float), facilities["latitude"].to_numpy(float), sampled_lons, sampled_lats
    )
    for bio_number, name in WORLDCLIM_VARIABLES.items():
        path = WORLDCLIM_DIR / f"wc2.1_5m_bio_{bio_number}.tif"
        with rasterio.open(path) as dataset:
            values = np.array([v[0] for v in dataset.sample(adjusted, masked=True)], dtype=float)
            values[(~np.isfinite(values)) | (values <= -1e20)] = np.nan
            result[name] = values
    return result


def grace_features(facilities: pd.DataFrame) -> pd.DataFrame:
    with xr.open_dataset(GRACE_NC, decode_times=False) as ds:
        lat_values = ds["lat"].values.astype(float)
        lon_values = ds["lon"].values.astype(float)
        point_lat = facilities["latitude"].to_numpy(float)
        point_lon_360 = np.mod(facilities["longitude"].to_numpy(float), 360.0)
        lat_idx = np.abs(lat_values[:, None] - point_lat[None, :]).argmin(axis=0)
        # Circular longitude difference avoids the 0/360 seam.
        lon_diff = np.abs(lon_values[:, None] - point_lon_360[None, :])
        lon_diff = np.minimum(lon_diff, 360.0 - lon_diff)
        lon_idx = lon_diff.argmin(axis=0)

        pairs = np.column_stack([lat_idx, lon_idx])
        unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
        selected = ds["lwe_thickness"].isel(
            lat=xr.DataArray(unique_pairs[:, 0], dims="site"),
            lon=xr.DataArray(unique_pairs[:, 1], dims="site"),
        ).values.astype(float)
        # selected has dimensions time x site.
        time_days = ds["time"].values.astype(float)
        time_years = time_days / 365.2425

    valid = np.isfinite(selected)
    n = valid.sum(axis=0).astype(float)
    x = time_years[:, None]
    x_mean = np.divide((valid * x).sum(axis=0), n, out=np.full_like(n, np.nan), where=n > 0)
    y_mean = np.divide(np.where(valid, selected, 0).sum(axis=0), n, out=np.full_like(n, np.nan), where=n > 0)
    dx = x - x_mean
    dy = selected - y_mean
    sxx = np.where(valid, dx * dx, 0).sum(axis=0)
    sxy = np.where(valid, dx * dy, 0).sum(axis=0)
    syy = np.where(valid, dy * dy, 0).sum(axis=0)
    slope = np.divide(sxy, sxx, out=np.full_like(sxy, np.nan), where=sxx > 0)
    intercept = y_mean - slope * x_mean
    residual = selected - (intercept[None, :] + slope[None, :] * x)
    sse = np.where(valid, residual * residual, 0).sum(axis=0)
    stderr = np.sqrt(np.divide(sse, np.maximum(n - 2, 1)) / sxx)
    t_stat = np.divide(slope, stderr, out=np.full_like(slope, np.nan), where=stderr > 0)
    p_value = 2 * stats.t.sf(np.abs(t_stat), np.maximum(n - 2, 1))
    r_squared = np.divide(sxy * sxy, sxx * syy, out=np.full_like(sxy, np.nan), where=(sxx > 0) & (syy > 0))

    slope_all = slope[inverse]
    stderr_all = stderr[inverse]
    p_all = p_value[inverse]
    r2_all = r_squared[inverse]
    n_all = n[inverse]
    grid_lats = lat_values[lat_idx]
    grid_lons_360 = lon_values[lon_idx]
    grid_lons = np.where(grid_lons_360 > 180, grid_lons_360 - 360, grid_lons_360)

    trend_class = np.select(
        [
            (slope_all < 0) & (p_all < 0.05),
            (slope_all < 0) & (p_all >= 0.05),
            (slope_all > 0) & (p_all < 0.05),
            (slope_all > 0) & (p_all >= 0.05),
        ],
        [
            "significantly_declining",
            "declining_not_significant",
            "significantly_increasing",
            "increasing_not_significant",
        ],
        default="no_estimate",
    )

    result = pd.DataFrame(index=np.arange(len(facilities)))
    result["grace_grid_id"] = [f"CSR025_{la:.3f}_{lo:.3f}" for la, lo in zip(grid_lats, grid_lons)]
    result["grace_grid_latitude"] = grid_lats
    result["grace_grid_longitude"] = grid_lons
    result["grace_match_distance_km"] = haversine_km(
        facilities["longitude"].to_numpy(float), facilities["latitude"].to_numpy(float), grid_lons, grid_lats
    )
    result["grace_tws_trend_cm_per_year_2002_2026"] = slope_all
    result["grace_tws_trend_standard_error"] = stderr_all
    result["grace_tws_trend_p_value"] = p_all
    result["grace_tws_trend_r_squared"] = r2_all
    result["grace_tws_observation_count"] = pd.array(n_all, dtype="Int64")
    result["grace_tws_trend_class"] = trend_class
    result["grace_tws_declining_flag"] = pd.array(slope_all < 0, dtype="Int64")
    result["grace_tws_significant_decline_flag"] = pd.array(
        (slope_all < 0) & (p_all < 0.05), dtype="Int64"
    )
    return result


def ghsl_features(facilities: pd.DataFrame) -> pd.DataFrame:
    coordinates = list(zip(facilities["longitude"].astype(float), facilities["latitude"].astype(float)))
    with rasterio.open(GHSL_SMOD) as dataset:
        values = np.array([v[0] for v in dataset.sample(coordinates, masked=True)], dtype=float)
        values[(~np.isfinite(values)) | (values == dataset.nodata)] = np.nan
    codes = pd.array(values, dtype="Int64")
    labels = pd.Series(codes).map(GHSL_SMOD_CLASSES).astype("string")
    broad = pd.Series(pd.NA, index=np.arange(len(facilities)), dtype="string")
    broad.loc[pd.Series(codes).eq(10)] = "water"
    broad.loc[pd.Series(codes).between(11, 13)] = "rural"
    broad.loc[pd.Series(codes).between(21, 30)] = "urban"
    return pd.DataFrame(
        {
            "ghsl_settlement_class_code_2020": codes,
            "ghsl_settlement_class_2020": labels,
            "ghsl_urban_rural_class_2020": broad,
        }
    )


def main() -> None:
    facilities = pd.read_csv(INPUT, low_memory=False)
    if len(facilities) != 10522 or facilities["record_id"].nunique() != 10522:
        raise ValueError("Expected exactly 10,522 unique facility records")
    if facilities[["latitude", "longitude"]].isna().any().any():
        raise ValueError("All facilities must have coordinates")

    aqueduct, _ = aqueduct_annual_join(facilities)
    monthly = aqueduct_monthly_features(aqueduct["aqueduct_pfaf_id"])
    worldclim = worldclim_features(facilities)
    grace = grace_features(facilities)
    ghsl = ghsl_features(facilities)

    enriched = pd.concat(
        [
            facilities.reset_index(drop=True),
            aqueduct.reset_index(drop=True),
            monthly.reset_index(drop=True),
            worldclim.reset_index(drop=True),
            grace.reset_index(drop=True),
            ghsl.reset_index(drop=True),
        ],
        axis=1,
    )
    compound_available = (
        enriched["aqueduct_high_or_extremely_high_water_stress_flag"].notna()
        & enriched["grace_tws_significant_decline_flag"].notna()
    )
    compound = pd.Series(pd.NA, index=enriched.index, dtype="Int64")
    compound.loc[compound_available] = (
        (enriched.loc[compound_available, "aqueduct_high_or_extremely_high_water_stress_flag"] == 1)
        & (enriched.loc[compound_available, "grace_tws_significant_decline_flag"] == 1)
    ).astype(int)
    enriched["compound_high_water_stress_and_significant_tws_decline_flag"] = compound
    enriched["aqueduct_data_version"] = "Aqueduct 4.0 baseline annual and monthly"
    enriched["grace_data_version"] = "CSR GRACE/GRACE-FO RL06.3 mascons, 2002-04 to 2026-08"
    enriched["worldclim_data_version"] = "WorldClim 2.1 bioclimatic normals, 1970-2000, 5 arc-minute"
    enriched["ghsl_data_version"] = "GHS-SMOD R2023A v2.0, 2020, 30 arc-second"
    enriched = clean_text_columns(enriched)

    if len(enriched) != 10522 or enriched["record_id"].nunique() != 10522:
        raise ValueError("Enrichment changed the facility population")
    if not np.array_equal(
        enriched["record_id"].astype(str).to_numpy(),
        facilities["record_id"].astype(str).to_numpy(),
    ):
        raise ValueError("Enrichment changed facility row order")
    if enriched[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Enrichment lost facility coordinates")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUTPUT, index=False, lineterminator="\n")
    print(f"WROTE {OUTPUT}")
    print(f"ROWS {len(enriched)}")
    print(f"COLUMNS {len(enriched.columns)}")
    print("AQUEDUCT_MATCH", enriched["aqueduct_match_method"].value_counts(dropna=False).to_dict())
    print("WORLDCLIM_MATCH", enriched["worldclim_match_method"].value_counts(dropna=False).to_dict())
    print("AQUEDUCT_MISSING", int(enriched["aqueduct_baseline_water_stress_score"].isna().sum()))
    print("WORLDCLIM_MISSING", int(enriched["climate_annual_mean_temperature_c"].isna().sum()))
    print("GRACE_MISSING", int(enriched["grace_tws_trend_cm_per_year_2002_2026"].isna().sum()))
    print("GHSL_MISSING", int(enriched["ghsl_settlement_class_code_2020"].isna().sum()))
    print("SPATIAL_TIER_COUNTS", enriched["spatial_tier"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
