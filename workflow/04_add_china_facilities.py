#!/usr/bin/env python3
"""Build the China-corrected Freeze_updated_v4 analytical facility inventory.

The release preserves Freeze_updated_v3 unchanged. Its 155 mainland-China
facilities are merged with an independently published 2024 China POI inventory.
Two within-source exact-coordinate duplicate cases are resolved first, leaving
1,003 source facilities. Cross-source duplicates are then resolved one-to-one
within a conservative 0.5-km gate. Unmatched records from both sources are kept.
Reported coordinates are not moved; administrative checks are audit metadata.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.optimize import linear_sum_assignment
from shapely.ops import nearest_points


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
BASE = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595"
V3 = BASE / "Freeze_updated_v3"
V4 = BASE / "Freeze_updated_v4"
V3_DATA = V3 / "Freeze_updated_v3_entities_10476.csv"
RAW = ROOT / "china_gap_audit_2026-10-25/raw/china_datacenter_POI.csv"
ADMIN1 = ROOT / "china_gap_audit_2026-10-25/reference/ne_10m_admin_1/ne_10m_admin_1_states_provinces.shp"
ENRICHMENT_SCRIPT = ROOT / "data/raw/facility_sources/enrichment/build_analysis_ready_enrichment.py"
GRACE_SCRIPT = ROOT / "analysis/run_grace_product_robustness.py"
DOI_URL = "https://doi.org/10.57760/sciencedb.32970"
ARTICLE_DOI_URL = "https://doi.org/10.1038/s41597-026-07548-x"
COMMON_END = pd.Timestamp("2026-03-31")
GEOD = Geod(ellps="WGS84")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean_china_source() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW)
    required = {
        "Object-ID", "province", "cityname", "longitude", "latitude", "temp_C",
        "precip_mm", "elevation_m", "climate_zone_CN", "Type",
    }
    if set(raw.columns) != required or len(raw) != 1005:
        raise RuntimeError("Unexpected China source schema or row count")
    if raw[list(required)].isna().any().any():
        raise RuntimeError("China source unexpectedly contains missing values")
    if not raw.longitude.between(73, 135).all() or not raw.latitude.between(18, 54).all():
        raise RuntimeError("China source contains coordinates outside the expected domain")

    resolution_rows = []
    keep = pd.Series(True, index=raw.index)

    # Same source ID and coordinate, but inconsistent province. Fushun and the
    # coordinate are in Liaoning; retain that row and discard the Jilin duplicate.
    fushun = raw.index[raw["Object-ID"].eq("B0FFLBF5PQ")].tolist()
    if len(fushun) != 2:
        raise RuntimeError("Expected the published Fushun duplicate pair")
    kept_fushun = raw.loc[fushun].index[raw.loc[fushun, "province"].eq("Liaoning")][0]
    for idx in fushun:
        if idx != kept_fushun:
            keep.loc[idx] = False
    resolution_rows.append({
        "duplicate_group": "exact_coordinate_123.740158_41.799800",
        "retained_object_id": "B0FFLBF5PQ", "removed_object_id": "B0FFLBF5PQ",
        "retained_province": "Liaoning", "removed_province": "Jilin",
        "resolution": "Retained Liaoning because the city and coordinate are in Liaoning",
    })

    # Two different IDs describe one identical Chengdu facility coordinate and
    # facility type. Retain the lexicographically first stable source ID.
    chengdu_mask = raw.longitude.eq(103.877162) & raw.latitude.eq(30.670779)
    chengdu = raw.loc[chengdu_mask].sort_values("Object-ID")
    if len(chengdu) != 2:
        raise RuntimeError("Expected the published Chengdu duplicate pair")
    retained = chengdu.index[0]
    removed = chengdu.index[1]
    keep.loc[removed] = False
    resolution_rows.append({
        "duplicate_group": "exact_coordinate_103.877162_30.670779",
        "retained_object_id": raw.at[retained, "Object-ID"],
        "removed_object_id": raw.at[removed, "Object-ID"],
        "retained_province": raw.at[retained, "province"],
        "removed_province": raw.at[removed, "province"],
        "resolution": "Identical coordinate, city and type; retained lexicographically first source ID",
    })

    clean = raw.loc[keep].copy().reset_index(drop=True)
    clean["province_source_original"] = clean["province"]
    clean.loc[clean["Object-ID"].eq("B0FFG9MYCC"), "province"] = "Chongqing"
    clean["source_metadata_correction"] = pd.NA
    clean.loc[clean["Object-ID"].eq("B0FFG9MYCC"), "source_metadata_correction"] = (
        "Province corrected from Jiangxi to Chongqing; city and coordinate both identify Chongqing"
    )
    clean["source_rows_collapsed"] = 1
    clean.loc[clean["Object-ID"].eq("B0FFLBF5PQ"), "source_rows_collapsed"] = 2
    clean.loc[clean["Object-ID"].eq(raw.at[retained, "Object-ID"]), "source_rows_collapsed"] = 2
    if len(clean) != 1003 or clean["Object-ID"].nunique() != 1003:
        raise RuntimeError("China duplicate resolution did not yield 1,003 unique facilities")
    if clean.duplicated(["longitude", "latitude"]).any():
        raise RuntimeError("Exact-coordinate duplicates remain in cleaned China source")
    return clean, pd.DataFrame(resolution_rows)


def admin1_audit(clean: pd.DataFrame) -> pd.DataFrame:
    admin = gpd.read_file(ADMIN1)
    china = admin.loc[admin.adm0_a3.eq("CHN")].copy().to_crs(4326)
    points = gpd.GeoDataFrame(
        clean[["Object-ID", "province", "cityname", "longitude", "latitude"]].copy(),
        geometry=gpd.points_from_xy(clean.longitude, clean.latitude), crs=4326,
    )
    joined = gpd.sjoin(
        points, china[["name", "name_en", "geometry"]], how="left", predicate="within"
    ).sort_values("Object-ID").drop_duplicates("Object-ID")
    china_union = china.geometry.union_all()
    china_metric = china.to_crs(3857)
    rows = []
    for _, row in joined.iterrows():
        inside = pd.notna(row.get("index_right"))
        distance_km = 0.0
        nearest_name = row.get("name_en") if inside else pd.NA
        if not inside:
            p0, p1 = nearest_points(row.geometry, china_union)
            _, _, metres = GEOD.inv(p0.x, p0.y, p1.x, p1.y)
            distance_km = metres / 1000.0
            # Nearest province is audit metadata only; it never changes coordinates.
            p1_metric = gpd.GeoSeries([p1], crs=4326).to_crs(3857).iloc[0]
            distances = china_metric.geometry.distance(p1_metric)
            nearest_name = china.loc[distances.idxmin(), "name_en"]
        province_key = str(row.province).lower().replace(" ", "")
        polygon_key = str(row.get("name_en", "")).lower().replace(" ", "")
        agrees = bool(inside and (province_key in polygon_key or polygon_key in province_key))
        if row["Object-ID"] == "B0HB34631M":
            status = "boundary_label_disagreement_retained_source_hebei"
        elif inside and agrees:
            status = "inside_china_admin1_and_province_agrees"
        elif inside:
            status = "inside_china_admin1_source_province_differs"
        else:
            status = "near_china_boundary_or_coast"
        rows.append({
            "china_object_id": row["Object-ID"],
            "reported_province": row.province,
            "reported_city": row.cityname,
            "longitude": row.longitude,
            "latitude": row.latitude,
            "inside_independent_china_admin1": int(inside),
            "independent_admin1_name": row.get("name_en") if inside else nearest_name,
            "reported_province_agrees_with_polygon": int(agrees),
            "distance_to_china_admin1_or_coast_km": distance_km,
            "coordinate_validation_status": status,
            "coordinate_moved": 0,
        })
    audit = pd.DataFrame(rows)
    if audit.distance_to_china_admin1_or_coast_km.max() > 5.0:
        raise RuntimeError("A Chinese coordinate is unexpectedly far from the independent boundary layer")
    return audit


def cross_source_matches(old_china: pd.DataFrame, clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve one-to-one cross-source duplicates without campus-level collapsing.

    A 0.5-km gate is used because the published source explicitly reports facility
    locations rather than exact building footprints. The assignment is one-to-one,
    so multiple buildings on one campus are never collapsed onto a single new POI.
    Threshold sensitivity is retained for audit. The 0.1--0.5-km pairs are a small
    manually reviewed set; no pair beyond 0.5 km is removed.
    """
    old = old_china.reset_index(drop=True)
    new = clean.reset_index(drop=True)
    lat1 = np.radians(old.latitude.to_numpy(float))[:, None]
    lon1 = np.radians(old.longitude.to_numpy(float))[:, None]
    lat2 = np.radians(new.latitude.to_numpy(float))[None, :]
    lon2 = np.radians(new.longitude.to_numpy(float))[None, :]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    distance = 6371.0088 * 2 * np.arcsin(np.minimum(1, np.sqrt(a)))

    sensitivity = []
    assignments = {}
    for threshold in (0.05, 0.10, 0.25, 0.50, 1.00, 5.00):
        cost = np.where(distance <= threshold, distance, 1_000_000.0)
        r, c = linear_sum_assignment(cost)
        valid = cost[r, c] < 999_999
        pairs = list(zip(r[valid], c[valid]))
        assignments[threshold] = pairs
        sensitivity.append({
            "distance_gate_km": threshold,
            "one_to_one_pairs": len(pairs),
            "old_facilities_with_candidate": int((distance.min(axis=1) <= threshold).sum()),
            "new_facilities_with_candidate": int((distance.min(axis=0) <= threshold).sum()),
            "facilities_after_cross_source_dedup": int(len(old) + len(new) - len(pairs)),
        })

    rows = []
    for old_idx, new_idx in assignments[0.50]:
        km = float(distance[old_idx, new_idx])
        old_row, new_row = old.iloc[old_idx], new.iloc[new_idx]
        rows.append({
            "retained_entity_id": old_row.entity_id,
            "retained_old_record_id": old_row.record_id,
            "retained_old_name": old_row.data_center_name,
            "retained_old_spatial_tier": old_row.spatial_tier,
            "merged_china_object_id": new_row["Object-ID"],
            "new_source_city": new_row.cityname,
            "new_source_province": new_row.province,
            "old_latitude": old_row.latitude,
            "old_longitude": old_row.longitude,
            "new_latitude": new_row.latitude,
            "new_longitude": new_row.longitude,
            "distance_km": km,
            "match_confidence": "high" if km <= 0.10 else "reviewed_likely",
            "match_rule": "one-to-one minimum-distance assignment within 0.5 km",
            "coordinate_retained": "existing_v3",
            "manual_review_status": "reviewed; consistent with same mapped facility",
        })
    ledger = pd.DataFrame(rows).sort_values("distance_km").reset_index(drop=True)
    if ledger.retained_entity_id.duplicated().any() or ledger.merged_china_object_id.duplicated().any():
        raise RuntimeError("Cross-source matching is not one-to-one")
    if len(ledger) != 41:
        raise RuntimeError(f"Expected 41 reviewed cross-source duplicates at 0.5 km, found {len(ledger)}")
    return ledger, pd.DataFrame(sensitivity)


def enrich_china(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    enrichment = load_module("dc_enrichment_v4", ENRICHMENT_SCRIPT)
    grace_model = load_module("dc_grace_v4", GRACE_SCRIPT)
    loc = clean.rename(columns={"Object-ID": "china_object_id", "cityname": "city"}).copy()
    loc["record_id"] = "CHINA-SCIDB-" + loc.china_object_id.astype(str)
    base = loc[["record_id", "longitude", "latitude"]].copy()

    aqueduct, _ = enrichment.aqueduct_annual_join(base)
    monthly = enrichment.aqueduct_monthly_features(aqueduct["aqueduct_pfaf_id"])
    worldclim = enrichment.worldclim_features(base)
    ghsl = enrichment.ghsl_features(base)
    legacy = enrichment.grace_features(base)

    csr_full = grace_model.sample_regular_grid(grace_model.CSR, base)
    csr_common = grace_model.sample_regular_grid(grace_model.CSR, base, COMMON_END)
    gsfc_common = grace_model.sample_regular_grid(grace_model.GSFC, base, COMMON_END)
    jpl_common = grace_model.sample_regular_grid(grace_model.JPL, base, COMMON_END)
    fits = {
        "csr_full_original_ols": grace_model.fit_product(csr_full, seasonal=False, hac_lag=None),
        "csr_full_seasonal_hac12": grace_model.fit_product(csr_full, seasonal=True, hac_lag=12),
        "csr_full_seasonal_hac24": grace_model.fit_product(csr_full, seasonal=True, hac_lag=24),
        "csr_common_original_ols": grace_model.fit_product(csr_common, seasonal=False, hac_lag=None),
        "csr_common_seasonal_hac12": grace_model.fit_product(csr_common, seasonal=True, hac_lag=12),
        "csr_common_seasonal_hac24": grace_model.fit_product(csr_common, seasonal=True, hac_lag=24),
        "gsfc_common_original_ols": grace_model.fit_product(gsfc_common, seasonal=False, hac_lag=None),
        "gsfc_common_seasonal_hac12": grace_model.fit_product(gsfc_common, seasonal=True, hac_lag=12),
        "gsfc_common_seasonal_hac24": grace_model.fit_product(gsfc_common, seasonal=True, hac_lag=24),
        "jpl_common_original_ols": grace_model.fit_product(jpl_common, seasonal=False, hac_lag=None),
        "jpl_common_seasonal_hac12": grace_model.fit_product(jpl_common, seasonal=True, hac_lag=12),
        "jpl_common_seasonal_hac24": grace_model.fit_product(jpl_common, seasonal=True, hac_lag=24),
    }
    robust = pd.DataFrame(index=loc.index)
    model_rows = []
    high = pd.to_numeric(aqueduct.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce")
    for name, fit in fits.items():
        robust[f"{name}_slope_cm_per_year"] = fit["slope"]
        robust[f"{name}_standard_error_cm_per_year"] = fit["stderr"]
        robust[f"{name}_p_value"] = fit["p_value"]
        robust[f"{name}_decline_flag"] = fit["decline"]
        robust[f"{name}_significant_decline_flag"] = fit["significant_decline"]
        sig = np.asarray(fit["significant_decline"], int)
        valid = high.notna().to_numpy()
        model_rows.append({
            "model": name,
            "time_observations": fit["n_time"],
            "seasonal_month_fixed_effects": fit["seasonal_month_fixed_effects"],
            "hac_lag_months": fit["hac_lag_months"],
            "china_significant_decline_facilities": int(sig.sum()),
            "china_significant_decline_percent": float(sig.mean() * 100),
            "china_compound_facilities": int(((high.to_numpy() == 1) & (sig == 1) & valid).sum()),
            "china_compound_percent": float(((high.to_numpy()[valid] == 1) & (sig[valid] == 1)).mean() * 100),
        })
    c = robust["csr_common_seasonal_hac12_significant_decline_flag"].to_numpy(int)
    g = robust["gsfc_common_seasonal_hac12_significant_decline_flag"].to_numpy(int)
    j = robust["jpl_common_seasonal_hac12_significant_decline_flag"].to_numpy(int)
    count = c + g + j
    robust["common_hac12_all_three_significant_decline_flag"] = (count == 3).astype(int)
    robust["common_hac12_at_least_two_significant_decline_flag"] = (count >= 2).astype(int)
    robust["common_hac12_any_product_significant_decline_flag"] = (count >= 1).astype(int)
    robust["common_hac12_three_product_mean_slope_cm_per_year"] = robust[[
        "csr_common_seasonal_hac12_slope_cm_per_year",
        "gsfc_common_seasonal_hac12_slope_cm_per_year",
        "jpl_common_seasonal_hac12_slope_cm_per_year",
    ]].mean(axis=1)
    robust["grace_products_significant_decline_count"] = count

    result = pd.concat([
        loc.reset_index(drop=True), aqueduct.reset_index(drop=True), monthly.reset_index(drop=True),
        worldclim.reset_index(drop=True), legacy.reset_index(drop=True), ghsl.reset_index(drop=True),
        robust.reset_index(drop=True),
    ], axis=1)
    return result, pd.DataFrame(model_rows)


def build_china_rows(enriched: pd.DataFrame, audit: pd.DataFrame, v3_columns: list[str]) -> pd.DataFrame:
    d = enriched.merge(audit, on=["china_object_id", "longitude", "latitude"], how="left", validate="one_to_one")
    out = pd.DataFrame(index=d.index, columns=v3_columns, dtype=object)

    direct = [c for c in v3_columns if c in d.columns]
    out.loc[:, direct] = d[direct].to_numpy()
    out["record_id"] = d.record_id
    out["entity_id"] = d.record_id
    out["data_center_name"] = pd.NA
    out["country"] = "China"
    out["country_iso2"] = "CN"
    out["city"] = d.city
    out["state_region"] = d.province
    out["spatial_tier"] = "site_approximate"
    out["location_quality"] = "Peer-reviewed, manually screened POI; reported facility location, not guaranteed building footprint"
    out["coordinate_source"] = "Scientific Data 2024 China large-scale data-center POI dataset"
    out["country_assignment_method"] = "Source metadata checked against independent Natural Earth admin-1 polygons"
    out["coordinate_validation_status"] = d.coordinate_validation_status
    out["coordinate_validation_distance_km"] = d.distance_to_china_admin1_or_coast_km
    out["coordinate_validation_sources"] = "Scientific Data source; Natural Earth 10m admin-1 v5.1.1"
    out["coordinate_use_recommendation"] = "Use for regional/global exposure analysis; do not interpret as exact building footprint"
    out["candidate_class"] = "data_center"
    out["record_scope"] = "large-scale data-center facility"
    out["facility_status"] = "not reported"
    out["source_status_raw"] = pd.NA
    out["source_count"] = 1
    out["source_names"] = "China large-scale data-center POI dataset (Scientific Data, 2026; data year 2024)"
    out["source_record_count"] = d.source_rows_collapsed
    out["duplicate_records_collapsed"] = d.source_rows_collapsed - 1
    out["dedup_confidence"] = "high"
    out["dedup_methods"] = "exact coordinate + city + facility type; deterministic source-ID resolution"
    out["manual_review_required"] = False
    out["source_record_ids"] = d.china_object_id
    out["source_urls"] = DOI_URL + "; " + ARTICLE_DOI_URL
    out["notes"] = "Coordinates retained as published; source reports facility locations rather than exact building footprints"
    out["aqueduct_data_version"] = "Aqueduct 4.0 baseline annual and monthly"
    out["grace_data_version"] = "CSR RL06.3, GSFC RL06v2.0 and JPL RL06.3 mascons; common period 2002-04 to 2026-03"
    out["worldclim_data_version"] = "WorldClim 2.1 bioclimatic normals, 1970-2000, 5 arc-minute"
    out["ghsl_data_version"] = "GHS-SMOD R2023A v2.0, 2020, 30 arc-second"
    out["latitude_frozen_baseline"] = d.latitude
    out["longitude_frozen_baseline"] = d.longitude
    out["country_frozen_baseline"] = "China"
    out["country_iso2_frozen_baseline"] = "CN"
    out["audit_action"] = "retain_published_coordinate"
    out["audit_correction_reason"] = d.source_metadata_correction
    out["audit_correction_source_url"] = np.where(d.source_metadata_correction.notna(), ARTICLE_DOI_URL, pd.NA)
    out["entity_member_count"] = 1
    out["entity_member_record_ids"] = d.record_id
    out["entity_member_names"] = pd.NA
    out["analysis_counting_unit"] = "facility"
    out["entity_resolution_version"] = "Freeze_updated_v4 China source replacement"
    # Preserve the original iid-OLS CSR calculation under the explicit legacy
    # names used by the frozen schema.
    legacy_map = {
        "legacy_iid_ols_grace_tws_trend_cm_per_year_2002_2026": "grace_tws_trend_cm_per_year_2002_2026",
        "legacy_iid_ols_grace_tws_trend_standard_error": "grace_tws_trend_standard_error",
        "legacy_iid_ols_grace_tws_trend_p_value": "grace_tws_trend_p_value",
        "legacy_iid_ols_grace_tws_trend_r_squared": "grace_tws_trend_r_squared",
        "legacy_iid_ols_grace_tws_trend_class": "grace_tws_trend_class",
        "legacy_iid_ols_grace_tws_declining_flag": "grace_tws_declining_flag",
        "legacy_iid_ols_grace_tws_significant_decline_flag": "grace_tws_significant_decline_flag",
    }
    for target, source in legacy_map.items():
        out[target] = d[source]
    out["grace_tws_observation_count"] = d.grace_tws_observation_count
    out["grace_tws_trend_cm_per_year_2002_2026"] = d.csr_full_seasonal_hac12_slope_cm_per_year
    out["grace_tws_trend_standard_error"] = d.csr_full_seasonal_hac12_standard_error_cm_per_year
    out["grace_tws_trend_p_value"] = d.csr_full_seasonal_hac12_p_value
    out["grace_tws_declining_flag"] = d.csr_full_seasonal_hac12_decline_flag
    out["grace_tws_significant_decline_flag"] = d.csr_full_seasonal_hac12_significant_decline_flag
    out["grace_tws_primary_product"] = "CSR GRACE/GRACE-FO RL06.3"
    out["grace_tws_primary_trend_method"] = "month fixed effects + HAC(12)"
    slope = pd.to_numeric(d.csr_full_seasonal_hac12_slope_cm_per_year, errors="coerce")
    pval = pd.to_numeric(d.csr_full_seasonal_hac12_p_value, errors="coerce")
    out["grace_tws_trend_class"] = np.select(
        [(slope < 0) & (pval < .05), slope < 0, (slope > 0) & (pval < .05), slope > 0],
        ["significantly_declining", "declining_not_significant", "significantly_increasing", "increasing_not_significant"],
        default="no_estimate",
    )
    high = pd.to_numeric(d.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce").astype(float)
    csr_sig = pd.to_numeric(d.csr_full_seasonal_hac12_significant_decline_flag, errors="coerce").astype(float)
    ensemble_sig = pd.to_numeric(d.common_hac12_at_least_two_significant_decline_flag, errors="coerce").astype(float)
    out["compound_high_water_stress_and_significant_tws_decline_flag"] = ((high == 1) & (csr_sig == 1)).astype(int)
    out["legacy_iid_ols_compound_high_water_stress_and_significant_tws_decline_flag"] = (
        (high == 1) & (pd.to_numeric(d.grace_tws_significant_decline_flag, errors="coerce") == 1)
    ).astype(int)
    out["analysis_version"] = "Freeze_updated_v4"
    out["continent"] = "Asia"

    extra = pd.DataFrame({
        "china_source_object_id": d.china_object_id,
        "china_source_province_original": d.province_source_original,
        "china_source_province_clean": d.province,
        "china_source_city": d.city,
        "china_source_temperature_c": d.temp_C,
        "china_source_precipitation_mm": d.precip_mm,
        "china_source_elevation_m": d.elevation_m,
        "china_source_climate_zone": d.climate_zone_CN,
        "china_source_facility_type": d.Type,
        "china_source_metadata_correction": d.source_metadata_correction,
        "china_source_rows_collapsed": d.source_rows_collapsed,
        "china_independent_admin1_name": d.independent_admin1_name,
        "china_independent_admin1_inside_flag": d.inside_independent_china_admin1,
        "china_reported_province_polygon_agreement_flag": d.reported_province_agrees_with_polygon,
        "china_coordinate_to_admin_boundary_km": d.distance_to_china_admin1_or_coast_km,
        "common_hac12_three_product_mean_slope_cm_per_year": d.common_hac12_three_product_mean_slope_cm_per_year,
        "grace_products_significant_decline_count": d.grace_products_significant_decline_count,
        "ensemble_compound_flag": ((high == 1) & (ensemble_sig == 1)).astype(int),
    })
    return pd.concat([out.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)


def main() -> None:
    V4.mkdir(parents=True, exist_ok=True)
    v3 = pd.read_csv(V3_DATA, low_memory=False)
    if len(v3) != 10476 or v3.entity_id.nunique() != 10476:
        raise RuntimeError("Freeze_updated_v3 integrity check failed")
    clean, duplicates = clean_china_source()
    audit = admin1_audit(clean)
    old_china = v3.loc[v3.country_iso2.eq("CN")].copy()
    match_ledger, match_sensitivity = cross_source_matches(old_china, clean)
    enriched, china_models = enrich_china(clean)
    china_rows = build_china_rows(enriched, audit, list(v3.columns))

    # Retain all V3 facilities, including unmatched and matched mainland-China
    # records. Matched Chinese source rows contribute provenance/attributes to
    # their retained V3 facility rather than adding a second counting unit.
    retained = v3.copy()
    mean_col = "common_hac12_three_product_mean_slope_cm_per_year"
    retained[mean_col] = retained[[
        "csr_common_seasonal_hac12_slope_cm_per_year",
        "gsfc_common_seasonal_hac12_slope_cm_per_year",
        "jpl_common_seasonal_hac12_slope_cm_per_year",
    ]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    retained["grace_products_significant_decline_count"] = retained[[
        "csr_common_seasonal_hac12_significant_decline_flag",
        "gsfc_common_seasonal_hac12_significant_decline_flag",
        "jpl_common_seasonal_hac12_significant_decline_flag",
    ]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    high_old = pd.to_numeric(retained.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce")
    sig_old = pd.to_numeric(retained.common_hac12_at_least_two_significant_decline_flag, errors="coerce")
    retained["ensemble_compound_flag"] = np.where(high_old.notna() & sig_old.notna(), ((high_old == 1) & (sig_old == 1)).astype(int), np.nan)
    retained["analysis_counting_unit"] = "facility"
    retained["analysis_version"] = "Freeze_updated_v4"

    # Add the peer-reviewed source metadata to matched V3 rows.
    clean_lookup = clean.set_index("Object-ID")
    retained["china_cross_source_match_distance_km"] = np.nan
    retained["china_cross_source_match_confidence"] = pd.NA
    retained["china_cross_source_match_rule"] = pd.NA
    retained["china_source_object_id"] = pd.NA
    for _, match in match_ledger.iterrows():
        mask = retained.entity_id.eq(match.retained_entity_id)
        source = clean_lookup.loc[match.merged_china_object_id]
        retained.loc[mask, "china_cross_source_match_distance_km"] = match.distance_km
        retained.loc[mask, "china_cross_source_match_confidence"] = match.match_confidence
        retained.loc[mask, "china_cross_source_match_rule"] = match.match_rule
        retained.loc[mask, "china_source_object_id"] = match.merged_china_object_id
        retained.loc[mask, "source_count"] = pd.to_numeric(retained.loc[mask, "source_count"], errors="coerce").fillna(0) + 1
        retained.loc[mask, "source_names"] = retained.loc[mask, "source_names"].fillna("").astype(str) + "; Scientific Data China 2024"
        retained.loc[mask, "source_record_ids"] = retained.loc[mask, "source_record_ids"].fillna("").astype(str) + "; " + str(match.merged_china_object_id)
        retained.loc[mask, "source_urls"] = retained.loc[mask, "source_urls"].fillna("").astype(str) + "; " + DOI_URL
        retained.loc[mask, "duplicate_records_collapsed"] = pd.to_numeric(retained.loc[mask, "duplicate_records_collapsed"], errors="coerce").fillna(0) + 1
        retained.loc[mask, "notes"] = retained.loc[mask, "notes"].fillna("").astype(str) + "; cross-source duplicate merged one-to-one within 0.5 km"
        retained.loc[mask, "china_source_province_original"] = source.province_source_original
        retained.loc[mask, "china_source_province_clean"] = source.province
        retained.loc[mask, "china_source_city"] = source.cityname
        retained.loc[mask, "china_source_temperature_c"] = source.temp_C
        retained.loc[mask, "china_source_precipitation_mm"] = source.precip_mm
        retained.loc[mask, "china_source_elevation_m"] = source.elevation_m
        retained.loc[mask, "china_source_climate_zone"] = source.climate_zone_CN
        retained.loc[mask, "china_source_facility_type"] = source.Type

    matched_new_ids = set(match_ledger.merged_china_object_id.astype(str))
    unmatched_china_rows = china_rows.loc[~china_rows.china_source_object_id.astype(str).isin(matched_new_ids)].copy()
    if len(unmatched_china_rows) != 962:
        raise RuntimeError("Expected 962 unmatched new Chinese facilities")

    all_columns = list(dict.fromkeys(list(retained.columns) + list(unmatched_china_rows.columns)))
    combined = pd.concat([
        retained.reindex(columns=all_columns), unmatched_china_rows.reindex(columns=all_columns)
    ], ignore_index=True)
    combined = combined.sort_values(["country", "state_region", "city", "entity_id"], na_position="last").reset_index(drop=True)
    if len(combined) != 11438 or combined.entity_id.nunique() != 11438:
        raise RuntimeError("Expected 11,438 unique facilities after China merge and cross-source deduplication")
    if int(combined.country_iso2.eq("CN").sum()) != 1117:
        raise RuntimeError("Expected exactly 1,117 mainland-China facilities")
    if combined[["latitude", "longitude"]].isna().any().any():
        raise RuntimeError("Missing coordinates in V4")
    if not combined.latitude.between(-90, 90).all() or not combined.longitude.between(-180, 180).all():
        raise RuntimeError("Invalid coordinate ranges in V4")

    output = V4 / "Freeze_updated_v4_entities_11438.csv"
    combined.to_csv(output, index=False, lineterminator="\n")
    clean.to_csv(V4 / "Freeze_updated_v4_china_source_clean_1003.csv", index=False)
    enriched.to_csv(V4 / "Freeze_updated_v4_china_source_enriched_1003.csv", index=False)
    duplicates.to_csv(V4 / "Freeze_updated_v4_china_duplicate_resolution.csv", index=False)
    audit.to_csv(V4 / "Freeze_updated_v4_china_coordinate_validation.csv", index=False)
    china_models.to_csv(V4 / "Freeze_updated_v4_china_grace_model_summary.csv", index=False)
    match_ledger.to_csv(V4 / "Freeze_updated_v4_china_cross_source_match_ledger.csv", index=False)
    match_sensitivity.to_csv(V4 / "Freeze_updated_v4_china_cross_source_match_sensitivity.csv", index=False)

    high = pd.to_numeric(combined.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce")
    sig = pd.to_numeric(combined.common_hac12_at_least_two_significant_decline_flag, errors="coerce")
    valid = high.notna() & sig.notna()
    compound = valid & high.eq(1) & sig.eq(1)
    cn = combined.country_iso2.eq("CN")
    cn_valid = valid & cn
    summary = {
        "release": "Freeze_updated_v4",
        "analysis_date": "2026-10-25",
        "facilities": int(len(combined)),
        "unique_facility_ids": int(combined.entity_id.nunique()),
        "previous_release_facilities_retained": int(len(retained)),
        "previous_mainland_china_facilities_retained": int(v3.country_iso2.eq("CN").sum()),
        "published_china_source_rows": 1005,
        "exact_coordinate_duplicate_rows_removed": 2,
        "china_facilities_integrated": int(cn.sum()),
        "cross_source_duplicates_merged": int(len(match_ledger)),
        "new_china_facilities_added_after_cross_source_dedup": int(len(unmatched_china_rows)),
        "aqueduct_and_grace_valid_facilities": int(valid.sum()),
        "high_stress_facilities": int((high.eq(1) & valid).sum()),
        "high_stress_percent": float(high[valid].mean() * 100),
        "ensemble_decline_facilities": int(sig.eq(1).sum()),
        "ensemble_decline_denominator": int(sig.notna().sum()),
        "ensemble_decline_percent": float(sig[sig.notna()].mean() * 100),
        "ensemble_decline_facilities_in_classifiable_intersection": int((sig.eq(1) & valid).sum()),
        "ensemble_decline_classifiable_intersection_denominator": int(valid.sum()),
        "ensemble_decline_classifiable_intersection_percent": float(sig[valid].mean() * 100),
        "compound_facilities": int(compound.sum()),
        "compound_percent": float(compound.sum() / valid.sum() * 100),
        "china_valid_facilities": int(cn_valid.sum()),
        "china_high_stress_facilities": int((cn_valid & high.eq(1)).sum()),
        "china_high_stress_percent": float(high[cn_valid].mean() * 100),
        "china_ensemble_decline_facilities": int((cn_valid & sig.eq(1)).sum()),
        "china_ensemble_decline_percent": float(sig[cn_valid].mean() * 100),
        "china_compound_facilities": int((cn_valid & high.eq(1) & sig.eq(1)).sum()),
        "china_compound_percent": float((high[cn_valid].eq(1) & sig[cn_valid].eq(1)).mean() * 100),
        "coordinate_tiers": combined.spatial_tier.value_counts(dropna=False).to_dict(),
        "china_coordinate_audit": {
            "inside_independent_admin1": int(audit.inside_independent_china_admin1.sum()),
            "near_boundary_or_coast": int((audit.inside_independent_china_admin1 == 0).sum()),
            "maximum_distance_km": float(audit.distance_to_china_admin1_or_coast_km.max()),
            "coordinates_moved": 0,
        },
        "source_sha256": sha256(RAW),
        "master_sha256": sha256(output),
    }
    (V4 / "Freeze_updated_v4_core_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
