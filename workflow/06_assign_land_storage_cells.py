#!/usr/bin/env python3
"""Build the authoritative land-aware GRACE/GRACE-FO facility classification.

The recommended rule keeps the value at the coordinate cell when that cell is
land.  When it is ocean, the nearest land cell in the immediately adjacent
grid-cell neighbourhood is used.  If no adjacent land cell exists, the product
is unavailable for that facility.  Direct-land-only, two-cell-neighbourhood,
and unlimited-nearest-land alternatives are retained as sensitivities.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = (
    ROOT
    / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595"
    / "Freeze_updated_v4/land_aware_grace"
)
OUT.mkdir(parents=True, exist_ok=True)

FACILITIES = (
    ROOT
    / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595"
    / "Freeze_updated_v4/Freeze_updated_v4_entities_11438.csv"
)
GRACE_SCRIPT = ROOT / "analysis/run_grace_product_robustness.py"
COMMON_END = pd.Timestamp("2026-03-31")

PRODUCTS = {
    "csr": {
        "data": ROOT / "data/raw/facility_sources/enrichment/raw/grace/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc",
        "mask": ROOT / "data/raw/facility_sources/enrichment/raw/grace/CSR_GRACE_GRACE-FO_RL06_Mascons_v02_LandMask.nc",
        "mask_var": "LO_val",
        "slope": "csr_common_seasonal_hac12_slope_cm_per_year",
        "p": "csr_common_seasonal_hac12_p_value",
        "sig": "csr_common_seasonal_hac12_significant_decline_flag",
    },
    "gsfc": {
        "data": ROOT / "data/raw/facility_sources/enrichment/raw/grace_gsfc/GSFC.glb.200204_202603_RL06v2.0_OBP-ICE6GD_HALFDEGREE.nc",
        "mask": None,
        "mask_var": "land_mask",
        "slope": "gsfc_common_seasonal_hac12_slope_cm_per_year",
        "p": "gsfc_common_seasonal_hac12_p_value",
        "sig": "gsfc_common_seasonal_hac12_significant_decline_flag",
    },
    "jpl": {
        "data": ROOT / "data/raw/facility_sources/enrichment/raw/grace_jpl/GRCTellus.JPL.200204_202607.GLO.RL06.3M.MSCNv04CRI.nc",
        "mask": None,
        "mask_var": "land_mask",
        "slope": "jpl_common_seasonal_hac12_slope_cm_per_year",
        "p": "jpl_common_seasonal_hac12_p_value",
        "sig": "jpl_common_seasonal_hac12_significant_decline_flag",
    },
}


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("grace_fit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def xyz(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat = np.radians(latitude)
    lon = np.radians(longitude)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def great_circle_km(lat1, lon1, lat2, lon2):
    a = xyz(np.asarray(lat1), np.asarray(lon1))
    b = xyz(np.asarray(lat2), np.asarray(lon2))
    chord = np.linalg.norm(a - b, axis=1)
    return 6371.0088 * 2 * np.arcsin(np.clip(chord / 2, 0, 1))


def nearest_grid_indices(grid: np.ndarray, points: np.ndarray, circular: bool = False) -> np.ndarray:
    delta = np.abs(grid[:, None] - points[None, :])
    if circular:
        delta = np.minimum(delta, 360 - delta)
    return delta.argmin(axis=0)


def local_land_assignment(mask: np.ndarray, lat_index: int, lon_index: int, radius: int,
                          lat_grid: np.ndarray, lon_grid: np.ndarray,
                          point_lat: float, point_lon: float) -> tuple[int, int] | None:
    lat_candidates = np.arange(max(0, lat_index - radius), min(len(lat_grid), lat_index + radius + 1))
    lon_candidates = np.arange(lon_index - radius, lon_index + radius + 1) % len(lon_grid)
    ii, jj = np.where(mask[np.ix_(lat_candidates, lon_candidates)] == 1)
    if len(ii) == 0:
        return None
    rows = lat_candidates[ii]
    cols = lon_candidates[jj]
    distances = great_circle_km(
        np.full(len(rows), point_lat), np.full(len(rows), point_lon),
        lat_grid[rows], lon_grid[cols],
    )
    best = int(np.argmin(distances))
    return int(rows[best]), int(cols[best])


def fit_assigned_cells(ds: xr.Dataset, dates: pd.DatetimeIndex, time_index: np.ndarray,
                       pairs: list[tuple[int, int]], fit_module) -> dict[tuple[int, int], dict]:
    if not pairs:
        return {}
    unique = np.unique(np.asarray(pairs, dtype=int), axis=0)
    selected = ds["lwe_thickness"].isel(
        time=xr.DataArray(time_index, dims="time_selection"),
        lat=xr.DataArray(unique[:, 0], dims="site"),
        lon=xr.DataArray(unique[:, 1], dims="site"),
    ).values.astype(float)
    if selected.shape[0] != len(dates) and selected.shape[-1] == len(dates):
        selected = selected.T
    fit = fit_module.fit_complete_columns(selected, dates, seasonal=True, hac_lag=12)
    result = {}
    for position, pair in enumerate(map(tuple, unique.tolist())):
        result[pair] = {
            "slope": float(fit["slope"][position]),
            "stderr": float(fit["stderr"][position]),
            "p": float(fit["p_value"][position]),
            "decline": float(fit["slope"][position] < 0),
            "sig": float(fit["significant_decline"][position]),
        }
    return result


def classify_ensemble(flags: np.ndarray) -> np.ndarray:
    available = np.isfinite(flags).sum(axis=1)
    significant = np.nansum(flags, axis=1)
    missing = 3 - available
    result = np.full(len(flags), np.nan)
    result[significant >= 2] = 1.0
    result[significant + missing < 2] = 0.0
    return result


def main() -> None:
    fit_module = load_module(GRACE_SCRIPT)
    facilities = pd.read_csv(FACILITIES, low_memory=False)
    point_lat = pd.to_numeric(facilities["latitude"], errors="coerce").to_numpy(float)
    point_lon = np.mod(pd.to_numeric(facilities["longitude"], errors="coerce").to_numpy(float), 360)
    n = len(facilities)
    scenarios = {"direct_land_only": 0, "adjacent_land_cell": 1, "two_cell_neighbourhood": 2, "nearest_land_unlimited": None}
    product_results: dict[str, dict[str, dict[str, np.ndarray]]] = {s: {} for s in scenarios}
    assignment_columns: dict[str, np.ndarray] = {}

    for product, config in PRODUCTS.items():
        with xr.open_dataset(config["data"], decode_times=False) as ds:
            lat_grid = ds["lat"].values.astype(float)
            lon_grid = np.mod(ds["lon"].values.astype(float), 360)
            lat_idx = nearest_grid_indices(lat_grid, point_lat)
            lon_idx = nearest_grid_indices(lon_grid, point_lon, circular=True)

            if config["mask"] is None:
                mask = ds[config["mask_var"]].values.astype(int)
            else:
                with xr.open_dataset(config["mask"], decode_times=False) as mask_ds:
                    mask = mask_ds[config["mask_var"]].values.astype(int)
                    if not (np.allclose(mask_ds["lat"].values, lat_grid) and np.allclose(mask_ds["lon"].values, lon_grid)):
                        raise RuntimeError(f"{product} mask grid does not match the data grid")

            dates_all = fit_module.dates_from_numeric(ds["time"])
            keep = np.flatnonzero((dates_all >= pd.Timestamp("2002-04-01")) & (dates_all <= COMMON_END))
            dates = dates_all[keep]
            coordinate_land = mask[lat_idx, lon_idx] == 1
            assignment_columns[f"{product}_coordinate_cell_land"] = coordinate_land.astype(int)
            assignment_columns[f"{product}_coordinate_grid_latitude"] = lat_grid[lat_idx]
            assignment_columns[f"{product}_coordinate_grid_longitude"] = np.where(lon_grid[lon_idx] > 180, lon_grid[lon_idx] - 360, lon_grid[lon_idx])

            land_rows, land_cols = np.where(mask == 1)
            tree = cKDTree(xyz(lat_grid[land_rows], lon_grid[land_cols]))
            _, unlimited_position = tree.query(xyz(point_lat, point_lon))
            unlimited_pairs = np.column_stack([land_rows[unlimited_position], land_cols[unlimited_position]])

            for scenario, radius in scenarios.items():
                assigned = np.full((n, 2), -1, dtype=int)
                assigned[coordinate_land, 0] = lat_idx[coordinate_land]
                assigned[coordinate_land, 1] = lon_idx[coordinate_land]
                ocean_indexes = np.flatnonzero(~coordinate_land)
                if radius is None:
                    assigned[ocean_indexes] = unlimited_pairs[ocean_indexes]
                elif radius > 0:
                    for index in ocean_indexes:
                        choice = local_land_assignment(
                            mask, int(lat_idx[index]), int(lon_idx[index]), radius,
                            lat_grid, lon_grid, float(point_lat[index]), float(point_lon[index]),
                        )
                        if choice is not None:
                            assigned[index] = choice

                reassigned = (~coordinate_land) & (assigned[:, 0] >= 0)
                unavailable = assigned[:, 0] < 0
                replacement_pairs = [tuple(x) for x in assigned[reassigned].tolist()]
                fitted = fit_assigned_cells(ds, dates, keep, replacement_pairs, fit_module)

                slope = pd.to_numeric(facilities[config["slope"]], errors="coerce").to_numpy(float).copy()
                stderr_column = config["slope"].replace("_slope_", "_standard_error_")
                stderr = pd.to_numeric(facilities[stderr_column], errors="coerce").to_numpy(float).copy()
                p_value = pd.to_numeric(facilities[config["p"]], errors="coerce").to_numpy(float).copy()
                decline_column = config["sig"].replace("_significant_decline_flag", "_decline_flag")
                decline = pd.to_numeric(facilities[decline_column], errors="coerce").to_numpy(float).copy()
                significant = pd.to_numeric(facilities[config["sig"]], errors="coerce").to_numpy(float).copy()
                slope[unavailable] = np.nan
                stderr[unavailable] = np.nan
                p_value[unavailable] = np.nan
                decline[unavailable] = np.nan
                significant[unavailable] = np.nan
                for index in np.flatnonzero(reassigned):
                    value = fitted[tuple(assigned[index])]
                    slope[index] = value["slope"]
                    stderr[index] = value["stderr"]
                    p_value[index] = value["p"]
                    decline[index] = value["decline"]
                    significant[index] = value["sig"]

                product_results[scenario][product] = {
                    "slope": slope,
                    "stderr": stderr,
                    "p": p_value,
                    "decline": decline,
                    "sig": significant,
                }
                assigned_lat = np.full(n, np.nan)
                assigned_lon = np.full(n, np.nan)
                ok = assigned[:, 0] >= 0
                assigned_lat[ok] = lat_grid[assigned[ok, 0]]
                assigned_lon[ok] = lon_grid[assigned[ok, 1]]
                distance = np.full(n, np.nan)
                distance[ok] = great_circle_km(point_lat[ok], point_lon[ok], assigned_lat[ok], assigned_lon[ok])
                if scenario == "adjacent_land_cell":
                    assignment_columns[f"{product}_land_assignment"] = np.where(
                        coordinate_land, "coordinate_land_cell", np.where(reassigned, "adjacent_land_cell", "unavailable_no_adjacent_land_cell")
                    )
                    assignment_columns[f"{product}_assigned_grid_latitude"] = assigned_lat
                    assignment_columns[f"{product}_assigned_grid_longitude"] = np.where(assigned_lon > 180, assigned_lon - 360, assigned_lon)
                    assignment_columns[f"{product}_assignment_distance_km"] = distance
                    assignment_columns[f"{product}_corrected_slope_cm_per_year"] = slope
                    assignment_columns[f"{product}_corrected_standard_error_cm_per_year"] = stderr
                    assignment_columns[f"{product}_corrected_p_value"] = p_value
                    assignment_columns[f"{product}_corrected_decline_flag"] = decline
                    assignment_columns[f"{product}_corrected_significant_decline_flag"] = significant

    high = pd.to_numeric(facilities["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce").to_numpy(float)
    rows = []
    scenario_ensemble = {}
    for scenario in scenarios:
        flags = np.column_stack([product_results[scenario][p]["sig"] for p in PRODUCTS])
        ensemble = classify_ensemble(flags)
        scenario_ensemble[scenario] = ensemble
        valid_compound = np.isfinite(high) & np.isfinite(ensemble)
        compound = (high == 1) & (ensemble == 1)
        row = {
            "scenario": scenario,
            "storage_classified_facilities": int(np.isfinite(ensemble).sum()),
            "storage_decline_facilities": int(np.nansum(ensemble == 1)),
            "storage_decline_percent": 100 * float(np.nanmean(ensemble)),
            "compound_assessed_facilities": int(valid_compound.sum()),
            "compound_facilities": int((compound & valid_compound).sum()),
            "compound_percent": 100 * float(compound[valid_compound].mean()),
        }
        for product in PRODUCTS:
            sig = product_results[scenario][product]["sig"]
            row[f"{product}_available"] = int(np.isfinite(sig).sum())
            row[f"{product}_significant_decline"] = int(np.nansum(sig == 1))
        rows.append(row)

    original_ensemble = pd.to_numeric(facilities["common_hac12_at_least_two_significant_decline_flag"], errors="coerce").to_numpy(float)
    original_valid = np.isfinite(high) & np.isfinite(original_ensemble)
    original_compound = (high == 1) & (original_ensemble == 1)
    rows.insert(0, {
        "scenario": "published_nearest_cell_without_land_check",
        "storage_classified_facilities": int(np.isfinite(original_ensemble).sum()),
        "storage_decline_facilities": int(np.nansum(original_ensemble == 1)),
        "storage_decline_percent": 100 * float(np.nanmean(original_ensemble)),
        "compound_assessed_facilities": int(original_valid.sum()),
        "compound_facilities": int((original_compound & original_valid).sum()),
        "compound_percent": 100 * float(original_compound[original_valid].mean()),
        **{f"{p}_available": n for p in PRODUCTS},
        **{f"{p}_significant_decline": int(pd.to_numeric(facilities[PRODUCTS[p]["sig"]], errors="coerce").eq(1).sum()) for p in PRODUCTS},
    })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "grace_land_sensitivity_summary.csv", index=False)

    recommended = scenario_ensemble["adjacent_land_cell"]
    identity_columns = [
        "entity_id", "record_id", "country", "city", "latitude", "longitude",
        "aqueduct_high_or_extremely_high_water_stress_flag",
    ]
    corrected = facilities[identity_columns].copy()
    for name, values in assignment_columns.items():
        corrected[name] = values
    corrected["land_aware_storage_decline_flag"] = recommended
    corrected["land_aware_compound_flag"] = np.where(
        np.isfinite(high) & np.isfinite(recommended), ((high == 1) & (recommended == 1)).astype(float), np.nan
    )
    corrected["land_aware_mean_slope_cm_per_year"] = np.nanmean(
        np.column_stack([product_results["adjacent_land_cell"][p]["slope"] for p in PRODUCTS]), axis=1
    )
    corrected.to_csv(OUT / "grace_land_aware_facility_classification.csv", index=False)

    metadata = {
        "recommended_rule": "coordinate land cell; otherwise nearest land cell within the immediately adjacent grid-cell neighbourhood; otherwise unavailable",
        "common_period": "2002-04 through 2026-03",
        "trend_model": "month fixed effects with HAC(12) standard errors",
        "classification_rule": "significant negative trend in at least two of three processing solutions; indeterminate if missing solutions could change the majority",
        "csr_land_mask_sha256": "65ddd8f3c7f7633c3a34f904e196307f71e4994e11ceb64f9337275908ff2f3b",
        "summary": summary.to_dict(orient="records"),
    }
    (OUT / "grace_land_aware_summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
