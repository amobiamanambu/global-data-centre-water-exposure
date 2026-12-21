#!/usr/bin/env python3
"""Compare CSR, GSFC, and JPL GRACE/GRACE-FO trend classifications.

The analysis uses the frozen 10,476-entity inventory. It does not modify the
existing freeze. Trends are estimated both with the original iid OLS test and
with month fixed effects plus Newey-West (HAC) standard errors. Product
comparisons use the common April 2002--March 2026 period. All products measure
total water storage anomaly; none is interpreted as groundwater alone.
"""

from __future__ import annotations

import json
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
FROZEN = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated"
ENTITIES = FROZEN / "Freeze_updated_entities_10476.csv"
CSR = ROOT / "data/raw/facility_sources/enrichment/raw/grace/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"
GSFC = ROOT / "data/raw/facility_sources/enrichment/raw/grace_gsfc/GSFC.glb.200204_202603_RL06v2.0_OBP-ICE6GD_HALFDEGREE.nc"
JPL = ROOT / "data/raw/facility_sources/enrichment/raw/grace_jpl/GRCTellus.JPL.200204_202607.GLO.RL06.3M.MSCNv04CRI.nc"
OUT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/freeze_update_candidate_2026-10-24"

COMMON_END = pd.Timestamp("2026-03-31")


def number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def time_units(variable: xr.DataArray) -> str:
    for key in ("units", "Units"):
        value = variable.attrs.get(key)
        if value:
            return str(value)
    raise ValueError("Time coordinate has no units attribute")


def dates_from_numeric(time: xr.DataArray) -> pd.DatetimeIndex:
    units = time_units(time)
    match = re.search(r"days since\s+([^Z]+)", units, flags=re.I)
    if not match:
        raise ValueError(f"Unsupported time units: {units}")
    origin = pd.Timestamp(match.group(1).strip())
    return pd.DatetimeIndex(origin + pd.to_timedelta(time.values.astype(float), unit="D"))


def nearest_indices(grid: np.ndarray, points: np.ndarray, circular: bool = False) -> np.ndarray:
    grid = np.asarray(grid, float)
    points = np.asarray(points, float)
    difference = np.abs(grid[:, None] - points[None, :])
    if circular:
        difference = np.minimum(difference, 360.0 - difference)
    return difference.argmin(axis=0)


def sample_regular_grid(path: Path, facilities: pd.DataFrame, end: pd.Timestamp | None = None) -> dict:
    with xr.open_dataset(path, decode_times=False) as ds:
        if "lat" not in ds.coords or "lon" not in ds.coords:
            raise ValueError(f"Regular lat/lon grid not found in {path}")
        if "lwe_thickness" not in ds:
            raise ValueError(f"lwe_thickness not found in {path}")
        dates = dates_from_numeric(ds["time"])
        keep_time = np.ones(len(dates), dtype=bool) if end is None else dates <= end
        dates = dates[keep_time]

        lat = ds["lat"].values.astype(float)
        lon = ds["lon"].values.astype(float)
        site_lat = number(facilities.latitude).to_numpy()
        site_lon = number(facilities.longitude).to_numpy()
        if np.nanmin(lon) >= 0:
            site_lon = np.mod(site_lon, 360.0)
        lat_idx = nearest_indices(lat, site_lat)
        lon_idx = nearest_indices(lon, site_lon, circular=True)
        pairs = np.column_stack([lat_idx, lon_idx])
        unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
        selected = ds["lwe_thickness"].isel(
            time=xr.DataArray(np.flatnonzero(keep_time), dims="time_selection"),
            lat=xr.DataArray(unique_pairs[:, 0], dims="site"),
            lon=xr.DataArray(unique_pairs[:, 1], dims="site"),
        ).values.astype(float)
        dims = ds["lwe_thickness"].dims
        # xarray advanced indexing yields time x site for the products used here.
        if selected.shape[0] != len(dates) and selected.shape[-1] == len(dates):
            selected = selected.T
        if selected.shape[0] != len(dates):
            raise ValueError(f"Unexpected selected shape {selected.shape} from dimensions {dims}")
        units = str(ds["lwe_thickness"].attrs.get("units", ds["lwe_thickness"].attrs.get("Units", "")))

    return {
        "dates": dates,
        "values_unique": selected,
        "inverse": inverse,
        "grid_lat": lat[lat_idx],
        "grid_lon": lon[lon_idx],
        "unique_grid_cells": int(len(unique_pairs)),
        "units": units,
    }


def design_matrix(dates: pd.DatetimeIndex, seasonal: bool) -> tuple[np.ndarray, int]:
    years = (dates - dates[0]).days.to_numpy(float) / 365.2425
    years = years - years.mean()
    columns = [np.ones(len(dates)), years]
    if seasonal:
        months = dates.month.to_numpy()
        columns.extend((months == month).astype(float) for month in range(2, 13))
    return np.column_stack(columns), 1


def fit_complete_columns(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    seasonal: bool,
    hac_lag: int | None,
) -> dict:
    y = np.asarray(values, float)
    if y.ndim != 2:
        raise ValueError("Expected a time x site matrix")
    complete = np.isfinite(y).all(axis=0)
    if not complete.all():
        raise ValueError(f"{int((~complete).sum())} sampled grid cells contain missing values")
    x, slope_index = design_matrix(dates, seasonal)
    n, k = x.shape
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    slope = beta[slope_index]

    if hac_lag is None:
        sse = np.sum(residual * residual, axis=0)
        sigma2 = sse / (n - k)
        variance = sigma2 * bread[slope_index, slope_index]
        distribution = "t"
        p_value = 2 * stats.t.sf(np.abs(slope / np.sqrt(variance)), n - k)
    else:
        influence = x @ bread[:, slope_index]
        score = residual * influence[:, None]
        variance = np.sum(score * score, axis=0)
        for lag in range(1, hac_lag + 1):
            weight = 1.0 - lag / (hac_lag + 1.0)
            variance += 2.0 * weight * np.sum(score[lag:] * score[:-lag], axis=0)
        variance *= n / (n - k)
        variance = np.maximum(variance, 0)
        distribution = "normal"
        p_value = 2 * stats.norm.sf(np.abs(slope / np.sqrt(variance)))

    stderr = np.sqrt(variance)
    return {
        "slope": slope,
        "stderr": stderr,
        "p_value": p_value,
        "significant_decline": (slope < 0) & (p_value < 0.05),
        "decline": slope < 0,
        "n_time": int(n),
        "k": int(k),
        "seasonal_month_fixed_effects": bool(seasonal),
        "hac_lag_months": hac_lag,
        "reference_distribution": distribution,
    }


def fit_product(sample: dict, seasonal: bool, hac_lag: int | None) -> dict:
    unique = fit_complete_columns(sample["values_unique"], sample["dates"], seasonal, hac_lag)
    inverse = sample["inverse"]
    return {
        **{key: value for key, value in unique.items() if not isinstance(value, np.ndarray)},
        "slope": unique["slope"][inverse],
        "stderr": unique["stderr"][inverse],
        "p_value": unique["p_value"][inverse],
        "significant_decline": unique["significant_decline"][inverse].astype(int),
        "decline": unique["decline"][inverse].astype(int),
    }


def exposure_summary(high: pd.Series, significant: np.ndarray) -> dict:
    high_values = number(high).to_numpy()
    valid = np.isfinite(high_values) & np.isfinite(significant)
    compound = (high_values[valid] == 1) & (significant[valid] == 1)
    return {
        "aqueduct_valid_entities": int(valid.sum()),
        "significant_decline_entities": int(np.sum(significant == 1)),
        "significant_decline_percent": 100 * float(np.mean(significant == 1)),
        "compound_entities": int(compound.sum()),
        "compound_percent": 100 * float(compound.mean()),
    }


def agreement(a: np.ndarray, b: np.ndarray, a_name: str, b_name: str) -> dict:
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    return {
        "same_classification_entities": int((a == b).sum()),
        "agreement_percent": 100 * float((a == b).mean()),
        "both_significant_decline_entities": int(((a == 1) & (b == 1)).sum()),
        f"{a_name}_only_entities": int(((a == 1) & (b == 0)).sum()),
        f"{b_name}_only_entities": int(((a == 0) & (b == 1)).sum()),
        "neither_entities": int(((a == 0) & (b == 0)).sum()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    facilities = pd.read_csv(ENTITIES, low_memory=False)
    if len(facilities) != 10476 or facilities.entity_id.nunique() != 10476:
        raise RuntimeError("Frozen inventory failed the 10,476-entity integrity check")
    if not GSFC.exists() or GSFC.stat().st_size < 500_000_000:
        raise RuntimeError("GSFC NetCDF is missing or incomplete")
    if not JPL.exists() or JPL.stat().st_size < 40_000_000:
        raise RuntimeError("JPL NetCDF is missing or incomplete")

    csr_full = sample_regular_grid(CSR, facilities)
    csr_common = sample_regular_grid(CSR, facilities, COMMON_END)
    gsfc_common = sample_regular_grid(GSFC, facilities, COMMON_END)
    jpl_common = sample_regular_grid(JPL, facilities, COMMON_END)

    fits = {
        "csr_full_original_ols": fit_product(csr_full, seasonal=False, hac_lag=None),
        "csr_full_seasonal_hac12": fit_product(csr_full, seasonal=True, hac_lag=12),
        "csr_full_seasonal_hac24": fit_product(csr_full, seasonal=True, hac_lag=24),
        "csr_common_original_ols": fit_product(csr_common, seasonal=False, hac_lag=None),
        "csr_common_seasonal_hac12": fit_product(csr_common, seasonal=True, hac_lag=12),
        "csr_common_seasonal_hac24": fit_product(csr_common, seasonal=True, hac_lag=24),
        "gsfc_common_original_ols": fit_product(gsfc_common, seasonal=False, hac_lag=None),
        "gsfc_common_seasonal_hac12": fit_product(gsfc_common, seasonal=True, hac_lag=12),
        "gsfc_common_seasonal_hac24": fit_product(gsfc_common, seasonal=True, hac_lag=24),
        "jpl_common_original_ols": fit_product(jpl_common, seasonal=False, hac_lag=None),
        "jpl_common_seasonal_hac12": fit_product(jpl_common, seasonal=True, hac_lag=12),
        "jpl_common_seasonal_hac24": fit_product(jpl_common, seasonal=True, hac_lag=24),
    }

    high = facilities.aqueduct_high_or_extremely_high_water_stress_flag
    summaries = {}
    columns = {"entity_id": facilities.entity_id}
    for name, fit in fits.items():
        summaries[name] = {
            "time_observations": fit["n_time"],
            "seasonal_month_fixed_effects": fit["seasonal_month_fixed_effects"],
            "hac_lag_months": fit["hac_lag_months"],
            **exposure_summary(high, fit["significant_decline"]),
        }
        columns[f"{name}_slope_cm_per_year"] = fit["slope"]
        columns[f"{name}_standard_error_cm_per_year"] = fit["stderr"]
        columns[f"{name}_p_value"] = fit["p_value"]
        columns[f"{name}_decline_flag"] = fit["decline"]
        columns[f"{name}_significant_decline_flag"] = fit["significant_decline"]

    csr_primary = fits["csr_full_seasonal_hac12"]["significant_decline"]
    csr_common_primary = fits["csr_common_seasonal_hac12"]["significant_decline"]
    gsfc_primary = fits["gsfc_common_seasonal_hac12"]["significant_decline"]
    jpl_primary = fits["jpl_common_seasonal_hac12"]["significant_decline"]
    product_sum = csr_common_primary + gsfc_primary + jpl_primary
    all_three = (product_sum == 3).astype(int)
    at_least_two = (product_sum >= 2).astype(int)
    any_product = (product_sum >= 1).astype(int)
    columns["common_hac12_all_three_significant_decline_flag"] = all_three
    columns["common_hac12_at_least_two_significant_decline_flag"] = at_least_two
    columns["common_hac12_any_product_significant_decline_flag"] = any_product

    product_agreement = {
        "csr_vs_gsfc": agreement(csr_common_primary, gsfc_primary, "csr", "gsfc"),
        "csr_vs_jpl": agreement(csr_common_primary, jpl_primary, "csr", "jpl"),
        "gsfc_vs_jpl": agreement(gsfc_primary, jpl_primary, "gsfc", "jpl"),
        "all_three_same_classification_entities": int(
            ((product_sum == 0) | (product_sum == 3)).sum()
        ),
        "all_three_agreement_percent": 100
        * float(((product_sum == 0) | (product_sum == 3)).mean()),
    }
    consensus = {
        "all_three_products": exposure_summary(high, all_three),
        "at_least_two_of_three_products": exposure_summary(high, at_least_two),
        "any_product": exposure_summary(high, any_product),
    }

    entity_out = pd.DataFrame(columns)
    entity_out.to_csv(OUT / "grace_product_robustness_by_entity.csv", index=False)

    summary = {
        "analysis_date": "2026-10-24",
        "entities": int(len(facilities)),
        "common_period_end": COMMON_END.date().isoformat(),
        "products": {
            "CSR": {
                "path": str(CSR),
                "full_start": csr_full["dates"][0].date().isoformat(),
                "full_end": csr_full["dates"][-1].date().isoformat(),
                "full_time_observations": int(len(csr_full["dates"])),
                "sampled_grid_cells": csr_full["unique_grid_cells"],
            },
            "GSFC": {
                "path": str(GSFC),
                "common_start": gsfc_common["dates"][0].date().isoformat(),
                "common_end": gsfc_common["dates"][-1].date().isoformat(),
                "common_time_observations": int(len(gsfc_common["dates"])),
                "sampled_grid_cells": gsfc_common["unique_grid_cells"],
            },
            "JPL": {
                "path": str(JPL),
                "common_start": jpl_common["dates"][0].date().isoformat(),
                "common_end": jpl_common["dates"][-1].date().isoformat(),
                "common_time_observations": int(len(jpl_common["dates"])),
                "sampled_grid_cells": jpl_common["unique_grid_cells"],
            },
        },
        "model_summaries": summaries,
        "common_period_hac12_product_agreement": product_agreement,
        "common_period_hac12_consensus_exposure": consensus,
        "recommended_primary_model": "csr_full_seasonal_hac12",
        "recommended_product_sensitivity": [
            "gsfc_common_seasonal_hac12",
            "jpl_common_seasonal_hac12",
            "common_hac12_at_least_two_of_three_products",
        ],
        "interpretation": "Primary classification uses CSR with month fixed effects and 12-month Newey-West errors. GSFC and JPL are independent product sensitivities over the common period. All three measure total water storage, not groundwater.",
    }
    (OUT / "grace_product_robustness_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    compact = []
    for name, values in summaries.items():
        compact.append({"model": name, **values})
    pd.DataFrame(compact).to_csv(OUT / "grace_product_robustness_summary.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
