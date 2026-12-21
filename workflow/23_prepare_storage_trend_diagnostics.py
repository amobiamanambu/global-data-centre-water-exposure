#!/usr/bin/env python3
"""Rebuild Supplementary Figure 3 with land-aware GRACE sampling."""

from __future__ import annotations

import importlib.util
import ast
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PKG = ROOT / "analysis_outputs"
TABLES = PKG / "tables"
TARGET = (
    PKG / "figures/supplementary/figure_S02_trend_sensitivity"
    / "figure_S02_trend_sensitivity_diagnostics.csv"
)
COMMON_END = pd.Timestamp("2026-03-31")
PRODUCTS = {
    "csr": ROOT / "data/raw/facility_sources/enrichment/raw/grace/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc",
    "gsfc": ROOT / "data/raw/facility_sources/enrichment/raw/grace_gsfc/GSFC.glb.200204_202603_RL06v2.0_OBP-ICE6GD_HALFDEGREE.nc",
    "jpl": ROOT / "data/raw/facility_sources/enrichment/raw/grace_jpl/GRCTellus.JPL.200204_202607.GLO.RL06.3M.MSCNv04CRI.nc",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def fit_assigned(product: str, d: pd.DataFrame, end, seasonal: bool, hac_lag):
    grace = load_module("grace_fit", ROOT / "analysis/run_grace_product_robustness.py")
    assigned_lat = pd.to_numeric(d[f"{product}_assigned_grid_latitude"], errors="coerce").to_numpy(float)
    assigned_lon = pd.to_numeric(d[f"{product}_assigned_grid_longitude"], errors="coerce").to_numpy(float)
    available = np.isfinite(assigned_lat) & np.isfinite(assigned_lon)
    result = np.full(len(d), np.nan)
    with xr.open_dataset(PRODUCTS[product], decode_times=False) as ds:
        dates = grace.dates_from_numeric(ds["time"])
        keep = np.ones(len(dates), dtype=bool) if end is None else dates <= end
        dates = dates[keep]
        lat = ds["lat"].values.astype(float)
        lon = np.mod(ds["lon"].values.astype(float), 360)
        lat_idx = grace.nearest_indices(lat, assigned_lat[available])
        lon_idx = grace.nearest_indices(lon, np.mod(assigned_lon[available], 360), circular=True)
        pairs = np.column_stack([lat_idx, lon_idx])
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        values = ds["lwe_thickness"].isel(
            time=xr.DataArray(np.flatnonzero(keep), dims="time_selection"),
            lat=xr.DataArray(unique[:, 0], dims="site"),
            lon=xr.DataArray(unique[:, 1], dims="site"),
        ).values.astype(float)
        if values.shape[0] != len(dates) and values.shape[-1] == len(dates):
            values = values.T
    fit = grace.fit_complete_columns(values, dates, seasonal=seasonal, hac_lag=hac_lag)
    result[available] = fit["significant_decline"][inverse].astype(float)
    return result, fit


def sample_assigned(product: str, d: pd.DataFrame, end):
    grace = load_module("grace_fit_cached", ROOT / "analysis/run_grace_product_robustness.py")
    assigned_lat = pd.to_numeric(d[f"{product}_assigned_grid_latitude"], errors="coerce").to_numpy(float)
    assigned_lon = pd.to_numeric(d[f"{product}_assigned_grid_longitude"], errors="coerce").to_numpy(float)
    available = np.isfinite(assigned_lat) & np.isfinite(assigned_lon)
    with xr.open_dataset(PRODUCTS[product], decode_times=False) as ds:
        dates = grace.dates_from_numeric(ds["time"])
        keep = np.ones(len(dates), dtype=bool) if end is None else dates <= end
        dates = dates[keep]
        lat = ds["lat"].values.astype(float)
        lon = np.mod(ds["lon"].values.astype(float), 360)
        lat_idx = grace.nearest_indices(lat, assigned_lat[available])
        lon_idx = grace.nearest_indices(lon, np.mod(assigned_lon[available], 360), circular=True)
        pairs = np.column_stack([lat_idx, lon_idx])
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        values = ds["lwe_thickness"].isel(
            time=xr.DataArray(np.flatnonzero(keep), dims="time_selection"),
            lat=xr.DataArray(unique[:, 0], dims="site"),
            lon=xr.DataArray(unique[:, 1], dims="site"),
        ).values.astype(float)
        if values.shape[0] != len(dates) and values.shape[-1] == len(dates):
            values = values.T
    return grace, dates, values, inverse, available


def cached_model_rows(d, product, period, end):
    grace, dates, values, inverse, available = sample_assigned(product, d, end)
    high = pd.to_numeric(
        d["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce"
    ).to_numpy(float)
    product_label = product.upper() if product != "gsfc" else "GSFC"
    rows = []
    for estimator, seasonal, hac_lag in (
        ("OLS", False, None),
        ("seasonal HAC12", True, 12),
        ("seasonal HAC24", True, 24),
    ):
        fit = grace.fit_complete_columns(values, dates, seasonal=seasonal, hac_lag=hac_lag)
        significant = np.full(len(d), np.nan)
        significant[available] = fit["significant_decline"][inverse].astype(float)
        valid = np.isfinite(high) & np.isfinite(significant)
        compound = (high == 1) & (significant == 1) & valid
        rows.append(
            {
                "record_type": "grace_model",
                "model": f"{product}_{period}_{estimator.lower().replace(' ', '_')}",
                "time_observations": fit["n_time"],
                "seasonal_month_fixed_effects": seasonal,
                "hac_lag_months": hac_lag,
                "aqueduct_valid_entities": int(valid.sum()),
                "significant_decline_entities": int(np.nansum(significant == 1)),
                "significant_decline_percent": 100 * float(np.nanmean(significant)),
                "compound_entities": int(compound.sum()),
                "compound_percent": 100 * float(compound.sum()) / valid.sum(),
                "product": product_label,
                "period": period,
                "estimator": estimator,
                "trajectory": f"{product_label} {period}",
            }
        )
    return rows


def model_row(d, product, period, estimator, end, seasonal, hac_lag):
    significant, fit = fit_assigned(product, d, end, seasonal, hac_lag)
    high = pd.to_numeric(
        d["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce"
    ).to_numpy(float)
    valid = np.isfinite(high) & np.isfinite(significant)
    compound = (high == 1) & (significant == 1) & valid
    product_label = product.upper() if product != "gsfc" else "GSFC"
    trajectory = f"{product_label} {period}"
    return {
        "record_type": "grace_model",
        "model": f"{product}_{period}_{estimator.lower().replace(' ', '_')}",
        "time_observations": fit["n_time"],
        "seasonal_month_fixed_effects": seasonal,
        "hac_lag_months": hac_lag,
        "aqueduct_valid_entities": int(valid.sum()),
        "significant_decline_entities": int(np.nansum(significant == 1)),
        "significant_decline_percent": 100 * float(np.nanmean(significant)),
        "compound_entities": int(compound.sum()),
        "compound_percent": 100 * float(compound.sum()) / valid.sum(),
        "product": product_label,
        "period": period,
        "estimator": estimator,
        "trajectory": trajectory,
    }


def product_combinations(d: pd.DataFrame) -> pd.DataFrame:
    flags = {
        product: pd.to_numeric(
            d[f"{product}_common_seasonal_hac12_significant_decline_flag"], errors="coerce"
        )
        for product in PRODUCTS
    }
    high = pd.to_numeric(d["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce")
    complete = high.notna()
    for series in flags.values():
        complete &= series.notna()
    rows = []
    for csr in (0, 1):
        for gsfc in (0, 1):
            for jpl in (0, 1):
                mask = complete & flags["csr"].eq(csr) & flags["gsfc"].eq(gsfc) & flags["jpl"].eq(jpl)
                labels = [name for name, member in (("CSR", csr), ("GSFC", gsfc), ("JPL", jpl)) if member]
                rows.append(
                    {
                        "record_type": "product_combination",
                        "combination": "+".join(labels) if labels else "No product",
                        "csr_member": csr,
                        "gsfc_member": gsfc,
                        "jpl_member": jpl,
                        "products_agreeing": csr + gsfc + jpl,
                        "entities": int(mask.sum()),
                        "high_stress_entities": int((mask & high.eq(1)).sum()),
                    }
                )
    return pd.DataFrame(rows)


def block_rows() -> pd.DataFrame:
    blocks = pd.read_csv(TABLES / "ensemble_spatial_block_bootstrap.csv")
    out = pd.DataFrame(
        {
            "record_type": "block_origin",
            "scheme": blocks["scheme"],
            "scale_km": blocks["scale_km"],
            "origin_x_fraction": blocks["origin_x_fraction"],
            "origin_y_fraction": blocks["origin_y_fraction"],
            "groups": blocks["groups"],
            "largest_group_n": blocks["largest_group_n"],
            "compound_point_percent": blocks["compound_point_percent"],
            "compound_ci_low": blocks["compound_bootstrap_ci95_percent"].map(lambda x: float(ast.literal_eval(x)[0])),
            "compound_ci_high": blocks["compound_bootstrap_ci95_percent"].map(lambda x: float(ast.literal_eval(x)[1])),
            "effective_units": blocks["groups"],
        }
    )
    out["compound_ci_width"] = out["compound_ci_high"] - out["compound_ci_low"]
    out["largest_block_share_percent"] = 100 * out["largest_group_n"] / 11_330
    return out


def main() -> None:
    d = pd.read_csv(TABLES / "analysis_entities_with_ensemble_and_campus.csv", low_memory=False)
    rows = []
    for product, periods in (
        ("csr", [("full", None), ("common", COMMON_END)]),
        ("gsfc", [("common", COMMON_END)]),
        ("jpl", [("common", COMMON_END)]),
    ):
        for period, end in periods:
            rows.extend(cached_model_rows(d, product, period, end))
    parts = [pd.DataFrame(rows), product_combinations(d), block_rows()]
    columns = sorted(set().union(*(part.columns for part in parts)))
    pd.concat([part.reindex(columns=columns) for part in parts], ignore_index=True).to_csv(
        TARGET, index=False
    )
    print(f"Wrote {TARGET} from land-aware product assignments.")


if __name__ == "__main__":
    main()
