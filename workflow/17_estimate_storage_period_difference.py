#!/usr/bin/env python3
"""Storage-first layer, step 1: observed storage level shift at data-center and urban-centre cells.

Reads the frozen V4 inventory and the authoritative land-aware GRACE assignment
(run_land_aware_grace.py). It does not modify any earlier output.

For every assigned land cell of the CSR, GSFC and JPL solutions it estimates:

* the primary level shift: mean storage in Apr 2021-Mar 2026 minus mean storage
  in Apr 2002-Mar 2011, from y = a + b*recent + month effects with Newey-West
  HAC(12) errors (Bartlett weights, n/(n-k) correction, normal reference), the
  same inference used for the existing trend test;
* five alternative early/recent window pairs (window sensitivity);
* persistence: number of complete years 2019-2025 whose deseasonalized mean
  lies below the Apr 2002-Mar 2011 reference mean, and the share of
  Jun 2018-Mar 2026 months below that reference;
* the glacier-covered fraction of a 3 x 3 degree box centred on the cell
  (approximate GRACE effective resolution; Natural Earth 10m glaciated areas).

A product indicates "lower storage" when b < 0 and P < 0.05. Facilities use the
existing at-least-two-of-three rule, keeping indeterminate rows unclassified.
All three products remove glacial isostatic adjustment with ICE-6G_D; this is
recorded in the metadata because a GIA model error would be shared by all three.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xarray as xr
from scipy import stats
from shapely.geometry import box

ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V4 = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4"
LAND = V4 / "land_aware_grace/grace_land_aware_facility_classification.csv"
URBAN = ROOT / "data/raw/facility_sources/enrichment/work/ghsl_urban_centres_environmental_controls.parquet"
GLACIERS = ROOT / "analysis_outputs/data/external/ne_10m_glaciated_areas/ne_10m_glaciated_areas.geojson"
OUT = V4 / "storage_level_shift"
OUT.mkdir(parents=True, exist_ok=True)
LAND_SCRIPT = ROOT / "analysis/run_land_aware_grace.py"
GRACE_SCRIPT = ROOT / "analysis/run_grace_product_robustness.py"

PRIMARY = "w0_primary"
WINDOWS = {
    # name: (early start, early end, recent start, recent end, description)
    "w0_primary": ("2002-04-01", "2011-03-31", "2021-04-01", "2026-03-31", "Apr 2002-Mar 2011 vs Apr 2021-Mar 2026 (primary)"),
    "w1_equal_five_years": ("2002-04-01", "2007-03-31", "2021-04-01", "2026-03-31", "equal five-year windows"),
    "w2_complete_years": ("2003-01-01", "2010-12-31", "2021-01-01", "2025-12-31", "complete calendar years only"),
    "w3_all_grace_fo": ("2002-04-01", "2011-03-31", "2018-06-01", "2026-03-31", "recent window = whole GRACE-FO record"),
    "w4_all_grace_pre2017": ("2002-04-01", "2016-12-31", "2021-04-01", "2026-03-31", "early window = GRACE through 2016"),
    "w5_drop_last_year": ("2002-04-01", "2011-03-31", "2020-04-01", "2025-03-31", "recent window ends Mar 2025"),
}
REF = ("2002-04-01", "2011-03-31")
PERSIST_YEARS = list(range(2019, 2026))  # complete GRACE-FO years
PERSIST_MIN_YEARS = 6
GLACIER_BOX_HALF_DEG = 1.5


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


LANDMOD = load_module("land_aware", LAND_SCRIPT)
FITMOD = load_module("grace_fit", GRACE_SCRIPT)
PRODUCTS = LANDMOD.PRODUCTS


def ols_hac_dummy(y: np.ndarray, dates: pd.DatetimeIndex, recent: np.ndarray, lag: int = 12):
    """Vectorized y = a + b*recent + month effects; Newey-West HAC(lag), n/(n-k)."""
    months = dates.month.to_numpy()
    x = np.column_stack([np.ones(len(dates)), recent.astype(float)] + [(months == m).astype(float) for m in range(2, 13)])
    n, k = x.shape
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    resid = y - x @ beta
    influence = x @ bread[:, 1]
    score = resid * influence[:, None]
    var = np.sum(score * score, axis=0)
    for l in range(1, lag + 1):
        var += 2.0 * (1.0 - l / (lag + 1.0)) * np.sum(score[l:] * score[:-l], axis=0)
    var = np.maximum(var * n / (n - k), 0)
    se = np.sqrt(var)
    p = 2 * stats.norm.sf(np.abs(beta[1] / se))
    return beta[1], se, p, x


def assign_cells(lat: np.ndarray, lon360: np.ndarray, lat_grid, lon_grid, mask) -> np.ndarray:
    """Same rule as run_land_aware_grace.py: coordinate land cell, else adjacent land cell, else none."""
    li = LANDMOD.nearest_grid_indices(lat_grid, lat)
    lj = LANDMOD.nearest_grid_indices(lon_grid, lon360, circular=True)
    out = np.full((len(lat), 2), -1, dtype=int)
    land = mask[li, lj] == 1
    out[land, 0] = li[land]
    out[land, 1] = lj[land]
    for i in np.flatnonzero(~land):
        choice = LANDMOD.local_land_assignment(mask, int(li[i]), int(lj[i]), 1, lat_grid, lon_grid, float(lat[i]), float(lon360[i]))
        if choice is not None:
            out[i] = choice
    return out


def main() -> None:
    land = pd.read_csv(LAND, low_memory=False)
    urban = pd.read_parquet(URBAN)
    glaciers = gpd.read_file(GLACIERS).to_crs(6933)
    glaciers = glaciers[~glaciers.geometry.is_empty].copy()
    glaciers["geometry"] = glaciers.buffer(0)
    gindex = glaciers.sindex
    to_ea = lambda geom: gpd.GeoSeries([geom], crs=4326).to_crs(6933).iloc[0]

    fac = land[["entity_id", "latitude", "longitude"]].copy()
    urb = urban[["urban_center_id", "latitude", "longitude"]].copy()
    metadata = {"windows": {k: v[4] for k, v in WINDOWS.items()}, "reference_period": REF,
                "persistence_years": PERSIST_YEARS, "persistence_min_years_below": PERSIST_MIN_YEARS,
                "glacier_box_half_width_degrees": GLACIER_BOX_HALF_DEG, "products": {}}
    cell_tables = []
    validation = {}
    for product, config in PRODUCTS.items():
        with xr.open_dataset(config["data"], decode_times=False) as ds:
            lat_grid = ds["lat"].values.astype(float)
            lon_grid = np.mod(ds["lon"].values.astype(float), 360)
            if config["mask"] is None:
                mask = ds[config["mask_var"]].values.astype(int)
            else:
                with xr.open_dataset(config["mask"], decode_times=False) as mds:
                    mask = mds[config["mask_var"]].values.astype(int)
            metadata["products"][product] = {
                "gia_removed": str(ds.attrs.get("GIA_Removed", ds.attrs.get("GIA_removed", "not stated")))[:80],
                "title": str(ds.attrs.get("title", ""))[:120],
            }
            dates_all = FITMOD.dates_from_numeric(ds["time"])
            # facility cells: exactly the authoritative land-aware assignment
            flat = np.mod(land[f"{product}_assigned_grid_longitude"].to_numpy(float), 360)
            flat_lat = land[f"{product}_assigned_grid_latitude"].to_numpy(float)
            fpairs = np.full((len(land), 2), -1, dtype=int)
            ok = np.isfinite(flat_lat)
            fpairs[ok, 0] = LANDMOD.nearest_grid_indices(lat_grid, flat_lat[ok])
            fpairs[ok, 1] = LANDMOD.nearest_grid_indices(lon_grid, flat[ok], circular=True)
            # urban-centre cells: same rule applied to centroids
            upairs = assign_cells(urb.latitude.to_numpy(float), np.mod(urb.longitude.to_numpy(float), 360), lat_grid, lon_grid, mask)
            allpairs = np.vstack([fpairs[fpairs[:, 0] >= 0], upairs[upairs[:, 0] >= 0]])
            unique = np.unique(allpairs, axis=0)
            series = ds["lwe_thickness"].isel(
                lat=xr.DataArray(unique[:, 0], dims="site"), lon=xr.DataArray(unique[:, 1], dims="site")
            ).values.astype(float)
            if series.shape[0] != len(dates_all):
                series = series.T
        complete = np.isfinite(series[(dates_all >= pd.Timestamp("2002-04-01")) & (dates_all <= pd.Timestamp("2026-03-31"))]).all(axis=0)
        cells = pd.DataFrame({"product": product, "lat_index": unique[:, 0], "lon_index": unique[:, 1],
                              "cell_latitude": lat_grid[unique[:, 0]],
                              "cell_longitude": np.where(lon_grid[unique[:, 1]] > 180, lon_grid[unique[:, 1]] - 360, lon_grid[unique[:, 1]]),
                              "complete_series": complete})
        for name, (e0, e1, r0, r1, _) in WINDOWS.items():
            early = (dates_all >= pd.Timestamp(e0)) & (dates_all <= pd.Timestamp(e1))
            recent = (dates_all >= pd.Timestamp(r0)) & (dates_all <= pd.Timestamp(r1))
            keep = early | recent
            d = dates_all[keep]
            y = series[keep][:, complete]
            b, se, p, x = ols_hac_dummy(y, d, recent[keep])
            for col, values in (("shift_cm", b), ("shift_se_cm", se), ("shift_p", p)):
                arr = np.full(len(unique), np.nan); arr[complete] = values
                cells[f"{name}_{col}"] = arr
            cells[f"{name}_lower_flag"] = np.where(complete, ((cells[f"{name}_shift_cm"] < 0) & (cells[f"{name}_shift_p"] < 0.05)).astype(float), np.nan)
            cells[f"{name}_months_early"] = int(early.sum()); cells[f"{name}_months_recent"] = int(recent.sum())
            if name == PRIMARY:
                # check the vectorized estimator against statsmodels on 25 cells
                rng = np.random.default_rng(1)
                diffs = []
                for c in rng.choice(y.shape[1], size=min(25, y.shape[1]), replace=False):
                    f = sm.OLS(y[:, c], x).fit(cov_type="HAC", cov_kwds={"maxlags": 12, "use_correction": True})
                    diffs.append(abs(f.pvalues[1] - p[c]))
                validation[f"{product}_max_abs_p_difference_vs_statsmodels"] = float(max(diffs))
        # persistence
        common = (dates_all >= pd.Timestamp("2002-04-01")) & (dates_all <= pd.Timestamp("2026-03-31"))
        dc = dates_all[common]; yc = series[common]
        frame = pd.DataFrame(yc, index=dc)
        anom = frame - frame.groupby(frame.index.month).transform("mean")
        ref = anom[(anom.index >= pd.Timestamp(REF[0])) & (anom.index <= pd.Timestamp(REF[1]))].mean()
        yearly = anom.groupby(anom.index.year).mean()
        below = (yearly.loc[PERSIST_YEARS] < ref).sum(axis=0).to_numpy()
        recent_m = anom[anom.index >= pd.Timestamp("2018-06-01")]
        cells["years_below_reference_2019_2025"] = np.where(complete, below, np.nan)
        cells["share_months_below_reference_2018_2026"] = np.where(complete, (recent_m < ref).mean(axis=0).to_numpy(), np.nan)
        cells["persistent_lower_flag"] = np.where(complete, (below >= PERSIST_MIN_YEARS).astype(float), np.nan)
        for yr in range(2002, 2027):
            cells[f"anomaly_minus_reference_{yr}_cm"] = (yearly.loc[yr] - ref).to_numpy() if yr in yearly.index else np.nan
        cells_f = set(map(tuple, fpairs[fpairs[:, 0] >= 0].tolist()))
        cells["used_by_facility"] = [ (a, b) in cells_f for a, b in zip(cells.lat_index, cells.lon_index)]
        # glacier fraction only for facility cells
        frac = np.full(len(cells), np.nan)
        for i in np.flatnonzero(cells.used_by_facility.to_numpy()):
            la, lo = cells.cell_latitude.iat[i], cells.cell_longitude.iat[i]
            bx = to_ea(box(lo - GLACIER_BOX_HALF_DEG, max(-90, la - GLACIER_BOX_HALF_DEG), lo + GLACIER_BOX_HALF_DEG, min(90, la + GLACIER_BOX_HALF_DEG)))
            hit = glaciers.iloc[list(gindex.intersection(bx.bounds))]
            frac[i] = float(hit.intersection(bx).area.sum() / bx.area) if len(hit) else 0.0
        cells["glacier_fraction_3deg_box"] = frac
        cell_tables.append(cells)
        # map facility and urban rows to cell values
        key = {(a, b): i for i, (a, b) in enumerate(zip(cells.lat_index, cells.lon_index))}
        cols = [c for c in cells.columns if c.endswith(("_shift_cm", "_shift_p", "_lower_flag")) or c in ("years_below_reference_2019_2025", "share_months_below_reference_2018_2026", "persistent_lower_flag", "glacier_fraction_3deg_box")]
        for target, pairs in ((fac, fpairs), (urb, upairs)):
            idx = np.array([key.get((a, b), -1) if a >= 0 else -1 for a, b in pairs])
            target[f"{product}_cell_id"] = np.where(idx >= 0, [f"{product}_{a}_{b}" for a, b in pairs], None)
            for c in cols:
                v = cells[c].to_numpy(float)
                target[f"{product}_{c}"] = np.where(idx >= 0, v[np.maximum(idx, 0)], np.nan)

    classify = LANDMOD.classify_ensemble
    for target in (fac, urb):
        for name in WINDOWS:
            flags = np.column_stack([target[f"{p}_{name}_lower_flag"].to_numpy(float) for p in PRODUCTS])
            target[f"{name}_lower_storage_flag"] = classify(flags)
            target[f"{name}_mean_shift_cm"] = np.nanmean(np.column_stack([target[f"{p}_{name}_shift_cm"] for p in PRODUCTS]), axis=1)
        flags = np.column_stack([target[f"{p}_persistent_lower_flag"].to_numpy(float) for p in PRODUCTS])
        target["persistent_lower_storage_flag"] = classify(flags)
        target["lower_storage_flag"] = target[f"{PRIMARY}_lower_storage_flag"]
    fac["glacier_fraction_max_of_products"] = np.nanmax(np.column_stack([fac[f"{p}_glacier_fraction_3deg_box"] for p in PRODUCTS]), axis=1)

    fac.to_csv(OUT / "facility_storage_level_shift.csv", index=False)
    urb.to_csv(OUT / "urban_centre_storage_level_shift.csv", index=False)
    pd.concat(cell_tables, ignore_index=True).to_csv(OUT / "grace_cell_storage_level_shift.csv", index=False)
    lower = fac.lower_storage_flag
    metadata["validation"] = validation
    metadata["summary"] = {
        "facilities": int(len(fac)), "classified": int(lower.notna().sum()), "lower_storage": int((lower == 1).sum()),
        "lower_storage_percent": float(100 * np.nanmean(lower)),
        "persistent_lower_storage": int((fac.persistent_lower_storage_flag == 1).sum()),
        "urban_centres_classified": int(urb.lower_storage_flag.notna().sum()),
        "urban_centres_lower_storage_percent": float(100 * np.nanmean(urb.lower_storage_flag)),
        "windows_lower_storage_percent": {n: float(100 * np.nanmean(fac[f"{n}_lower_storage_flag"])) for n in WINDOWS},
    }
    metadata["note"] = "All three products remove GIA with ICE-6G_D; GIA model error is therefore common to all three solutions."
    (OUT / "storage_level_shift_summary.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    print(json.dumps(metadata["summary"], indent=2), json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
