#!/usr/bin/env python3
"""Magnitude ("1.5-variability") tests for the lower-storage classification (6 November 2026).

The primary rule calls recent storage lower when the level-shift model gives a significant negative shift. These
tests also require the shift to be large compared with normal year-to-year swings in storage:

    shift <= -1.5 x sigma            (per product, at the facility's assigned GRACE cell)

sigma is computed from water-year (April-March) means of the monthly storage anomaly (month-of-year means
removed over the two comparison windows) for the 9 early years (April 2002 - March 2011) and the 5 recent years
(April 2021 - March 2026):
  pooled_sd     pooled within-period SD (deviations from each period's own mean; n - 2 degrees of freedom)
  early_sd      SD of the 9 early water years (n - 1)
  robust_mad    1.4826 x median absolute within-period deviation
A facility passes a test when at least two of the three products pass it (same ensemble rule as the primary,
indeterminate kept). The compound version adds high annual water stress (Aqueduct category 3 or 4).

Check: on the inventory before the 6 November correction these definitions give 25-km populations of
523.87, 521.32 and 526.34 million in 379, 375 and 377 water-stress areas, matching the earlier figure CSVs
(523.88, 521.32, 526.34 million; 379, 375, 377 areas) to within 4,400 people.

Steps:  python analysis/run_storage_magnitude_tests.py cells        (water-year means and sigma per cell)
        python analysis/run_storage_magnitude_tests.py facilities   (facility flags)
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V4 = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4/storage_level_shift"
OUT = ROOT / "analysis_outputs/tables/storage_first"
CELLS_OUT = OUT / "storage_first_magnitude_cells.csv"
FAC_OUT = OUT / "storage_first_magnitude_tests_facility.csv"
EARLY = range(2002, 2011)          # water years starting April 2002 ... April 2010
RECENT = range(2021, 2026)         # water years starting April 2021 ... April 2025
K = 1.5
TESTS = {"pooled_sd": "Pooled annual SD", "early_sd": "Early-period annual SD", "robust_mad": "Robust annual MAD"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def step_cells():
    S = load("shift", ROOT / "analysis/run_storage_level_shift.py")
    cells = pd.read_csv(V4 / "grace_cell_storage_level_shift.csv", usecols=["product", "lat_index", "lon_index"])
    parts = []
    for p, cfg in S.PRODUCTS.items():
        c = cells[cells["product"].eq(p)].reset_index(drop=True)
        with xr.open_dataset(cfg["data"], decode_times=False) as ds:
            dates = S.FITMOD.dates_from_numeric(ds["time"])
            y = ds["lwe_thickness"].isel(lat=xr.DataArray(c.lat_index.values, dims="site"),
                                         lon=xr.DataArray(c.lon_index.values, dims="site")).values.astype(float)
            if y.shape[0] != len(dates):
                y = y.T
        df = pd.DataFrame(y, index=dates)
        df = df[(dates >= pd.Timestamp("2002-04-01")) & (dates <= pd.Timestamp("2026-03-31"))]
        win = ((df.index <= pd.Timestamp("2011-03-31")) | (df.index >= pd.Timestamp("2021-04-01")))
        clim = df[win].groupby(df[win].index.month).mean()
        anom = df - clim.reindex(df.index.month).to_numpy()
        wy = np.where(df.index.month >= 4, df.index.year, df.index.year - 1)
        A = anom.groupby(wy).mean()
        e = A.loc[list(EARLY)].to_numpy().T; r = A.loc[list(RECENT)].to_numpy().T
        de = e - np.nanmean(e, 1, keepdims=True); dr = r - np.nanmean(r, 1, keepdims=True)
        dev = np.hstack([de, dr])
        out = c.copy()
        out["cell_id"] = p + "_" + out.lat_index.astype(str) + "_" + out.lon_index.astype(str)
        out["sigma_pooled_sd_cm"] = np.sqrt(np.nansum(dev ** 2, 1) / (np.isfinite(dev).sum(1) - 2))
        out["sigma_early_sd_cm"] = np.nanstd(e, 1, ddof=1)
        out["sigma_robust_mad_cm"] = 1.4826 * np.nanmedian(np.abs(dev), 1)
        out["early_water_years"] = np.isfinite(e).sum(1); out["recent_water_years"] = np.isfinite(r).sum(1)
        parts.append(out)
    pd.concat(parts, ignore_index=True).to_csv(CELLS_OUT, index=False)
    print(f"Wrote {CELLS_OUT.name}: {sum(len(p) for p in parts)} cells")


def step_facilities():
    LA = load("land", ROOT / "analysis/run_land_aware_grace.py")
    sig = pd.read_csv(CELLS_OUT).set_index("cell_id")
    shift = pd.read_csv(V4 / "facility_storage_level_shift.csv", low_memory=False)
    ent = pd.read_csv(ROOT / "analysis_outputs/tables/analysis_entities_with_ensemble_and_campus.csv",
                      usecols=["entity_id", "aqueduct_high_or_extremely_high_water_stress_flag"], low_memory=False)
    d = ent.merge(shift, on="entity_id", how="left", validate="one_to_one")
    hi0 = pd.to_numeric(d.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce")
    d["storage_stress_compound"] = np.where(hi0.notna() & d.lower_storage_flag.notna(), (hi0.eq(1) & d.lower_storage_flag.eq(1)).astype(float), np.nan)
    high = pd.to_numeric(d.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce")
    out = d[["entity_id"]].copy()
    for t in TESTS:
        flags = []
        for p in ("csr", "gsfc", "jpl"):
            sh = pd.to_numeric(d[f"{p}_w0_primary_shift_cm"], errors="coerce").to_numpy()
            lf = pd.to_numeric(d[f"{p}_w0_primary_lower_flag"], errors="coerce").to_numpy()
            s = d[f"{p}_cell_id"].map(sig[f"sigma_{t}_cm"]).to_numpy(float)
            flags.append(np.where(np.isfinite(lf), ((lf == 1) & (sh <= -K * s)).astype(float), np.nan))
        L = LA.classify_ensemble(np.column_stack(flags))
        out[f"lower_storage_magnitude_{t}"] = L
        ok = high.notna().to_numpy() & np.isfinite(L)
        out[f"compound_magnitude_{t}"] = np.where(ok, ((high.to_numpy() == 1) & (L == 1)).astype(float), np.nan)
    # a magnitude test can only remove facilities from the primary classification
    for t in TESTS:
        extra = (out[f"compound_magnitude_{t}"].eq(1) & ~pd.to_numeric(d.storage_stress_compound, errors="coerce").eq(1)).sum()
        assert extra == 0, t
    out.to_csv(FAC_OUT, index=False)
    for t in TESTS:
        v = out[f"compound_magnitude_{t}"]
        print(f"{t}: {int(v.eq(1).sum()):,} of {int(v.notna().sum()):,} facilities ({100 * v.eq(1).sum() / v.notna().sum():.2f}%)")


if __name__ == "__main__":
    {"cells": step_cells, "facilities": step_facilities}[sys.argv[1]]()
