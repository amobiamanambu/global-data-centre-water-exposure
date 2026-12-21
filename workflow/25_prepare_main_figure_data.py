#!/usr/bin/env python3
"""Prepare the seven main-figure datasets for the storage-first analysis.

This script reads only validated analytical outputs.  It does not edit either
analysis output.  Every figure folder receives a self-contained CSV (and,
where a map requires it, the additional local CSV layers used by its plotting
script).
"""

from __future__ import annotations

import importlib.util
from collections import defaultdict
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry import mapping
from shapely.ops import unary_union
from statsmodels.stats.proportion import proportion_confint


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
MS = ROOT / "analysis_outputs"
TABLES = MS / "tables"
SF = TABLES / "storage_first"
FIG = MS / "figures"
CORE = TABLES / "analysis_entities_with_ensemble_and_campus.csv"
SHIFT = (
    ROOT
    / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4"
    / "storage_level_shift/facility_storage_level_shift.csv"
)


# Display names for functional urban areas whose GHSL name carries a bracketed partner city.
HUB_NAME_FIXES = {"Minneapolis [Saint Paul]": "Minneapolis\u2013Saint Paul"}


def clean_hub_names(names: pd.Series) -> pd.Series:
    """GHSL names a two-centre urban area as "City [Partner]"; show it as "City\u2013Partner".
    The original GHSL name stays unchanged in eFUA_name."""
    out = names.replace(HUB_NAME_FIXES)
    return out.str.replace(r"\s*\[(.+?)\]\s*$", lambda m: "\u2013" + m.group(1), regex=True)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def number(x):
    return pd.to_numeric(x, errors="coerce").astype(float)


def wilson(k: int, n: int):
    lo, hi = proportion_confint(k, n, method="wilson")
    return 100 * lo, 100 * hi


def mode_or_first(s: pd.Series):
    s = s.dropna()
    if not len(s):
        return np.nan
    m = s.mode()
    return m.iloc[0] if len(m) else s.iloc[0]


def load_facilities():
    keep = [
        "entity_id", "country", "continent", "latitude", "longitude", "campus_id",
        "aqueduct_string_id", "aqueduct_pfaf_id",
        "aqueduct_high_or_extremely_high_water_stress_flag",
        "aqueduct_months_high_or_extremely_high_water_stress",
        "aqueduct_baseline_water_stress_raw", "aqueduct_baseline_water_stress_label",
        "aqueduct_interannual_variability_label", "aqueduct_drought_risk_label",
        "aqueduct_interannual_variability_cat", "aqueduct_drought_risk_cat",
    ] + [f"month_{m:02d}_high_or_extremely_high_water_stress_flag" for m in range(1, 13)]
    core = pd.read_csv(CORE, usecols=lambda c: c in set(keep), low_memory=False)
    layer = pd.read_csv(SF / "storage_first_facility_layer.csv", low_memory=False)
    shift = pd.read_csv(SHIFT, low_memory=False)
    shift_keep = ["entity_id"] + [
        c for c in shift.columns
        if c.endswith("w0_primary_lower_flag") or c.endswith("w0_primary_shift_cm")
    ]
    layer_keep = [
        "entity_id", "lower_storage", "storage_stress_compound",
        "storage_stress_mismatch", "lower_outside_annual_stress",
        "persistent_lower_storage", "persistent_compound", "persistent_mismatch",
        "trend_storage_decline", "trend_compound", "grace_cell_triplet",
        "w0_primary_mean_shift_cm",
    ]
    d = core.merge(
        layer[[c for c in layer_keep if c in layer.columns]],
        on="entity_id", how="left", validate="one_to_one",
    )
    d = d.merge(shift[shift_keep], on="entity_id", how="left", validate="one_to_one")
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    low = number(d.lower_storage)
    compound = number(d.storage_stress_compound)
    mismatch = number(d.storage_stress_mismatch)
    d["context_code"] = np.where(high.isna() | low.isna(), -1, high.fillna(0).astype(int) + 2 * low.fillna(0).astype(int))
    d["story_code"] = np.select(
        [compound.eq(1), mismatch.eq(1), low.eq(1)], [1, 2, 3], default=0
    )
    d["story_label"] = d.story_code.map({
        0: "Other mapped facilities", 1: "Lower storage and high stress",
        2: "Lower storage outside stress screens", 3: "Other lower-storage facilities",
    })
    # Number of products (0-3) with significantly lower recent storage. Facilities whose
    # ensemble storage result is indeterminate or unavailable get no value, so they are not
    # counted as "0 products lower" in Figure 3a.
    products_lower = sum(number(d[f"{p}_w0_primary_lower_flag"]).fillna(0) for p in ("csr", "gsfc", "jpl"))
    d["storage_products_lower"] = products_lower.where(low.notna())
    shifts = np.column_stack(
        [number(d[f"{p}_w0_primary_shift_cm"]) for p in ("csr", "gsfc", "jpl")]
    )
    valid_shifts = np.isfinite(shifts).sum(axis=1)
    d["mean_storage_shift_cm"] = np.divide(
        np.nansum(shifts, axis=1),
        valid_shifts,
        out=np.full(len(d), np.nan, dtype=float),
        where=valid_shifts > 0,
    )
    return d


def build_campuses(d):
    camp = d.groupby("campus_id", as_index=False).agg(
        latitude=("latitude", "mean"), longitude=("longitude", "mean"),
        country=("country", mode_or_first), continent=("continent", mode_or_first),
        facilities=("entity_id", "nunique"), lower_mean=("lower_storage", "mean"),
        compound_mean=("storage_stress_compound", "mean"), mismatch_mean=("storage_stress_mismatch", "mean"),
    )
    # A campus is counted when at least one facility on that campus meets the
    # definition. This matches the population analysis, which builds its
    # distance buffers from the qualifying facility locations within a campus.
    # Campuses with no assessed facility get flag 0 here; the shares in Figure 3 use
    # only campuses with at least one assessed facility (campus_any_* in the summary table).
    for c in ("lower", "compound", "mismatch"):
        camp[f"{c}_flag"] = (camp[f"{c}_mean"] > 0).astype(int)
    fua = pd.read_csv(TABLES / "campus_fua_assignments.csv", low_memory=False)
    cols = ["campus_id", "eFUA_ID", "eFUA_name", "Cntry_name", "hub_name", "hub_country", "FUA_p_2015"]
    camp = camp.merge(fua[cols].drop_duplicates("campus_id"), on="campus_id", how="left", validate="one_to_one")
    camp["hub_name"] = clean_hub_names(camp["hub_name"])
    return camp


def build_hubs(camp):
    c = camp.dropna(subset=["eFUA_ID"]).copy()
    hubs = c.groupby(["eFUA_ID", "eFUA_name", "Cntry_name", "hub_name", "hub_country"], as_index=False).agg(
        all_campuses=("campus_id", "nunique"), lower_campuses=("lower_flag", "sum"),
        compound_campuses=("compound_flag", "sum"), mismatch_campuses=("mismatch_flag", "sum"),
        latitude=("latitude", "mean"), longitude=("longitude", "mean"), FUA_population_2015=("FUA_p_2015", "max"),
    )
    hubs = hubs.sort_values(["lower_campuses", "all_campuses"], ascending=False).reset_index(drop=True)
    hubs["rank"] = np.arange(1, len(hubs) + 1)
    hubs["cumulative_lower_campuses"] = hubs.lower_campuses.cumsum()
    hubs["cumulative_share_percent"] = 100 * hubs.cumulative_lower_campuses / hubs.lower_campuses.sum()
    return hubs


def write_figure_01(d, hubs):
    cols = ["entity_id", "latitude", "longitude", "country", "continent", "campus_id", "lower_storage", "storage_stress_compound", "storage_stress_mismatch", "story_code", "story_label",
            "trend_storage_decline", "trend_compound"]   # trend columns: (b) markers, 2002-2026 declining-trend check
    entities = d[cols].copy(); entities.insert(0, "record_type", "facility")
    rows = []
    for region, g in d.groupby("continent"):
        row = {"record_type": "region", "continent": region, "facilities": len(g)}
        for col in ("lower_storage", "storage_stress_compound", "storage_stress_mismatch", "trend_storage_decline", "trend_compound"):
            x = number(g[col]).dropna(); row[f"{col}_n"] = int(x.sum()); row[f"{col}_assessed"] = len(x); row[f"{col}_percent"] = 100 * x.mean()
        rows.append(row)
    region = pd.DataFrame(rows)
    top = hubs.head(12).copy(); top.insert(0, "record_type", "hub")
    pd.concat([entities, region, top], ignore_index=True, sort=False).to_csv(FIG / "figure_01/figure_01.csv", index=False)


AQUEDUCT_GDB = (
    ROOT / "data/raw/facility_sources/enrichment/raw/aqueduct/extracted"
    / "Aqueduct40_waterrisk_download_Y2023M07D05/GDB/Aq40_Y2023D07M05.gdb"
)


def aqueduct_display_grid(chunk: int = 5000) -> pd.DataFrame:
    """Aqueduct 4.0 baseline water-stress category at 0.5-degree cell centres.

    Same rasterization as analysis/build_figure_02_spatial_data_package.py
    (origin -180, 90; cell centre rule, all_touched=False; later polygons win),
    read in chunks so it fits in limited memory.  Cells with no Aqueduct polygon
    or only the residual polygon without a country are dropped.
    """
    import pyogrio
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    lat = np.arange(-89.75, 90.0, 0.5); lon = np.arange(-179.75, 180.0, 0.5)
    shape = (len(lat), len(lon)); transform = from_origin(-180, 90, 0.5, 0.5)
    n = pyogrio.read_info(AQUEDUCT_GDB, layer="baseline_annual")["features"]
    index = np.zeros(shape, dtype=np.int64); names = []; cats = []
    for start in range(0, n, chunk):
        part = gpd.read_file(AQUEDUCT_GDB, layer="baseline_annual", columns=["name_0", "bws_cat"], engine="pyogrio",
                             skip_features=start, max_features=chunk)
        names.extend(part["name_0"].tolist()); cats.extend(number(part["bws_cat"]).tolist())
        shapes = ((g, start + i + 1) for i, g in enumerate(part.geometry) if g is not None and not g.is_empty)
        burn = rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="int32", all_touched=False)
        index = np.where(burn > 0, burn, index)
        del part, burn
    index = np.flipud(index).ravel()
    lat_mesh, lon_mesh = np.meshgrid(lat, lon, indexing="ij")
    names = np.array(names, dtype=object); cats = np.array(cats, dtype=float)
    matched = index > 0
    name = np.where(matched, names[np.maximum(index - 1, 0)], None)
    cat = np.where(matched, cats[np.maximum(index - 1, 0)], np.nan)
    cat[cat <= -9998] = np.nan
    keep = matched & pd.notna(name)
    return pd.DataFrame({"latitude": lat_mesh.ravel()[keep], "longitude": lon_mesh.ravel()[keep],
                         "aqueduct_baseline_water_stress_cat": cat[keep]})


GRID_CACHE = ROOT / "analysis/_cache_storage_first_grid"


def grid_step(step: str) -> None:
    """One step of the Figure 2 display-grid build (see rebuild_global_context_grid).

    Steps: "aqueduct", then one step per GRACE product ("csr", "gsfc", "jpl"),
    then "assemble".  Intermediate results are cached in analysis/_cache_storage_first_grid.
    """
    GRID_CACHE.mkdir(parents=True, exist_ok=True)
    if step == "aqueduct":
        aqueduct_display_grid().to_parquet(GRID_CACHE / "aqueduct.parquet"); return
    base = pd.read_parquet(GRID_CACHE / "aqueduct.parquet")
    storage = load_module("storage_shift", ROOT / "analysis/run_storage_level_shift.py")
    if step in storage.PRODUCTS:
        import xarray as xr
        config = storage.PRODUCTS[step]
        latp = base.latitude.to_numpy(float); lonp = np.mod(base.longitude.to_numpy(float), 360)
        with xr.open_dataset(config["data"], decode_times=False) as ds:
            lat_grid = ds.lat.values.astype(float); lon_grid = np.mod(ds.lon.values.astype(float), 360)
            if config["mask"] is None:
                mask = ds[config["mask_var"]].values.astype(int)
            else:
                with xr.open_dataset(config["mask"], decode_times=False) as mds:
                    mask = mds[config["mask_var"]].values.astype(int)
            pairs = storage.assign_cells(latp, lonp, lat_grid, lon_grid, mask)
            valid = pairs[:, 0] >= 0
            unique, inv = np.unique(pairs[valid], axis=0, return_inverse=True)
            y = ds.lwe_thickness.isel(
                lat=xr.DataArray(unique[:, 0], dims="site"), lon=xr.DataArray(unique[:, 1], dims="site")
            ).values.astype(float)
            if y.shape[0] != len(ds.time): y = y.T
            dates = storage.FITMOD.dates_from_numeric(ds.time)
        early = (dates >= pd.Timestamp("2002-04-01")) & (dates <= pd.Timestamp("2011-03-31"))
        recent = (dates >= pd.Timestamp("2021-04-01")) & (dates <= pd.Timestamp("2026-03-31"))
        keep = early | recent
        complete = np.isfinite(y[keep]).all(axis=0)
        f = np.full(len(unique), np.nan)
        sh = np.full(len(unique), np.nan)
        if complete.any():
            b, _se, pv, _x = storage.ols_hac_dummy(y[keep][:, complete], dates[keep], recent[keep])
            f[complete] = ((b < 0) & (pv < 0.05)).astype(float)
            sh[complete] = b
        inv = np.asarray(inv).ravel()
        mapped = np.full(len(base), np.nan); mapped[valid] = f[inv]
        mapped_shift = np.full(len(base), np.nan); mapped_shift[valid] = sh[inv]
        pd.DataFrame({f"{step}_lower_storage_flag": mapped, f"{step}_storage_shift_cm": mapped_shift}).to_parquet(GRID_CACHE / f"{step}.parquet")
        print(step, "lower cells:", int(np.nansum(mapped)), "of", int(np.isfinite(mapped).sum())); return
    if step != "assemble":
        raise ValueError(step)
    out = FIG / "figure_02/data/figure_02_context_grid_0p5deg.csv"
    land = load_module("land_aware", ROOT / "analysis/run_land_aware_grace.py")
    bws_cat = base.aqueduct_baseline_water_stress_cat.to_numpy(float)
    high = np.isin(bws_cat, [3, 4]).astype(int)
    flags, shifts = [], []
    for product in storage.PRODUCTS:
        part = pd.read_parquet(GRID_CACHE / f"{product}.parquet")
        if len(part) != len(base):
            raise RuntimeError(f"{product} cache does not match the Aqueduct grid")
        base[f"{product}_lower_storage_flag"] = part[f"{product}_lower_storage_flag"].to_numpy()
        base[f"{product}_storage_shift_cm"] = part[f"{product}_storage_shift_cm"].to_numpy()
        flags.append(base[f"{product}_lower_storage_flag"].to_numpy(float)); shifts.append(base[f"{product}_storage_shift_cm"].to_numpy(float))
    a = np.column_stack(flags)
    shift_array = np.column_stack(shifts)
    known = np.isfinite(a).sum(axis=1)
    lower = land.classify_ensemble(a)
    valid_shifts = np.isfinite(shift_array).sum(axis=1)
    base["mean_three_product_storage_shift_cm"] = np.divide(
        np.nansum(shift_array, axis=1), valid_shifts,
        out=np.full(len(base), np.nan, dtype=float), where=valid_shifts > 0,
    )
    base["products_with_lower_storage"] = np.where(known > 0, np.nansum(a == 1, axis=1), np.nan)
    base["lower_storage_flag"] = lower
    base["high_water_stress_flag"] = high
    lower_integer = np.where(np.isfinite(lower), lower, 0).astype(int)
    base["hydrological_context_code"] = np.where(
        np.isfinite(lower) & np.isfinite(bws_cat), high + 2 * lower_integer, -1
    )
    cols = ["latitude", "longitude", "hydrological_context_code", "lower_storage_flag", "high_water_stress_flag",
            "aqueduct_baseline_water_stress_cat"] + [c for c in base.columns if c.startswith(("csr_", "gsfc_", "jpl_"))] + \
           ["mean_three_product_storage_shift_cm", "products_with_lower_storage"]
    base[cols].to_csv(out, index=False)
    print("Figure 2 grid:", len(base), "cells;", base.hydrological_context_code.value_counts().sort_index().to_dict())


def rebuild_global_context_grid(d=None):
    """Build the Figure 2 0.5-degree display grid from the source data.

    Nothing is read from an earlier version of the grid.  Water stress comes
    directly from Aqueduct 4.0 (baseline annual polygons rasterized at 0.5 degree
    cell centres; high = category 3 or 4, so arid and low water use is not high).
    Lower recent storage is recalculated for every display cell with the same
    three-product level-shift model and the same ensemble rule (at least two of
    three products; indeterminate when the missing products could change the
    answer) used for the facilities.  On a machine with a time limit per command,
    run the steps one at a time with --grid-step.
    """
    for step in ("aqueduct", "csr", "gsfc", "jpl", "assemble"):
        grid_step(step)


def write_figure_02(d, camp, rebuild_grid: bool):
    f = d[["entity_id", "latitude", "longitude", "country", "continent", "lower_storage", "storage_stress_compound", "storage_stress_mismatch", "context_code", "story_code"]].copy()
    f = f.rename(columns={"entity_id": "facility_id", "context_code": "hydrological_context_code"})
    f["aqueduct_core_data_available_flag"] = number(d.aqueduct_high_or_extremely_high_water_stress_flag).notna().astype(int)
    f.to_csv(FIG / "figure_02/data/figure_02_facility_points.csv", index=False)
    camp.to_csv(FIG / "figure_02/data/figure_02_campus_points_1km.csv", index=False)
    if rebuild_grid:
        rebuild_global_context_grid(d)
    valid = d[number(d.aqueduct_high_or_extremely_high_water_stress_flag).notna() & number(d.lower_storage).notna()].copy()
    rows = []
    for (continent, country), g in valid.groupby(["continent", "country"]):
        counts = g.context_code.value_counts()
        row = {"continent": continent, "country": country, "facilities": len(g)}
        for k, label in ((3, "compound"), (1, "stress_only"), (2, "lower_storage_only"), (0, "neither")):
            row[f"facilities_{label}"] = int(counts.get(k, 0)); row[f"{label}_percent"] = 100 * counts.get(k, 0) / len(g)
        cg = camp[camp.country.eq(country)]
        row["campuses"] = len(cg); row["campuses_compound"] = int(cg.compound_flag.sum())
        rows.append(row)
    pd.DataFrame(rows).sort_values("facilities", ascending=False).to_csv(FIG / "figure_02/figure_02.csv", index=False)


S08 = FIG / "supplementary/figure_S05_lower_storage_robustness"


def write_supplementary_s08(d):
    """Supplementary Figure S5 (numbered S8 before 7 November 2026): robustness of the lower-storage classification."""
    S08.mkdir(parents=True, exist_ok=True)
    rows = []
    order = ["Arid and Low Water Use", "Low (<10%)", "Low - Medium (10-20%)", "Medium - High (20-40%)", "High (40-80%)", "Extremely High (>80%)"]
    for stress in order:
        g = d[d.aqueduct_baseline_water_stress_label.eq(stress)]
        # Agreement counts use only facilities with a determinate ensemble storage result.
        ga = g[number(g.lower_storage).notna()]
        for nprod in range(4):
            rows.append({"record_type": "stress_agreement", "stress_category": stress, "products_lower": nprod, "facilities": int((ga.storage_products_lower == nprod).sum()), "row_total": len(ga)})
        for outcome in ("lower_storage", "storage_stress_compound", "storage_stress_mismatch"):
            x = number(g[outcome]).dropna(); k = int(x.sum()); lo, hi = wilson(k, len(x)) if len(x) else (np.nan, np.nan)
            rows.append({"record_type": "stress_share", "stress_category": stress, "outcome": outcome, "facilities": k, "assessed": len(x), "percent": 100 * x.mean() if len(x) else np.nan, "ci_low": lo, "ci_high": hi})
    primary = pd.read_csv(SF / "storage_first_primary_summary.csv")
    for _, r in primary[primary.group.isin(["lower_storage", "storage_stress_compound", "storage_stress_mismatch"])].iterrows():
        # Every counting unit carries the same kind of interval: the 300-km spatial block
        # bootstrap envelope (nine origins, seed 20261024), computed on that unit.  Campuses
        # count when any of their facilities qualifies; GRACE footprints are unique
        # CSR|GSFC|JPL cell triplets, each weighted equally.
        for unit, value, lo, hi, n_units, interval in (
            ("Facilities", r.percent, r.block300_envelope_low, r.block300_envelope_high, r.denominator, "300-km block envelope, facilities"),
            ("1-km campuses", r.campus_any_percent, r.campus_any_block300_envelope_low, r.campus_any_block300_envelope_high, r.campus_assessed_units, "300-km block envelope, campuses"),
            ("Storage footprints", r.grace_cell_equal_weight_percent, r.grace_cell_block300_envelope_low, r.grace_cell_block300_envelope_high, r.grace_cell_units, "300-km block envelope, GRACE cells"),
        ):
            rows.append({"record_type": "counting_unit", "outcome": r.group, "unit": unit, "percent": value, "ci_low": lo, "ci_high": hi, "units": n_units, "interval": interval})
        rows.append({"record_type": "block_envelope", "outcome": r.group, "unit": "300-km blocks", "percent": r.percent, "ci_low": r.block300_envelope_low, "ci_high": r.block300_envelope_high})
    win = pd.read_csv(SF / "storage_first_window_sensitivity.csv")
    for _, r in win.iterrows():
        rows.append({"record_type": "window", "window": r.window, "outcome": {"lower_storage_flag": "lower_storage", "compound": "storage_stress_compound", "mismatch": "storage_stress_mismatch"}[r.measure], "facilities": r.facilities, "assessed": r.denominator, "percent": r.percent})
    for name in ("persistent_lower_storage", "persistent_compound", "persistent_mismatch"):
        r = primary[primary.group.eq(name)].iloc[0]
        rows.append({"record_type": "window", "window": "persistent_6_of_7_years", "outcome": {"persistent_lower_storage": "lower_storage", "persistent_compound": "storage_stress_compound", "persistent_mismatch": "storage_stress_mismatch"}[name], "facilities": r.facilities, "assessed": r.denominator, "percent": r.percent})
    pd.DataFrame(rows).to_csv(S08 / "figure_S05_lower_storage_robustness.csv", index=False)


# =========================================================================================
# Figures 3, 4 and 6 in the original (pre-storage-first) designs, filled with storage-first
# results.  Column names follow the original plotting scripts where possible.
# =========================================================================================
STRESS_ORDER = ["Arid and Low Water Use", "Low (<10%)", "Low - Medium (10-20%)", "Medium - High (20-40%)",
                "High (40-80%)", "Extremely High (>80%)"]
REGION_ORDER = ["Europe", "Asia", "North America", "South America", "Africa", "Oceania"]
CLUSTER_DEFS = ["Facility", "Exact", "0.1 km", "0.5 km", "1 km"]


def _envelope(frame, values, seed_base):
    """300-km block envelope (percent) for unit values located at frame.latitude/longitude."""
    sfa = load_module("storage_first_analysis", ROOT / "analysis/build_storage_first_analysis.py")
    rev = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    x, y = rev.spatial_xy(frame)
    return sfa.block_envelope(x, y, np.asarray(values, float), seed_base), sfa


def cluster_labels(d):
    """Facility, exact-coordinate and 0.1 / 0.5 / 1 km DBSCAN (haversine) groupings."""
    from sklearn.cluster import DBSCAN
    coords = np.radians(d[["latitude", "longitude"]].astype(float).to_numpy())
    out = {"Facility": np.arange(len(d)),
           "Exact": pd.factorize(d.latitude.round(7).astype(str) + ":" + d.longitude.round(7).astype(str))[0]}
    for r in (0.1, 0.5, 1.0):
        out[f"{r:g} km"] = DBSCAN(eps=r / 6371.0088, min_samples=1, metric="haversine",
                                  algorithm="ball_tree").fit_predict(coords)
    return out


def write_figure_03_decline():
    """Figure 3f: yearly storage anomaly by continent and country (unique satellite footprints, median and IQR),
    plus trend-versus-level agreement. Countries: at least 50 facilities with a storage result and at least
    15 unique satellite footprints. Written by build_storage_first_analysis.py decline."""
    ts = pd.read_csv(SF / "storage_first_decline_timeseries.csv")
    ag = pd.read_csv(SF / "storage_first_trend_vs_level_by_region.csv")
    keep = ag[(ag.geography_type != "country") | (ag.footprints >= 15)]
    ts = ts.merge(keep[["geography_type", "geography"]], on=["geography_type", "geography"])
    out = pd.concat([ts.assign(record_type="timeseries"), keep.assign(record_type="agreement")], ignore_index=True, sort=False)
    out.to_csv(FIG / "figure_03/figure_03_f_decline.csv", index=False)


def write_figure_03(d):
    """Figure 3 (a-c): stress-class agreement, lower storage by stress class and the monthly stress ladder
    (figure_03.csv, figure_03_e_months.csv). The campus-clustering sensitivity and the stress-storage scatter were
    moved to Supplementary Fig. 5 (then numbered 8) on 7 November 2026 and are written to that folder here (Figure 3 d-e: see
    write_figure_03_decline)."""
    out = FIG / "figure_03"
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    low = number(d.lower_storage); comp = number(d.storage_stress_compound)
    rows = []
    for cat in STRESS_ORDER:
        g = d[d.aqueduct_baseline_water_stress_label.eq(cat) & low.notna()]
        k = int(number(g.lower_storage).eq(1).sum()); lo, hi = wilson(k, len(g))
        for nprod in range(4):
            n = int((g.storage_products_lower == nprod).sum())
            rows.append({"record_type": "stress_agreement", "stress_category": cat, "products_lower": nprod, "n": n,
                         "row_total": len(g), "row_percent": 100 * n / len(g), "majority_n": k,
                         "majority_percent": 100 * k / len(g), "majority_ci_low": lo, "majority_ci_high": hi})
    # campus-clustering sensitivity: a unit counts when any of its facilities qualifies;
    # intervals are the 300-km block envelope used throughout (facility level = paper values)
    sfa = load_module("storage_first_analysis", ROOT / "analysis/build_storage_first_analysis.py")
    labels = cluster_labels(d)
    endpoints = {"high_stress": high, "lower_storage": low, "compound": comp}
    core_seed = {"lower_storage": sfa.SEED + 100 * sfa.GROUPS.index("lower_storage"),
                 "compound": sfa.SEED + 100 * sfa.GROUPS.index("storage_stress_compound")}
    for di, name in enumerate(CLUSTER_DEFS):
        lab = labels[name]
        row = {"record_type": "clustering", "cluster_definition": name}
        sizes = pd.Series(lab).value_counts().to_numpy(int)
        for ei, (ep, v) in enumerate(endpoints.items()):
            grp = v.groupby(lab)
            unit = grp.max()[grp.count() > 0]
            loc = d[["latitude", "longitude"]].apply(number).groupby(lab).mean().loc[unit.index]
            seed = core_seed[ep] if (name == "Facility" and ep in core_seed) else sfa.SEED + 20_000 + 1_000 * di + 100 * ei
            (lo, hi), _ = _envelope(loc, unit.to_numpy(float), seed)
            row.update({f"{ep}_units": len(unit), f"{ep}_n": int(unit.sum()), f"{ep}_percent": 100 * unit.mean(),
                        f"{ep}_ci_low": lo, f"{ep}_ci_high": hi})
        rows.append(row)
        rows.append({"record_type": "clustering_structure", "cluster_definition": name, "spatial_units": len(sizes),
                     "retained_percent": 100 * len(sizes) / len(d),
                     "singleton_units_percent": 100 * float((sizes == 1).mean()),
                     "entities_in_multi_record_units_percent": 100 * float(sizes[sizes > 1].sum() / sizes.sum()),
                     "maximum_membership": int(sizes.max()), "mean_membership": float(sizes.mean())})
    rows = pd.DataFrame(rows)
    rows[rows.record_type.eq("stress_agreement")].dropna(axis=1, how="all").to_csv(out / "figure_03.csv", index=False)
    S08.mkdir(parents=True, exist_ok=True)
    rows[rows.record_type.isin(["clustering", "clustering_structure"])].dropna(axis=1, how="all").to_csv(
        S08 / "figure_S05_lower_storage_robustness_campus.csv", index=False)
    # (e) monthly ladder: one denominator, facilities with annual stress, monthly stress and storage results
    months = number(d.aqueduct_months_high_or_extremely_high_water_stress)
    ok = months.notna() & low.notna() & high.notna(); m, L, H = months[ok], low[ok], high[ok]
    em = [{"record_type": "monthly", "min_months": k, "n_assessed": int(ok.sum()),
           "stressed_n": int((m >= k).sum()), "stressed_percent": 100 * (m >= k).mean(),
           "compound_n": int(((m >= k) & (L == 1)).sum()), "compound_percent": 100 * ((m >= k) & (L == 1)).mean(),
           "stress_only_percent": 100 * ((m >= k) & (L == 0)).mean()} for k in range(1, 13)]
    em.append({"record_type": "annual", "n_assessed": int(ok.sum()), "stressed_n": int((H == 1).sum()),
               "stressed_percent": 100 * (H == 1).mean(), "compound_n": int(((H == 1) & (L == 1)).sum()),
               "compound_percent": 100 * ((H == 1) & (L == 1)).mean()})
    pd.DataFrame(em).to_csv(out / "figure_03_e_months.csv", index=False)
    # (f) every assessed facility: stress ratio against the three-product mean storage change
    pts = pd.DataFrame({"facility_id": d.entity_id, "stress_ratio": number(d.aqueduct_baseline_water_stress_raw),
                        "stress_label": d.aqueduct_baseline_water_stress_label,
                        "mean_storage_shift_cm": d.mean_storage_shift_cm, "products_lower": d.storage_products_lower,
                        "lower_storage": low, "compound": comp})
    pts.to_csv(S08 / "figure_S05_lower_storage_robustness_stress_change.csv", index=False)


def four_class_counts(g):
    hi = number(g.aqueduct_high_or_extremely_high_water_stress_flag); lo = number(g.lower_storage)
    ok = hi.notna() & lo.notna(); hi, lo = hi[ok], lo[ok]
    return {"n": int(ok.sum()), "compound": int(((hi == 1) & (lo == 1)).sum()), "stress_only": int(((hi == 1) & (lo == 0)).sum()),
            "lower_only": int(((hi == 0) & (lo == 1)).sum()), "neither": int(((hi == 0) & (lo == 0)).sum())}


def write_figure_04(d, camp, hubs):
    """Figure 4 (original design): regional four-class split with a global row, lower-storage hubs,
    concentration across urban areas, host-city matching, months of stress and hydrological context."""
    out = FIG / "figure_04"
    rows = []
    for region in ["Global"] + REGION_ORDER:
        g = d if region == "Global" else d[d.continent.eq(region)]
        c = four_class_counts(g)
        row = {"record_type": "region", "region": region, "facilities": len(g), **c}
        for k in ("compound", "stress_only", "lower_only", "neither"):
            row[f"{k}_percent"] = 100 * c[k] / c["n"] if c["n"] else np.nan
        row["high_stress_percent"] = row["compound_percent"] + row["stress_only_percent"]
        row["lower_storage_percent"] = row["compound_percent"] + row["lower_only_percent"]
        rows.append(row)
    h = hubs.copy()
    h["other_lower_campuses"] = h.lower_campuses - h.compound_campuses - h.mismatch_campuses
    h.insert(0, "record_type", "hub"); rows.extend(h.to_dict("records"))
    host = pd.read_csv(SF / "storage_first_host_city_matching.csv").copy()
    host["specification"] = np.where(host.matching.str.contains("within-country"), "sensitivity", "primary")
    host.insert(0, "record_type", "host_matching"); rows.extend(host.to_dict("records"))
    pd.DataFrame(rows).to_csv(out / "figure_04.csv", index=False)

    ef = []
    comp = d[number(d.storage_stress_compound).eq(1)]
    mon = number(comp.aqueduct_months_high_or_extremely_high_water_stress)
    bins = {"months_1-3": (1, 3), "months_4-6": (4, 6), "months_7-9": (7, 9), "months_10-11": (10, 11), "months_12": (12, 12)}
    for region in ["All regions"] + REGION_ORDER:
        sel = np.ones(len(comp), bool) if region == "All regions" else comp.continent.eq(region).to_numpy()
        m = mon[sel]
        row = {"record_type": "months", "group": region, "n": int(len(m))}
        for k, (lo, hi) in bins.items():
            row[k] = int(m.between(lo, hi).sum())
        row["median_months"] = float(m.median()) if len(m) else np.nan
        ef.append(row)
    for group, col, cat in (("interannual_variability", "aqueduct_interannual_variability_label", "aqueduct_interannual_variability_cat"),
                            ("drought_risk", "aqueduct_drought_risk_label", "aqueduct_drought_risk_cat")):
        z = d[number(d[cat]).notna()]
        for (code, label), g in z.groupby([number(z[cat]), col]):
            c = four_class_counts(g)
            ef.append({"record_type": "context", "group": group, "class_label": label, "class_order": int(code), **c})
    pd.DataFrame(ef).to_csv(out / "figure_04_ef.csv", index=False)


def write_figure_06(d, camp):
    """Figure 6: population near facilities with lower storage and high annual stress (compound exposure);
    persistent compound exposure is the second line in (a); (b) uses the compound version of each product rule.  Area records (e, f) come from the Supplementary Figure 7
    table, so it must be built first (prepare_storage_first_supplementary_population_data.py)."""
    out = FIG / "figure_06"
    rows = []
    pop = pd.read_csv(SF / "storage_first_population_summary.csv")
    # population focus: lower storage plus high stress; second line: persistent lower storage plus high stress
    for g in ("storage_stress_compound", "persistent_compound"):
        z = pop[pop.group.eq(g)].copy()
        z["order"] = z.radius_km.fillna(1e9); z = z.sort_values("order")
        for _, r in z.iterrows():
            rows.append({"source_table": "population_summary", "record_type": "distance", "group": g,
                         "radius_km": r.radius_km, "population_2025": r.population_2025, "facilities": r.facilities,
                         "campuses": r.campuses, "aqueduct_units": r.aqueduct_units})
    defs = pd.read_csv(SF / "storage_first_compound_population_by_definition_25km.csv")
    rows.extend(defs.assign(source_table="population_summary", record_type="product").to_dict("records"))
    reg = pd.read_csv(SF / "storage_first_population_by_region_25km.csv")
    reg = reg[reg.group.eq("storage_stress_compound")]
    comp_camp = camp[camp.compound_flag.eq(1)].groupby("continent").size()
    for _, r in reg.iterrows():
        rows.append({"source_table": "population_summary", "record_type": "region", "representative_continent": r.region,
                     "population_2025": 1e6 * r.population_million, "compound_campuses": int(comp_camp.get(r.region, 0))})
    cty = pd.read_csv(SF / "storage_first_population_by_country_25km.csv")
    cty = cty[cty.group.eq("storage_stress_compound")].nlargest(12, "population_million")
    cont = d.groupby("country").continent.agg(mode_or_first)
    for _, r in cty.iterrows():
        rows.append({"source_table": "population_summary", "record_type": "country", "representative_country": r.country,
                     "continent": cont.get(r.country), "population_2025": 1e6 * r.population_million})
    s7 = pd.read_csv(FIG / "supplementary/figure_S04_population_sensitivity/figure_S04_population_sensitivity_concentration.csv", low_memory=False)
    s7 = s7[s7.source_table.eq("catchment_distribution")]
    out_df = pd.concat([pd.DataFrame(rows), s7], ignore_index=True, sort=False)
    out_df.to_csv(out / "figure_06_data.csv", index=False)


def write_figure_05(d):
    selected = ["Turkey", "Belgium", "Mexico", "Chile", "Germany", "Italy", "United Kingdom", "China", "France", "India", "United States", "Canada", "Netherlands", "South Africa", "Indonesia", "Australia", "Japan", "Brazil"]
    rows = []
    for country in selected:
        g = d[d.country.eq(country)].copy()
        # Facilities without a determinate storage result or without monthly stress are excluded.
        lower = number(g.lower_storage); months = number(g.aqueduct_months_high_or_extremely_high_water_stress)
        assessed = lower.notna() & months.notna(); g = g[assessed]; L = lower[assessed].eq(1); months = months[assessed]
        row = {"record_type": "country", "country": country, "continent": mode_or_first(g.continent), "assessed_facilities": len(g)}
        row["compound_1_4"] = int((L & months.between(1, 4)).sum()); row["compound_5_8"] = int((L & months.between(5, 8)).sum()); row["compound_9_12"] = int((L & months.between(9, 12)).sum())
        row["stress_only"] = int((~L & (months >= 1)).sum()); row["lower_storage_no_stressed_month"] = int((L & (months == 0)).sum()); row["neither"] = int((~L & (months == 0)).sum())
        row["monthly_stress_percent"] = 100 * (months >= 1).mean(); row["lower_storage_percent"] = 100 * L.mean(); row["monthly_compound_percent"] = 100 * (L & (months >= 1)).mean()
        rows.append(row)
    popc = pd.read_csv(SF / "storage_first_population_by_country_25km.csv")
    wide = popc.pivot_table(index="country", columns="group", values="population_million", aggfunc="sum", fill_value=0).reset_index()
    top = wide.sort_values("lower_storage", ascending=False).head(12)
    for _, r in top.iterrows():
        z = r.to_dict(); z["record_type"] = "population_country"; rows.append(z)
    pd.DataFrame(rows).to_csv(FIG / "figure_05/figure_05_data.csv", index=False)


def clamp(window, width, height):
    c0 = max(0, int(np.floor(window.col_off))); r0 = max(0, int(np.floor(window.row_off)))
    c1 = min(width, int(np.ceil(window.col_off + window.width))); r1 = min(height, int(np.ceil(window.row_off + window.height)))
    return None if c1 <= c0 or r1 <= r0 else rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)


def write_figure_07(d, camp):
    nwa = load_module("nature_analysis", ROOT / "analysis/build_nature_water_analysis.py")
    # population focus: facilities with lower storage and high annual water stress
    exposed = d[number(d.storage_stress_compound).eq(1) & d.aqueduct_string_id.notna()].copy()
    d[["entity_id", "latitude", "longitude", "lower_storage", "storage_stress_compound", "storage_stress_mismatch", "story_code"]].to_csv(
        FIG / "figure_07/figure_02_facility_points.csv", index=False
    )
    rows = []
    campus_rows = camp.copy(); campus_rows.insert(0, "record_type", "campus"); campus_rows["radius_km"] = 25.0; rows.extend(campus_rows.to_dict("records"))
    cell_values = {}; footprints = []
    with rasterio.open(nwa.POPULATION) as population:
        units = nwa.load_catchments(set(exposed.aqueduct_string_id.astype(str)), population.crs).set_index("string_id")
        points = gpd.GeoDataFrame(exposed, geometry=gpd.points_from_xy(exposed.longitude, exposed.latitude), crs=4326).to_crs(population.crs)
        for unit, g in points.groupby("aqueduct_string_id"):
            unit = str(unit)
            if unit not in units.index: continue
            geom = unary_union([p.buffer(25_000) for p in g.geometry]).intersection(units.loc[unit].geometry)
            if geom is None or geom.is_empty: continue
            footprints.append((unit, geom)); rows.append({"record_type": "exposure_footprint", "aqueduct_string_id": unit, "geometry_wkt": geom.wkt, "radius_km": 25.0})
            w = clamp(from_bounds(*geom.bounds, transform=population.transform), population.width, population.height)
            if w is None: continue
            vals = population.read(1, window=w, masked=False)
            inside = geometry_mask([mapping(geom)], out_shape=vals.shape, transform=population.window_transform(w), invert=True, all_touched=False)
            valid = inside & np.isfinite(vals) & (vals >= 0); rr, cc = np.where(valid); rr += int(w.row_off); cc += int(w.col_off)
            for r, c, v in zip(rr, cc, vals[valid]): cell_values[(int(r), int(c))] = float(v)
        bins = defaultdict(float)
        for (r, c), v in cell_values.items():
            x, y = population.xy(r, c); bx = np.floor(x / 50_000) * 50_000 + 25_000; by = np.floor(y / 50_000) * 50_000 + 25_000; bins[(float(bx), float(by))] += v
    for (x, y), v in bins.items(): rows.append({"record_type": "population_bin", "x": x, "y": y, "population_2025": v, "display_cell_km": 50.0, "radius_km": 25.0})
    total = float(sum(bins.values()))
    rows.append({"record_type": "summary", "population_2025": total, "display_cell_km": 50.0, "radius_km": 25.0, "campus_count": int(camp.compound_flag.sum()), "entity_count_total": len(d), "lower_storage_entity_count": int(number(d.lower_storage).eq(1).sum()), "compound_entity_count": len(exposed), "mismatch_entity_count": int(number(d.storage_stress_mismatch).eq(1).sum()), "compound_area_count": len(footprints)})
    pd.DataFrame(rows).to_csv(FIG / "figure_07/figure_07.csv", index=False)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-global-grid", action="store_true")
    ap.add_argument("--only", default="1,2,3,4,5,6,7", help="comma-separated figure numbers to prepare")
    ap.add_argument("--grid-only", action="store_true", help="rebuild only the Figure 2 display grid")
    ap.add_argument("--grid-step", choices=["aqueduct", "csr", "gsfc", "jpl", "assemble"], help="run one step of the grid build")
    args = ap.parse_args()
    if args.grid_step:
        grid_step(args.grid_step); return
    d = load_facilities(); camp = build_campuses(d); hubs = build_hubs(camp)
    if args.grid_only:
        rebuild_global_context_grid(d); return
    only = {int(x) for x in args.only.split(",") if x.strip()}
    if 1 in only: write_figure_01(d, hubs)
    if 2 in only: write_figure_02(d, camp, rebuild_grid=not args.skip_global_grid)
    if 3 in only: write_figure_03(d); write_figure_03_decline(); write_supplementary_s08(d)
    if 4 in only: write_figure_04(d, camp, hubs)
    if 5 in only: write_figure_05(d)
    if 6 in only: write_figure_06(d, camp)
    if 7 in only: write_figure_07(d, camp)
    print("Prepared storage-first datasets for Figures", sorted(only))


if __name__ == "__main__":
    main()
