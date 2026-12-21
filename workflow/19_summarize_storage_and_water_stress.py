#!/usr/bin/env python3
"""Storage-first layer, step 2: analytical tables for the storage-first framing.

Run after run_storage_level_shift.py.  Usage:
    python3 build_storage_first_analysis.py core         # shares, robustness, regions, reconciliation, host cities, Europe timeline
    python3 build_storage_first_analysis.py intervals    # campus (any-facility rule) and GRACE-footprint intervals only
    python3 build_storage_first_analysis.py population   # population near each group (10, 25, 50 km, whole units)
    python3 build_storage_first_analysis.py validate     # consistency checks across the outputs

Writes only to analysis_outputs/tables/storage_first/.  It does
not change the existing validated tables or figures.

Groups (facility level):
  lower_storage            storage in Apr 2021-Mar 2026 significantly lower than Apr 2002-Mar 2011
                           (at least two of CSR, GSFC, JPL; land-aware cells)
  storage_stress_compound  lower_storage and high or extremely high annual Aqueduct stress
  storage_stress_mismatch  lower_storage but not flagged by any Aqueduct screen used here:
                           no annual high stress, no high-stress month and no month of
                           high or extremely high consumption-based depletion
  lower_outside_annual_stress  lower_storage and not annual high stress (looser variant)
  persistent_lower_storage / persistent_compound / persistent_mismatch use the persistence rule
  trend_compound           the current reference definition (land-aware trend, for reference)
Arid-and-low-water-use classes are never counted as high stress or high depletion.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V4 = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4"
SHIFT = V4 / "storage_level_shift"
TABLES = ROOT / "analysis_outputs/tables"
OUT = TABLES / "storage_first"
OUT.mkdir(parents=True, exist_ok=True)
ENTITIES = TABLES / "analysis_entities_with_ensemble_and_campus.csv"
AQ_CSV = ROOT / "data/raw/facility_sources/enrichment/raw/aqueduct/extracted/Aqueduct40_waterrisk_download_Y2023M07D05/CVS"
ROSA = ROOT / "data/raw/facility_sources/raw/rosa_2026/SummaryByCountry.xlsx"
URBAN = ROOT / "data/raw/facility_sources/enrichment/work/ghsl_urban_centres_environmental_controls.parquet"
SEED = 20261024
REPS = 5000
GIA_COUNTRIES = {"Canada", "Norway", "Sweden", "Finland", "Iceland", "Greenland"}
GLACIER_THRESHOLDS = (0.005, 0.01)
WINDOWS = ["w0_primary", "w1_equal_five_years", "w2_complete_years", "w3_all_grace_fo", "w4_all_grace_pre2017", "w5_drop_last_year"]
GROUPS = ["lower_storage", "storage_stress_compound", "storage_stress_mismatch", "lower_outside_annual_stress",
          "persistent_lower_storage", "persistent_compound", "persistent_mismatch", "trend_storage_decline", "trend_compound",
          "compound_magnitude_pooled_sd", "compound_magnitude_early_sd", "compound_magnitude_robust_mad",
          "mismatch_magnitude_pooled_sd", "mismatch_magnitude_early_sd", "mismatch_magnitude_robust_mad"]
# 1.5-variability magnitude tests (analysis/run_storage_magnitude_tests.py, run before "core")
MAGNITUDE = OUT / "storage_first_magnitude_tests_facility.csv"
MAGNITUDE_GROUPS = ["compound_magnitude_pooled_sd", "compound_magnitude_early_sd", "compound_magnitude_robust_mad"]
# Added 7 November 2026: the same three magnitude tests for lower storage outside all stress screens (the reduction
# must also exceed 1.5 x annual variability). Appended at the end of GROUPS so the random seeds of all earlier groups
# (which depend on their position) are unchanged.
MAGNITUDE_TESTS = ("pooled_sd", "early_sd", "robust_mad")
MISMATCH_MAGNITUDE_GROUPS = [f"mismatch_magnitude_{t}" for t in MAGNITUDE_TESTS]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def number(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def monthly_high_counts(pfaf: pd.Series, indicator: str) -> np.ndarray:
    cols = ["pfaf_id"] + [f"{indicator}_{m:02d}_cat" for m in range(1, 13)]
    mo = pd.read_csv(AQ_CSV / "Aqueduct40_baseline_monthly_y2023m07d05.csv", usecols=cols, low_memory=False)
    mo["_k"] = number(mo.pfaf_id).round()
    mo = mo.drop_duplicates("_k").set_index("_k")
    cats = np.column_stack([number(number(pfaf).round().map(mo[f"{indicator}_{m:02d}_cat"])) for m in range(1, 13)])
    valid = np.isfinite(cats) & (cats != -9999)
    high = (cats == 3) | (cats == 4)
    return np.where(valid.any(axis=1), (high & valid).sum(axis=1), np.nan)


def annual_bwd_high(string_id: pd.Series) -> np.ndarray:
    an = pd.read_csv(AQ_CSV / "Aqueduct40_baseline_annual_y2023m07d05.csv", usecols=["string_id", "bwd_cat"], low_memory=False)
    an = an.drop_duplicates("string_id").set_index("string_id")
    cat = number(string_id.astype(str).map(an.bwd_cat))
    return np.where(np.isfinite(cat) & (cat != -9999), ((cat == 3) | (cat == 4)).astype(float), np.nan)


def flag(cond, valid):
    return np.where(valid, np.asarray(cond, bool).astype(float), np.nan)


def build_layer() -> pd.DataFrame:
    d = pd.read_csv(ENTITIES, low_memory=False)
    s = pd.read_csv(SHIFT / "facility_storage_level_shift.csv", low_memory=False)
    keep = ["entity_id", "lower_storage_flag", "persistent_lower_storage_flag", "glacier_fraction_max_of_products",
            "csr_cell_id", "gsfc_cell_id", "jpl_cell_id", "w0_primary_mean_shift_cm"] + [f"{w}_lower_storage_flag" for w in WINDOWS]
    d = d.merge(s[keep], on="entity_id", how="left", validate="one_to_one")
    if len(d) != 11438:
        raise RuntimeError("Storage-first layer lost facilities")
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    months = number(d.aqueduct_months_high_or_extremely_high_water_stress)
    d["aqueduct_months_high_or_extremely_high_depletion_cat"] = monthly_high_counts(d.aqueduct_pfaf_id, "bwd")
    d["aqueduct_annual_high_depletion_flag"] = annual_bwd_high(d.aqueduct_string_id)
    bwdm = number(d.aqueduct_months_high_or_extremely_high_depletion_cat)
    trend = number(d.common_hac12_at_least_two_significant_decline_flag)
    for prefix, L in (("", number(d.lower_storage_flag)), ("persistent_", number(d.persistent_lower_storage_flag))):
        vh = high.notna() & L.notna()
        vm = vh & months.notna() & bwdm.notna()
        name_l = "lower_storage" if not prefix else "persistent_lower_storage"
        d[f"{name_l}"] = L
        d[f"{prefix}compound" if prefix else "storage_stress_compound"] = flag((high == 1) & (L == 1), vh)
        d[f"{prefix}mismatch" if prefix else "storage_stress_mismatch"] = flag((L == 1) & (high == 0) & (months == 0) & (bwdm == 0), vm)
        if not prefix:
            d["lower_outside_annual_stress"] = flag((L == 1) & (high == 0), vh)
    d["trend_storage_decline"] = trend
    d["trend_compound"] = flag((high == 1) & (trend == 1), high.notna() & trend.notna())
    for w in WINDOWS:
        L = number(d[f"{w}_lower_storage_flag"]); vh = high.notna() & L.notna(); vm = vh & months.notna() & bwdm.notna()
        d[f"{w}_compound"] = flag((high == 1) & (L == 1), vh)
        d[f"{w}_mismatch"] = flag((L == 1) & (high == 0) & (months == 0) & (bwdm == 0), vm)
    mag = pd.read_csv(MAGNITUDE)
    d = d.merge(mag[["entity_id"] + MAGNITUDE_GROUPS + [f"lower_storage_magnitude_{t}" for t in MAGNITUDE_TESTS]],
                on="entity_id", how="left", validate="one_to_one")
    for t in MAGNITUDE_TESTS:   # outside-screen definition with the magnitude-tested lower-storage flag
        Lm = number(d[f"lower_storage_magnitude_{t}"])
        vm = high.notna() & Lm.notna() & months.notna() & bwdm.notna()
        d[f"mismatch_magnitude_{t}"] = flag((Lm == 1) & (high == 0) & (months == 0) & (bwdm == 0), vm)
    d["gia_region_flag"] = d.country.isin(GIA_COUNTRIES) | ((d.country == "United States") & (number(d.latitude) >= 55))
    d["grace_cell_triplet"] = d.csr_cell_id.astype(str) + "|" + d.gsfc_cell_id.astype(str) + "|" + d.jpl_cell_id.astype(str)
    cols = ["entity_id", "country", "continent", "latitude", "longitude", "campus_id", "aqueduct_string_id", "aqueduct_pfaf_id",
            "aqueduct_high_or_extremely_high_water_stress_flag", "aqueduct_months_high_or_extremely_high_water_stress",
            "aqueduct_annual_high_depletion_flag", "aqueduct_months_high_or_extremely_high_depletion_cat",
            "w0_primary_mean_shift_cm", "glacier_fraction_max_of_products", "gia_region_flag", "grace_cell_triplet"] + GROUPS + \
           [f"{w}_{x}" for w in WINDOWS for x in ("lower_storage_flag", "compound", "mismatch")]
    layer = d[cols].copy()
    layer.to_csv(OUT / "storage_first_facility_layer.csv", index=False)
    return layer


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return 100 * lo, 100 * hi


def share_row(x: pd.Series):
    x = number(x).dropna(); k, n = int(x.sum()), int(len(x))
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return k, n, (100 * k / n if n else np.nan), lo, hi


def block_envelope(x: np.ndarray, y: np.ndarray, values: np.ndarray, seed_base: int) -> tuple[float, float]:
    """300-km spatial-block bootstrap envelope used for every facility-share interval in the paper.

    Facilities are grouped into 300-km equal-area blocks (EPSG:6933) at nine grid origins
    (offsets of 0, 1/3 and 2/3 of a block in x and y). Blocks are resampled with replacement
    (REPS draws) and the share is recomputed. The interval is the envelope across the nine
    origins: the lowest 2.5th percentile and the highest 97.5th percentile. Origin (i, j) uses
    the random seed seed_base + 10 * i + j. Returns percentages.
    """
    reviewer = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    env = []
    for oi, ox in enumerate((0, 1 / 3, 2 / 3)):
        for oj, oy in enumerate((0, 1 / 3, 2 / 3)):
            lab = reviewer.block_labels(x, y, 300.0, ox, oy)
            t = pd.DataFrame({"l": lab, "v": values}).groupby("l").v.agg(["sum", "count"]).to_numpy(float)
            r = np.random.default_rng(seed_base + 10 * oi + oj)
            idx = r.integers(0, len(t), (REPS, len(t)))
            prop = t[idx, 0].sum(axis=1) / t[idx, 1].sum(axis=1)
            env.append(np.quantile(prop, [0.025, 0.975]))
    env = np.array(env)
    return 100 * float(env[:, 0].min()), 100 * float(env[:, 1].max())


def unit_intervals(d: pd.DataFrame, g: str, gi: int) -> dict:
    """Shares and 95% intervals when 1-km campuses or GRACE cells are the counting unit.

    Campus rule (used in every figure and table): a campus is counted when at least one of
    its facilities meets the definition; campuses with no assessed facility are excluded.
    GRACE footprint rule: each unique CSR|GSFC|JPL cell triplet is one unit, weighted
    equally (its value is the mean over the facilities it holds). Two intervals are given
    for each: a simple unit bootstrap (REPS draws) and the 300-km block envelope, which is
    the one the figures use.
    """
    v = number(d[g])
    grp = v.groupby(d.campus_id)
    camp_any = grp.max()[grp.count() > 0]
    r = np.random.default_rng(SEED + 500 + gi)
    bs_any = camp_any.to_numpy()[r.integers(0, len(camp_any), (REPS, len(camp_any)))].mean(axis=1)
    cell = v.groupby(d.grace_cell_triplet).mean().dropna()
    r = np.random.default_rng(SEED + 900 + gi)
    bs_cell = cell.to_numpy()[r.integers(0, len(cell), (REPS, len(cell)))].mean(axis=1)
    # Spatial version (used in the figures): each unit sits at the mean coordinate of its
    # facilities and the same 300-km block envelope as for facilities is applied, so every
    # counting unit carries an interval of the same kind.
    reviewer = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    loc = d[["latitude", "longitude"]].apply(number)
    cxy = loc.groupby(d.campus_id).mean().loc[camp_any.index]
    gxy = loc.groupby(d.grace_cell_triplet).mean().loc[cell.index]
    cx, cy = reviewer.spatial_xy(cxy); gx, gy = reviewer.spatial_xy(gxy)
    c_lo, c_hi = block_envelope(cx, cy, camp_any.to_numpy(float), SEED + 100 * gi + 5000)
    g_lo, g_hi = block_envelope(gx, gy, cell.to_numpy(float), SEED + 100 * gi + 7000)
    return {"campus_any_units": int(camp_any.sum()), "campus_assessed_units": len(camp_any),
            "campus_any_percent": 100 * camp_any.mean(),
            "campus_any_bootstrap_low": 100 * np.quantile(bs_any, 0.025), "campus_any_bootstrap_high": 100 * np.quantile(bs_any, 0.975),
            "campus_any_block300_envelope_low": c_lo, "campus_any_block300_envelope_high": c_hi,
            "grace_cell_bootstrap_low": 100 * np.quantile(bs_cell, 0.025), "grace_cell_bootstrap_high": 100 * np.quantile(bs_cell, 0.975),
            "grace_cell_block300_envelope_low": g_lo, "grace_cell_block300_envelope_high": g_hi}


def intervals() -> None:
    """Add the campus (any-facility rule) and GRACE-footprint intervals to the primary summary
    without rerunning the slower parts of core()."""
    d = pd.read_csv(OUT / "storage_first_facility_layer.csv", low_memory=False)
    s = pd.read_csv(OUT / "storage_first_primary_summary.csv")
    extra = pd.DataFrame([{"group": g, **unit_intervals(d, g, gi)} for gi, g in enumerate(GROUPS)])
    s = s.drop(columns=[c for c in extra.columns if c != "group" and c in s.columns]).merge(extra, on="group", how="left", validate="one_to_one")
    s.to_csv(OUT / "storage_first_primary_summary.csv", index=False)
    print(s[["group", "percent", "campus_any_units", "campus_any_percent", "campus_any_block300_envelope_low", "campus_any_block300_envelope_high",
             "grace_cell_equal_weight_percent", "grace_cell_block300_envelope_low", "grace_cell_block300_envelope_high"]].round(2).to_string(index=False))


def core() -> None:
    reviewer = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    audit = load_module("audit", ROOT / "analysis/run_urban_population_and_matching_audit_2026_10_28.py")
    d = build_layer()
    rows = []
    x, y = reviewer.spatial_xy(d)
    for gi, g in enumerate(GROUPS):
        rows.append(group_row(d, g, gi, x, y))
    pd.DataFrame(rows).to_csv(OUT / "storage_first_primary_summary.csv", index=False)
    _core_rest(d)


def group_row(d: pd.DataFrame, g: str, gi: int, x, y) -> dict:
    """One row of storage_first_primary_summary.csv (seeds depend on the group's position gi in GROUPS)."""
    k, n, p, lo, hi = share_row(d[g])
    camp = d.groupby("campus_id")[g].mean().dropna()
    rng = np.random.default_rng(SEED + gi)
    bs = camp.to_numpy()[rng.integers(0, len(camp), (REPS, len(camp)))].mean(axis=1)
    cell = d.groupby("grace_cell_triplet")[g].mean().dropna()
    ok = d[g].notna().to_numpy()
    env_low, env_high = block_envelope(x[ok], y[ok], number(d[g])[ok].to_numpy(), SEED + 100 * gi)
    return {"group": g, "facilities": k, "denominator": n, "percent": p, "wilson_low": lo, "wilson_high": hi,
                 "campus_units": len(camp), "campus_majority_units": int((camp >= 0.5).sum()),
                 "campus_equal_weight_percent": 100 * camp.mean(),
                 "campus_bootstrap_low": 100 * np.quantile(bs, 0.025), "campus_bootstrap_high": 100 * np.quantile(bs, 0.975),
                 "grace_cell_units": len(cell), "grace_cell_equal_weight_percent": 100 * cell.mean(),
                 "block300_envelope_low": env_low, "block300_envelope_high": env_high,
                 **unit_intervals(d, g, gi)}


def _core_rest(d: pd.DataFrame) -> None:
    """Remainder of core() after the primary summary (unchanged code, moved into a function)."""
    reviewer = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    audit = load_module("audit", ROOT / "analysis/run_urban_population_and_matching_audit_2026_10_28.py")
    # window sensitivity
    w_rows = []
    for w in WINDOWS:
        for part in ("lower_storage_flag", "compound", "mismatch"):
            k, n, p, lo, hi = share_row(d[f"{w}_{part}"])
            w_rows.append({"window": w, "measure": part, "facilities": k, "denominator": n, "percent": p})
    pd.DataFrame(w_rows).to_csv(OUT / "storage_first_window_sensitivity.csv", index=False)

    # screens
    s_rows = []
    gl = number(d.glacier_fraction_max_of_products)
    screens = {"all facilities": np.ones(len(d), bool), "excluding GIA regions": ~d.gia_region_flag.to_numpy(bool)}
    for t in GLACIER_THRESHOLDS:
        screens[f"excluding cells with glacier fraction >= {t:.3f}"] = ~(gl >= t).to_numpy()
        screens[f"excluding GIA regions and glacier fraction >= {t:.3f}"] = (~(gl >= t).to_numpy()) & ~d.gia_region_flag.to_numpy(bool)
    for sname, m in screens.items():
        for g in ("lower_storage", "storage_stress_compound", "storage_stress_mismatch", "trend_compound"):
            k, n, p, lo, hi = share_row(d.loc[m, g])
            s_rows.append({"screen": sname, "group": g, "facilities": k, "denominator": n, "percent": p})
    pd.DataFrame(s_rows).to_csv(OUT / "storage_first_glacier_gia_screens.csv", index=False)

    # agreement of trend and level-shift
    pd.crosstab(d.trend_storage_decline, d.lower_storage, margins=True).to_csv(OUT / "storage_first_trend_vs_level_shift.csv")

    # regions and countries
    def summarize(group_col):
        out = []
        for key, g in d.groupby(group_col):
            row = {group_col: key, "facilities": len(g)}
            for c in ("lower_storage", "storage_stress_compound", "storage_stress_mismatch", "trend_compound"):
                k, n, p, lo, hi = share_row(g[c]); row[f"{c}_n"] = k; row[f"{c}_denominator"] = n; row[f"{c}_percent"] = p
            row["median_mean_shift_cm"] = float(number(g.w0_primary_mean_shift_cm).median())
            out.append(row)
        return pd.DataFrame(out).sort_values("facilities", ascending=False)
    summarize("continent").to_csv(OUT / "storage_first_by_region.csv", index=False)
    summarize("country").to_csv(OUT / "storage_first_by_country.csv", index=False)

    # metric reconciliation (why Aqueduct one-third differs from Rosa et al. one-quarter)
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag); base = high.notna()
    rec = []
    for label, cond, valid in [
        ("Aqueduct withdrawal-based stress, annual (high or extremely high)", high == 1, base),
        ("Aqueduct withdrawal-based stress, at least one month", number(d.aqueduct_months_high_or_extremely_high_water_stress) >= 1, base),
        ("Aqueduct consumption-based depletion, annual (high or extremely high)", number(d.aqueduct_annual_high_depletion_flag) == 1, base),
        ("Aqueduct consumption-based depletion, at least one month", number(d.aqueduct_months_high_or_extremely_high_depletion_cat) >= 1, base),
    ]:
        rec.append({"measure": label, "facilities": int((cond & valid).sum()), "denominator": int(valid.sum()), "percent": 100 * (cond & valid).sum() / valid.sum()})
    rosa = pd.read_excel(ROSA, sheet_name="Summary by country", header=None, skiprows=2).iloc[:, :6]
    rosa.columns = ["country", "n", "m0", "m14", "m58", "m912"]
    rosa = rosa.dropna(subset=["country"])
    rosa = rosa[~rosa.country.astype(str).str.strip().str.lower().isin(["global", "total", "world"])].copy()
    rosa["n"] = number(rosa.n); rosa = rosa[rosa.n > 0]
    if int(rosa.n.sum()) != 9347:
        raise RuntimeError(f"Rosa country rows sum to {int(rosa.n.sum())}, expected 9,347")
    rosa["rosa_any_month_gap_percent"] = 100 * (1 - number(rosa.m0) / rosa.n)
    rosa["country"] = rosa.country.replace({"USA": "United States", "The Netherlands": "Netherlands", "Czech Republic": "Czechia"})
    g = d[base].groupby("country").agg(our_facilities=("entity_id", "size"),
        our_annual_stress=("aqueduct_high_or_extremely_high_water_stress_flag", lambda s: 100 * number(s).mean()),
        our_annual_depletion=("aqueduct_annual_high_depletion_flag", lambda s: 100 * number(s).mean()),
        our_lower_storage=("lower_storage", lambda s: 100 * number(s).mean()))
    m = rosa.merge(g, left_on="country", right_index=True, how="inner")
    m.to_csv(OUT / "storage_first_rosa_country_comparison.csv", index=False)
    for col, label in (("our_annual_stress", "our annual stress"), ("our_annual_depletion", "our annual depletion")):
        rec.append({"measure": f"Our national {label} rates applied to Rosa et al. national facility counts", "facilities": np.nan,
                    "denominator": int(m.n.sum()), "percent": float((m[col] * m.n).sum() / m.n.sum())})
    rec.append({"measure": "Rosa et al. at least one water-gap month (published)", "facilities": 2315, "denominator": 9347, "percent": 100 * 2315 / 9347})
    big = m[(m.n >= 30) & (m.our_facilities >= 30)]
    for col in ("our_annual_stress", "our_annual_depletion", "our_lower_storage"):
        r, p = spearmanr(big.rosa_any_month_gap_percent, big[col], nan_policy="omit")
        rec.append({"measure": f"Spearman correlation across {len(big)} countries: Rosa gap share vs {col}", "facilities": np.nan, "denominator": len(big), "percent": float(r)})
    pd.DataFrame(rec).to_csv(OUT / "storage_first_metric_reconciliation.csv", index=False)

    # Europe timeline from unique GRACE cells (2026 = Jan-Mar only)
    cells = pd.read_csv(SHIFT / "grace_cell_storage_level_shift.csv", low_memory=False)
    cells["cell_id"] = cells["product"] + "_" + cells.lat_index.astype(str) + "_" + cells.lon_index.astype(str)
    years = list(range(2002, 2027)); tl = []
    eu = d[d.continent == "Europe"]
    for subset_name, sub in (("all European facility cells", eu), ("cells of European lower-storage facilities", eu[eu.lower_storage == 1])):
        for product in ("csr", "gsfc", "jpl"):
            ids = sub[f"{product}_cell_id"] if f"{product}_cell_id" in sub else None
        per_product = {}
        for product in ("csr", "gsfc", "jpl"):
            ids = set(d.loc[sub.index, "grace_cell_triplet"].str.split("|").str[("csr", "gsfc", "jpl").index(product)])
            c = cells[cells.cell_id.isin(ids)]
            per_product[product] = (c[[f"anomaly_minus_reference_{yr}_cm" for yr in years]].median(), len(c))
        for yr in years:
            vals = [per_product[p][0][f"anomaly_minus_reference_{yr}_cm"] for p in per_product]
            tl.append({"subset": subset_name, "year": yr, "partial_year": yr in (2002, 2026),
                       "months_in_year": 3 if yr == 2026 else (9 if yr == 2002 else 12),
                       **{f"{p}_median_unique_cells_cm": per_product[p][0][f"anomaly_minus_reference_{yr}_cm"] for p in per_product},
                       "mean_of_products_cm": float(np.mean(vals)),
                       **{f"{p}_unique_cells": per_product[p][1] for p in per_product}})
    pd.DataFrame(tl).to_csv(OUT / "storage_first_europe_timeline_unique_cells.csv", index=False)

    # host-city comparison with storage outcomes (same matching code as the primary analysis)
    urban = pd.read_parquet(URBAN)
    us = pd.read_csv(SHIFT / "urban_centre_storage_level_shift.csv")
    urban = urban.merge(us[["urban_center_id", "lower_storage_flag", "persistent_lower_storage_flag"]], on="urban_center_id", how="left", validate="one_to_one")
    uh = number(urban.aqueduct_high_or_extremely_high_water_stress_flag)
    um = monthly_high_counts(urban.aqueduct_pfaf_id, "bws"); ud = monthly_high_counts(urban.aqueduct_pfaf_id, "bwd")
    L = number(urban.lower_storage_flag)
    outcomes = {
        "high annual stress (current outcome)": uh,
        "lower storage": L,
        "storage-stress compound": pd.Series(flag((uh == 1) & (L == 1), uh.notna() & L.notna())),
        "storage-stress mismatch": pd.Series(flag((L == 1) & (uh == 0) & (um == 0) & (ud == 0), uh.notna() & L.notna() & np.isfinite(um) & np.isfinite(ud))),
    }
    hosts = {"inside urban-centre polygon": "dc_count_within_urban_center_polygon", "nearest same-country centre within 10 km": "dc_count_nearest_within_10km",
             "nearest same-country centre within 25 km": "dc_count_nearest_within_25km", "nearest same-country centre within 50 km": "dc_count_nearest_within_50km"}
    h_rows = []
    for oi, (oname, oval) in enumerate(outcomes.items()):
        ctl = urban.copy(); ctl["aqueduct_high_or_extremely_high_water_stress_flag"] = np.asarray(oval, float)
        for hi_, (hname, hcol) in enumerate(hosts.items()):
            work = audit.prepare_matching_data(ctl, host_column=hcol)
            raw_host = 100 * work.loc[work.host, "high"].mean(); raw_non = 100 * work.loc[~work.host, "high"].mean()
            for spec, std, cal in (("global standardization (published)", "global", None), ("within-country standardization, caliper 1.8", "within_country", 1.8)):
                pairs = audit.match_within_country(work, std, cal)
                lo, hi = audit.country_bootstrap(pairs, SEED + 1000 * oi + 10 * hi_ + (cal is not None))
                h_rows.append({"outcome": oname, "host_definition": hname, "matching": spec, "pairs": len(pairs), "countries": pairs.country.nunique(),
                               "raw_host_percent": raw_host, "raw_nonhost_percent": raw_non,
                               "host_percent": 100 * pairs.host_high.mean(), "control_percent": 100 * pairs.control_high.mean(),
                               "difference_points": 100 * pairs.outcome_difference.mean(), "ci95_low": lo, "ci95_high": hi})
    pd.DataFrame(h_rows).to_csv(OUT / "storage_first_host_city_matching.csv", index=False)
    print(pd.read_csv(OUT / "storage_first_primary_summary.csv")[["group", "facilities", "denominator", "percent", "campus_equal_weight_percent", "grace_cell_equal_weight_percent", "block300_envelope_low", "block300_envelope_high"]].round(2).to_string(index=False))


def population() -> None:
    """Population within 10, 25 and 50 km (and the whole unit) of each group's facilities, clipped to the same
    Aqueduct unit. Results are cached per group, so on a machine with a time limit per command the step can be
    run again until it reports completion (delete analysis/_cache_storage_first_popsummary to start over)."""
    import pickle, time
    nwa = load_module("nwa", ROOT / "analysis/build_nature_water_analysis.py")
    import geopandas as gpd, rasterio
    from shapely.ops import unary_union
    cache = ROOT / "analysis/_cache_storage_first_popsummary"; cache.mkdir(exist_ok=True)
    d = pd.read_csv(OUT / "storage_first_facility_layer.csv", low_memory=False)
    stamp = str(pd.util.hash_pandas_object(d[["entity_id", "aqueduct_string_id"] + [g for g in GROUPS if g in d]], index=False).sum())
    groups = ["trend_compound", "lower_storage", "storage_stress_compound", "storage_stress_mismatch", "persistent_compound", "all_facilities"] + MAGNITUDE_GROUPS + MISMATCH_MAGNITUDE_GROUPS
    t0 = time.time()
    with rasterio.open(nwa.POPULATION) as ds:
        ids = set(d.aqueduct_string_id.dropna().astype(str))
        catch = None
        for g in groups:
            f = cache / f"{g}.pkl"
            if f.exists() and pickle.load(open(f, "rb"))["stamp"] == stamp:
                continue
            if time.time() - t0 > 100:
                print("Time budget reached; run the population step again to continue."); return
            if catch is None:
                catch = nwa.load_catchments(ids, ds.crs).set_index("string_id")
            e = d[d.aqueduct_string_id.notna()] if g == "all_facilities" else d[number(d[g]) == 1]
            pts = gpd.GeoDataFrame(e, geometry=gpd.points_from_xy(e.longitude, e.latitude), crs=4326).to_crs(ds.crs)
            res = {"stamp": stamp, "rows": [], "region": [], "country": [], "det25": None}
            for r in (10.0, 25.0, 50.0, None):
                if (g == "all_facilities" or g in MAGNITUDE_GROUPS or g in MISMATCH_MAGNITUDE_GROUPS) and r != 25.0:
                    continue
                det = []
                for unit, grp in pts.groupby("aqueduct_string_id"):
                    if str(unit) not in catch.index:
                        continue
                    geom = catch.loc[str(unit)].geometry if r is None else unary_union([p.buffer(r * 1000) for p in grp.geometry]).intersection(catch.loc[str(unit)].geometry)
                    pop, cells = nwa.population_in_geometry(ds, geom)
                    det.append({"aqueduct_string_id": str(unit), "population_2025": pop, "facilities": len(grp), "campus_memberships": grp.campus_id.nunique(),
                                "representative_country": nwa.mode_or_first(grp.country), "representative_continent": nwa.mode_or_first(grp.continent)})
                det = pd.DataFrame(det)
                res["rows"].append({"group": g, "radius_km": r, "facilities": len(e), "campuses": e.campus_id.nunique(), "aqueduct_units": len(det),
                                    "population_2025": det.population_2025.sum(), "population_million": det.population_2025.sum() / 1e6})
                if r == 25.0:
                    res["det25"] = det
                    for k, v in det.groupby("representative_continent").population_2025.sum().items():
                        res["region"].append({"group": g, "region": k, "population_million": v / 1e6})
                    for k, v in det.groupby("representative_country").population_2025.sum().items():
                        res["country"].append({"group": g, "country": k, "population_million": v / 1e6})
            pickle.dump(res, open(f, "wb"))
            print(g, [round(x["population_million"], 1) for x in res["rows"]])
    rows, region_rows, country_rows = [], [], []
    for g in groups:
        res = pickle.load(open(cache / f"{g}.pkl", "rb"))
        rows += res["rows"]; region_rows += res["region"]; country_rows += res["country"]
        res["det25"].to_csv(OUT / f"storage_first_population_by_unit_25km_{g}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "storage_first_population_summary.csv", index=False)
    pd.DataFrame(region_rows).to_csv(OUT / "storage_first_population_by_region_25km.csv", index=False)
    pd.DataFrame(country_rows).sort_values(["group", "population_million"], ascending=[True, False]).to_csv(OUT / "storage_first_population_by_country_25km.csv", index=False)
    print("Population step complete.")


def decline() -> None:
    """Storage decline through time and agreement with the 2002-2026 trend (added 6 November 2026).

    (1) Yearly storage anomaly relative to the April 2002 - March 2011 reference, for each continent, for every
        country with at least 50 facilities with a storage result, and globally. Each unique satellite footprint
        (the CSR, GSFC and JPL cells under a facility) counts once: per footprint the three products are averaged,
        then the median and interquartile range across footprints are reported. Calendar years; 2002 starts in
        April, 2026 has January-March only, and 2017-2018 contain the GRACE / GRACE-FO gap (month counts given).
    (2) For the same geographies, the share of facilities with a significant 2002-2026 decline (three-product
        HAC trend, at least two of three) next to the share with lower recent storage, and how often they agree.
    """
    shift_mod = load_module("shift_months", ROOT / "analysis/run_storage_level_shift.py")
    import xarray as xr
    d = pd.read_csv(OUT / "storage_first_facility_layer.csv", low_memory=False)
    ent = pd.read_csv(ENTITIES, usecols=["entity_id", "common_hac12_three_product_mean_slope_cm_per_year"], low_memory=False)
    d = d.merge(ent, on="entity_id", how="left", validate="one_to_one")
    cells = pd.read_csv(SHIFT / "grace_cell_storage_level_shift.csv", low_memory=False)
    cells["cell_id"] = cells["product"] + "_" + cells.lat_index.astype(str) + "_" + cells.lon_index.astype(str)
    years = list(range(2002, 2027))
    ycols = [f"anomaly_minus_reference_{y}_cm" for y in years]
    cv = cells.set_index("cell_id")[ycols]
    # months of data per calendar year inside the common period (CSR record; the three products share the gap)
    with xr.open_dataset(shift_mod.PRODUCTS["csr"]["data"], decode_times=False) as ds:
        dates = shift_mod.FITMOD.dates_from_numeric(ds["time"])
    dates = dates[(dates >= pd.Timestamp("2002-04-01")) & (dates <= pd.Timestamp("2026-03-31"))]
    months = pd.Series(dates.year).value_counts().reindex(years).fillna(0).astype(int)
    trip = d.grace_cell_triplet.dropna().drop_duplicates()
    fp = {}
    for t in trip:
        ids = [x for x in t.split("|") if x in cv.index]
        if ids:
            fp[t] = cv.loc[ids].mean(axis=0, skipna=True).to_numpy(float)
    has_storage = number(d.lower_storage).notna()
    geos = [("global", "Global", d[has_storage])]
    geos += [("continent", c, g) for c, g in d[has_storage].groupby("continent")]
    big = d[has_storage].country.value_counts()
    geos += [("country", c, d[has_storage & d.country.eq(c)]) for c in big[big >= 50].index]
    rows, agree = [], []
    for kind, name, g in geos:
        ts = np.array([fp[t] for t in g.grace_cell_triplet.dropna().unique() if t in fp])
        if not len(ts):
            continue
        for j, y in enumerate(years):
            v = ts[:, j]; v = v[np.isfinite(v)]
            rows.append({"geography_type": kind, "geography": name, "year": y, "months_with_data": int(months[y]),
                         "footprints": len(v), "median_anomaly_cm": float(np.median(v)) if len(v) else np.nan,
                         "q25_anomaly_cm": float(np.quantile(v, 0.25)) if len(v) else np.nan,
                         "q75_anomaly_cm": float(np.quantile(v, 0.75)) if len(v) else np.nan})
        t, l = number(g.trend_storage_decline), number(g.lower_storage)
        ok = t.notna() & l.notna()
        recent = [r["median_anomaly_cm"] for r in rows[-len(years):] if 2021 <= r["year"] <= 2025]
        agree.append({"geography_type": kind, "geography": name, "facilities": int(ok.sum()),
                      "footprints": len(ts), "trend_decline_percent": 100 * float(t[ok].mean()),
                      "lower_recent_storage_percent": 100 * float(l[ok].mean()),
                      "methods_agree_percent": 100 * float((t[ok] == l[ok]).mean()),
                      "median_trend_cm_per_year": float(number(g.common_hac12_three_product_mean_slope_cm_per_year).median()),
                      "median_anomaly_2021_2025_cm": float(np.mean(recent))})
    pd.DataFrame(rows).to_csv(OUT / "storage_first_decline_timeseries.csv", index=False)
    a = pd.DataFrame(agree); a.to_csv(OUT / "storage_first_trend_vs_level_by_region.csv", index=False)
    print(a.round(1).to_string(index=False))


def magnitude_mismatch() -> None:
    """Step added 7 November 2026: rebuild the facility layer (adds the mismatch_magnitude_* columns) and add their rows
    to storage_first_primary_summary.csv without rerunning the slower parts of core(). Each row is computed by the same
    group_row() as in core() with the same seed index, so a later full core() run gives identical values."""
    reviewer = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    d = build_layer()
    x, y = reviewer.spatial_xy(d)
    s = pd.read_csv(OUT / "storage_first_primary_summary.csv")
    s = s[~s.group.isin(MISMATCH_MAGNITUDE_GROUPS)]
    new = pd.DataFrame([group_row(d, g, GROUPS.index(g), x, y) for g in MISMATCH_MAGNITUDE_GROUPS])
    s = pd.concat([s, new], ignore_index=True)
    s.to_csv(OUT / "storage_first_primary_summary.csv", index=False)
    print(new[["group", "facilities", "denominator", "percent", "block300_envelope_low", "block300_envelope_high",
               "campus_any_units"]].round(2).to_string(index=False))


def validate() -> None:
    checks = {}
    s = pd.read_csv(OUT / "storage_first_primary_summary.csv").set_index("group")
    p = pd.read_csv(OUT / "storage_first_population_summary.csv")
    distance_sensitivity = pd.read_csv(TABLES / "ensemble_population_distance_sensitivity.csv")
    m25 = float(
        distance_sensitivity.loc[
            distance_sensitivity.radius_km == 25, "population_2025"
        ].iloc[0]
    )
    t25 = float(p.loc[(p.group == "trend_compound") & (p.radius_km == 25), "population_2025"].iloc[0])
    # The legacy table predates the 2026-11-06 inventory correction (one coordinate moved, 28 catchment re-joins;
    # analysis/apply_inventory_corrections_2026_11_06.py). The trend compound changed from 2,303 facilities and
    # 573.06 M people to 2,304 and 573.84 M; the checks below confirm the corrected values and keep the legacy
    # figure for reference.
    checks["trend_compound_population_is_corrected_value_25km"] = abs(t25 - 573838656.99) < 1e4
    checks["trend_compound_change_vs_legacy_below_1_million"] = abs(m25 - t25) < 1e6
    checks["trend_compound_count_is_2304_after_inventory_correction"] = int(s.loc["trend_compound", "facilities"]) == 2304
    checks["lower_storage_count_is_5170"] = int(s.loc["lower_storage", "facilities"]) == 5170
    checks["compound_le_lower_storage"] = s.loc["storage_stress_compound", "facilities"] <= s.loc["lower_storage", "facilities"]
    checks["compound_plus_mismatch_le_lower"] = s.loc["storage_stress_compound", "facilities"] + s.loc["storage_stress_mismatch", "facilities"] <= s.loc["lower_storage", "facilities"]
    pop = p[p.radius_km == 25].set_index("group").population_2025
    checks["population_nested"] = pop["storage_stress_compound"] <= pop["lower_storage"] <= pop["all_facilities"]
    for g, sub in p[p.group != "all_facilities"].groupby("group"):
        v = sub.sort_values("radius_km", na_position="last").population_2025.to_numpy()
        checks[f"{g}_population_monotonic"] = bool(np.all(np.diff(v) >= 0))
    for t in MAGNITUDE_TESTS:   # magnitude tests can only remove facilities (7 November 2026)
        checks[f"mismatch_magnitude_{t}_le_mismatch"] = s.loc[f"mismatch_magnitude_{t}", "facilities"] <= s.loc["storage_stress_mismatch", "facilities"]
        checks[f"mismatch_magnitude_{t}_population_le_mismatch"] = pop[f"mismatch_magnitude_{t}"] <= pop["storage_stress_mismatch"]
    checks["mismatch_magnitude_counts_1978_1923_1874"] = [int(s.loc[f"mismatch_magnitude_{t}", "facilities"]) for t in MAGNITUDE_TESTS] == [1978, 1923, 1874]
    checks = {k: bool(v) for k, v in checks.items()}
    out = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "legacy_pre_correction_25km_population": m25, "recomputed_trend_compound_25km": t25}
    (OUT / "storage_first_validation.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "core"
    {"core": core, "intervals": intervals, "population": population, "decline": decline, "validate": validate,
     "magnitude_mismatch": magnitude_mismatch}[part]()
