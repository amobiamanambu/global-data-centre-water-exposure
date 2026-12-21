#!/usr/bin/env python3
"""Correct the facility inventory where a location or a catchment match is wrong (2026-11-06).

Two kinds of correction, both recomputed with the production code paths, never typed in by hand:

1. Coordinate correction. GDC-C28C01D9F03C (Global Zone, Manama Internet Exchange) is listed by PeeringDB
   (fac/13915) at Building 1778, Road 5143, Block 951, Askar, Bahrain, but the stored point (26.0418 N, 50.3643 E)
   lies in the Gulf about 25 km west of Bahrain. It is moved to Askar (26.0572 N, 50.6164 E). Every
   location-derived field is then recomputed for the new point: Aqueduct annual and monthly, WorldClim, GHSL,
   the legacy CSR trend, the three-product trend fits, the land-aware GRACE assignment and the level-shift
   storage classification.

2. Catchment re-join. A facility is re-joined when its Aqueduct unit has no country (a residual coastal sliver
   of the Aqueduct union layer, string_id with no admin-1 code) or when the stored match distance exceeds 25 km.
   Rule: the Aqueduct unit with a country that contains the point; otherwise the nearest such unit within
   25 km (selected and measured exactly as the production join does). If no unit with a country lies within
   25 km the original join is kept and the row is listed as retained.

The re-join uses aqueduct_annual_join and aqueduct_monthly_features from
data/raw/facility_sources/enrichment/build_analysis_ready_enrichment.py unchanged; only the
polygons it reads are limited to a bounding box around each facility (and, for the re-join, to units with a
country). The same call without the country filter is first run on control facilities and must reproduce the
stored values exactly.

Steps (each under the 180 s device limit):
  python analysis/apply_inventory_corrections_2026_11_06.py aqueduct   recompute and validate Aqueduct fields
  python analysis/apply_inventory_corrections_2026_11_06.py grace      recompute and validate GRACE and other
                                                                       location fields for the moved point
  python analysis/apply_inventory_corrections_2026_11_06.py apply      patch the inventory and analysis inputs
                                                                       (backups and a change log are written)
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import warnings
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
WORK = ROOT / "analysis/_inventory_corrections_2026_11_06"
WORK.mkdir(parents=True, exist_ok=True)
BACKUP = ROOT / "analysis_outputs/audits/inventory_correction_backup_2026-11-06"
OUTDIR = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595"
V4 = OUTDIR / "Freeze_updated_v4"
FREEZE = V4 / "Freeze_updated_v4_entities_11438.csv"
LAND = V4 / "land_aware_grace/grace_land_aware_facility_classification.csv"
SHIFT = V4 / "storage_level_shift/facility_storage_level_shift.csv"
ENTITIES = ROOT / "analysis_outputs/tables/analysis_entities_with_ensemble_and_campus.csv"
ENRICH = ROOT / "data/raw/facility_sources/enrichment/build_analysis_ready_enrichment.py"
MASTERS = [ROOT / "data/raw/facility_sources/work/research_ready_master.csv",
           ROOT / "data/raw/facility_sources/work/deduplicated_master.csv",
           OUTDIR / "global_data_center_clean_dataset_2026-10-24.csv",
           OUTDIR / "global_data_center_analysis_ready_enriched_2026-10-24.csv"]
CAP_KM = 25.0
MOVES = {"GDC-C28C01D9F03C": {"latitude": 26.0572, "longitude": 50.6164,
                              "evidence": "PeeringDB fac/13915 address Building 1778, Road 5143, Block 951, Askar, Bahrain; "
                                          "stored point was in the Gulf about 25 km west of Bahrain"}}
SEED = 20261106


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def number(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def enrichment_module():
    E = load("enrich", ENRICH)
    base = ROOT / "data/raw/facility_sources/enrichment"
    E.ENRICHMENT = base
    E.AQUEDUCT_GDB = base / "raw/aqueduct/extracted/Aqueduct40_waterrisk_download_Y2023M07D05/GDB/Aq40_Y2023D07M05.gdb"
    E.WORLDCLIM_DIR = base / "raw/worldclim/extracted"
    E.GRACE_NC = base / "raw/grace/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"
    E.GHSL_SMOD = base / "raw/ghsl/extracted/GHS_SMOD_E2020_GLOBE_R2023A_4326_30ss_V2_0.tif"
    return E


class BoxedGeopandas:
    """Stands in for geopandas inside the production join: same calls, polygons read from a bounding box."""

    def __init__(self, gpd, bbox, country_only):
        self._gpd, self.bbox, self.country_only = gpd, bbox, country_only

    def __getattr__(self, name):
        return getattr(self._gpd, name)

    def read_file(self, path, layer=None, columns=None, **kw):
        if layer != "baseline_annual":
            return self._gpd.read_file(path, layer=layer, columns=columns, **kw)
        cols = [c for c in (columns or []) if c != "geometry"]
        if "name_0" not in cols:
            cols = cols + ["name_0"]
        g = self._gpd.read_file(path, layer=layer, columns=cols, bbox=self.bbox, engine="pyogrio")
        if self.country_only:
            g = g[g["name_0"].notna() & g["gid_1"].notna()].copy()
        return g.reset_index(drop=True)


def production_aqueduct(E, rows: pd.DataFrame, country_only: bool) -> pd.DataFrame:
    import geopandas as gpd
    out = []
    for _, r in rows.iterrows():
        lat, lon = float(r.latitude), float(r.longitude)
        E.gpd = BoxedGeopandas(gpd, (lon - 0.6, lat - 0.6, lon + 0.6, lat + 0.6), country_only)
        f = pd.DataFrame({"record_id": [r.entity_id], "latitude": [lat], "longitude": [lon]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res, _ = E.aqueduct_annual_join(f)
        res.insert(0, "entity_id", r.entity_id)
        out.append(res)
    E.gpd = gpd
    a = pd.concat(out, ignore_index=True)
    monthly = E.aqueduct_monthly_features(a["aqueduct_pfaf_id"])
    return pd.concat([a.reset_index(drop=True), monthly.reset_index(drop=True)], axis=1)


def nature_water_monthly(pfaf: pd.Series) -> pd.DataFrame:
    """Exactly the cat-based monthly rule of build_nature_water_analysis.apply_land_and_monthly_corrections."""
    nwa_monthly = ROOT / ("data/raw/facility_sources/enrichment/raw/aqueduct/extracted/"
                          "Aqueduct40_waterrisk_download_Y2023M07D05/CVS/Aqueduct40_baseline_monthly_y2023m07d05.csv")
    cols = ["pfaf_id"] + [f"bws_{m:02d}_cat" for m in range(1, 13)]
    monthly = pd.read_csv(nwa_monthly, usecols=cols, low_memory=False)
    monthly["_pfaf"] = number(monthly.pfaf_id).round().astype("Int64")
    monthly = monthly.drop_duplicates("_pfaf").set_index("_pfaf")
    keys = number(pfaf).round().astype("Int64")
    cats = np.column_stack([number(keys.map(monthly[f"bws_{m:02d}_cat"])) for m in range(1, 13)])
    valid = np.isfinite(cats) & (cats != -9999)
    high = (cats == 3) | (cats == 4)
    out = pd.DataFrame({"aqueduct_months_high_or_extremely_high_water_stress":
                        np.where(valid.any(axis=1), (high & valid).sum(axis=1), np.nan)})
    for m in range(1, 13):
        out[f"month_{m:02d}_high_or_extremely_high_water_stress_flag"] = np.where(valid[:, m - 1], high[:, m - 1].astype(float), np.nan)
    return out


def same(a, b) -> bool:
    a = float(a) if isinstance(a, (bool, np.bool_)) else a
    b = float(b) if isinstance(b, (bool, np.bool_)) else b
    if isinstance(a, str) and a in ("True", "False"):
        a = float(a == "True")
    if isinstance(b, str) and b in ("True", "False"):
        b = float(b == "True")
    x, y = pd.to_numeric(pd.Series([a]), errors="coerce").iloc[0], pd.to_numeric(pd.Series([b]), errors="coerce").iloc[0]
    if pd.notna(x) or pd.notna(y):
        return (pd.isna(x) and pd.isna(y)) or (pd.notna(x) and pd.notna(y) and abs(x - y) <= 1e-6 * max(1.0, abs(x)))
    return (pd.isna(a) and pd.isna(b)) or str(a) == str(b)


# --------------------------------------------------------------------------------------------- step: aqueduct
def step_aqueduct() -> None:
    E = enrichment_module()
    d = pd.read_csv(ENTITIES, low_memory=False)
    aq_cols = [c for c in d.columns if c.startswith("aqueduct_")]
    for eid, mv in MOVES.items():
        d.loc[d.entity_id.eq(eid), ["latitude", "longitude"]] = [mv["latitude"], mv["longitude"]]
    bad = d.aqueduct_country_name.isna() | (number(d.aqueduct_match_distance_km) > CAP_KM)
    target = d[bad | d.entity_id.isin(MOVES)].copy()

    # validation: random normal joins, every stored nearest join within 25 km, and stored residual joins, all
    # recomputed without the country filter. (The two joins thousands of km away cannot be reproduced from a
    # local box; they are the errors being corrected.)
    rng = np.random.default_rng(SEED)
    normal = d[~bad & ~d.entity_id.isin(MOVES)]
    ctrl = pd.concat([normal.iloc[rng.choice(len(normal), 30, replace=False)],
                      d[d.aqueduct_match_method.eq("nearest_catchment") & ~d.entity_id.isin(MOVES)
                        & number(d.aqueduct_match_distance_km).le(CAP_KM)],
                      d[bad & ~d.entity_id.isin(MOVES)].head(12)]).drop_duplicates("entity_id")
    rec = production_aqueduct(E, ctrl, country_only=False)
    nw = nature_water_monthly(rec.aqueduct_pfaf_id)
    rec = rec.drop(columns=["aqueduct_months_high_or_extremely_high_water_stress"]).join(nw)
    checks = []
    for _, r in rec.iterrows():
        s = d[d.entity_id.eq(r.entity_id)].iloc[0]
        cols = [c for c in rec.columns if c in d.columns and c != "entity_id"]
        miss = [c for c in cols if not same(r[c], s[c])]
        checks.append({"entity_id": r.entity_id, "stored_match": s.aqueduct_match_method, "columns_compared": len(cols),
                       "columns_differing": len(miss), "differing": ";".join(miss)})
    checks = pd.DataFrame(checks)
    checks.to_csv(WORK / "aqueduct_control_validation.csv", index=False)
    print("control facilities", len(checks), "| columns compared", int(checks.columns_compared.max()),
          "| facilities with any difference", int((checks.columns_differing > 0).sum()))
    if (checks.columns_differing > 0).any():
        print(checks[checks.columns_differing > 0].to_string())
        raise SystemExit("Validation failed: the bounded production join does not reproduce stored values")

    # recomputation with the corrected rule
    new = production_aqueduct(E, target, country_only=True)
    nw = nature_water_monthly(new.aqueduct_pfaf_id)
    new = new.drop(columns=["aqueduct_months_high_or_extremely_high_water_stress"]).join(nw)
    keep = number(new.aqueduct_match_distance_km).le(CAP_KM) & new.aqueduct_country_name.notna()
    new["correction_outcome"] = np.where(keep, np.where(new.aqueduct_match_method.eq("point_in_catchment"),
                                                         "rejoined_containing_country_unit", "rejoined_nearest_country_unit_within_25km"),
                                         "retained_original_no_country_unit_within_25km")
    new.to_csv(WORK / "aqueduct_recomputed.csv", index=False)
    show = new[["entity_id", "aqueduct_string_id", "aqueduct_country_name", "aqueduct_match_method", "aqueduct_match_distance_km",
                "aqueduct_baseline_water_stress_label", "correction_outcome"]]
    print(show.to_string())


# --------------------------------------------------------------------------------------------- step: grace
def step_grace() -> None:
    E = enrichment_module()
    G = load("grace_fit", ROOT / "analysis/run_grace_product_robustness.py")
    LA = load("land_aware", ROOT / "analysis/run_land_aware_grace.py")
    S = load("storage_shift", ROOT / "analysis/run_storage_level_shift.py")
    f = pd.read_csv(FREEZE, low_memory=False)
    land = pd.read_csv(LAND, low_memory=False)
    shift = pd.read_csv(SHIFT, low_memory=False)
    rng = np.random.default_rng(SEED)
    controls = ["GDC-DB7CC4D411AD", "GDC-EB7A4E4E01CF"] + list(f.entity_id.iloc[rng.choice(len(f), 6, replace=False)])
    rows = f[f.entity_id.isin(controls)].copy()
    for eid, mv in MOVES.items():
        r = f[f.entity_id.eq(eid)].copy()
        r["latitude"], r["longitude"] = mv["latitude"], mv["longitude"]
        rows = pd.concat([rows, r], ignore_index=True)
    rows = rows.reset_index(drop=True)
    rows["latitude"] = number(rows.latitude); rows["longitude"] = number(rows.longitude)
    is_ctrl = rows.entity_id.isin(controls).to_numpy()

    # location features from the enrichment code
    wc = E.worldclim_features(rows)
    gr = E.grace_features(rows).rename(columns={
        "grace_tws_trend_cm_per_year_2002_2026": "legacy_iid_ols_grace_tws_trend_cm_per_year_2002_2026",
        "grace_tws_trend_standard_error": "legacy_iid_ols_grace_tws_trend_standard_error",
        "grace_tws_trend_p_value": "legacy_iid_ols_grace_tws_trend_p_value",
        "grace_tws_trend_r_squared": "legacy_iid_ols_grace_tws_trend_r_squared",
        "grace_tws_trend_class": "legacy_iid_ols_grace_tws_trend_class",
        "grace_tws_declining_flag": "legacy_iid_ols_grace_tws_declining_flag",
        "grace_tws_significant_decline_flag": "legacy_iid_ols_grace_tws_significant_decline_flag"})
    gh = E.ghsl_features(rows)
    # the twelve product fits exactly as run_grace_product_robustness.main
    samples = {"csr_full": G.sample_regular_grid(G.CSR, rows), "csr_common": G.sample_regular_grid(G.CSR, rows, G.COMMON_END),
               "gsfc_common": G.sample_regular_grid(G.GSFC, rows, G.COMMON_END), "jpl_common": G.sample_regular_grid(G.JPL, rows, G.COMMON_END)}
    fits = {}
    for key, sm in samples.items():
        for spec, (seas, lag) in {"original_ols": (False, None), "seasonal_hac12": (True, 12), "seasonal_hac24": (True, 24)}.items():
            fits[f"{key}_{spec}"] = G.fit_product(sm, seasonal=seas, hac_lag=lag)
    fc = {}
    for name, fit in fits.items():
        fc[f"{name}_slope_cm_per_year"] = fit["slope"]; fc[f"{name}_standard_error_cm_per_year"] = fit["stderr"]
        fc[f"{name}_p_value"] = fit["p_value"]; fc[f"{name}_decline_flag"] = fit["decline"]
        fc[f"{name}_significant_decline_flag"] = fit["significant_decline"]
    s3 = fits["csr_common_seasonal_hac12"]["significant_decline"] + fits["gsfc_common_seasonal_hac12"]["significant_decline"] + \
        fits["jpl_common_seasonal_hac12"]["significant_decline"]
    fc["common_hac12_all_three_significant_decline_flag"] = (s3 == 3).astype(int)
    fc["common_hac12_at_least_two_significant_decline_flag"] = (s3 >= 2).astype(int)
    fc["common_hac12_any_product_significant_decline_flag"] = (s3 >= 1).astype(int)
    fc = pd.DataFrame(fc)
    s = number(fc.csr_full_seasonal_hac12_slope_cm_per_year); p = number(fc.csr_full_seasonal_hac12_p_value)
    fc["grace_tws_trend_cm_per_year_2002_2026"] = s
    fc["grace_tws_trend_standard_error"] = fc.csr_full_seasonal_hac12_standard_error_cm_per_year
    fc["grace_tws_trend_p_value"] = p
    fc["grace_tws_trend_class"] = np.select([(s < 0) & (p < 0.05), s < 0, (s > 0) & (p < 0.05), s > 0],
                                            ["significant decline", "decline, not significant", "significant increase", "increase, not significant"], "no_estimate")
    freeze_part = pd.concat([wc, gr, gh, fc], axis=1)
    freeze_part.insert(0, "entity_id", rows.entity_id.to_numpy())

    # land-aware assignment and level shift: the production main() functions run on these rows only
    tmp = Path(tempfile.mkdtemp(dir=WORK))
    rows_for_land = rows.copy()
    for c in fc.columns:
        rows_for_land[c] = fc[c].to_numpy()
    rows_for_land.to_csv(tmp / "facilities.csv", index=False)
    LA.FACILITIES = tmp / "facilities.csv"; LA.OUT = tmp
    LA.main()
    S.LAND = tmp / "grace_land_aware_facility_classification.csv"; S.OUT = tmp
    pd.read_parquet(S.URBAN).head(3).to_parquet(tmp / "urban.parquet"); S.URBAN = tmp / "urban.parquet"
    S.main()
    land_new = pd.read_csv(tmp / "grace_land_aware_facility_classification.csv", low_memory=False)
    shift_new = pd.read_csv(tmp / "facility_storage_level_shift.csv", low_memory=False)

    # validation: every recomputed field must equal the stored value for the control facilities
    report = []
    for label, new_tab, old_tab in (("freeze", freeze_part, f), ("land_aware", land_new, land), ("level_shift", shift_new, shift)):
        cols = [c for c in new_tab.columns if c in old_tab.columns and c not in ("entity_id", "record_id")]
        for eid in controls:
            a = new_tab[new_tab.entity_id.eq(eid)].iloc[0]; b = old_tab[old_tab.entity_id.eq(eid)].iloc[0]
            miss = [c for c in cols if not same(a[c], b[c])]
            report.append({"table": label, "entity_id": eid, "columns_compared": len(cols), "columns_differing": len(miss), "differing": ";".join(miss)})
    report = pd.DataFrame(report)
    report.to_csv(WORK / "grace_control_validation.csv", index=False)
    print(report.groupby("table")[["columns_compared", "columns_differing"]].agg(["max", "sum"]).to_string())
    if (report.columns_differing > 0).any():
        print(report[report.columns_differing > 0].to_string())
        raise SystemExit("Validation failed: recomputation does not reproduce stored control values")
    moved = list(MOVES)
    freeze_part[freeze_part.entity_id.isin(moved)].to_csv(WORK / "moved_freeze_fields.csv", index=False)
    land_new[land_new.entity_id.isin(moved)].to_csv(WORK / "moved_land_aware.csv", index=False)
    shift_new[shift_new.entity_id.isin(moved)].to_csv(WORK / "moved_level_shift.csv", index=False)
    shutil.rmtree(tmp, ignore_errors=True)
    for eid in moved:
        o = shift[shift.entity_id.eq(eid)].iloc[0]; n_ = shift_new[shift_new.entity_id.eq(eid)].iloc[0]
        print(eid, "lower_storage_flag", o.lower_storage_flag, "->", n_.lower_storage_flag,
              "| cells", [o[f"{q}_cell_id"] for q in ("csr", "gsfc", "jpl")], "->", [n_[f"{q}_cell_id"] for q in ("csr", "gsfc", "jpl")])


# --------------------------------------------------------------------------------------------- step: apply
def write_csv(frame: pd.DataFrame, path: Path) -> None:
    import os
    tmp = path.with_name(path.name + ".tmp_write")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


def backup(path: Path) -> None:
    dest = BACKUP / path.relative_to(ROOT)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def patch_row(frame: pd.DataFrame, key: str, ident: str, values: dict, log: list, table: str) -> None:
    idx = frame.index[frame[key].astype(str).eq(ident)]
    if len(idx) != 1:
        raise RuntimeError(f"{table}: expected one row for {ident}, found {len(idx)}")
    i = idx[0]
    for col, new in values.items():
        if col not in frame.columns:
            continue
        old = frame.at[i, col]
        if same(old, new):
            continue
        if frame[col].dtype != object and isinstance(new, str):
            frame[col] = frame[col].astype(object)
        try:
            frame.at[i, col] = new
        except (TypeError, ValueError):
            frame[col] = frame[col].astype(object); frame.at[i, col] = new
        log.append({"table": table, "id": ident, "column": col, "old": old, "new": new})


def compound(high, sig):
    h, s_ = number(pd.Series([high])).iloc[0], number(pd.Series([sig])).iloc[0]
    return float((h == 1) and (s_ == 1)) if pd.notna(h) and pd.notna(s_) else np.nan


def ne10m_country_check(lat: float, lon: float, country: str) -> dict:
    import geopandas as gpd
    from shapely.geometry import Point
    path = ROOT / "data/raw/facility_sources/metadata/ne_10m_admin_0_countries.geojson"
    w = gpd.read_file(path, bbox=(lon - 2, lat - 2, lon + 2, lat + 2))
    name_col = "ADMIN" if "ADMIN" in w.columns else "NAME"
    pt = Point(lon, lat)
    inside = w[w.contains(pt)]
    ea = w.to_crs(6933); pe = gpd.GeoSeries([pt], crs=4326).to_crs(6933).iloc[0]
    k = ea.distance(pe).idxmin()
    return {"inside": inside[name_col].tolist(), "nearest": w.at[k, name_col], "nearest_km": float(ea.distance(pe).min()) / 1000}


def step_apply() -> None:
    E = enrichment_module()
    NWA = load("nwa", ROOT / "analysis/build_nature_water_analysis.py")
    aq = pd.read_csv(WORK / "aqueduct_recomputed.csv", low_memory=False)
    aq = aq[aq.correction_outcome.str.startswith("rejoined")].reset_index(drop=True)
    # enrichment-format monthly fields (score based) for the inventory files
    enr_monthly = E.aqueduct_monthly_features(aq["aqueduct_pfaf_id"])
    moved_f = pd.read_csv(WORK / "moved_freeze_fields.csv", low_memory=False)
    moved_l = pd.read_csv(WORK / "moved_land_aware.csv", low_memory=False)
    moved_s = pd.read_csv(WORK / "moved_level_shift.csv", low_memory=False)
    annual_cols = [c for c in aq.columns if c.startswith("aqueduct_") and not c.startswith(("aqueduct_monthly_", "aqueduct_months_"))]
    month_cols_nw = [c for c in aq.columns if c.startswith("month_") or c == "aqueduct_months_high_or_extremely_high_water_stress"]
    log: list[dict] = []
    for p in [FREEZE, LAND, SHIFT, ENTITIES] + MASTERS:
        backup(p)

    # ---- 1. frozen inventory (Freeze_updated_v4_entities_11438.csv)
    f = pd.read_csv(FREEZE, low_memory=False)
    for i, r in aq.iterrows():
        vals = {c: r[c] for c in annual_cols}
        vals.update({c: enr_monthly.at[i, c] for c in enr_monthly.columns})
        patch_row(f, "entity_id", r.entity_id, vals, log, "freeze_v4")
    for eid, mv in MOVES.items():
        vals = {"latitude": mv["latitude"], "longitude": mv["longitude"]}
        mf = moved_f[moved_f.entity_id.eq(eid)].iloc[0]
        vals.update({c: mf[c] for c in moved_f.columns if c != "entity_id"})
        vals["grace_tws_significant_decline_flag"] = mf["csr_full_seasonal_hac12_significant_decline_flag"]
        vals["grace_tws_declining_flag"] = mf["csr_full_seasonal_hac12_decline_flag"]
        chk = ne10m_country_check(mv["latitude"], mv["longitude"], "Bahrain")
        vals.update({"country_polygon_agrees": "Bahrain" in chk["inside"], "nearest_polygon_country": chk["nearest"],
                     "nearest_polygon_distance_km": 0.0 if chk["inside"] else chk["nearest_km"],
                     "country_nearest_polygon_agrees": chk["nearest"] == "Bahrain",
                     "country_audit_severity": "coordinate_corrected_2026-11-06",
                     "audit_action": "coordinate_corrected_2026-11-06: " + mv["evidence"]})
        patch_row(f, "entity_id", eid, vals, log, "freeze_v4")
    changed = sorted(set(aq.entity_id) | set(MOVES))
    for eid in changed:
        r = f[f.entity_id.eq(eid)].iloc[0]
        h = r.aqueduct_high_or_extremely_high_water_stress_flag
        patch_row(f, "entity_id", eid, {
            "ensemble_compound_flag": compound(h, r.common_hac12_at_least_two_significant_decline_flag),
            "compound_high_water_stress_and_significant_tws_decline_flag": compound(h, r.grace_tws_significant_decline_flag),
            "legacy_iid_ols_compound_high_water_stress_and_significant_tws_decline_flag": compound(h, r.legacy_iid_ols_grace_tws_significant_decline_flag),
        }, log, "freeze_v4")
    write_csv(f, FREEZE)

    # ---- 2. land-aware classification and level-shift facility table
    land = pd.read_csv(LAND, low_memory=False)
    for eid, mv in MOVES.items():
        ml = moved_l[moved_l.entity_id.eq(eid)].iloc[0]
        patch_row(land, "entity_id", eid, {c: ml[c] for c in moved_l.columns if c != "entity_id"}, log, "land_aware")
    for eid in changed:
        h = f.loc[f.entity_id.eq(eid), "aqueduct_high_or_extremely_high_water_stress_flag"].iloc[0]
        r = land[land.entity_id.eq(eid)].iloc[0]
        patch_row(land, "entity_id", eid, {"aqueduct_high_or_extremely_high_water_stress_flag": h,
                                           "land_aware_compound_flag": compound(h, r.land_aware_storage_decline_flag)}, log, "land_aware")
    write_csv(land, LAND)
    shift = pd.read_csv(SHIFT, low_memory=False)
    for eid in MOVES:
        ms = moved_s[moved_s.entity_id.eq(eid)].iloc[0]
        patch_row(shift, "entity_id", eid, {c: ms[c] for c in moved_s.columns if c != "entity_id"}, log, "level_shift")
    write_csv(shift, SHIFT)

    # ---- 3. analysis entity table, rebuilt for the changed rows with the production function
    ent = pd.read_csv(ENTITIES, low_memory=False)
    rng = np.random.default_rng(SEED)
    controls = list(ent.entity_id[~ent.entity_id.isin(changed)].iloc[rng.choice(len(ent) - len(changed), 25, replace=False)])
    sub = f[f.entity_id.isin(changed + controls)].copy()
    tmp = Path(tempfile.mkdtemp(dir=WORK))
    land[land.entity_id.isin(sub.entity_id)].to_csv(tmp / "land.csv", index=False)
    NWA.LAND_AWARE_GRACE = tmp / "land.csv"
    sub = sub.astype({c: object for c in sub.columns if sub[c].dtype == bool})
    raw = pd.read_csv(FREEZE, keep_default_na=False, low_memory=False)
    sub = raw[raw.entity_id.isin(changed + controls)].copy()
    sub["latitude"] = number(sub.latitude); sub["longitude"] = number(sub.longitude)
    rebuilt = NWA.apply_land_and_monthly_corrections(sub.reset_index(drop=True))
    cols = [c for c in ent.columns if c in rebuilt.columns]
    bad = []
    for eid in controls:
        a = rebuilt[rebuilt.entity_id.eq(eid)].iloc[0]; b = ent[ent.entity_id.eq(eid)].iloc[0]
        miss = [c for c in cols if not (same(a[c], b[c]) or (str(a[c]) in ("", "nan") and pd.isna(b[c])))]
        if miss:
            bad.append((eid, miss))
    print("entity-table rebuild: controls", len(controls), "| columns", len(cols), "| controls with differences", len(bad))
    if bad:
        print(bad[:5]); raise SystemExit("Entity-table rebuild does not reproduce stored control rows")
    for eid in changed:
        a = rebuilt[rebuilt.entity_id.eq(eid)].iloc[0]
        vals = {c: (np.nan if str(a[c]) == "" else a[c]) for c in cols if c != "campus_id"}
        patch_row(ent, "entity_id", eid, vals, log, "analysis_entities")
    # 1-km campus rule: the moved point must stay a single-facility campus or the rule is re-run
    from sklearn.neighbors import BallTree
    for eid in MOVES:
        r = ent[ent.entity_id.eq(eid)].iloc[0]
        others = ent[~ent.entity_id.eq(eid)]
        tree = BallTree(np.radians(others[["latitude", "longitude"]].to_numpy(float)), metric="haversine")
        dist_km = float(tree.query(np.radians([[r.latitude, r.longitude]]), k=1)[0][0][0]) * 6371.0088
        members = int(ent.campus_id.eq(r.campus_id).sum())
        print(eid, "nearest other facility", round(dist_km, 2), "km | campus members", members)
        if dist_km <= 1.0 or members != 1:
            raise SystemExit("Moved point changes campus membership; rerun the campus rule")
    write_csv(ent, ENTITIES)

    # ---- 4. upstream inventory masters: coordinates (and enrichment fields in the enriched file)
    for path in MASTERS:
        m = pd.read_csv(path, low_memory=False)
        key = "record_id" if "record_id" in m.columns else next(c for c in m.columns if m[c].astype(str).eq(list(MOVES)[0]).any())
        name = path.stem
        for eid, mv in MOVES.items():
            patch_row(m, key, eid, {"latitude": mv["latitude"], "longitude": mv["longitude"]}, log, name)
        if "aqueduct_string_id" in m.columns:
            for i, r in aq.iterrows():
                if m[key].astype(str).eq(r.entity_id).any():
                    vals = {c: r[c] for c in annual_cols}
                    vals.update({c: enr_monthly.at[i, c] for c in enr_monthly.columns})
                    patch_row(m, key, r.entity_id, vals, log, name)
            for eid in MOVES:
                if m[key].astype(str).eq(eid).any():
                    mf = moved_f[moved_f.entity_id.eq(eid)].iloc[0]
                    back = {c.replace("legacy_iid_ols_", ""): mf[c] for c in mf.index if c.startswith("legacy_iid_ols_")}
                    back.update({c: mf[c] for c in mf.index if c.startswith(("worldclim_", "climate_", "ghsl_", "grace_grid", "grace_match"))})
                    patch_row(m, key, eid, back, log, name)
            for eid in changed:
                if m[key].astype(str).eq(eid).any() and "compound_high_water_stress_and_significant_tws_decline_flag" in m.columns:
                    r = m[m[key].astype(str).eq(eid)].iloc[0]
                    patch_row(m, key, eid, {"compound_high_water_stress_and_significant_tws_decline_flag":
                                            compound(r.aqueduct_high_or_extremely_high_water_stress_flag, r.grace_tws_significant_decline_flag)}, log, name)
        write_csv(m, path)
    lg = pd.DataFrame(log)
    lg.to_csv(WORK / "inventory_correction_change_log.csv", index=False)
    print("cells changed by table:", lg.groupby("table").size().to_dict())
    print("facilities changed:", lg.id.nunique())


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    {"aqueduct": step_aqueduct, "grace": step_grace, "apply": step_apply}.get(step, lambda: print(__doc__))()
