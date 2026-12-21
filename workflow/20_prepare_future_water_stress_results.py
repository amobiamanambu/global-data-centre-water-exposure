#!/usr/bin/env python3
"""Data for Supplementary Figure S1 (projected water stress at the mapped facilities).

Each facility takes the Aqueduct 4.0 future annual water-stress category of its baseline sub-basin (pfaf_id).
High stress is category 3 or 4 (>= 3), the same rule as the baseline. The denominator is every facility with a
baseline Aqueduct class. Scenarios: opt = SSP1-2.6, bau = SSP3-7.0, pes = SSP5-8.5; years 2030, 2050, 2080
(30-year windows 2015-2045, 2035-2065, 2065-2095).

Written 2026-11-06 so the panel can be rebuilt after the inventory correction. Before use it is checked against
the earlier figure CSV: run with --check-against <old entity table> <old figure csv> and it must reproduce that
CSV exactly.

Run:  python analysis/prepare_storage_first_future_stress_figure_data.py
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
ENTITIES = ROOT / "analysis_outputs/tables/analysis_entities_with_ensemble_and_campus.csv"
FUTURE = ROOT / ("data/raw/facility_sources/enrichment/raw/aqueduct/extracted/"
                 "Aqueduct40_waterrisk_download_Y2023M07D05/CVS/Aqueduct40_future_annual_y2023m07d05.csv")
OUT = ROOT / "analysis_outputs/figures/supplementary/figure_S01_future_stress/figure_S01_future_stress.csv"
SCEN = [("opt", "SSP1–2.6"), ("bau", "SSP3–7.0"), ("pes", "SSP5–8.5")]
YEARS = [(30, 2030, "2015–2045"), (50, 2050, "2035–2065"), (80, 2080, "2065–2095")]
TRANS = [(0, "remain_below", "Remain below high stress"), (1, "leave_high", "High now, below high in 2050"),
         (2, "remain_high", "High now and in 2050"), (3, "new_high", "Newly high in 2050")]


def build(entities: Path) -> pd.DataFrame:
    d = pd.read_csv(entities, usecols=["entity_id", "continent", "aqueduct_pfaf_id",
                                       "aqueduct_high_or_extremely_high_water_stress_flag"], low_memory=False)
    cols = ["pfaf_id"] + [f"{s}{y}_ws_x_c" for s, _ in SCEN for y, _, _ in YEARS]
    f = pd.read_csv(FUTURE, usecols=cols, low_memory=False)
    f["_k"] = pd.to_numeric(f.pfaf_id, errors="coerce").round()
    f = f.drop_duplicates("_k").set_index("_k")
    high = pd.to_numeric(d.aqueduct_high_or_extremely_high_water_stress_flag, errors="coerce")
    d = d[high.notna()].copy(); high = high[high.notna()]
    key = pd.to_numeric(d.aqueduct_pfaf_id, errors="coerce").round()
    n = len(d)
    rows = []
    for s, ssp in SCEN:
        rows.append(dict(panel="a_trajectory", scenario_code=s, scenario_ssp=ssp, year=2019, period_label="Current",
                         denominator_facilities=n, high_stress_count=int(high.sum()), high_stress_percent=100 * high.mean()))
        for y, yr, per in YEARS:
            fh = pd.to_numeric(key.map(f[f"{s}{y}_ws_x_c"]), errors="coerce") >= 3
            rows.append(dict(panel="a_trajectory", scenario_code=s, scenario_ssp=ssp, year=yr, period_label=str(yr),
                             denominator_facilities=n, high_stress_count=int(fh.sum()), high_stress_percent=100 * fh.mean(),
                             projection_period=per))
    for s, ssp in SCEN:
        fh = pd.to_numeric(key.map(f[f"{s}50_ws_x_c"]), errors="coerce") >= 3
        cls = np.select([(high == 0) & ~fh, (high == 1) & ~fh, (high == 1) & fh], [0, 1, 2], 3)
        for order, cat, label in TRANS:
            k = int((cls == order).sum())
            rows.append(dict(panel="b_transition_2050", scenario_code=s, scenario_ssp=ssp, year=2050,
                             denominator_facilities=n, high_stress_count=int(fh.sum()), high_stress_percent=100 * fh.mean(),
                             projection_period="2035–2065", transition_order=float(order), transition_category=cat,
                             transition_label=label, transition_count=float(k), transition_percent=100 * k / n))
    fh = pd.to_numeric(key.map(f["bau50_ws_x_c"]), errors="coerce") >= 3
    for region, g in d.groupby("continent"):
        h, fr = high[g.index], fh[g.index]
        rows.append(dict(panel="c_region_ssp3_2050", scenario_code="bau", scenario_ssp="SSP3–7.0", year=2050,
                         denominator_facilities=len(g), high_stress_count=int(fr.sum()), high_stress_percent=100 * fr.mean(),
                         projection_period="2035–2065", region=region, baseline_high_count=float(h.sum()),
                         baseline_high_percent=100 * h.mean(), high_stress_change_pp=100 * (fr.mean() - h.mean()),
                         new_high_count=float(((h == 0) & fr).sum()), leave_high_count=float(((h == 1) & ~fr).sum())))
    cols_out = ["panel", "scenario_code", "scenario_ssp", "year", "period_label", "denominator_facilities", "high_stress_count",
                "high_stress_percent", "projection_period", "transition_order", "transition_category", "transition_label",
                "transition_count", "transition_percent", "region", "baseline_high_count", "baseline_high_percent",
                "high_stress_change_pp", "new_high_count", "leave_high_count"]
    return pd.DataFrame(rows).reindex(columns=cols_out)


def main() -> None:
    if "--check-against" in sys.argv:
        i = sys.argv.index("--check-against")
        new = build(Path(sys.argv[i + 1])); old = pd.read_csv(sys.argv[i + 2])
        diff = []
        for c in old.columns:
            a, b = pd.to_numeric(old[c], errors="coerce"), pd.to_numeric(new[c], errors="coerce")
            if a.notna().any():
                bad = ~((a.isna() & b.isna()) | ((a - b).abs() < 1e-5))
            else:
                bad = old[c].fillna("").astype(str) != new[c].fillna("").astype(str)
            if bad.any():
                diff.append((c, int(bad.sum())))
        print("reproduces earlier CSV" if not diff else f"DIFFERENCES {diff}")
        sys.exit(1 if diff else 0)
    out = build(ENTITIES)
    out.to_csv(OUT, index=False, float_format="%.6f")
    print(out[out.panel.eq("a_trajectory")][["scenario_code", "year", "denominator_facilities", "high_stress_count", "high_stress_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
