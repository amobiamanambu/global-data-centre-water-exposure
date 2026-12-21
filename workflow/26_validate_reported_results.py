#!/usr/bin/env python3
"""Check numerical consistency across the seven storage-first main figures.

The checks are intentionally independent of the plotting code. They confirm
that every figure uses the same facility set, storage definitions, water-stress
partition and population totals before the publication files are rendered.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
FIG = ROOT / "analysis_outputs/figures"

# Values after the 2026-11-06 inventory correction (analysis/apply_inventory_corrections_2026_11_06.py).
# Figure 3c uses the 11,330 facilities with both monthly stress and storage results;
# its annual reference is therefore a subset of the 11,334-facility primary analysis.
EXPECTED = {
    "mapped": 11_438,
    "lower_assessed": 11_336,
    "lower": 5_170,
    "compound_assessed": 11_334,
    "compound": 2_329,
    "mismatch": 2_368,
    "campuses": 6_914,
    "lower_campuses": 3_115,
    "compound_campuses": 1_371,
    "mismatch_campuses": 1_422,
    "monthly_joint_assessed": 11_330,
    "monthly_subset_annual_stressed": 4_271,
    "monthly_subset_annual_compound": 2_328,
}


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def close(actual, expected, tolerance=1e-6):
    if not np.isclose(actual, expected, rtol=0, atol=tolerance):
        raise AssertionError(f"Expected {expected}, found {actual}")


def main():
    f1 = pd.read_csv(FIG / "figure_01/figure_01.csv", low_memory=False)
    facilities = f1[f1.record_type.eq("facility")].copy()
    regions = f1[f1.record_type.eq("region")].copy()

    assert len(facilities) == EXPECTED["mapped"]
    assert facilities.entity_id.is_unique
    lower = numeric(facilities.lower_storage)
    compound = numeric(facilities.storage_stress_compound)
    mismatch = numeric(facilities.storage_stress_mismatch)
    assert lower.notna().sum() == EXPECTED["lower_assessed"]
    assert int(lower.sum()) == EXPECTED["lower"]
    assert compound.notna().sum() == EXPECTED["compound_assessed"]
    assert int(compound.sum()) == EXPECTED["compound"]
    assert int(mismatch.sum()) == EXPECTED["mismatch"]

    for column, total in (
        ("facilities", EXPECTED["mapped"]),
        ("lower_storage_n", EXPECTED["lower"]),
        ("storage_stress_compound_n", EXPECTED["compound"]),
        ("storage_stress_mismatch_n", EXPECTED["mismatch"]),
    ):
        assert int(numeric(regions[column]).sum()) == total

    f2 = pd.read_csv(
        FIG / "figure_02/data/figure_02_facility_points.csv", low_memory=False
    )
    assert set(f2.entity_id) == set(facilities.entity_id)
    assert int(numeric(f2.lower_storage).sum()) == EXPECTED["lower"]
    assert int(numeric(f2.storage_stress_compound).sum()) == EXPECTED["compound"]
    assert int(numeric(f2.storage_stress_mismatch).sum()) == EXPECTED["mismatch"]
    campus = pd.read_csv(
        FIG / "figure_02/data/figure_02_campus_points_1km.csv", low_memory=False
    )
    assert len(campus) == EXPECTED["campuses"]
    assert int(campus.lower_flag.sum()) == EXPECTED["lower_campuses"]
    assert int(campus.compound_flag.sum()) == EXPECTED["compound_campuses"]
    assert int(campus.mismatch_flag.sum()) == EXPECTED["mismatch_campuses"]

    S08 = FIG / "supplementary/figure_S05_lower_storage_robustness"
    f3 = pd.read_csv(S08 / "figure_S05_lower_storage_robustness.csv", low_memory=False)   # former storage-first Figure 3
    primary = f3[
        f3.record_type.eq("counting_unit") & f3.unit.eq("Facilities")
    ].set_index("outcome")
    close(primary.loc["lower_storage", "percent"], 100 * EXPECTED["lower"] / EXPECTED["lower_assessed"])
    close(primary.loc["storage_stress_compound", "percent"], 100 * EXPECTED["compound"] / EXPECTED["compound_assessed"])
    close(primary.loc["storage_stress_mismatch", "percent"], 100 * EXPECTED["mismatch"] / EXPECTED["compound_assessed"])

    # ---------------------------------------------------------------- Figure 3 (original design)
    n3 = pd.read_csv(FIG / "figure_03/figure_03.csv", low_memory=False)
    ag = n3[n3.record_type.eq("stress_agreement")]
    tot = ag.groupby("stress_category").row_total.first()
    assert (ag.groupby("stress_category").n.sum() == tot).all()
    maj = ag.groupby("stress_category").majority_n.first()
    assert int(maj.reindex(["High (40-80%)", "Extremely High (>80%)"]).sum()) == EXPECTED["compound"]
    assert int(tot.sum()) == EXPECTED["compound_assessed"]
    # campus panels and the stress-storage scatter moved to Supplementary Fig. 5 (then numbered 8) on 7 November 2026
    s8c = pd.read_csv(S08 / "figure_S05_lower_storage_robustness_campus.csv", low_memory=False)
    cl = s8c[s8c.record_type.eq("clustering")].set_index("cluster_definition")
    close(cl.loc["Facility", "lower_storage_percent"], 100 * EXPECTED["lower"] / EXPECTED["lower_assessed"])
    close(cl.loc["Facility", "compound_percent"], 100 * EXPECTED["compound"] / EXPECTED["compound_assessed"])
    assert int(cl.loc["1 km", "lower_storage_n"]) == EXPECTED["lower_campuses"]
    assert int(cl.loc["1 km", "compound_n"]) == EXPECTED["compound_campuses"]
    cs = s8c[s8c.record_type.eq("clustering_structure")].set_index("cluster_definition")
    assert int(cs.loc["1 km", "spatial_units"]) == EXPECTED["campuses"]
    em = pd.read_csv(FIG / "figure_03/figure_03_e_months.csv")
    ann = em[em.record_type.eq("annual")].iloc[0]
    assert int(ann.n_assessed) == EXPECTED["monthly_joint_assessed"]
    assert int(ann.stressed_n) == EXPECTED["monthly_subset_annual_stressed"]
    assert int(ann.compound_n) == EXPECTED["monthly_subset_annual_compound"]
    mo = em[em.record_type.eq("monthly")].sort_values("min_months")
    assert (np.diff(mo.stressed_percent) <= 0).all() and (np.diff(mo.compound_percent) <= 0).all()
    fp = pd.read_csv(S08 / "figure_S05_lower_storage_robustness_stress_change.csv")
    assert len(fp) == EXPECTED["mapped"] and int(numeric(fp.compound).sum()) == EXPECTED["compound"]
    assert set(n3.record_type) == {"stress_agreement"}
    # Figure 3 (d, e): storage through time and trend-versus-level agreement
    dec = pd.read_csv(FIG / "figure_03/figure_03_f_decline.csv")
    agr = dec[dec.record_type.eq("agreement")].set_index("geography")
    close(agr.loc["Global", "lower_recent_storage_percent"], 100 * EXPECTED["lower"] / EXPECTED["lower_assessed"])
    assert int(agr.loc["Global", "facilities"]) == EXPECTED["lower_assessed"]
    psum = pd.read_csv(ROOT / "analysis_outputs/tables/storage_first/storage_first_primary_summary.csv").set_index("group")
    close(agr.loc["Global", "trend_decline_percent"], psum.loc["trend_storage_decline", "percent"], tolerance=1e-6)
    cty = agr[agr.geography_type.eq("country")]
    assert (cty.facilities >= 50).all() and (cty.footprints >= 15).all()
    tsr = dec[dec.record_type.eq("timeseries")]
    assert set(tsr.geography) == set(agr.index) and tsr.groupby("geography").year.nunique().eq(25).all()

    # ---------------------------------------------------------------- Figure 4 (original design)
    f4 = pd.read_csv(FIG / "figure_04/figure_04.csv", low_memory=False)
    r4 = f4[f4.record_type.eq("region")].set_index("region")
    glob = r4.loc["Global"]
    assert int(glob.n) == EXPECTED["compound_assessed"] and int(glob.compound) == EXPECTED["compound"]
    assert int(glob.compound) + int(glob.lower_only) <= EXPECTED["lower"]
    regs = r4.drop(index="Global")
    for k in ("n", "compound", "stress_only", "lower_only", "neither"):
        assert int(numeric(regs[k]).sum()) == int(glob[k]), k
    assert int(glob.compound + glob.stress_only + glob.lower_only + glob.neither) == int(glob.n)
    hub = f4[f4.record_type.eq("hub")]
    assert int(numeric(hub.lower_campuses).sum()) <= EXPECTED["lower_campuses"]
    assert (numeric(hub.other_lower_campuses) >= 0).all()
    ef4 = pd.read_csv(FIG / "figure_04/figure_04_ef.csv")
    allr = ef4[ef4.record_type.eq("months") & ef4.group.eq("All regions")].iloc[0]
    assert int(allr.n) == EXPECTED["compound"]
    assert int(sum(allr[c] for c in ("months_1-3", "months_4-6", "months_7-9", "months_10-11", "months_12"))) == EXPECTED["compound"]
    ctx4 = ef4[ef4.record_type.eq("context")]
    assert not ctx4.class_label.astype(str).str.contains("No Data").any()
    assert ((ctx4.compound + ctx4.stress_only + ctx4.lower_only + ctx4.neither) == ctx4.n).all()

    # ---------------------------------------------------------------- Figure 6 (population focus: lower storage + high stress)
    f6 = pd.read_csv(FIG / "figure_06/figure_06_data.csv", low_memory=False)
    dist = f6[f6.record_type.eq("distance")]
    p25 = dist[numeric(dist.radius_km).eq(25)].set_index("group")
    expected_population = {
        "lower_storage": 975.721432008596,
        "storage_stress_compound": 568.994190531609,
        "storage_stress_mismatch": 328.918366854444,
        "persistent_compound": 576.018174242011,
    }
    for group in ("storage_stress_compound", "persistent_compound"):
        close(p25.loc[group, "population_2025"] / 1e6, expected_population[group], tolerance=1e-5)
    prod = f6[f6.record_type.eq("product")].set_index("definition")
    close(prod.loc["At least two of three", "population_25km"] / 1e6, expected_population["storage_stress_compound"], tolerance=1e-5)
    assert int(prod.loc["At least two of three", "facilities"]) == EXPECTED["compound"]
    reg6 = f6[f6.record_type.eq("region")]
    assert int(numeric(reg6.compound_campuses).sum()) <= EXPECTED["compound_campuses"]
    cat6 = f6[f6.record_type.eq("catchment")]
    close(numeric(cat6.population_2025).sum() / 1e6, expected_population["storage_stress_compound"], tolerance=1e-5)

    f7 = pd.read_csv(FIG / "figure_07/figure_07.csv", low_memory=False)
    summary = f7[f7.record_type.eq("summary")].iloc[0]
    assert int(summary.entity_count_total) == EXPECTED["mapped"]
    assert int(summary.lower_storage_entity_count) == EXPECTED["lower"]
    assert int(summary.compound_entity_count) == EXPECTED["compound"]
    assert int(summary.mismatch_entity_count) == EXPECTED["mismatch"]
    assert int(summary.campus_count) == EXPECTED["compound_campuses"]
    close(summary.population_2025 / 1e6, expected_population["storage_stress_compound"], tolerance=1e-5)
    assert int(summary.compound_area_count) == 412  # 411 before the 2026-11-06 inventory correction

    # ------------------------------------------------------------------ added checks (6 November 2026)
    sf = pd.read_csv(ROOT / "analysis_outputs/tables/storage_first/storage_first_primary_summary.csv").set_index("group")
    # one campus rule everywhere: a campus counts when any facility qualifies
    for col, grp in (("lower_flag", "lower_storage"), ("compound_flag", "storage_stress_compound"), ("mismatch_flag", "storage_stress_mismatch")):
        assert int(campus[col].sum()) == int(sf.loc[grp, "campus_any_units"]), col
    # Figure 1: no stale category label
    assert "Other assessed facilities" not in set(facilities.story_label.dropna())
    # Figure 3a: only facilities with a determinate storage result
    agree = f3[f3.record_type.eq("stress_agreement")]
    assert numeric(agree.facilities).notna().all()
    per_class = agree.groupby("stress_category").facilities.sum()
    assert (per_class == agree.groupby("stress_category").row_total.first()).all()
    assert int(per_class.sum()) <= EXPECTED["lower_assessed"]
    # Figure 3c: each counting unit has its own interval and it brackets the estimate
    cu = f3[f3.record_type.eq("counting_unit")]
    assert (numeric(cu.ci_low) <= numeric(cu.percent)).all() and (numeric(cu.percent) <= numeric(cu.ci_high)).all()
    fac = cu[cu.unit.eq("Facilities")].set_index("outcome")
    env = f3[f3.record_type.eq("block_envelope")].set_index("outcome")
    assert np.allclose(fac.ci_low, env.loc[fac.index, "ci_low"]) and np.allclose(fac.ci_high, env.loc[fac.index, "ci_high"])
    foot = cu[cu.unit.eq("Storage footprints")].set_index("outcome")
    assert np.allclose(foot.ci_low, sf.loc[foot.index, "grace_cell_block300_envelope_low"])
    cmp_ = cu[cu.unit.eq("1-km campuses")].set_index("outcome")
    assert np.allclose(cmp_.ci_low, sf.loc[cmp_.index, "campus_any_block300_envelope_low"])
    # Figure 4: both host-city specifications; ordered context classes without "No Data"
    hm = f4[f4.record_type.eq("host_matching")]
    assert set(hm.specification) == {"primary", "sensitivity"} and len(hm) == 32
    assert int(ctx4[ctx4.group.eq("drought_risk")].n.sum()) <= EXPECTED["compound_assessed"]
    # Figure 5: facilities without a storage result are excluded
    f5 = pd.read_csv(FIG / "figure_05/figure_05_data.csv", low_memory=False)
    layer = pd.read_csv(ROOT / "analysis_outputs/tables/storage_first/storage_first_facility_layer.csv", low_memory=False)
    for _, r in f5[f5.record_type.eq("country")].iterrows():
        g = layer[layer.country.eq(r.country)]
        n = int((numeric(g.lower_storage).notna() & numeric(g.aqueduct_months_high_or_extremely_high_water_stress).notna()).sum())
        assert int(r.assessed_facilities) == n, r.country
        parts = ["compound_1_4", "compound_5_8", "compound_9_12", "stress_only", "lower_storage_no_stressed_month", "neither"]
        assert int(sum(r[c] for c in parts)) == n, r.country
    # Figure 2 grid: class code is consistent with its two flags
    grid = pd.read_csv(FIG / "figure_02/data/figure_02_context_grid_0p5deg.csv")
    ok = numeric(grid.lower_storage_flag).notna() & numeric(grid.aqueduct_baseline_water_stress_cat).notna()
    code = numeric(grid.high_water_stress_flag) + 2 * numeric(grid.lower_storage_flag)
    assert (numeric(grid.hydrological_context_code)[ok] == code[ok]).all() and (numeric(grid.hydrological_context_code)[~ok] == -1).all()
    assert (numeric(grid.high_water_stress_flag) == numeric(grid.aqueduct_baseline_water_stress_cat).isin([3, 4]).astype(int)).all()
    # Supplementary Figure 4d uses the primary storage-first capacity definition.
    s4 = pd.read_csv(FIG / "supplementary/figure_S02_trend_sensitivity/figure_S02_trend_sensitivity_odds_ratios.csv")
    cap = s4[s4.panel.eq("d")].set_index(["endpoint", "weighting"])
    close(cap.loc[("Storage decline", "Reported-capacity weighted"), "estimate_percent"], 48.378171054295265)
    close(cap.loc[("Compound", "Reported-capacity weighted"), "estimate_percent"], 25.447677421681064)
    assert int(cap.loc[("Compound", "Facilities with reported capacity"), "n_facilities"]) == 1_259
    close(cap.loc[("Compound", "Facilities with reported capacity"), "reported_mw"], 373_053.491)
    # Supplementary Figure 5 uses the same interval as Supplementary Figure 8 (and Figure 3c, facility level)
    s5 = pd.read_csv(FIG / "supplementary/figure_S03_watergap_sensitivity/figure_S03_watergap_sensitivity.csv")
    a5 = s5[s5.panel.eq("a") & s5.method.eq("Aqueduct 4.0") & s5.outcome.eq("High stress and lower recent storage")].iloc[0]
    close(a5.block_ci_low, env.loc["storage_stress_compound", "ci_low"]); close(a5.block_ci_high, env.loc["storage_stress_compound", "ci_high"])
    # Supplementary Figures 6 and 7: population near lower storage + high stress, and the magnitude tests
    pop = pd.read_csv(ROOT / "analysis_outputs/tables/storage_first/storage_first_population_summary.csv")
    pl = pop[pop.group.eq("storage_stress_compound")].set_index("radius_km").population_2025
    s6 = pd.read_csv(FIG / "supplementary/figure_S04_population_sensitivity/figure_S04_population_sensitivity_maps.csv", low_memory=False)
    s6s = s6[s6.record_type.eq("summary")].set_index("radius_km")
    for r in (10.0, 50.0):
        close(s6s.loc[r, "population_2025"], pl.loc[r], tolerance=1.0)
        close(numeric(s6[s6.record_type.eq("population_bin") & numeric(s6.radius_km).eq(r)].population_2025).sum(), pl.loc[r], tolerance=1.0)
    assert int(s6s.iloc[0].compound_campus_count) == EXPECTED["compound_campuses"]
    s7 = pd.read_csv(FIG / "supplementary/figure_S04_population_sensitivity/figure_S04_population_sensitivity_concentration.csv", low_memory=False)
    close(numeric(s7[s7.record_type.eq("catchment")].population_2025).sum(), pl.loc[25.0], tolerance=1.0)
    g7 = s7[s7.record_type.eq("concentration_region") & s7.geography.eq("Global")].sort_values("top_n_campuses")
    close(float(g7.union_population_2025.iloc[-1]), pl.loc[25.0], tolerance=1.0)
    assert int(g7.campus_total.iloc[0]) == EXPECTED["compound_campuses"]
    close(cl.loc["Facility", "compound_ci_low"], env.loc["storage_stress_compound", "ci_low"])
    dg = s6[s6.record_type.eq("distance_group")]
    close(numeric(dg[dg.group.eq("storage_stress_compound") & numeric(dg.radius_km).eq(25)].population_2025).iloc[0] / 1e6,
          expected_population["storage_stress_compound"], tolerance=1e-5)
    # 1.5-variability magnitude tests: each test is a subset of the primary compound group
    mag = {"compound_magnitude_pooled_sd": (2_220, 524.12), "compound_magnitude_early_sd": (2_218, 521.56),
           "compound_magnitude_robust_mad": (2_237, 527.12)}
    acg = s7[s7.record_type.eq("area_concentration_group")]
    assert set(acg.group) == set(mag)
    for g, (n, pm) in mag.items():
        tot = numeric(acg[acg.group.eq(g)].population_2025).sum() / 1e6
        close(tot, pm, tolerance=0.01)
        assert tot <= expected_population["storage_stress_compound"]
        close(numeric(s7[s7.record_type.eq("region_group") & s7.group.eq(g)].population_million).sum(), pm, tolerance=0.01)
        r = pop[pop.group.eq(g)].iloc[0]
        assert int(r.facilities) == n and int(r.facilities) <= EXPECTED["compound"]
    # Display names of urban areas are clean in every storage-first figure CSV (the GHSL
    # source name is kept unchanged in eFUA_name).
    for path in [FIG / "figure_01/figure_01.csv", FIG / "figure_04/figure_04.csv", FIG / "figure_07/figure_07.csv",
                 FIG / "figure_02/data/figure_02_campus_points_1km.csv",
                 FIG / "supplementary/figure_S04_population_sensitivity/figure_S04_population_sensitivity_maps.csv"]:
        names = pd.read_csv(path, low_memory=False, usecols=lambda c: c == "hub_name").get("hub_name", pd.Series(dtype=str))
        assert not names.astype(str).str.contains(r"\[", regex=True).any(), path

    print("All main-figure consistency checks passed.")
    print(
        f"Facilities: {EXPECTED['mapped']:,}; lower storage: {EXPECTED['lower']:,}; "
        f"lower storage + high stress: {EXPECTED['compound']:,}; "
        f"outside the high-stress classifications: {EXPECTED['mismatch']:,}."
    )
    print(
        "Population within 25 km (millions): "
        + ", ".join(f"{key}={value:.1f}" for key, value in expected_population.items())
        + "."
    )


if __name__ == "__main__":
    main()
