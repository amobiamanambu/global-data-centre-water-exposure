#!/usr/bin/env python3
"""Create the definitive 10,476-entity data-center water analysis.

This script does not change the frozen candidate inventory. It promotes the
conservative entity layer to the single counting unit used in the reported analysis,
adds entity-level cooling labels, and recomputes every headline and spatial
robustness statistic from that layer.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex-matplotlib-definitive-dc")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.cluster import DBSCAN
from statsmodels.stats.proportion import proportion_confint


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
AUDIT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/validation_enrichment_2026-10-24"
ENTITY_IN = AUDIT / "global_data_center_conservative_entity_sensitivity_2026-10-24.csv"
MEMBERSHIP = AUDIT / "conservative_entity_membership.csv"
COOLING = AUDIT / "cooling_technology_strict_classification.csv"
OLD_FULL = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/full_analysis_2026-10-24/full_analysis_summary.json"
OUT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/definitive_entity_analysis_2026-10-24"

ENTITY_OUT = OUT / "global_data_center_definitive_entities_10476_2026-10-24.csv"
SUMMARY_OUT = OUT / "definitive_entity_analysis_summary.json"
REPORT_OUT = OUT / "updated_analysis_10476.md"
FIGURE_OUT = OUT / "definitive_analysis_diagnostics.png"

SEED = 20261024


def number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def derived_binary(condition: pd.Series, valid: pd.Series) -> pd.Series:
    result = pd.Series(np.nan, index=condition.index, dtype=float)
    result.loc[valid] = condition.loc[valid].astype(float)
    return result


def binary_summary(series: pd.Series) -> dict:
    values = number(series).dropna()
    n = int(len(values))
    count = int(values.eq(1).sum())
    low, high = proportion_confint(count, n, alpha=0.05, method="wilson")
    return {
        "count": count,
        "denominator": n,
        "percent": 100 * count / n,
        "ci95_low_percent": 100 * low,
        "ci95_high_percent": 100 * high,
    }


def odds_ratio(table: np.ndarray) -> dict:
    result = fisher_exact(table)
    a, b, c, d = table.astype(float).ravel()
    log_or = math.log((a * d) / (b * c))
    se = math.sqrt(sum(1 / value for value in (a, b, c, d)))
    return {
        "table": table.astype(int).tolist(),
        "odds_ratio": float(result.statistic),
        "ci95_low": float(math.exp(log_or - 1.96 * se)),
        "ci95_high": float(math.exp(log_or + 1.96 * se)),
        "p_value_fisher": float(result.pvalue),
    }


def aggregate_cooling_to_entities() -> pd.DataFrame:
    membership = pd.read_csv(MEMBERSHIP, keep_default_na=False)
    cooling = pd.read_csv(COOLING, keep_default_na=False, low_memory=False)
    work = cooling.merge(membership[["record_id", "entity_id"]], on="record_id", how="left", validate="one_to_one")

    rows = []
    for entity_id, group in work.groupby("entity_id", sort=False):
        flags = number(group.strict_water_consumptive_cooling_flag).dropna().unique()
        classes = set(group.strict_cooling_class.astype(str))
        if len(flags) > 1:
            entity_class = "mixed_or_conflicting"
            entity_flag = np.nan
        elif len(flags) == 1:
            entity_flag = float(flags[0])
            entity_class = "water_consumptive" if entity_flag == 1 else "non_consumptive"
        elif "mixed_or_phase_dependent" in classes:
            entity_class = "mixed_or_phase_dependent"
            entity_flag = np.nan
        elif "ambiguous_closed_loop" in classes:
            entity_class = "ambiguous_closed_loop"
            entity_flag = np.nan
        else:
            entity_class = "unknown"
            entity_flag = np.nan
        rows.append({
            "entity_id": entity_id,
            "strict_cooling_class_entity": entity_class,
            "strict_water_consumptive_cooling_flag_entity": entity_flag,
            "cooling_evidence_member_records": int(group.strict_water_consumptive_cooling_flag.astype(str).str.strip().ne("").sum()),
        })
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, iterations: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    draws = np.empty(iterations)
    for index in range(iterations):
        draws[index] = rng.choice(values, size=len(values), replace=True).mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def cluster_sensitivity(d: pd.DataFrame, high: pd.Series, sig: pd.Series, compound: pd.Series) -> list[dict]:
    rng = np.random.default_rng(SEED)
    coords = np.radians(d[["latitude", "longitude"]].astype(float).to_numpy())
    definitions: list[tuple[str, float | None, np.ndarray]] = [
        ("Entity-level", None, np.arange(len(d))),
        ("Exact-coordinate clusters", 0.0, (d.latitude.round(7).astype(str) + ":" + d.longitude.round(7).astype(str)).to_numpy()),
    ]
    for radius in (0.1, 0.5, 1.0):
        labels = DBSCAN(
            eps=radius / 6371.0088,
            min_samples=1,
            metric="haversine",
            algorithm="ball_tree",
        ).fit_predict(coords)
        definitions.append((f"{radius:g} km clusters", radius, labels))

    rows = []
    for label, radius, labels in definitions:
        grouped = pd.DataFrame({
            "cluster": labels,
            "high": high,
            "sig": sig,
            "compound": compound,
        }).groupby("cluster", sort=False).mean(numeric_only=True)
        high_low, high_high = bootstrap_mean_ci(grouped.high.to_numpy(), rng)
        sig_low, sig_high = bootstrap_mean_ci(grouped.sig.to_numpy(), rng)
        comp_low, comp_high = bootstrap_mean_ci(grouped.compound.to_numpy(), rng)
        rows.append({
            "scale": label,
            "radius_km": radius,
            "clusters": int(len(grouped)),
            "high_stress_percent": 100 * float(grouped.high.mean()),
            "high_stress_ci95_percent": [100 * high_low, 100 * high_high],
            "significant_decline_percent": 100 * float(grouped.sig.mean()),
            "significant_decline_ci95_percent": [100 * sig_low, 100 * sig_high],
            "compound_percent": 100 * float(grouped.compound.mean()),
            "compound_ci95_percent": [100 * comp_low, 100 * comp_high],
        })
    return rows


def capacity_summary(d: pd.DataFrame, compound: pd.Series) -> dict:
    weight = number(d.expanded_stored_or_megawattlas_or_dcx_mw)
    keep = weight.gt(0) & compound.notna()
    work = pd.DataFrame({"weight": weight[keep], "outcome": compound[keep]}).reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    values = np.empty(5000)
    w = work.weight.to_numpy(float)
    y = work.outcome.to_numpy(float)
    for index in range(len(values)):
        chosen = rng.integers(0, len(work), len(work))
        values[index] = 100 * np.sum(w[chosen] * y[chosen]) / np.sum(w[chosen])
    return {
        "entities": int(len(work)),
        "coverage_percent_of_inventory": 100 * len(work) / len(d),
        "total_reported_mw": float(w.sum()),
        "compound_reported_mw": float(np.sum(w * y)),
        "compound_capacity_percent": 100 * float(np.sum(w * y) / np.sum(w)),
        "bootstrap_ci95_percent": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
        "scope_warning": "Reported values mix IT load, utility/grid supply, planned capacity and full-buildout statements; this is a secondary coverage sensitivity.",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ENTITY_IN, keep_default_na=False, low_memory=False)
    d = d.merge(aggregate_cooling_to_entities(), on="entity_id", how="left", validate="one_to_one")
    d["analysis_counting_unit"] = "conservatively resolved physical site/campus entity"
    d["entity_resolution_version"] = "2026-10-24"
    d = d.sort_values(["country", "city", "data_center_name", "entity_id"], kind="stable").reset_index(drop=True)

    if len(d) != 10476 or d.entity_id.nunique() != 10476:
        raise RuntimeError(f"Definitive entity count failed: rows={len(d)}, unique={d.entity_id.nunique()}")
    if number(d.latitude).isna().any() or number(d.longitude).isna().any():
        raise RuntimeError("Definitive entity layer contains a missing coordinate")
    d.to_csv(ENTITY_OUT, index=False)

    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    sig = number(d.grace_tws_significant_decline_flag)
    slope = number(d.grace_tws_trend_cm_per_year_2002_2026)
    months_high = number(d.aqueduct_months_high_or_extremely_high_water_stress)
    compound = derived_binary(high.eq(1) & sig.eq(1), high.notna() & sig.notna())

    exposure = {
        "annual_high_or_extremely_high_water_stress": binary_summary(high),
        "any_month_high_or_extremely_high_water_stress": binary_summary(derived_binary(months_high.ge(1), months_high.notna())),
        "significant_total_water_storage_decline": binary_summary(sig),
        "compound_high_stress_and_significant_decline": binary_summary(compound),
    }

    valid = high.notna() & sig.notna()
    table = np.array([
        [int((high.eq(1) & sig.eq(1) & valid).sum()), int((high.eq(1) & sig.eq(0) & valid).sum())],
        [int((high.eq(0) & sig.eq(1) & valid).sum()), int((high.eq(0) & sig.eq(0) & valid).sum())],
    ])
    association = odds_ratio(table)
    association["significant_decline_percent_within_high_stress"] = 100 * float(sig[high.eq(1)].mean())
    association["significant_decline_percent_outside_high_stress"] = 100 * float(sig[high.eq(0)].mean())
    association["risk_ratio"] = (
        association["significant_decline_percent_within_high_stress"]
        / association["significant_decline_percent_outside_high_stress"]
    )

    intersections = pd.DataFrame({
        "aqueduct": d.aqueduct_string_id.replace("", np.nan),
        "grace": d.grace_grid_id.replace("", np.nan),
        "score": number(d.aqueduct_baseline_water_stress_score),
        "high": high,
        "sig": sig,
        "slope": slope,
    }).dropna()
    intersections = intersections.groupby(["aqueduct", "grace"], as_index=False).agg(
        score=("score", "mean"), high=("high", "mean"), sig=("sig", "mean"), slope=("slope", "mean")
    )
    intersection_table = np.array([
        [int((intersections.high.ge(0.5) & intersections.sig.ge(0.5)).sum()), int((intersections.high.ge(0.5) & intersections.sig.lt(0.5)).sum())],
        [int((intersections.high.lt(0.5) & intersections.sig.ge(0.5)).sum()), int((intersections.high.lt(0.5) & intersections.sig.lt(0.5)).sum())],
    ])
    intersection_association = odds_ratio(intersection_table)
    rho, rho_p = spearmanr(intersections.score, intersections.slope)
    intersection_association.update({
        "unique_aqueduct_grace_intersections": int(len(intersections)),
        "spearman_rho_water_stress_vs_storage_slope": float(rho),
        "spearman_p_value": float(rho_p),
    })

    clusters = cluster_sensitivity(d, high, sig, compound)
    capacity = capacity_summary(d, compound)

    cooling_flag = number(d.strict_water_consumptive_cooling_flag_entity)
    cooling_keep = cooling_flag.notna() & high.notna()
    cooling_table = pd.crosstab(
        high[cooling_keep].astype(int), cooling_flag[cooling_keep].astype(int)
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy()
    # Rows outside/high stress; columns non-consumptive/consumptive.
    cooling_test = odds_ratio(np.array([
        [cooling_table[1, 1], cooling_table[1, 0]],
        [cooling_table[0, 1], cooling_table[0, 0]],
    ]))
    score = number(d.aqueduct_baseline_water_stress_score)
    consumptive_scores = score[cooling_flag.eq(1)].dropna()
    non_consumptive_scores = score[cooling_flag.eq(0)].dropna()
    mw = mannwhitneyu(consumptive_scores, non_consumptive_scores, alternative="two-sided")
    cooling = {
        "class_counts": d.strict_cooling_class_entity.value_counts(dropna=False).to_dict(),
        "strict_classified_entities": int(cooling_flag.notna().sum()),
        "coverage_percent": 100 * float(cooling_flag.notna().mean()),
        "water_consumptive_entities": int(cooling_flag.eq(1).sum()),
        "non_consumptive_entities": int(cooling_flag.eq(0).sum()),
        "consumptive_share_in_high_stress_percent": 100 * float(cooling_flag[high.eq(1)].mean()),
        "consumptive_share_outside_high_stress_percent": 100 * float(cooling_flag[high.eq(0)].mean()),
        "fisher": cooling_test,
        "median_water_stress_score_consumptive": float(consumptive_scores.median()),
        "median_water_stress_score_non_consumptive": float(non_consumptive_scores.median()),
        "mann_whitney_p_value": float(mw.pvalue),
        "warning": "This is a highly selected public-evidence subset and not a representative global sample.",
    }

    coordinate_tiers = d.spatial_tier.value_counts().to_dict()
    old_full = json.loads(OLD_FULL.read_text())
    summary = {
        "analysis_date": "2026-10-24",
        "definitive_counting_unit": "conservatively resolved physical site/campus entity",
        "definitive_entities": int(len(d)),
        "coordinate_complete_entities": int((number(d.latitude).notna() & number(d.longitude).notna()).sum()),
        "coordinate_tier_counts": coordinate_tiers,
        "aqueduct_valid_entities": int(high.notna().sum()),
        "aqueduct_missing_entities": int(high.isna().sum()),
        "grace_valid_entities": int(sig.notna().sum()),
        "exposure": exposure,
        "facility_association": association,
        "hydrologic_intersection_association": intersection_association,
        "spatial_cluster_sensitivity": clusters,
        "capacity_weighted_sensitivity": capacity,
        "cooling_exploratory": cooling,
        "urban_counterfactual": old_full["urban_comparator"],
        "year_start_nonmissing": int(number(d.year_start_min).notna().sum()),
        "year_announced_nonmissing": int(number(d.year_announced_min).notna().sum()),
        "data_flow": {
            "raw_source_records": 33442,
            "deduplicated_master_records": 28008,
            "physical_facility_candidates": 27538,
            "project_only_records_separated": 470,
            "coordinate_eligible_candidates": 10522,
            "definitive_false_positive_removed": 1,
            "publication_candidates_after_false_positive_removal": 10521,
            "residual_alias_rows_collapsed": 45,
            "multirow_entities_resolved": 44,
            "definitive_analytical_entities": 10476,
        },
        "recommended_title": "Water stress and storage decline coincide at one in five data centers worldwide",
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    exp_high = exposure["annual_high_or_extremely_high_water_stress"]
    exp_month = exposure["any_month_high_or_extremely_high_water_stress"]
    exp_sig = exposure["significant_total_water_storage_decline"]
    exp_comp = exposure["compound_high_stress_and_significant_decline"]
    c1 = clusters[-1]
    report = f"""# Updated definitive analysis: 10,476 data-center entities

## Best-supported headline

**Water stress and storage decline coincide at one in five data centers worldwide.**

This is the strongest claim because it is global, simple, novel, and robust.

- **{exp_high['percent']:.1f}%** are in areas of high or extremely high annual water stress: **{exp_high['count']:,} of {exp_high['denominator']:,}** entities with valid Aqueduct coverage.
- **{exp_month['percent']:.1f}%** experience high or extremely high water stress during at least one month of the year: **{exp_month['count']:,} of {exp_month['denominator']:,}**.
- **{exp_sig['percent']:.1f}%** are in GRACE grid cells experiencing statistically significant total-water-storage decline: **{exp_sig['count']:,} of {exp_sig['denominator']:,}**.
- **{exp_comp['percent']:.1f}% - {exp_comp['count']:,} entities - face both high water stress and significant storage decline.** The 95% binomial confidence interval is **{exp_comp['ci95_low_percent']:.1f}-{exp_comp['ci95_high_percent']:.1f}%**.
- Significant storage decline occurs approximately **{association['risk_ratio']:.1f} times** as frequently among entities in high-stress areas: **{association['significant_decline_percent_within_high_stress']:.1f}%**, compared with **{association['significant_decline_percent_outside_high_stress']:.1f}%** outside high-stress areas.
- At the entity level, high water stress is associated with **{association['odds_ratio']:.2f} times higher odds** of significant storage decline (95% CI {association['ci95_low']:.2f}-{association['ci95_high']:.2f}).
- The relationship remains across **{intersection_association['unique_aqueduct_grace_intersections']:,} unique Aqueduct-GRACE spatial intersections**: odds ratio **{intersection_association['odds_ratio']:.2f}**, Fisher p={intersection_association['p_value_fisher']:.2g}.
- Among the expanded capacity-reported subset, **{capacity['compound_capacity_percent']:.1f}%** of reported capacity faces compound exposure. This result is secondary because mixed-scope capacity is available for only **{capacity['entities']:,} entities ({capacity['coverage_percent_of_inventory']:.1f}% of the inventory)**.

All study-wide facility conclusions now use one definitive denominator: **10,476 conservatively resolved physical site/campus entities**. All 10,476 have coordinates. Aqueduct has valid coverage for {exp_high['denominator']:,}; the remaining {len(d)-exp_high['denominator']:,} are excluded only from water-stress denominators. GRACE covers all 10,476.

## Separate co-location analysis

High water stress and significant storage decline were tested independently so clustering does not obscure the headline compound finding.

| Spatial treatment | Units | High water stress | Significant storage decline | Compound exposure |
| --- | ---: | ---: | ---: | ---: |
"""
    for row in clusters:
        report += f"| {row['scale']} | {row['clusters']:,} | {row['high_stress_percent']:.2f}% | {row['significant_decline_percent']:.2f}% | {row['compound_percent']:.2f}% |\n"
    report += f"""

At the preferred 1 km campus scale:

- High-stress exposure changes from **{exp_high['percent']:.1f}% to {c1['high_stress_percent']:.1f}%**.
- Significant storage decline changes from **{exp_sig['percent']:.1f}% to {c1['significant_decline_percent']:.1f}%**.
- The 95% cluster-bootstrap intervals are **{c1['high_stress_ci95_percent'][0]:.1f}-{c1['high_stress_ci95_percent'][1]:.1f}%** for high stress and **{c1['significant_decline_ci95_percent'][0]:.1f}-{c1['significant_decline_ci95_percent'][1]:.1f}%** for significant storage decline.
- The compound estimate is **{c1['compound_percent']:.1f}%** at 1 km versus **{exp_comp['percent']:.1f}%** at the entity level.

Dense or multi-building campuses therefore modestly increase the entity-weighted high-stress percentage. They do not produce the storage-decline result or the one-in-five compound result.

## Stories the evidence does not support

### 1. Data centers are disproportionately concentrated in water-stressed regions

The independent GHSL global urban-centre counterfactual does not support this framing. Across alternative host-city definitions, data-center host cities have 32.6-34.2% high water stress, compared with about 42% among non-host cities. Same-country matching reduces the difference to -2.9 to approximately zero percentage points, and country-adjusted models are nonsignificant.

### 2. The data-center boom is moving toward water stress

Only **{int(number(d.year_start_min).notna().sum())}** definitive entity has a usable start year and **{int(number(d.year_announced_min).notna().sum())}** has an announcement year. The hypothesis remains promising, but it cannot be tested with this inventory without creating a new global construction-date dataset from historical imagery.

### 3. Water-stressed data centers are more likely to cool with water

Strict heat-rejection evidence classifies only **{cooling['strict_classified_entities']:,} entities ({cooling['coverage_percent']:.1f}%)**. Water-consumptive cooling occurs in **{cooling['consumptive_share_in_high_stress_percent']:.1f}%** of the classified high-stress subset versus **{cooling['consumptive_share_outside_high_stress_percent']:.1f}%** outside it (OR {cooling['fisher']['odds_ratio']:.2f}, p={cooling['fisher']['p_value_fisher']:.2f}). The result is sparse, selected, and does not support the proposed cooling headline.

## Recommended objectives

1. Quantify global data-center exposure to annual and seasonal water stress and to observed 2002-2026 total-water-storage change.
2. Identify the magnitude and geography of compound exposure while testing high water stress and significant storage decline separately across entity resolution, spatial clustering, capacity weighting, country composition, and an urban counterfactual.

Cooling technology should remain an explicitly exploratory analysis until a representative global cooling dataset is created.

## Central scientific contribution

A new open-source global entity inventory reveals where chronic water stress already coincides with observed satellite-era water-storage decline. The storage evidence comes from CSR GRACE/GRACE-FO mascons rather than a future scenario or a static scarcity layer.

The paper's simple message is:

**More than one-third of the world's mapped data-center entities are exposed to high water stress, almost two-fifths are located where water storage is significantly declining, and approximately one in five faces both conditions simultaneously.**
"""
    REPORT_OUT.write_text(report, encoding="utf-8")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1))
    navy, teal, rust, gray = "#17324D", "#138A8A", "#C9573A", "#75808C"

    labels = ["Annual high\nstress", "Any-month high\nstress", "Significant storage\ndecline", "Compound\nexposure"]
    values = [exp_high["percent"], exp_month["percent"], exp_sig["percent"], exp_comp["percent"]]
    bars = axes[0].bar(labels, values, color=[navy, teal, gray, rust])
    axes[0].set_ylim(0, 55)
    axes[0].set_ylabel("Share of entities (%)")
    axes[0].set_title("a  Global exposure")
    axes[0].tick_params(axis="x", labelrotation=12)
    for bar, value in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width()/2, value + 1.0, f"{value:.1f}%", ha="center", fontsize=9)

    scales = [row["scale"].replace(" clusters", "") for row in clusters]
    x = np.arange(len(scales))
    axes[1].plot(x, [row["high_stress_percent"] for row in clusters], "o-", color=navy, lw=2, label="High stress")
    axes[1].plot(x, [row["significant_decline_percent"] for row in clusters], "o-", color=gray, lw=2, label="Storage decline")
    axes[1].plot(x, [row["compound_percent"] for row in clusters], "o-", color=rust, lw=2, label="Compound")
    axes[1].set_xticks(x, scales, rotation=25, ha="right")
    axes[1].set_ylabel("Equal-weight spatial-unit share (%)")
    axes[1].set_title("b  Spatial robustness")
    axes[1].legend(frameon=False, fontsize=8)

    flow_labels = ["Raw source\nrecords", "Master after\ndeduplication", "Geocoded\ncandidates", "Definitive\nentities"]
    flow_values = [33442, 28008, 10522, 10476]
    bars = axes[2].barh(flow_labels[::-1], flow_values[::-1], color=[rust, teal, gray, navy])
    axes[2].set_xlabel("Records / entities")
    axes[2].set_title("c  Data cleaning flow")
    for bar, value in zip(bars, flow_values[::-1]):
        axes[2].text(value + 450, bar.get_y() + bar.get_height()/2, f"{value:,}", va="center", fontsize=9)
    axes[2].set_xlim(0, 38000)

    fig.suptitle("Definitive global data-center water analysis", x=0.035, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.035, 0.015, "Counting unit: 10,476 conservatively resolved physical site/campus entities. Error bars and full denominators are reported in the analysis record.", fontsize=8.5, color="#4B5563")
    fig.tight_layout(rect=[0.02, 0.05, 1, 0.93])
    fig.savefig(FIGURE_OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({
        "entities": len(d),
        "aqueduct_valid": int(high.notna().sum()),
        "high_stress": exp_high,
        "monthly_high": exp_month,
        "significant_decline": exp_sig,
        "compound": exp_comp,
        "association": association,
        "hydrologic_intersections": intersection_association,
        "cluster_1km": c1,
        "capacity": capacity,
        "cooling": cooling,
        "coordinate_tiers": coordinate_tiers,
        "outputs": [str(ENTITY_OUT), str(SUMMARY_OUT), str(REPORT_OUT), str(FIGURE_OUT)],
    }, indent=2))


if __name__ == "__main__":
    main()
