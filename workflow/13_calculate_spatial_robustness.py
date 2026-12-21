#!/usr/bin/env python3
"""Run the reviewer-suggested spatial, climate, and host-city robustness tests.

The frozen 10,476-entity result is read-only. All outputs are written to a new
reviewer-robustness directory and do not alter Freeze_updated.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pyproj import Transformer
from sklearn.neighbors import NearestNeighbors


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
FROZEN = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated"
DATA = FROZEN / "Freeze_updated_entities_10476.csv"
FROZEN_SUMMARY = FROZEN / "Freeze_updated_summary.json"
URBAN = ROOT / "data/raw/facility_sources/enrichment/work/ghsl_urban_centres_environmental_controls.parquet"
OUT = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/reviewer_robustness_2026-10-24"

SUMMARY_OUT = OUT / "reviewer_robustness_summary.json"
REPORT_OUT = OUT / "reviewer_robustness_report.md"
BLOCK_OUT = OUT / "spatial_block_bootstrap_results.csv"
HOST_OUT = OUT / "host_city_robustness_results.csv"

SEED = 20261024
REPS = 5000


def number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def spatial_xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    x, y = transformer.transform(number(frame.longitude).to_numpy(), number(frame.latitude).to_numpy())
    return np.asarray(x, float), np.asarray(y, float)


def block_labels(x: np.ndarray, y: np.ndarray, scale_km: float, ox_fraction: float, oy_fraction: float) -> np.ndarray:
    size = scale_km * 1000.0
    ix = np.floor((x + ox_fraction * size) / size).astype(np.int64)
    iy = np.floor((y + oy_fraction * size) / size).astype(np.int64)
    return np.char.add(np.char.add(ix.astype(str), ":"), iy.astype(str))


def grouped_bootstrap(frame: pd.DataFrame, group: pd.Series, seed: int, reps: int = REPS) -> dict:
    work = frame.copy()
    work["group"] = np.asarray(group)
    work = work.dropna(subset=["high", "sig", "compound"])
    grouped = work.groupby("group", sort=False).agg(
        n=("compound", "size"),
        compound=("compound", "sum"),
        a=("a", "sum"), b=("b", "sum"), c=("c", "sum"), d=("d", "sum"),
    )
    stats = grouped[["n", "compound", "a", "b", "c", "d"]].to_numpy(float)
    rng = np.random.default_rng(seed)
    prop = np.empty(reps)
    odds = np.empty(reps)
    n_groups = len(stats)
    for index in range(reps):
        chosen = rng.integers(0, n_groups, n_groups)
        values = stats[chosen].sum(axis=0)
        n, compound, a, b, c, d = values
        prop[index] = compound / n
        odds[index] = (a * d) / (b * c) if min(a, b, c, d) > 0 else np.nan
    point_a = work.a.sum()
    point_b = work.b.sum()
    point_c = work.c.sum()
    point_d = work.d.sum()
    return {
        "groups": int(n_groups),
        "largest_group_n": int(grouped.n.max()),
        "compound_point_percent": 100 * float(work.compound.mean()),
        "compound_bootstrap_ci95_percent": [100 * float(np.quantile(prop, 0.025)), 100 * float(np.quantile(prop, 0.975))],
        "odds_ratio_point": float((point_a * point_d) / (point_b * point_c)),
        "odds_ratio_bootstrap_ci95": [float(np.nanquantile(odds, 0.025)), float(np.nanquantile(odds, 0.975))],
    }


def all_spatial_bootstraps(d: pd.DataFrame) -> tuple[list[dict], np.ndarray, np.ndarray]:
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    sig = number(d.grace_tws_significant_decline_flag)
    valid = high.notna() & sig.notna()
    work = pd.DataFrame({
        "high": high[valid],
        "sig": sig[valid],
    }).reset_index(drop=True)
    work["compound"] = (work.high.eq(1) & work.sig.eq(1)).astype(float)
    work["a"] = (work.high.eq(1) & work.sig.eq(1)).astype(int)
    work["b"] = (work.high.eq(1) & work.sig.eq(0)).astype(int)
    work["c"] = (work.high.eq(0) & work.sig.eq(1)).astype(int)
    work["d"] = (work.high.eq(0) & work.sig.eq(0)).astype(int)
    dv = d.loc[valid].reset_index(drop=True)
    x, y = spatial_xy(dv)

    rows: list[dict] = []
    grace = grouped_bootstrap(work, dv.grace_grid_id.astype(str), SEED + 1)
    grace.update({"scheme": "GRACE grid ID", "scale_km": None, "origin_x_fraction": None, "origin_y_fraction": None})
    rows.append(grace)

    origins = (0.0, 1 / 3, 2 / 3)
    for scale_index, scale in enumerate((100.0, 200.0, 300.0, 500.0)):
        for ox_index, ox in enumerate(origins):
            for oy_index, oy in enumerate(origins):
                labels = block_labels(x, y, scale, ox, oy)
                result = grouped_bootstrap(
                    work,
                    pd.Series(labels),
                    SEED + 1000 * scale_index + 100 * ox_index + oy_index,
                )
                result.update({
                    "scheme": f"{int(scale)} km equal-area block",
                    "scale_km": scale,
                    "origin_x_fraction": ox,
                    "origin_y_fraction": oy,
                })
                rows.append(result)
    return rows, x, y


def summarize_block_origins(rows: list[dict]) -> list[dict]:
    frame = pd.DataFrame(rows)
    summaries = []
    for scheme, group in frame.groupby("scheme", sort=False):
        low_prop = np.array([x[0] for x in group.compound_bootstrap_ci95_percent], float)
        high_prop = np.array([x[1] for x in group.compound_bootstrap_ci95_percent], float)
        low_or = np.array([x[0] for x in group.odds_ratio_bootstrap_ci95], float)
        high_or = np.array([x[1] for x in group.odds_ratio_bootstrap_ci95], float)
        summaries.append({
            "scheme": scheme,
            "origins_tested": int(len(group)),
            "occupied_blocks_min": int(group.groups.min()),
            "occupied_blocks_max": int(group.groups.max()),
            "largest_block_n_max": int(group.largest_group_n.max()),
            "compound_point_percent": float(group.compound_point_percent.iloc[0]),
            "median_bootstrap_ci95_percent": [float(np.median(low_prop)), float(np.median(high_prop))],
            "origin_sensitivity_ci95_envelope_percent": [float(low_prop.min()), float(high_prop.max())],
            "odds_ratio_point": float(group.odds_ratio_point.iloc[0]),
            "median_odds_ratio_bootstrap_ci95": [float(np.median(low_or)), float(np.median(high_or))],
            "origin_sensitivity_odds_ratio_ci95_envelope": [float(low_or.min()), float(high_or.max())],
        })
    return summaries


def mode_or_first(series: pd.Series) -> str:
    mode = series.dropna().astype(str).mode()
    return mode.iloc[0] if len(mode) else ""


def logistic_result(fit, term: str) -> dict:
    coef = float(fit.params[term])
    ci = fit.conf_int().loc[term]
    return {
        "n": int(fit.nobs),
        "odds_ratio": float(np.exp(coef)),
        "ci95_low": float(np.exp(ci.iloc[0])),
        "ci95_high": float(np.exp(ci.iloc[1])),
        "p_value": float(fit.pvalues[term]),
    }


def landscape_models(d: pd.DataFrame) -> list[dict]:
    columns = {
        "high": "aqueduct_high_or_extremely_high_water_stress_flag",
        "sig": "grace_tws_significant_decline_flag",
        "annual_precip": "climate_annual_precipitation_mm",
        "dry_precip": "climate_precipitation_driest_month_mm",
        "mean_temp": "climate_annual_mean_temperature_c",
        "max_temp": "climate_max_temperature_warmest_month_c",
        "precip_cv": "climate_precipitation_seasonality_cv",
        "arid_low_use": "aqueduct_arid_and_low_water_use_flag",
    }
    temp = pd.DataFrame({name: number(d[source]) for name, source in columns.items()})
    temp["aqueduct"] = d.aqueduct_string_id.replace("", np.nan)
    temp["grace"] = d.grace_grid_id.replace("", np.nan)
    temp["latitude"] = number(d.latitude)
    temp["longitude"] = number(d.longitude)
    temp["country"] = d.country.astype(str)
    temp = temp.dropna(subset=["aqueduct", "grace", "high", "sig"])
    agg = temp.groupby(["aqueduct", "grace"], as_index=False).agg(
        high=("high", "mean"), sig=("sig", "mean"),
        annual_precip=("annual_precip", "mean"), dry_precip=("dry_precip", "mean"),
        mean_temp=("mean_temp", "mean"), max_temp=("max_temp", "mean"),
        precip_cv=("precip_cv", "mean"), arid_low_use=("arid_low_use", "mean"),
        latitude=("latitude", "mean"), longitude=("longitude", "mean"),
        country=("country", mode_or_first),
    )
    agg["high"] = agg.high.ge(0.5).astype(int)
    agg["sig"] = agg.sig.ge(0.5).astype(int)
    agg["arid_low_use"] = agg.arid_low_use.ge(0.5).astype(int)
    agg["log_annual_precip"] = np.log1p(agg.annual_precip.clip(lower=0))
    agg["log_dry_precip"] = np.log1p(agg.dry_precip.clip(lower=0))
    climate = ["log_annual_precip", "log_dry_precip", "mean_temp", "max_temp", "precip_cv"]
    for col in climate:
        agg["z_" + col] = (agg[col] - agg[col].mean()) / agg[col].std()
    counts = agg.country.value_counts()
    agg["country_group"] = agg.country.where(agg.country.map(counts).ge(10), "Other")
    x, y = spatial_xy(agg)
    agg["block300"] = block_labels(x, y, 300, 0, 0)

    formulas = {
        "raw intersection association": "sig ~ high",
        "climate and aridity proxy adjusted": (
            "sig ~ high + arid_low_use + z_log_annual_precip + z_log_dry_precip + "
            "z_mean_temp + z_max_temp + z_precip_cv"
        ),
        "climate plus country adjusted": (
            "sig ~ high + arid_low_use + z_log_annual_precip + z_log_dry_precip + "
            "z_mean_temp + z_max_temp + z_precip_cv + C(country_group)"
        ),
    }
    results = []
    for name, formula in formulas.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.glm(formula, data=agg, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": agg.block300}, maxiter=200
            )
        result = logistic_result(fit, "high")
        result.update({
            "model": name,
            "unit": "unique Aqueduct-GRACE intersection",
            "spatial_se_clusters": int(agg.block300.nunique()),
            "controls": formula.split("~", 1)[1].strip(),
        })
        results.append(result)
    return results


def country_cluster_bootstrap(differences: pd.DataFrame, seed: int, reps: int = REPS) -> tuple[float, float]:
    grouped = differences.groupby("country").difference.agg(["sum", "count"]).to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = np.empty(reps)
    for i in range(reps):
        idx = rng.integers(0, len(grouped), len(grouped))
        sample = grouped[idx].sum(axis=0)
        draws[i] = sample[0] / sample[1]
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def matching_result(u: pd.DataFrame, host_col: str, covars: list[str], seed: int) -> dict:
    required = [host_col, "high", "country"] + covars
    work = u[required].dropna().copy()
    for col in covars:
        sd = work[col].std()
        work[col] = (work[col] - work[col].mean()) / sd if sd > 0 else 0
    pairs = []
    for country, group in work.groupby("country"):
        hosts = group[group[host_col]]
        controls = group[~group[host_col]]
        if hosts.empty or controls.empty:
            continue
        nearest = NearestNeighbors(n_neighbors=1).fit(controls[covars])
        indexes = nearest.kneighbors(hosts[covars], return_distance=False).ravel()
        chosen = controls.iloc[indexes]
        for host_value, control_value in zip(hosts.high.to_numpy(), chosen.high.to_numpy()):
            pairs.append({"country": country, "host": host_value, "control": control_value, "difference": host_value - control_value})
    pairs = pd.DataFrame(pairs)
    low, high = country_cluster_bootstrap(pairs, seed)
    return {
        "pairs": int(len(pairs)),
        "countries": int(pairs.country.nunique()),
        "host_high_stress_percent": 100 * float(pairs.host.mean()),
        "matched_control_high_stress_percent": 100 * float(pairs.control.mean()),
        "difference_percentage_points": 100 * float(pairs.difference.mean()),
        "country_cluster_bootstrap_ci95_percentage_points": [100 * low, 100 * high],
        "equivalent_within_plus_or_minus_5pp": bool(low > -0.05 and high < 0.05),
    }


def host_city_robustness() -> dict:
    u = pd.read_parquet(URBAN).copy()
    u["country"] = u.country.astype(str)
    u["high"] = number(u.aqueduct_high_or_extremely_high_water_stress_flag)
    source_map = {
        "logpop": "urban_center_population_2025",
        "logarea": "urban_center_area_km2",
        "loggdp": "gdp_total_2020",
    }
    for target, source in source_map.items():
        u[target] = np.log1p(number(u[source]).clip(lower=0))
    for target, source in {
        "telecom": "critical_infrastructure_telecom_index_2020",
        "road": "road_density_2024",
        "tmax": "climate_max_temperature_warmest_month_c",
        "precip": "climate_annual_precipitation_mm",
    }.items():
        u[target] = number(u[source])
    definitions = {
        "inside urban-centre polygon": "dc_count_within_urban_center_polygon",
        "nearest same-country centre within 10 km": "dc_count_nearest_within_10km",
        "nearest same-country centre within 25 km": "dc_count_nearest_within_25km",
        "nearest same-country centre within 50 km": "dc_count_nearest_within_50km",
    }
    match_specs = {
        "population only": ["logpop"],
        "urban size and GDP": ["logpop", "logarea", "loggdp"],
        "plus infrastructure": ["logpop", "logarea", "loggdp", "telecom", "road"],
        "plus climate": ["logpop", "logarea", "loggdp", "telecom", "road", "tmax", "precip"],
    }
    output = {"definitions": []}
    for def_index, (label, count_col) in enumerate(definitions.items()):
        host_col = "host"
        u[host_col] = number(u[count_col]).fillna(0).gt(0)
        host = u[host_col]
        entry = {
            "definition": label,
            "host_cities": int(host.sum()),
            "raw_host_high_stress_percent": 100 * float(u.loc[host, "high"].mean()),
            "raw_nonhost_high_stress_percent": 100 * float(u.loc[~host, "high"].mean()),
            "matching": {},
        }
        for spec_index, (spec_name, covars) in enumerate(match_specs.items()):
            entry["matching"][spec_name] = matching_result(
                u, host_col, covars, SEED + 100 * def_index + spec_index
            )

        model_covars = ["logpop", "logarea", "loggdp", "telecom", "road", "tmax", "precip"]
        model_data = u[[host_col, "high", "country"] + model_covars].dropna().copy()
        for col in model_covars:
            model_data["z_" + col] = (model_data[col] - model_data[col].mean()) / model_data[col].std()
        formula = "host ~ high + " + " + ".join("z_" + c for c in model_covars) + " + C(country)"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.glm(formula, model_data, family=sm.families.Binomial()).fit(
                cov_type="cluster", cov_kwds={"groups": model_data.country}, maxiter=200
            )
        model = logistic_result(fit, "high")
        model["equivalent_no_more_than_20pct_higher_odds"] = bool(model["ci95_high"] < 1.20)
        entry["country_fixed_effect_model"] = model
        output["definitions"].append(entry)
    return output


def rosa_reconciliation() -> dict:
    total = 9347
    zero_months = 7032
    any_month = total - zero_months
    return {
        "prior_inventory_total": total,
        "prior_any_month_water_scarcity_n": any_month,
        "prior_any_month_water_scarcity_percent": 100 * any_month / total,
        "this_inventory_entities": 10476,
        "this_study_annual_high_stress_percent": 36.145733461169705,
        "this_study_any_month_high_stress_percent": 46.10738255033557,
        "comparison_validity": "Not directly comparable: the prior study uses modeled monthly water gaps for a 2001-2010 baseline, whereas this study uses Aqueduct 4.0 annual and monthly water-stress categories plus observed GRACE storage trends.",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA, low_memory=False, keep_default_na=False)
    frozen = json.loads(FROZEN_SUMMARY.read_text())
    if len(d) != 10476 or d.entity_id.nunique() != 10476:
        raise RuntimeError("Freeze_updated entity layer failed the 10,476-row integrity check")

    raw_block_rows, _, _ = all_spatial_bootstraps(d)
    block_summary = summarize_block_origins(raw_block_rows)
    landscape = landscape_models(d)
    host = host_city_robustness()
    rosa = rosa_reconciliation()

    pd.DataFrame(raw_block_rows).to_csv(BLOCK_OUT, index=False)
    flat_host = []
    for definition in host["definitions"]:
        model = definition["country_fixed_effect_model"]
        flat_host.append({
            "definition": definition["definition"],
            "analysis": "country fixed effect model",
            "estimate": model["odds_ratio"],
            "ci95_low": model["ci95_low"],
            "ci95_high": model["ci95_high"],
            "p_value": model["p_value"],
        })
        for name, result in definition["matching"].items():
            flat_host.append({
                "definition": definition["definition"],
                "analysis": "matching " + name,
                "estimate": result["difference_percentage_points"],
                "ci95_low": result["country_cluster_bootstrap_ci95_percentage_points"][0],
                "ci95_high": result["country_cluster_bootstrap_ci95_percentage_points"][1],
                "p_value": np.nan,
            })
    pd.DataFrame(flat_host).to_csv(HOST_OUT, index=False)

    summary = {
        "analysis_date": "2026-10-24",
        "input_freeze": str(FROZEN),
        "input_entities": int(len(d)),
        "frozen_compound_point_percent": frozen["exposure"]["compound_high_stress_and_significant_decline"]["percent"],
        "occupied_grace_grid_ids": int(d.grace_grid_id.astype(str).replace("", np.nan).nunique()),
        "largest_grace_grid_entity_count": int(d.groupby("grace_grid_id").size().max()),
        "spatial_block_bootstrap": block_summary,
        "landscape_association_models": landscape,
        "host_city_robustness": host,
        "prior_study_reconciliation": rosa,
        "decision": {
            "retain_title": True,
            "retain_1km_campus_analysis": True,
            "adopt_spatial_block_ci_as_additional_inference": True,
            "demote_raw_landscape_odds_ratio": True,
            "host_city_language": "Use 'not more concentrated in high-stress cities under the preferred comparisons' only if confidence intervals and equivalence checks support it; avoid language implying intention.",
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    block_map = {row["scheme"]: row for row in block_summary}
    b100 = block_map["100 km equal-area block"]
    b200 = block_map["200 km equal-area block"]
    b300 = block_map["300 km equal-area block"]
    b500 = block_map["500 km equal-area block"]
    grace = block_map["GRACE grid ID"]
    climate = {row["model"]: row for row in landscape}
    host_lines = []
    for definition in host["definitions"]:
        full = definition["matching"]["plus climate"]
        model = definition["country_fixed_effect_model"]
        host_lines.append(
            f"| {definition['definition']} | {full['difference_percentage_points']:.1f} "
            f"({full['country_cluster_bootstrap_ci95_percentage_points'][0]:.1f} to "
            f"{full['country_cluster_bootstrap_ci95_percentage_points'][1]:.1f}) | "
            f"{model['odds_ratio']:.2f} ({model['ci95_low']:.2f} to {model['ci95_high']:.2f}) |"
        )

    report = f"""# Reviewer suggested robustness analysis

## Main decision

The frozen point estimate does not change: **18.65%**, or 1,945 of 10,430 Aqueduct-covered entities, face compound exposure. The existing 1 km campus analysis also remains valid for co-location and duplication. The new tests answer a different question: how much uncertainty remains when broad regional hydrologic dependence is acknowledged.

## Spatial dependence

The 10,476 entities occupy **{summary['occupied_grace_grid_ids']:,} GRACE grid IDs**, but neighboring grid values are spatially correlated and should not be treated as fully independent.

| Resampling unit | Occupied units | Compound point estimate | Median 95% block-bootstrap interval | Interval envelope across grid origins |
| --- | ---: | ---: | ---: | ---: |
| GRACE grid ID | {grace['occupied_blocks_min']:,} | {grace['compound_point_percent']:.2f}% | {grace['median_bootstrap_ci95_percent'][0]:.1f}-{grace['median_bootstrap_ci95_percent'][1]:.1f}% | same |
| 100 km blocks | {b100['occupied_blocks_min']:,}-{b100['occupied_blocks_max']:,} | {b100['compound_point_percent']:.2f}% | {b100['median_bootstrap_ci95_percent'][0]:.1f}-{b100['median_bootstrap_ci95_percent'][1]:.1f}% | {b100['origin_sensitivity_ci95_envelope_percent'][0]:.1f}-{b100['origin_sensitivity_ci95_envelope_percent'][1]:.1f}% |
| 200 km blocks | {b200['occupied_blocks_min']:,}-{b200['occupied_blocks_max']:,} | {b200['compound_point_percent']:.2f}% | {b200['median_bootstrap_ci95_percent'][0]:.1f}-{b200['median_bootstrap_ci95_percent'][1]:.1f}% | {b200['origin_sensitivity_ci95_envelope_percent'][0]:.1f}-{b200['origin_sensitivity_ci95_envelope_percent'][1]:.1f}% |
| 300 km blocks | {b300['occupied_blocks_min']:,}-{b300['occupied_blocks_max']:,} | {b300['compound_point_percent']:.2f}% | {b300['median_bootstrap_ci95_percent'][0]:.1f}-{b300['median_bootstrap_ci95_percent'][1]:.1f}% | {b300['origin_sensitivity_ci95_envelope_percent'][0]:.1f}-{b300['origin_sensitivity_ci95_envelope_percent'][1]:.1f}% |
| 500 km blocks | {b500['occupied_blocks_min']:,}-{b500['occupied_blocks_max']:,} | {b500['compound_point_percent']:.2f}% | {b500['median_bootstrap_ci95_percent'][0]:.1f}-{b500['median_bootstrap_ci95_percent'][1]:.1f}% | {b500['origin_sensitivity_ci95_envelope_percent'][0]:.1f}-{b500['origin_sensitivity_ci95_envelope_percent'][1]:.1f}% |

The 1 km analysis and the 300 km analysis should both be retained. The 1 km analysis addresses whether multiple buildings or aliases inflate the result. The 300 km block analysis addresses regional dependence in the environmental layers. They are not substitutes.

## Water stress and storage decline association after climate adjustment

| Model at unique Aqueduct-GRACE intersections | Odds ratio | 95% spatially clustered CI | p value |
| --- | ---: | ---: | ---: |
| Raw landscape association | {climate['raw intersection association']['odds_ratio']:.2f} | {climate['raw intersection association']['ci95_low']:.2f}-{climate['raw intersection association']['ci95_high']:.2f} | {climate['raw intersection association']['p_value']:.2g} |
| Climate and aridity proxy adjusted | {climate['climate and aridity proxy adjusted']['odds_ratio']:.2f} | {climate['climate and aridity proxy adjusted']['ci95_low']:.2f}-{climate['climate and aridity proxy adjusted']['ci95_high']:.2f} | {climate['climate and aridity proxy adjusted']['p_value']:.2g} |
| Climate plus country adjusted | {climate['climate plus country adjusted']['odds_ratio']:.2f} | {climate['climate plus country adjusted']['ci95_low']:.2f}-{climate['climate plus country adjusted']['ci95_high']:.2f} | {climate['climate plus country adjusted']['p_value']:.2g} |

These are landscape associations at data-center locations, not evidence that data centers cause storage decline. Adjustment determines whether the association is explained entirely by broad climate geography.

## Host city robustness

The preferred matching specification includes population, urban area, GDP, telecommunications, roads, temperature, and precipitation. Confidence intervals resample countries rather than treating every city as independent.

| Host-city definition | Matched high-stress difference in percentage points, 95% CI | Country-adjusted host-location OR, 95% CI |
| --- | ---: | ---: |
{os.linesep.join(host_lines)}

The matching specifications and model estimates should be read together. A nonsignificant coefficient alone is not proof of identical siting patterns. The equivalence checks indicate where the data rule out a practically important excess and where uncertainty remains.

## Comparison with prior work

The prior country summary reports {rosa['prior_any_month_water_scarcity_n']:,} of {rosa['prior_inventory_total']:,} facilities ({rosa['prior_any_month_water_scarcity_percent']:.1f}%) experiencing at least one month of modeled water scarcity during its 2001-2010 baseline. This study reports 36.1% under Aqueduct annual high-stress categories and 46.1% experiencing at least one high-stress month. These percentages should not be presented as direct replications because the inventories, hydrologic metrics, thresholds, and periods differ.

## Recommendation

Retain the current title and the 1 km campus robustness analysis. Add the 300 km spatial-block interval as the primary dependence-aware uncertainty result. Keep the raw odds ratio secondary and describe it as a landscape association. Use the host-city comparison only with its confidence interval and avoid words that imply data centers intentionally seek or avoid particular locations.
"""
    REPORT_OUT.write_text(report, encoding="utf-8")

    print(json.dumps({
        "summary": str(SUMMARY_OUT),
        "report": str(REPORT_OUT),
        "block_results": str(BLOCK_OUT),
        "host_results": str(HOST_OUT),
        "block_summary": block_summary,
        "landscape_models": landscape,
        "host_city": host,
    }, indent=2))


if __name__ == "__main__":
    main()
