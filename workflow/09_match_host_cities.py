#!/usr/bin/env python3
"""Audit the urban-population benchmark and preferred host-city matching.

This script leaves the finalized facility inventory unchanged. It:

1. Intersects the 2025 one-kilometre GHS-POP grid with GHS urban-centre
   polygons and Aqueduct 4.0 baseline-water-stress catchments. This replaces
   the earlier city-centroid population weighting with a population-cell
   calculation.
2. Repeats the population calculation for urban centres associated with data
   centres under the polygon, 10-km, 25-km and 50-km host definitions.
3. Audits balance and control reuse in the preferred 25-km matched-city
   comparison, including country-standardized and caliper sensitivities.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.neighbors import NearestNeighbors


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
MANUSCRIPT = ROOT / "analysis_outputs"
OUT = MANUSCRIPT / "audits" / "urban_population_and_matching_2026-10-28"

POPULATION = (
    ROOT
    / "data/raw/facility_sources"
    / "enrichment/raw/ghsl_population/extracted"
    / "GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.tif"
)
URBAN_GPKG = (
    ROOT
    / "data/raw/facility_sources"
    / "enrichment/raw/ghsl_ucdb/extracted/GHS_UCDB_GLOBE_R2024A.gpkg"
)
URBAN_CONTROLS = (
    ROOT
    / "data/raw/facility_sources"
    / "enrichment/work/ghsl_urban_centres_environmental_controls.parquet"
)
AQUEDUCT_GDB = (
    ROOT
    / "data/raw/facility_sources"
    / "enrichment/raw/aqueduct/extracted"
    / "Aqueduct40_waterrisk_download_Y2023M07D05/GDB/Aq40_Y2023D07M05.gdb"
)

URBAN_LAYER = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
SEED = 20261028
BOOTSTRAP_REPS = 5_000

HOST_COLUMNS = {
    "all_urban_centres": None,
    "host_inside_urban_centre_polygon": "dc_count_within_urban_center_polygon",
    "host_nearest_same_country_within_10km": "dc_count_nearest_within_10km",
    "host_nearest_same_country_within_25km": "dc_count_nearest_within_25km",
    "host_nearest_same_country_within_50km": "dc_count_nearest_within_50km",
}

COVARIATES = {
    "log_population": "urban_center_population_2025",
    "log_area": "urban_center_area_km2",
    "log_gdp": "gdp_total_2020",
    "telecommunications_infrastructure": "critical_infrastructure_telecom_index_2020",
    "road_density": "road_density_2024",
    "maximum_warm_month_temperature": "climate_max_temperature_warmest_month_c",
    "annual_precipitation": "climate_annual_precipitation_mm",
}


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def build_spatial_masks(temp: Path, controls: pd.DataFrame) -> tuple[Path, Path, Path]:
    with rasterio.open(POPULATION) as src:
        bounds = src.bounds
        width = src.width
        height = src.height
        target_crs = src.crs

    urban = gpd.read_file(
        URBAN_GPKG,
        layer=URBAN_LAYER,
        columns=["ID_UC_G0", "geometry"],
    ).rename(columns={"ID_UC_G0": "urban_center_id"})
    urban["urban_center_id"] = urban["urban_center_id"].astype(np.int32)
    flags = controls[["urban_center_id", *[c for c in HOST_COLUMNS.values() if c]]].copy()
    urban = urban.merge(flags, on="urban_center_id", how="left", validate="one_to_one")
    for column in [c for c in HOST_COLUMNS.values() if c]:
        urban[column] = pd.to_numeric(urban[column], errors="coerce").fillna(0).astype(np.int32)
    urban = urban.to_crs(target_crs)
    urban_vectors = temp / "urban_centres.gpkg"
    urban.to_file(urban_vectors, layer="urban_centres", driver="GPKG")

    coverage_vectors = temp / "aqueduct_coverage.gpkg"
    high_vectors = temp / "aqueduct_high.gpkg"
    run(
        [
            shutil.which("ogr2ogr") or "/opt/miniconda3/bin/ogr2ogr",
            "-f",
            "GPKG",
            str(coverage_vectors),
            str(AQUEDUCT_GDB),
            "baseline_annual",
            "-where",
            "bws_cat <> -9999",
            "-t_srs",
            str(target_crs),
            "-nln",
            "aqueduct_coverage",
            "-overwrite",
        ]
    )
    run(
        [
            shutil.which("ogr2ogr") or "/opt/miniconda3/bin/ogr2ogr",
            "-f",
            "GPKG",
            str(high_vectors),
            str(AQUEDUCT_GDB),
            "baseline_annual",
            "-where",
            "bws_cat IN (3,4)",
            "-t_srs",
            str(target_crs),
            "-nln",
            "aqueduct_high",
            "-overwrite",
        ]
    )

    urban_raster = temp / "urban_center_id.tif"
    coverage_raster = temp / "aqueduct_coverage.tif"
    high_raster = temp / "aqueduct_high.tif"

    common = [
        "-te",
        str(bounds.left),
        str(bounds.bottom),
        str(bounds.right),
        str(bounds.top),
        "-ts",
        str(width),
        str(height),
        "-init",
        "0",
        "-a_nodata",
        "0",
        "-co",
        "TILED=YES",
        "-co",
        "COMPRESS=DEFLATE",
        "-co",
        "BIGTIFF=YES",
    ]
    gdal_rasterize = shutil.which("gdal_rasterize") or "/opt/miniconda3/bin/gdal_rasterize"
    run(
        [
            gdal_rasterize,
            "-l",
            "urban_centres",
            "-a",
            "urban_center_id",
            "-ot",
            "Int32",
            *common,
            str(urban_vectors),
            str(urban_raster),
        ]
    )
    for vectors, layer, output in (
        (coverage_vectors, "aqueduct_coverage", coverage_raster),
        (high_vectors, "aqueduct_high", high_raster),
    ):
        run(
            [
                gdal_rasterize,
                "-l",
                layer,
                "-burn",
                "1",
                "-ot",
                "Byte",
                *common,
                str(vectors),
                str(output),
            ]
        )
    return urban_raster, coverage_raster, high_raster


def pixel_population_benchmarks(
    controls: pd.DataFrame,
    urban_raster: Path,
    coverage_raster: Path,
    high_raster: Path,
) -> pd.DataFrame:
    maximum_id = int(controls["urban_center_id"].max())
    lookups: dict[str, np.ndarray] = {}
    for label, column in HOST_COLUMNS.items():
        lookup = np.zeros(maximum_id + 1, dtype=bool)
        if column is None:
            lookup[pd.to_numeric(controls["urban_center_id"]).astype(int)] = True
        else:
            ids = pd.to_numeric(
                controls.loc[pd.to_numeric(controls[column], errors="coerce").fillna(0).gt(0), "urban_center_id"]
            ).astype(int)
            lookup[ids] = True
        lookups[label] = lookup

    totals = {
        label: {"population_in_urban_polygons": 0.0, "population_with_aqueduct": 0.0, "population_high_stress": 0.0}
        for label in HOST_COLUMNS
    }
    cell_counts = {
        label: {"urban_cells": 0, "covered_cells": 0, "high_stress_cells": 0}
        for label in HOST_COLUMNS
    }

    with (
        rasterio.open(POPULATION) as pop_src,
        rasterio.open(urban_raster) as urban_src,
        rasterio.open(coverage_raster) as coverage_src,
        rasterio.open(high_raster) as high_src,
    ):
        for other in (urban_src, coverage_src, high_src):
            if (
                other.width != pop_src.width
                or other.height != pop_src.height
                or other.transform != pop_src.transform
                or other.crs != pop_src.crs
            ):
                raise RuntimeError("Raster masks are not aligned with GHS-POP")

        for _, window in pop_src.block_windows(1):
            population = pop_src.read(1, window=window)
            urban_id = urban_src.read(1, window=window)
            coverage = coverage_src.read(1, window=window).astype(bool)
            high = high_src.read(1, window=window).astype(bool)
            populated = np.isfinite(population) & (population > 0)
            urban_valid = (urban_id > 0) & (urban_id <= maximum_id)
            for label, lookup in lookups.items():
                selected = populated & urban_valid & lookup[np.clip(urban_id, 0, maximum_id)]
                covered = selected & coverage
                stressed = covered & high
                totals[label]["population_in_urban_polygons"] += float(population[selected].sum(dtype=np.float64))
                totals[label]["population_with_aqueduct"] += float(population[covered].sum(dtype=np.float64))
                totals[label]["population_high_stress"] += float(population[stressed].sum(dtype=np.float64))
                cell_counts[label]["urban_cells"] += int(selected.sum())
                cell_counts[label]["covered_cells"] += int(covered.sum())
                cell_counts[label]["high_stress_cells"] += int(stressed.sum())

    rows = []
    for label, column in HOST_COLUMNS.items():
        values = totals[label]
        denominator = values["population_with_aqueduct"]
        high_population = values["population_high_stress"]
        centre_count = len(controls) if column is None else int(pd.to_numeric(controls[column], errors="coerce").fillna(0).gt(0).sum())
        rows.append(
            {
                "method": "one_kilometre_population_cells",
                "population_universe": label,
                "urban_centres": centre_count,
                **values,
                "aqueduct_population_coverage_percent": 100 * denominator / values["population_in_urban_polygons"],
                "high_stress_population_percent": 100 * high_population / denominator,
                **cell_counts[label],
            }
        )

    population = pd.to_numeric(controls["urban_center_population_2025"], errors="coerce")
    high = pd.to_numeric(controls["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce")
    for label, column in HOST_COLUMNS.items():
        selected = population.notna()
        if column is not None:
            selected &= pd.to_numeric(controls[column], errors="coerce").fillna(0).gt(0)
        covered = selected & high.notna()
        stressed = covered & high.eq(1)
        rows.append(
            {
                "method": "urban_centre_centroid_population_weighting",
                "population_universe": label,
                "urban_centres": int(selected.sum()),
                "population_in_urban_polygons": float(population[selected].sum()),
                "population_with_aqueduct": float(population[covered].sum()),
                "population_high_stress": float(population[stressed].sum()),
                "aqueduct_population_coverage_percent": 100 * float(population[covered].sum()) / float(population[selected].sum()),
                "high_stress_population_percent": 100 * float(population[stressed].sum()) / float(population[covered].sum()),
                "urban_cells": np.nan,
                "covered_cells": np.nan,
                "high_stress_cells": np.nan,
            }
        )
    result = pd.DataFrame(rows)
    pixel = result[result["method"].eq("one_kilometre_population_cells")][
        ["population_universe", "high_stress_population_percent"]
    ].rename(columns={"high_stress_population_percent": "pixel_percent"})
    centroid = result[result["method"].eq("urban_centre_centroid_population_weighting")][
        ["population_universe", "high_stress_population_percent"]
    ].rename(columns={"high_stress_population_percent": "centroid_percent"})
    difference = pixel.merge(centroid, on="population_universe")
    difference["pixel_minus_centroid_percentage_points"] = difference["pixel_percent"] - difference["centroid_percent"]
    difference.to_csv(OUT / "urban_population_pixel_vs_centroid.csv", index=False)
    return result


def validate_rasterized_aqueduct_at_centroids(
    controls: pd.DataFrame,
    coverage_raster: Path,
    high_raster: Path,
) -> pd.DataFrame:
    """Compare rasterized Aqueduct classes with the original vector point join."""
    with rasterio.open(coverage_raster) as coverage_src, rasterio.open(high_raster) as high_src:
        transformer = Transformer.from_crs("EPSG:4326", coverage_src.crs, always_xy=True)
        x, y = transformer.transform(
            pd.to_numeric(controls["longitude"], errors="coerce").to_numpy(float),
            pd.to_numeric(controls["latitude"], errors="coerce").to_numpy(float),
        )
        coordinates = list(zip(x, y))
        raster_coverage = np.array([value[0] for value in coverage_src.sample(coordinates)], dtype=float)
        raster_high = np.array([value[0] for value in high_src.sample(coordinates)], dtype=float)

    vector_high = pd.to_numeric(
        controls["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce"
    ).to_numpy(float)
    vector_valid = np.isfinite(vector_high)
    coverage_match = (~vector_valid & (raster_coverage == 0)) | (vector_valid & (raster_coverage == 1))
    high_comparable = vector_valid & (raster_coverage == 1)
    high_match = np.zeros(len(controls), dtype=bool)
    high_match[high_comparable] = raster_high[high_comparable] == vector_high[high_comparable]
    rows = [
        {
            "check": "Aqueduct coverage at urban-centre centroids",
            "comparable_centres": len(controls),
            "matching_centres": int(coverage_match.sum()),
            "agreement_percent": 100 * float(coverage_match.mean()),
        },
        {
            "check": "High-stress class at covered urban-centre centroids",
            "comparable_centres": int(high_comparable.sum()),
            "matching_centres": int(high_match[high_comparable].sum()),
            "agreement_percent": 100 * float(high_match[high_comparable].mean()),
        },
    ]
    return pd.DataFrame(rows)


def smd(host: np.ndarray, control: np.ndarray) -> float:
    pooled = math.sqrt((float(np.var(host, ddof=1)) + float(np.var(control, ddof=1))) / 2)
    if pooled == 0:
        return 0.0
    return (float(np.mean(host)) - float(np.mean(control))) / pooled


def country_bootstrap(pairs: pd.DataFrame, seed: int) -> tuple[float, float]:
    grouped = pairs.groupby("country")["outcome_difference"].agg(["sum", "count"]).to_numpy(float)
    rng = np.random.default_rng(seed)
    estimates = np.empty(BOOTSTRAP_REPS)
    for index in range(BOOTSTRAP_REPS):
        selected = grouped[rng.integers(0, len(grouped), len(grouped))].sum(axis=0)
        estimates[index] = selected[0] / selected[1]
    low, high = np.quantile(estimates, [0.025, 0.975])
    return 100 * float(low), 100 * float(high)


def prepare_matching_data(
    controls: pd.DataFrame,
    host_column: str = "dc_count_nearest_within_25km",
) -> pd.DataFrame:
    work = pd.DataFrame(
        {
            "urban_center_id": pd.to_numeric(controls["urban_center_id"], errors="coerce"),
            "country": controls["country"].astype(str),
            "host": pd.to_numeric(controls[host_column], errors="coerce").fillna(0).gt(0),
            "high": pd.to_numeric(controls["aqueduct_high_or_extremely_high_water_stress_flag"], errors="coerce"),
        }
    )
    for target, source in COVARIATES.items():
        values = pd.to_numeric(controls[source], errors="coerce")
        if target.startswith("log_"):
            values = np.log1p(values.clip(lower=0))
        work[target] = values
    return work.dropna().reset_index(drop=True)


def match_within_country(
    work: pd.DataFrame,
    standardization: str,
    caliper: float | None,
) -> pd.DataFrame:
    covariates = list(COVARIATES)
    standardized = work.copy()
    if standardization == "global":
        for column in covariates:
            sd = standardized[column].std()
            standardized[column] = (standardized[column] - standardized[column].mean()) / sd if sd > 0 else 0.0
    elif standardization != "within_country":
        raise ValueError(standardization)

    rows = []
    for country, group in standardized.groupby("country", sort=False):
        original_group = work.loc[group.index]
        hosts = group[group["host"]]
        controls = group[~group["host"]]
        if hosts.empty or controls.empty:
            continue
        if standardization == "within_country":
            local = group.copy()
            for column in covariates:
                sd = local[column].std()
                local[column] = (local[column] - local[column].mean()) / sd if sd > 0 else 0.0
            hosts = local[local["host"]]
            controls = local[~local["host"]]
        nearest = NearestNeighbors(n_neighbors=1).fit(controls[covariates])
        distances, positions = nearest.kneighbors(hosts[covariates], return_distance=True)
        chosen = controls.iloc[positions[:, 0]]
        for host_index, control_index, distance in zip(hosts.index, chosen.index, distances[:, 0]):
            if caliper is not None and float(distance) > caliper:
                continue
            host_raw = original_group.loc[host_index]
            control_raw = original_group.loc[control_index]
            row = {
                "country": country,
                "host_id": int(host_raw["urban_center_id"]),
                "control_id": int(control_raw["urban_center_id"]),
                "distance": float(distance),
                "host_high": float(host_raw["high"]),
                "control_high": float(control_raw["high"]),
                "outcome_difference": float(host_raw["high"] - control_raw["high"]),
            }
            for column in covariates:
                row[f"host_{column}"] = float(host_raw[column])
                row[f"control_{column}"] = float(control_raw[column])
            rows.append(row)
    return pd.DataFrame(rows)


def matching_audit(controls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = prepare_matching_data(controls)
    specifications = [
        ("published_global_standardization", "global", None),
        ("within_country_standardization", "within_country", None),
        ("within_country_caliper_3", "within_country", 3.0),
        ("within_country_caliper_2", "within_country", 2.0),
        ("within_country_caliper_1p8", "within_country", 1.8),
    ]
    summaries = []
    balances = []
    covariates = list(COVARIATES)
    eligible_countries = work.groupby("country")["host"].agg(["sum", "count"])
    eligible = eligible_countries[(eligible_countries["sum"] > 0) & (eligible_countries["sum"] < eligible_countries["count"])].index
    before = work[work["country"].isin(eligible)]

    for spec_index, (label, standardization, caliper) in enumerate(specifications):
        pairs = match_within_country(work, standardization, caliper)
        if pairs.empty:
            raise RuntimeError(f"No matched pairs for {label}")
        low, high = country_bootstrap(pairs, SEED + spec_index)
        control_reuse = pairs["control_id"].value_counts()
        summaries.append(
            {
                "specification": label,
                "standardization": standardization,
                "caliper": caliper,
                "matched_pairs": len(pairs),
                "countries": pairs["country"].nunique(),
                "unique_controls": pairs["control_id"].nunique(),
                "control_reuse_median": float(control_reuse.median()),
                "control_reuse_p95": float(control_reuse.quantile(0.95)),
                "control_reuse_max": int(control_reuse.max()),
                "match_distance_median": float(pairs["distance"].median()),
                "match_distance_p95": float(pairs["distance"].quantile(0.95)),
                "host_high_stress_percent": 100 * float(pairs["host_high"].mean()),
                "control_high_stress_percent": 100 * float(pairs["control_high"].mean()),
                "difference_percentage_points": 100 * float(pairs["outcome_difference"].mean()),
                "country_bootstrap_ci95_low": low,
                "country_bootstrap_ci95_high": high,
            }
        )
        for column in covariates:
            before_host = before.loc[before["host"], column].to_numpy(float)
            before_control = before.loc[~before["host"], column].to_numpy(float)
            after_host = pairs[f"host_{column}"].to_numpy(float)
            after_control = pairs[f"control_{column}"].to_numpy(float)
            balances.append(
                {
                    "specification": label,
                    "covariate": column,
                    "smd_before_matching": smd(before_host, before_control),
                    "smd_after_matching": smd(after_host, after_control),
                    "absolute_smd_after_matching": abs(smd(after_host, after_control)),
                }
            )
    return pd.DataFrame(summaries), pd.DataFrame(balances)


def balanced_matching_across_host_definitions(controls: pd.DataFrame) -> pd.DataFrame:
    definitions = {
        "inside urban-centre polygon": "dc_count_within_urban_center_polygon",
        "nearest same-country centre within 10 km": "dc_count_nearest_within_10km",
        "nearest same-country centre within 25 km": "dc_count_nearest_within_25km",
        "nearest same-country centre within 50 km": "dc_count_nearest_within_50km",
    }
    rows = []
    for index, (definition, column) in enumerate(definitions.items()):
        work = prepare_matching_data(controls, host_column=column)
        pairs = match_within_country(work, "within_country", 1.8)
        low, high = country_bootstrap(pairs, SEED + 500 + index)
        covariate_smds = {
            covariate: abs(
                smd(
                    pairs[f"host_{covariate}"].to_numpy(float),
                    pairs[f"control_{covariate}"].to_numpy(float),
                )
            )
            for covariate in COVARIATES
        }
        reuse = pairs["control_id"].value_counts()
        rows.append(
            {
                "host_definition": definition,
                "matched_pairs": len(pairs),
                "countries": pairs["country"].nunique(),
                "unique_controls": pairs["control_id"].nunique(),
                "maximum_absolute_smd": max(covariate_smds.values()),
                "host_high_stress_percent": 100 * float(pairs["host_high"].mean()),
                "control_high_stress_percent": 100 * float(pairs["control_high"].mean()),
                "difference_percentage_points": 100 * float(pairs["outcome_difference"].mean()),
                "country_bootstrap_ci95_low": low,
                "country_bootstrap_ci95_high": high,
                "maximum_control_reuse": int(reuse.max()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    controls = pd.read_parquet(URBAN_CONTROLS)
    if len(controls) != 11_422 or controls["urban_center_id"].nunique() != 11_422:
        raise RuntimeError("Unexpected GHS urban-centre control table")

    with tempfile.TemporaryDirectory(prefix="urban_benchmark_", dir="/private/tmp") as directory:
        urban_raster, coverage_raster, high_raster = build_spatial_masks(Path(directory), controls)
        raster_validation = validate_rasterized_aqueduct_at_centroids(
            controls,
            coverage_raster,
            high_raster,
        )
        population_results = pixel_population_benchmarks(
            controls,
            urban_raster,
            coverage_raster,
            high_raster,
        )

    matching_summary, matching_balance = matching_audit(controls)
    host_definition_sensitivity = balanced_matching_across_host_definitions(controls)
    population_results.to_csv(OUT / "urban_population_benchmark.csv", index=False)
    raster_validation.to_csv(OUT / "urban_centroid_rasterization_validation.csv", index=False)
    matching_summary.to_csv(OUT / "host_city_matching_sensitivity.csv", index=False)
    matching_balance.to_csv(OUT / "host_city_matching_balance.csv", index=False)
    host_definition_sensitivity.to_csv(
        OUT / "host_city_balanced_matching_by_definition.csv",
        index=False,
    )

    pixel_global = population_results.loc[
        population_results["method"].eq("one_kilometre_population_cells")
        & population_results["population_universe"].eq("all_urban_centres")
    ].iloc[0]
    centroid_global = population_results.loc[
        population_results["method"].eq("urban_centre_centroid_population_weighting")
        & population_results["population_universe"].eq("all_urban_centres")
    ].iloc[0]
    published = matching_summary.loc[
        matching_summary["specification"].eq("published_global_standardization")
    ].iloc[0]
    balance_published = matching_balance.loc[
        matching_balance["specification"].eq("published_global_standardization")
    ]
    summary = {
        "analysis_date": "2026-10-28",
        "frozen_inputs_modified": False,
        "pixel_global_urban_population_with_aqueduct": float(pixel_global["population_with_aqueduct"]),
        "pixel_global_urban_population_high_stress": float(pixel_global["population_high_stress"]),
        "pixel_global_high_stress_percent": float(pixel_global["high_stress_population_percent"]),
        "centroid_global_high_stress_percent": float(centroid_global["high_stress_population_percent"]),
        "pixel_minus_centroid_percentage_points": float(
            pixel_global["high_stress_population_percent"]
            - centroid_global["high_stress_population_percent"]
        ),
        "urban_population_raster_minus_ucdb_attribute": float(
            pixel_global["population_in_urban_polygons"]
            - centroid_global["population_in_urban_polygons"]
        ),
        "rasterized_high_stress_centroid_agreement_percent": float(
            raster_validation.loc[
                raster_validation["check"].eq("High-stress class at covered urban-centre centroids"),
                "agreement_percent",
            ].iloc[0]
        ),
        "published_matching_difference_percentage_points": float(published["difference_percentage_points"]),
        "published_matching_ci95": [
            float(published["country_bootstrap_ci95_low"]),
            float(published["country_bootstrap_ci95_high"]),
        ],
        "published_matching_max_absolute_smd": float(balance_published["absolute_smd_after_matching"].max()),
        "published_matching_unique_controls": int(published["unique_controls"]),
        "published_matching_max_control_reuse": int(published["control_reuse_max"]),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nPopulation benchmark")
    print(population_results.to_string(index=False))
    print("\nRasterization validation")
    print(raster_validation.to_string(index=False))
    print("\nMatching sensitivity")
    print(matching_summary.to_string(index=False))
    print("\nMatching balance")
    print(matching_balance.to_string(index=False))
    print("\nBalanced matching across host definitions")
    print(host_definition_sensitivity.to_string(index=False))


if __name__ == "__main__":
    main()
