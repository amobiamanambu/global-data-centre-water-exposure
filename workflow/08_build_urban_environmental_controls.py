#!/usr/bin/env python3
"""Build an environmental comparison dataset for all GHSL urban centres."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
GPKG = ROOT / "data/raw/facility_sources/enrichment/raw/ghsl_ucdb/extracted/GHS_UCDB_GLOBE_R2024A.gpkg"
FACILITIES_CSV = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4/Freeze_updated_v4_entities_11438.csv"
OUTPUT = ROOT / "data/raw/facility_sources/enrichment/work/ghsl_urban_centres_environmental_controls.parquet"
ENRICHMENT_SCRIPT = ROOT / "data/raw/facility_sources/enrichment/build_analysis_ready_enrichment.py"

GENERAL_LAYER = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"
INFRA_LAYER = "GHSL_UCDB_THEME_INFRASTRUCTURES_GLOBE_R2024A"
SOCIO_LAYER = "GHSL_UCDB_THEME_SOCIOECONOMIC_GLOBE_R2024A"
CENTROID_LAYER = "UC_centroids"


COUNTRY_ALIASES = {
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Cape Verde": "Cabo Verde",
    "Congo (Dem. Rep.)": "Democratic Republic of the Congo",
    "Congo (Rep.)": "Republic of the Congo",
    "Czech Republic": "Czechia",
    "Côte d’Ivoire": "Côte d'Ivoire",
    "Hong Kong": "China",
    "Macau": "China",
    "Guam": "United States",
    "Northern Mariana Islands": "United States",
    "Myanmar (Burma)": "Myanmar",
    "Trinidad & Tobago": "Trinidad and Tobago",
    "Isle of Man": "United Kingdom",
    "St Barthelemy": "France",
    "Mexico": "México",
}


def repair_mojibake(value):
    if not isinstance(value, str) or "Ã" not in value:
        return value
    try:
        return value.encode("latin1").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value


def load_enrichment_module():
    spec = importlib.util.spec_from_file_location("dc_enrichment", ENRICHMENT_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    general_columns = [
        "ID_UC_G0",
        "GC_UCN_MAI_2025",
        "GC_CNT_GAD_2025",
        "GC_UCA_KM2_2025",
        "GC_POP_TOT_2025",
        "GC_DEV_WIG_2025",
        "GC_DEV_USR_2025",
        "geometry",
    ]
    general = gpd.read_file(GPKG, layer=GENERAL_LAYER, columns=general_columns)
    general["GC_CNT_GAD_2025"] = general["GC_CNT_GAD_2025"].map(repair_mojibake)
    general["GC_UCN_MAI_2025"] = general["GC_UCN_MAI_2025"].map(repair_mojibake)

    centroids = gpd.read_file(GPKG, layer=CENTROID_LAYER, columns=["ID_UC_G0", "geometry"])
    centroids = centroids.to_crs(4326)
    centroids["longitude"] = centroids.geometry.x
    centroids["latitude"] = centroids.geometry.y

    attributes = general.drop(columns="geometry").copy()
    controls = centroids.merge(attributes, on="ID_UC_G0", how="left", validate="one_to_one")
    controls = controls.rename(
        columns={
            "ID_UC_G0": "urban_center_id",
            "GC_UCN_MAI_2025": "urban_center_name",
            "GC_CNT_GAD_2025": "country",
            "GC_UCA_KM2_2025": "urban_center_area_km2",
            "GC_POP_TOT_2025": "urban_center_population_2025",
            "GC_DEV_WIG_2025": "world_bank_income_group",
            "GC_DEV_USR_2025": "world_region",
        }
    )
    controls["record_id"] = controls["urban_center_id"].map(lambda x: f"GHSL-UC-{int(x):05d}")

    infra = gpd.read_file(
        GPKG,
        layer=INFRA_LAYER,
        columns=["ID_UC_G0", "IN_CIS_ENE_2020", "IN_CIS_TEL_2020", "IN_CIS_ALL_2020", "IN_ROA_DEN_2024"],
        ignore_geometry=True,
    ).rename(
        columns={
            "ID_UC_G0": "urban_center_id",
            "IN_CIS_ENE_2020": "critical_infrastructure_energy_index_2020",
            "IN_CIS_TEL_2020": "critical_infrastructure_telecom_index_2020",
            "IN_CIS_ALL_2020": "critical_infrastructure_total_index_2020",
            "IN_ROA_DEN_2024": "road_density_2024",
        }
    )
    socio = gpd.read_file(
        GPKG,
        layer=SOCIO_LAYER,
        columns=["ID_UC_G0", "SC_GDP_AVG_2020", "SC_GDP_SUM_2020", "SC_SEC_HDI_2020"],
        ignore_geometry=True,
    ).rename(
        columns={
            "ID_UC_G0": "urban_center_id",
            "SC_GDP_AVG_2020": "gdp_average_2020",
            "SC_GDP_SUM_2020": "gdp_total_2020",
            "SC_SEC_HDI_2020": "hdi_2020",
        }
    )
    controls = controls.merge(infra, on="urban_center_id", how="left", validate="one_to_one")
    controls = controls.merge(socio, on="urban_center_id", how="left", validate="one_to_one")

    facilities = pd.read_csv(FACILITIES_CSV, low_memory=False)
    facility_points = gpd.GeoDataFrame(
        facilities[["record_id", "country", "longitude", "latitude"]].copy(),
        geometry=gpd.points_from_xy(facilities["longitude"], facilities["latitude"]),
        crs=4326,
    )

    # Strict urban-centre membership from harmonized UC polygons.
    inside = gpd.sjoin(
        facility_points.to_crs(general.crs),
        general[["ID_UC_G0", "geometry"]],
        how="left",
        predicate="within",
    ).drop_duplicates("record_id")
    inside_counts = inside["ID_UC_G0"].value_counts().rename("dc_count_within_urban_center_polygon")
    controls = controls.merge(inside_counts, left_on="urban_center_id", right_index=True, how="left")
    controls["dc_count_within_urban_center_polygon"] = controls["dc_count_within_urban_center_polygon"].fillna(0).astype(int)

    # Nearest same-country urban centre, used only for explicit distance sensitivities.
    facilities["country_match"] = facilities["country"].replace(COUNTRY_ALIASES)
    facilities["country_match"] = facilities["country_match"].map(repair_mojibake)
    controls["country_match"] = controls["country"].map(repair_mojibake)
    assignments = []
    for country, group in facilities.groupby("country_match"):
        candidates = controls.loc[controls["country_match"].eq(country)]
        if candidates.empty:
            continue
        tree = BallTree(
            np.radians(candidates[["latitude", "longitude"]].to_numpy(float)),
            metric="haversine",
        )
        distances, indices = tree.query(
            np.radians(group[["latitude", "longitude"]].to_numpy(float)), k=1
        )
        matched = pd.DataFrame(
            {
                "record_id": group["record_id"].to_numpy(),
                "urban_center_id": candidates.iloc[indices[:, 0]]["urban_center_id"].to_numpy(),
                "distance_km": distances[:, 0] * 6371.0088,
            }
        )
        assignments.append(matched)
    nearest = pd.concat(assignments, ignore_index=True)
    for radius in (10, 25, 50):
        counts = (
            nearest.loc[nearest["distance_km"] <= radius, "urban_center_id"]
            .value_counts()
            .rename(f"dc_count_nearest_within_{radius}km")
        )
        controls = controls.merge(counts, left_on="urban_center_id", right_index=True, how="left")
        controls[f"dc_count_nearest_within_{radius}km"] = controls[
            f"dc_count_nearest_within_{radius}km"
        ].fillna(0).astype(int)

    enrichment = load_enrichment_module()
    base = controls[["record_id", "longitude", "latitude"]].copy()
    aqueduct, _ = enrichment.aqueduct_annual_join(base)
    monthly = enrichment.aqueduct_monthly_features(aqueduct["aqueduct_pfaf_id"])
    worldclim = enrichment.worldclim_features(base)
    grace = enrichment.grace_features(base)
    controls = pd.concat(
        [
            controls.drop(columns="geometry").reset_index(drop=True),
            aqueduct.reset_index(drop=True),
            monthly.reset_index(drop=True),
            worldclim.reset_index(drop=True),
            grace.reset_index(drop=True),
        ],
        axis=1,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    controls.to_parquet(OUTPUT, index=False)
    print(f"WROTE {OUTPUT}")
    print("ROWS", len(controls), "COLUMNS", len(controls.columns))
    print("POLYGON_HOST_CITIES", int((controls["dc_count_within_urban_center_polygon"] > 0).sum()))
    for radius in (10, 25, 50):
        column = f"dc_count_nearest_within_{radius}km"
        print(column.upper(), int((controls[column] > 0).sum()), int(controls[column].sum()))
    print("AQUEDUCT_MISSING", int(controls["aqueduct_baseline_water_stress_score"].isna().sum()))
    print("GRACE_MISSING", int(controls["grace_tws_trend_cm_per_year_2002_2026"].isna().sum()))


if __name__ == "__main__":
    main()
