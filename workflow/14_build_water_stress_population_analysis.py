#!/usr/bin/env python3
"""Build the ensemble-primary Nature Water analytical tables.

This script reads the immutable China-corrected Freeze_updated_v4 facility layer
and writes a new analytical package. It does not modify any earlier freeze. The primary
storage definition is agreement by at least two of CSR, GSFC and JPL over the
common period using seasonal HAC(12) inference.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex-mpl-nature-water")

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from scipy.stats import fisher_exact
from shapely.geometry import mapping
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
BASE = ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595"
V4 = BASE / "Freeze_updated_v4"
DATA = V4 / "Freeze_updated_v4_entities_11438.csv"
OUT = ROOT / "analysis_outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
SUPP = OUT / "supplementary"
for directory in (OUT, TABLES, FIGURES, SUPP):
    directory.mkdir(parents=True, exist_ok=True)

FUA = OUT / "data/external/GHS_FUA/GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0.gpkg"
WORLD = OUT / "data/external/ne_110m_admin_0_countries/ne_110m_admin_0_countries.shp"
POPULATION = ROOT / "data/raw/facility_sources/enrichment/raw/ghsl_population/extracted/GHS_POP_E2025_GLOBE_R2023A_54009_1000_V1_0.tif"
AQUEDUCT = ROOT / "data/raw/facility_sources/enrichment/raw/aqueduct/extracted/Aqueduct40_waterrisk_download_Y2023M07D05/GDB/Aq40_Y2023D07M05.gdb"
MONTHLY_AQUEDUCT = ROOT / "data/raw/facility_sources/enrichment/raw/aqueduct/extracted/Aqueduct40_waterrisk_download_Y2023M07D05/CVS/Aqueduct40_baseline_monthly_y2023m07d05.csv"
LAND_AWARE_GRACE = V4 / "land_aware_grace/grace_land_aware_facility_classification.csv"

PRIMARY_SIG = "common_hac12_at_least_two_significant_decline_flag"
PRIMARY_COMPOUND = "ensemble_compound_flag"
EARTH_RADIUS_KM = 6371.0088
SEED = 20261024

COLORS = {
    "ink": "#17212B",
    "muted": "#6B7280",
    "grid": "#D9DEE5",
    "water": "#2A6FBB",
    "teal": "#148F8B",
    "stress": "#E07A1F",
    "compound": "#B33A3A",
    "decline": "#6C4AA3",
    "light": "#E9EDF2",
    "darkgray": "#475569",
    "gold": "#B68A1E",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def mode_or_first(series: pd.Series):
    values = series.dropna()
    if values.empty:
        return np.nan
    mode = values.mode()
    return mode.iloc[0] if len(mode) else values.iloc[0]


def classify_at_least_two(flags: np.ndarray) -> np.ndarray:
    """Classify majority agreement while retaining indeterminate rows."""
    available = np.isfinite(flags).sum(axis=1)
    significant = np.nansum(flags, axis=1)
    missing = flags.shape[1] - available
    result = np.full(len(flags), np.nan)
    result[significant >= 2] = 1.0
    result[significant + missing < 2] = 0.0
    return result


def classify_all_three(flags: np.ndarray) -> np.ndarray:
    result = np.full(len(flags), np.nan)
    result[np.any(flags == 0, axis=1)] = 0.0
    result[np.all(flags == 1, axis=1)] = 1.0
    return result


def classify_any(flags: np.ndarray) -> np.ndarray:
    result = np.full(len(flags), np.nan)
    result[np.any(flags == 1, axis=1)] = 1.0
    result[np.all(flags == 0, axis=1)] = 0.0
    return result


def apply_land_and_monthly_corrections(d: pd.DataFrame) -> pd.DataFrame:
    """Apply the land-only storage overlay and one Aqueduct class rule."""
    if not LAND_AWARE_GRACE.exists():
        raise FileNotFoundError(
            f"Missing {LAND_AWARE_GRACE}; run analysis/run_land_aware_grace.py first"
        )
    land = pd.read_csv(LAND_AWARE_GRACE, low_memory=False)
    if set(d.entity_id) != set(land.entity_id):
        raise RuntimeError("Land-aware GRACE output does not match the 11,438-facility inventory")
    land = land.set_index("entity_id").reindex(d.entity_id)
    products = ("csr", "gsfc", "jpl")
    for product in products:
        mapping = {
            f"{product}_common_seasonal_hac12_slope_cm_per_year": f"{product}_corrected_slope_cm_per_year",
            f"{product}_common_seasonal_hac12_standard_error_cm_per_year": f"{product}_corrected_standard_error_cm_per_year",
            f"{product}_common_seasonal_hac12_p_value": f"{product}_corrected_p_value",
            f"{product}_common_seasonal_hac12_decline_flag": f"{product}_corrected_decline_flag",
            f"{product}_common_seasonal_hac12_significant_decline_flag": f"{product}_corrected_significant_decline_flag",
        }
        for target, source in mapping.items():
            d[target] = land[source].to_numpy()
        for source in (
            f"{product}_coordinate_cell_land",
            f"{product}_land_assignment",
            f"{product}_assigned_grid_latitude",
            f"{product}_assigned_grid_longitude",
            f"{product}_assignment_distance_km",
        ):
            d[source] = land[source].to_numpy()

    flags = np.column_stack([
        number(d[f"{product}_common_seasonal_hac12_significant_decline_flag"])
        for product in products
    ])
    slopes = np.column_stack([
        number(d[f"{product}_common_seasonal_hac12_slope_cm_per_year"])
        for product in products
    ])
    d[PRIMARY_SIG] = classify_at_least_two(flags)
    d["common_hac12_all_three_significant_decline_flag"] = classify_all_three(flags)
    d["common_hac12_any_product_significant_decline_flag"] = classify_any(flags)
    d["grace_products_significant_decline_count"] = np.nansum(flags, axis=1)
    d["common_hac12_three_product_mean_slope_cm_per_year"] = np.nanmean(slopes, axis=1)
    d["grace_tws_trend_cm_per_year_2002_2026"] = d["common_hac12_three_product_mean_slope_cm_per_year"]
    d["grace_tws_significant_decline_flag"] = d[PRIMARY_SIG]
    d["grace_tws_primary_product"] = "CSR, GSFC and JPL land-aware ensemble"
    d["grace_tws_primary_trend_method"] = "month fixed effects with Newey-West HAC(12); land-only cells"

    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    sig = number(d[PRIMARY_SIG])
    d[PRIMARY_COMPOUND] = np.where(
        high.notna() & sig.notna(), (high.eq(1) & sig.eq(1)).astype(float), np.nan
    )
    d["compound_high_water_stress_and_significant_tws_decline_flag"] = d[PRIMARY_COMPOUND]

    monthly_columns = ["pfaf_id"] + [
        f"bws_{month:02d}_cat" for month in range(1, 13)
    ]
    monthly = pd.read_csv(MONTHLY_AQUEDUCT, usecols=monthly_columns, low_memory=False)
    monthly["_pfaf"] = number(monthly.pfaf_id).round().astype("Int64")
    monthly = monthly.drop_duplicates("_pfaf").set_index("_pfaf")
    keys = number(d.aqueduct_pfaf_id).round().astype("Int64")
    categories = np.column_stack([
        number(keys.map(monthly[f"bws_{month:02d}_cat"]))
        for month in range(1, 13)
    ])
    valid = np.isfinite(categories) & (categories != -9999)
    monthly_high = (categories == 3) | (categories == 4)
    d["aqueduct_months_high_or_extremely_high_water_stress"] = np.where(
        valid.any(axis=1), (monthly_high & valid).sum(axis=1), np.nan
    )
    for month in range(1, 13):
        d[f"month_{month:02d}_high_or_extremely_high_water_stress_flag"] = np.where(
            valid[:, month - 1], monthly_high[:, month - 1].astype(float), np.nan
        )
    d["analysis_version"] = "Freeze_updated_v4_land_aware_2026-10-28"
    return d


def odds_ratio(table: np.ndarray) -> tuple[float, float, float, float]:
    result = fisher_exact(table)
    a, b, c, d = table.astype(float).ravel()
    log_or = math.log((a * d) / (b * c))
    se = math.sqrt(sum(1 / x for x in (a, b, c, d)))
    return float(result.statistic), math.exp(log_or - 1.96 * se), math.exp(log_or + 1.96 * se), float(result.pvalue)


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "Arial",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "axes.edgecolor": COLORS["ink"],
        "axes.linewidth": 0.7,
        "axes.labelcolor": COLORS["ink"],
        "text.color": COLORS["ink"],
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, label: str) -> None:
    ax.text(-0.08, 1.06, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")


def clean_axes(ax, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS["grid"], lw=0.55, alpha=0.8)
        ax.set_axisbelow(True)


def save_figure(fig, name: str, dpi: int = 400) -> None:
    fig.savefig(FIGURES / f"{name}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clamp_window(window: Window, width: int, height: int) -> Window | None:
    col_start = max(0, int(np.floor(window.col_off)))
    row_start = max(0, int(np.floor(window.row_off)))
    col_stop = min(width, int(np.ceil(window.col_off + window.width)))
    row_stop = min(height, int(np.ceil(window.row_off + window.height)))
    if col_stop <= col_start or row_stop <= row_start:
        return None
    return Window(col_start, row_start, col_stop - col_start, row_stop - row_start)


def population_in_geometry(dataset: rasterio.io.DatasetReader, geometry) -> tuple[float, int]:
    if geometry is None or geometry.is_empty:
        return 0.0, 0
    window = clamp_window(from_bounds(*geometry.bounds, transform=dataset.transform), dataset.width, dataset.height)
    if window is None:
        return 0.0, 0
    values = dataset.read(1, window=window, masked=False)
    inside = geometry_mask(
        [mapping(geometry)], out_shape=values.shape,
        transform=dataset.window_transform(window), invert=True, all_touched=False,
    )
    valid = inside & np.isfinite(values) & (values >= 0)
    return float(values[valid].sum(dtype=np.float64)), int(valid.sum())


def load_catchments(ids: set[str], target_crs) -> gpd.GeoDataFrame:
    catchments = gpd.read_file(
        AQUEDUCT, layer="baseline_annual",
        columns=["string_id", "gid_0", "name_0", "area_km2", "bws_cat", "bws_score", "geometry"],
    )
    catchments = catchments.loc[catchments.string_id.astype(str).isin(ids)].copy()
    catchments = catchments.sort_values("area_km2").drop_duplicates("string_id")
    return catchments.to_crs(target_crs)


def population_scenario(exposed: pd.DataFrame, catchments: gpd.GeoDataFrame, dataset, radius_km: float | None):
    lookup = catchments.set_index("string_id")
    points = gpd.GeoDataFrame(
        exposed[["entity_id", "aqueduct_string_id", "country", "continent", "longitude", "latitude", "campus_id"]].copy(),
        geometry=gpd.points_from_xy(exposed.longitude, exposed.latitude), crs=4326,
    ).to_crs(dataset.crs)
    rows, geometries = [], []
    for catchment_id, group in points.groupby("aqueduct_string_id"):
        if str(catchment_id) not in lookup.index:
            continue
        source = lookup.loc[str(catchment_id)]
        if radius_km is None:
            target = source.geometry
        else:
            target = unary_union([g.buffer(radius_km * 1000) for g in group.geometry]).intersection(source.geometry)
        if target is None or target.is_empty:
            continue
        population, cells = population_in_geometry(dataset, target)
        geometries.append(target)
        rows.append({
            "aqueduct_string_id": str(catchment_id),
            "aqueduct_country_name": source.name_0,
            "representative_country": mode_or_first(group.country),
            "representative_continent": mode_or_first(group.continent),
            "compound_entities": int(group.entity_id.nunique()),
            "compound_campuses": int(group.campus_id.nunique()),
            "population_2025": population,
            "population_grid_cells": cells,
            "radius_km": radius_km,
        })
    details = pd.DataFrame(rows)
    total, cells = population_in_geometry(dataset, unary_union(geometries))
    return {
        "radius_km": radius_km,
        "population_2025": total,
        "population_grid_cells": cells,
        "unique_catchments": int(len(details)),
        "aqueduct_spatial_units": int(len(details)),
        "compound_entities": int(exposed.entity_id.nunique()),
        "compound_campuses": int(exposed.campus_id.nunique()),
    }, details


def assign_campuses_once(details: pd.DataFrame, exposed: pd.DataFrame) -> pd.DataFrame:
    """Assign a cross-boundary campus once in spatial-unit summaries."""
    membership = (
        exposed.groupby(["campus_id", "aqueduct_string_id"], as_index=False)
        .size()
        .rename(columns={"size": "compound_facilities_in_unit"})
    )
    unit_population = details.set_index("aqueduct_string_id")["population_2025"]
    membership["unit_population_2025"] = (
        membership.aqueduct_string_id.map(unit_population).fillna(0)
    )
    primary = (
        membership.sort_values(
            ["campus_id", "compound_facilities_in_unit", "unit_population_2025", "aqueduct_string_id"],
            ascending=[True, False, False, True],
        )
        .drop_duplicates("campus_id")
    )
    counts = primary.aqueduct_string_id.value_counts()
    result = details.copy()
    result["campus_unit_memberships"] = result["compound_campuses"]
    result["compound_campuses"] = result.aqueduct_string_id.map(counts).fillna(0).astype(int)
    result["aqueduct_spatial_unit_id"] = result.aqueduct_string_id
    return result


def make_primary_tables(d: pd.DataFrame):
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    sig = number(d[PRIMARY_SIG])
    compound = pd.Series(np.nan, index=d.index, dtype=float)
    valid = high.notna() & sig.notna()
    compound.loc[valid] = (high.loc[valid].eq(1) & sig.loc[valid].eq(1)).astype(float)
    d[PRIMARY_COMPOUND] = compound

    exposure = pd.DataFrame([
        ["High or extremely high annual water stress", int(high.eq(1).sum()), int(high.notna().sum()), 100 * high.mean()],
        ["Significant storage decline in at least two GRACE products", int(sig.eq(1).sum()), int(sig.notna().sum()), 100 * sig.mean()],
        ["High stress and ensemble storage decline", int(compound.eq(1).sum()), int(compound.notna().sum()), 100 * compound.mean()],
    ], columns=["measure", "count", "denominator", "percent"])
    exposure.to_csv(TABLES / "primary_exposure_summary.csv", index=False)

    table = np.array([
        [int((high.eq(1) & sig.eq(1) & valid).sum()), int((high.eq(1) & sig.eq(0) & valid).sum())],
        [int((high.eq(0) & sig.eq(1) & valid).sum()), int((high.eq(0) & sig.eq(0) & valid).sum())],
    ])
    entity_or = odds_ratio(table)
    association = {
        "contingency_table": table.tolist(),
        "odds_ratio": entity_or[0], "ci95_low": entity_or[1], "ci95_high": entity_or[2], "p_value": entity_or[3],
        "decline_percent_high_stress": 100 * sig[high.eq(1)].mean(),
        "decline_percent_other": 100 * sig[high.eq(0)].mean(),
    }
    association["risk_ratio"] = association["decline_percent_high_stress"] / association["decline_percent_other"]
    return exposure, association


def make_campuses(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    for column in (
        "aqueduct_high_or_extremely_high_water_stress_flag",
        PRIMARY_SIG,
        PRIMARY_COMPOUND,
        "expanded_stored_or_megawattlas_or_dcx_mw",
    ):
        d[column] = number(d[column])
    coords = np.radians(d[["latitude", "longitude"]].astype(float).to_numpy())
    labels = DBSCAN(
        eps=1.0 / EARTH_RADIUS_KM, min_samples=1, metric="haversine", algorithm="ball_tree"
    ).fit_predict(coords)
    d["campus_id"] = [f"CAMPUS-{x:05d}" for x in labels]
    grouped = d.groupby("campus_id", as_index=False).agg(
        entity_count=("entity_id", "size"),
        latitude=("latitude", "mean"), longitude=("longitude", "mean"),
        country=("country", mode_or_first), continent=("continent", mode_or_first), city=("city", mode_or_first),
        high_mean=("aqueduct_high_or_extremely_high_water_stress_flag", "mean"),
        sig_mean=(PRIMARY_SIG, "mean"), compound_mean=(PRIMARY_COMPOUND, "mean"),
        satellite_ready_entities=("spatial_tier", lambda s: int(s.eq("satellite_ready").sum())),
        reported_capacity_mw=("expanded_stored_or_megawattlas_or_dcx_mw", lambda s: number(s).sum(min_count=1)),
    )
    grouped["high_flag"] = np.where(grouped.high_mean.notna(), (grouped.high_mean >= 0.5).astype(int), np.nan)
    grouped["sig_flag"] = np.where(grouped.sig_mean.notna(), (grouped.sig_mean >= 0.5).astype(int), np.nan)
    grouped["compound_flag"] = np.where(grouped.compound_mean.notna(), (grouped.compound_mean >= 0.5).astype(int), np.nan)
    mixed = d.groupby("campus_id").agg(
        high_unique=("aqueduct_high_or_extremely_high_water_stress_flag", lambda s: number(s).dropna().nunique()),
        sig_unique=(PRIMARY_SIG, lambda s: number(s).dropna().nunique()),
        compound_unique=(PRIMARY_COMPOUND, lambda s: number(s).dropna().nunique()),
    ).reset_index()
    grouped = grouped.merge(mixed, on="campus_id", how="left", validate="one_to_one")
    d.to_csv(TABLES / "analysis_entities_with_ensemble_and_campus.csv", index=False)
    grouped.to_csv(TABLES / "campus_units_1km.csv", index=False)
    return d, grouped


def assign_fua(campuses: pd.DataFrame) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    fua = gpd.read_file(FUA)
    points = gpd.GeoDataFrame(campuses.copy(), geometry=gpd.points_from_xy(campuses.longitude, campuses.latitude), crs=4326).to_crs(fua.crs)
    aliases = {
        "unitedstatesofamerica": "unitedstates", "russianfederation": "russia",
        "republicofkorea": "southkorea", "korearepublicof": "southkorea",
        "czechrepublic": "czechia", "hongkong": "china", "macao": "china",
    }
    normalize = lambda value: aliases.get(re.sub(r"[^a-z0-9]", "", str(value).lower()), re.sub(r"[^a-z0-9]", "", str(value).lower()))
    points["country_key"] = points.country.map(normalize)
    fua["fua_country_key"] = fua.Cntry_name.map(normalize)
    joined = gpd.sjoin(points, fua[["eFUA_ID", "eFUA_name", "Cntry_name", "fua_country_key", "FUA_p_2015", "UC_num", "geometry"]], how="left", predicate="within")
    joined = joined.sort_values(["campus_id", "FUA_p_2015"], ascending=[True, False]).drop_duplicates("campus_id")
    mismatch = joined.eFUA_ID.notna() & joined.country_key.ne(joined.fua_country_key)
    joined.loc[mismatch, ["eFUA_ID", "eFUA_name", "Cntry_name", "fua_country_key", "FUA_p_2015", "UC_num", "index_right"]] = np.nan
    joined["inside_country_matched_fua"] = joined.eFUA_ID.notna()
    missing = joined.eFUA_ID.isna()
    if missing.any():
        nearest_parts = []
        for country_key, group in points.loc[missing].groupby("country_key"):
            candidates = fua.loc[fua.fua_country_key.eq(country_key), ["eFUA_ID", "eFUA_name", "Cntry_name", "fua_country_key", "FUA_p_2015", "UC_num", "geometry"]]
            if candidates.empty:
                continue
            nearest_parts.append(gpd.sjoin_nearest(
                group[["campus_id", "geometry"]], candidates, how="left",
                max_distance=25000, distance_col="fua_distance_m",
            ))
        nearest = pd.concat(nearest_parts, ignore_index=True) if nearest_parts else pd.DataFrame(columns=["campus_id"])
        nearest = nearest.sort_values(["campus_id", "fua_distance_m"]).drop_duplicates("campus_id")
        for col in ["eFUA_ID", "eFUA_name", "Cntry_name", "FUA_p_2015", "UC_num"]:
            mapping_col = nearest.set_index("campus_id")[col]
            joined.loc[missing, col] = joined.loc[missing, "campus_id"].map(mapping_col)
        dist_map = nearest.set_index("campus_id")["fua_distance_m"]
        joined.loc[missing, "fua_distance_m"] = joined.loc[missing, "campus_id"].map(dist_map)
    joined["fua_assignment"] = np.where(joined.inside_country_matched_fua, "inside FUA", np.where(joined.eFUA_ID.notna(), "nearest same-country FUA within 25 km", "unassigned"))
    name_map = {"Delhi [New Delhi]": "Delhi", "Frankfurt am Main": "Frankfurt Rhine-Main"}
    joined["hub_name"] = joined.eFUA_name.replace(name_map)
    joined["hub_country"] = joined.Cntry_name.astype("string").str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True)
    out = pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
    out.to_csv(TABLES / "campus_fua_assignments.csv", index=False)
    return out, fua


def make_fua_rankings(campus_fua: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    assigned = campus_fua.dropna(subset=["eFUA_ID"]).copy()
    rankings = assigned.groupby(["eFUA_ID", "eFUA_name", "Cntry_name"], as_index=False).agg(
        all_campuses=("campus_id", "nunique"),
        compound_campuses=("compound_flag", lambda s: int(number(s).eq(1).sum())),
        high_stress_campuses=("high_flag", lambda s: int(number(s).eq(1).sum())),
        storage_decline_campuses=("sig_flag", lambda s: int(number(s).eq(1).sum())),
        raw_entities=("entity_count", "sum"),
        FUA_population_2015=("FUA_p_2015", "max"),
        urban_centres_in_fua=("UC_num", "max"),
        longitude=("longitude", "mean"), latitude=("latitude", "mean"),
    )
    rankings["compound_percent"] = 100 * rankings.compound_campuses / rankings.all_campuses
    rankings["hub_name"] = rankings.eFUA_name.replace({"Delhi [New Delhi]": "Delhi", "Frankfurt am Main": "Frankfurt Rhine-Main"})
    rankings["hub_country"] = rankings.Cntry_name.astype("string").str.replace(r"(?<=[a-z])(?=[A-Z])", " ", regex=True)
    us_tijuana = rankings.eFUA_name.eq("Tijuana") & rankings.hub_country.eq("United States")
    rankings.loc[us_tijuana, "hub_name"] = "San Diego"
    rankings = rankings.sort_values(["compound_campuses", "all_campuses", "FUA_population_2015"], ascending=[False, False, False]).reset_index(drop=True)
    rankings["rank"] = np.arange(1, len(rankings) + 1)
    rankings["cumulative_compound_campuses"] = rankings.compound_campuses.cumsum()
    rankings["cumulative_share_percent"] = 100 * rankings.cumulative_compound_campuses / rankings.compound_campuses.sum()
    rankings.to_csv(TABLES / "fua_hub_rankings_1km_campuses.csv", index=False)

    entity_fua = d[["entity_id", "campus_id", PRIMARY_COMPOUND]].merge(
        campus_fua[["campus_id", "eFUA_ID", "eFUA_name", "Cntry_name"]], on="campus_id", how="left", validate="many_to_one"
    )
    raw = entity_fua.groupby(["eFUA_ID", "eFUA_name", "Cntry_name"], dropna=False, as_index=False).agg(
        raw_entities=("entity_id", "nunique"),
        raw_compound_entities=(PRIMARY_COMPOUND, lambda s: int(number(s).eq(1).sum())),
    )
    raw.to_csv(TABLES / "fua_raw_entity_counts.csv", index=False)
    return rankings


def build_population_outputs(d: pd.DataFrame, campus_fua: pd.DataFrame):
    exposed = d.loc[number(d[PRIMARY_COMPOUND]).eq(1)].copy()
    with rasterio.open(POPULATION) as dataset:
        catchments = load_catchments(set(exposed.aqueduct_string_id.astype(str)), dataset.crs)
        scenarios, details_25 = [], None
        for radius in (10.0, 25.0, 50.0, None):
            summary, details = population_scenario(exposed, catchments, dataset, radius)
            summary["scope"] = "entire selected high-stress Aqueduct spatial units" if radius is None else f"within {radius:g} km and same high-stress Aqueduct spatial unit"
            scenarios.append(summary)
            if radius == 25.0:
                details_25 = details
        scenario_df = pd.DataFrame(scenarios)
        scenario_df.to_csv(TABLES / "ensemble_population_distance_sensitivity.csv", index=False)
        assert details_25 is not None
        details_25 = assign_campuses_once(details_25, exposed)
        details_25.to_csv(TABLES / "ensemble_population_by_catchment_25km.csv", index=False)

        region = details_25.groupby("representative_continent", as_index=False).agg(
            population_2025=("population_2025", "sum"), compound_entities=("compound_entities", "sum"),
            compound_campuses=("compound_campuses", "sum"), catchments=("aqueduct_string_id", "nunique"),
        ).sort_values("population_2025", ascending=False)
        region.to_csv(TABLES / "ensemble_population_by_region_25km.csv", index=False)
        country = details_25.groupby("representative_country", as_index=False).agg(
            population_2025=("population_2025", "sum"), compound_entities=("compound_entities", "sum"),
            compound_campuses=("compound_campuses", "sum"), catchments=("aqueduct_string_id", "nunique"),
        ).sort_values("population_2025", ascending=False)
        country.to_csv(TABLES / "ensemble_population_by_country_25km.csv", index=False)

        lookup = catchments.set_index("string_id")
        points = gpd.GeoDataFrame(
            exposed[["entity_id", "campus_id", "aqueduct_string_id", "longitude", "latitude"]].copy(),
            geometry=gpd.points_from_xy(exposed.longitude, exposed.latitude), crs=4326,
        ).to_crs(dataset.crs)
        campus_geometry = defaultdict(list)
        campus_population_rows = []
        for campus_id, campus_group in points.groupby("campus_id"):
            population = 0.0
            cells = 0
            geoms = []
            for catchment_id, group in campus_group.groupby("aqueduct_string_id"):
                catchment_id = str(catchment_id)
                if catchment_id not in lookup.index:
                    continue
                geometry = unary_union([g.buffer(25000) for g in group.geometry]).intersection(lookup.loc[catchment_id].geometry)
                if geometry is None or geometry.is_empty:
                    continue
                pop, count = population_in_geometry(dataset, geometry)
                population += pop
                cells += count
                campus_geometry[campus_id].append((catchment_id, geometry))
                geoms.append(geometry)
            campus_population_rows.append({
                "campus_id": campus_id, "standalone_population_25km": population,
                "population_grid_cells": cells, "exposed_entities_in_campus": int(campus_group.entity_id.nunique()),
            })
        campus_pop = pd.DataFrame(campus_population_rows).merge(
            campus_fua[["campus_id", "entity_count", "city", "country", "eFUA_name", "Cntry_name", "hub_name", "hub_country", "latitude", "longitude"]],
            on="campus_id", how="left", validate="one_to_one",
        ).sort_values("standalone_population_25km", ascending=False).reset_index(drop=True)
        campus_pop["standalone_rank"] = np.arange(1, len(campus_pop) + 1)
        campus_pop.to_csv(TABLES / "compound_campus_population_rankings.csv", index=False)

        campus_to_fua = campus_fua.set_index("campus_id")
        fua_geometries = defaultdict(lambda: defaultdict(list))
        fua_campuses = defaultdict(set)
        for campus_id, pairs in campus_geometry.items():
            if campus_id not in campus_to_fua.index or pd.isna(campus_to_fua.loc[campus_id, "eFUA_ID"]):
                continue
            fua_id = float(campus_to_fua.loc[campus_id, "eFUA_ID"])
            fua_campuses[fua_id].add(campus_id)
            for catchment_id, geometry in pairs:
                fua_geometries[fua_id][catchment_id].append(geometry)
        fua_population_rows = []
        for fua_id, by_catchment in fua_geometries.items():
            population = 0.0
            for geometries in by_catchment.values():
                pop, _ = population_in_geometry(dataset, unary_union(geometries))
                population += pop
            sample = campus_to_fua.loc[next(iter(fua_campuses[fua_id]))]
            fua_population_rows.append({
                "eFUA_ID": fua_id, "eFUA_name": sample.eFUA_name, "hub_name": sample.hub_name,
                "hub_country": sample.hub_country, "compound_campuses": len(fua_campuses[fua_id]),
                "population_reach_25km": population,
            })
        fua_population = pd.DataFrame(fua_population_rows).sort_values("population_reach_25km", ascending=False)
        fua_population["population_rank"] = np.arange(1, len(fua_population) + 1)
        fua_population.to_csv(TABLES / "fua_population_reach_25km.csv", index=False)

        cumulative_rows = []
        primary_total = float(scenario_df.loc[scenario_df.radius_km.eq(25), "population_2025"].iloc[0])
        for n in [1, 2, 5, 10, 20, 50, 100, 250, 500, min(1000, len(campus_pop))]:
            selected = campus_pop.head(n).campus_id.tolist()
            by_catchment = defaultdict(list)
            for campus_id in selected:
                for catchment_id, geometry in campus_geometry[campus_id]:
                    by_catchment[catchment_id].append(geometry)
            total = 0.0
            for geometries in by_catchment.values():
                pop, _ = population_in_geometry(dataset, unary_union(geometries))
                total += pop
            cumulative_rows.append({
                "top_n_campuses": n, "union_population_2025": total,
                "share_of_primary_population_percent": 100 * total / primary_total,
            })
        cumulative_rows.append({"top_n_campuses": len(campus_pop), "union_population_2025": primary_total, "share_of_primary_population_percent": 100.0})
        cumulative = pd.DataFrame(cumulative_rows).drop_duplicates("top_n_campuses").sort_values("top_n_campuses")
        cumulative.to_csv(TABLES / "compound_campus_population_concentration.csv", index=False)

        # Rebuild the regional concentration curves from the same corrected
        # campus set and population grid used by the primary estimate.
        campus_region = (
            d.drop_duplicates("campus_id").set_index("campus_id")["continent"].to_dict()
        )
        ranked = campus_pop.copy()
        ranked["continent"] = ranked["campus_id"].map(campus_region)

        def union_population(campus_ids):
            by_unit = defaultdict(list)
            for campus_id in campus_ids:
                for unit_id, geometry in campus_geometry[campus_id]:
                    by_unit[unit_id].append(geometry)
            total = 0.0
            for geometries in by_unit.values():
                value, _ = population_in_geometry(dataset, unary_union(geometries))
                total += value
            return total

        concentration_rows = []
        geography_sets = [("Global", ranked)] + [
            (region, ranked.loc[ranked["continent"].eq(region)])
            for region in sorted(ranked["continent"].dropna().unique())
        ]
        for geography, geography_ranked in geography_sets:
            geography_ranked = geography_ranked.sort_values(
                "standalone_population_25km", ascending=False
            )
            campus_total = len(geography_ranked)
            if campus_total == 0:
                continue
            denominator = union_population(geography_ranked["campus_id"].tolist())
            thresholds = [1, 2, 5, 10, 20, 50, 100, 250, 500, min(1000, campus_total), campus_total]
            for top_n in sorted(set(n for n in thresholds if n <= campus_total)):
                selected_ids = geography_ranked.head(top_n)["campus_id"].tolist()
                value = union_population(selected_ids)
                concentration_rows.append(
                    {
                        "geography": geography,
                        "top_n_campuses": top_n,
                        "union_population_2025": value,
                        "denominator_population_2025": denominator,
                        "cumulative_share_percent": 100 * value / denominator,
                        "campus_total": campus_total,
                        "radius_km": 25,
                        "ranking_metric": "standalone population within 25 km and same high-stress Aqueduct spatial unit",
                        "population_method": "union recomputed within Aqueduct spatial unit at each rank threshold",
                    }
                )
        pd.DataFrame(concentration_rows).to_csv(
            TABLES / "regional_campus_population_concentration.csv", index=False
        )
    return scenario_df, region, country, campus_pop, cumulative, fua_population


def regional_summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_compound = int(number(d[PRIMARY_COMPOUND]).eq(1).sum())
    for region, group in d.groupby("continent"):
        high = number(group.aqueduct_high_or_extremely_high_water_stress_flag)
        sig = number(group[PRIMARY_SIG])
        comp = number(group[PRIMARY_COMPOUND])
        rows.append({
            "region": region, "entities": len(group), "inventory_share_percent": 100 * len(group) / len(d),
            "high_stress_entities": int(high.eq(1).sum()), "high_stress_assessed_facilities": int(high.notna().sum()), "high_stress_percent": 100 * high.mean(),
            "significant_decline_entities": int(sig.eq(1).sum()), "storage_assessed_facilities": int(sig.notna().sum()), "significant_decline_percent": 100 * sig.mean(),
            "compound_entities": int(comp.eq(1).sum()), "compound_assessed_facilities": int(comp.notna().sum()), "compound_percent": 100 * comp.mean(),
            "share_global_compound_percent": 100 * comp.eq(1).sum() / total_compound,
        })
    result = pd.DataFrame(rows).sort_values("entities", ascending=False)
    result.to_csv(TABLES / "ensemble_regional_results.csv", index=False)
    return result


def product_robustness(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    definitions = [
        ("CSR", "csr_common_seasonal_hac12_significant_decline_flag", "csr_common_hac12"),
        ("GSFC", "gsfc_common_seasonal_hac12_significant_decline_flag", "gsfc_common_hac12"),
        ("JPL", "jpl_common_seasonal_hac12_significant_decline_flag", "jpl_common_hac12"),
        ("At least two of three", PRIMARY_SIG, "at_least_two_of_three_common_hac12"),
        ("All three", "common_hac12_all_three_significant_decline_flag", "all_three_common_hac12"),
        ("Any product", "common_hac12_any_product_significant_decline_flag", "any_product_common_hac12"),
    ]
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    exposed_by_definition = {}
    for label, flag, scenario in definitions:
        sig = number(d[flag])
        valid = high.notna() & sig.notna()
        compound = high.eq(1) & sig.eq(1) & valid
        exposed_by_definition[label] = d.loc[compound].copy()
        rows.append({
            "definition": label, "significant_decline_entities": int(sig.eq(1).sum()),
            "significant_decline_percent": 100 * sig.mean(),
            "compound_entities": int(compound.sum()), "compound_denominator": int(valid.sum()),
            "compound_percent": 100 * compound.sum() / valid.sum(),
        })
    # Population follows the same GRACE definition as each infrastructure count;
    # it is recomputed rather than inherited from the previous freeze.
    with rasterio.open(POPULATION) as dataset:
        ids = set()
        for exposed in exposed_by_definition.values():
            ids.update(exposed.aqueduct_string_id.dropna().astype(str))
        catchments = load_catchments(ids, dataset.crs)
        for row in rows:
            summary, _ = population_scenario(
                exposed_by_definition[row["definition"]], catchments, dataset, 25.0
            )
            row["population_25km"] = summary["population_2025"]
            row["catchments_25km"] = summary["unique_catchments"]
    result = pd.DataFrame(rows)
    result.to_csv(TABLES / "table_1_grace_ensemble_robustness.csv", index=False)
    return result


def supplemental_validation_tables(d: pd.DataFrame, campuses: pd.DataFrame) -> dict:
    coord = d.groupby("spatial_tier", as_index=False).agg(
        entities=("entity_id", "nunique"),
        aqueduct_valid_entities=(PRIMARY_COMPOUND, lambda s: int(number(s).notna().sum())),
        compound_entities=(PRIMARY_COMPOUND, lambda s: int(number(s).eq(1).sum())),
        high_stress_entities=("aqueduct_high_or_extremely_high_water_stress_flag", lambda s: int(number(s).eq(1).sum())),
    )
    coord["compound_percent"] = 100 * coord.compound_entities / coord.aqueduct_valid_entities
    coord.to_csv(TABLES / "coordinate_tier_summary.csv", index=False)
    cooling = d.loc[number(d.strict_water_consumptive_cooling_flag_entity).notna()].copy()
    cooling_summary = pd.crosstab(
        number(cooling.aqueduct_high_or_extremely_high_water_stress_flag).map({1: "High stress", 0: "Other"}),
        number(cooling.strict_water_consumptive_cooling_flag_entity).map({1: "Water-consumptive", 0: "Non-consumptive"}),
    ).reset_index()
    cooling_summary.to_csv(TABLES / "cooling_classified_subset.csv", index=False)
    return {"coordinate": coord, "cooling": cooling_summary}


def make_figures(d, exposure, association, product, cluster, blocks, block_summary, landscape, regional,
                 campus_fua, fua_rank, population_scenarios, pop_region, pop_country, campus_pop, cumulative, fua_population,
                 capacity, validation):
    configure_style()

    # Figure 1: one-panel global map.
    world = gpd.read_file(WORLD).to_crs("+proj=robin")
    points = gpd.GeoDataFrame(d.copy(), geometry=gpd.points_from_xy(d.longitude, d.latitude), crs=4326).to_crs("+proj=robin")
    comp = points.loc[number(points[PRIMARY_COMPOUND]).eq(1)]
    fig, ax = plt.subplots(figsize=(10.8, 5.9))
    world.plot(ax=ax, color="#F2F4F7", edgecolor="#AAB2BD", linewidth=0.35)
    points.plot(ax=ax, color=COLORS["darkgray"], markersize=1.8, alpha=0.28, linewidth=0, rasterized=True)
    comp.plot(ax=ax, color=COLORS["compound"], markersize=6.2, alpha=0.72, linewidth=0, rasterized=True)
    top = fua_rank.head(10)
    top_points = gpd.GeoDataFrame(top.copy(), geometry=gpd.points_from_xy(top.longitude, top.latitude), crs=4326).to_crs("+proj=robin")
    top_points.plot(ax=ax, facecolor="none", edgecolor=COLORS["ink"], markersize=42, linewidth=0.8)
    label_offsets = {
        "Phoenix": (8, -13), "Los Angeles": (8, -16), "Salt Lake City": (8, 7),
        "London": (-34, -18), "Frankfurt Rhine-Main": (10, 7), "Moscow": (10, 11),
        "Istanbul": (10, -13), "Delhi": (10, 8), "Bangkok": (10, -12), "Santiago": (8, -12),
    }
    for _, row in top_points.iterrows():
        offset = label_offsets.get(str(row.hub_name), (7, 6))
        ax.annotate(str(row.hub_name), (row.geometry.x, row.geometry.y), xytext=offset, textcoords="offset points", fontsize=6.2, color=COLORS["ink"])
    ax.set_axis_off()
    ax.set_title("Global overlap of data-center infrastructure, high water stress and declining total water storage", loc="left", fontsize=11, fontweight="bold", pad=8)
    ax.text(0.01, 0.02, f"All mapped entities  n = {len(d):,}\nEnsemble compound exposure  n = {int(number(d[PRIMARY_COMPOUND]).eq(1).sum()):,}", transform=ax.transAxes, fontsize=7.6, va="bottom")
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["darkgray"], alpha=.45, markeredgewidth=0, markersize=5, label="All data-center entities"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["compound"], markeredgewidth=0, markersize=6, label="High stress + decline in ≥2 GRACE products"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=COLORS["ink"], markersize=7, label="Leading functional urban areas"),
    ]
    ax.legend(handles=legend, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(.57, .01))
    save_figure(fig, "Figure_1_global_map")

    # Figure 2: objective 1.
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0))
    ax = axes[0, 0]; panel_label(ax, "a")
    h = number(d.aqueduct_high_or_extremely_high_water_stress_flag); s = number(d[PRIMARY_SIG]); valid = h.notna() & s.notna()
    matrix = np.array([[int((h.eq(0)&s.eq(0)&valid).sum()), int((h.eq(0)&s.eq(1)&valid).sum())], [int((h.eq(1)&s.eq(0)&valid).sum()), int((h.eq(1)&s.eq(1)&valid).sum())]])
    cell_colors = np.array([
        [mpl.colors.to_rgb("#E9EDF2"), mpl.colors.to_rgb("#E6DDF2")],
        [mpl.colors.to_rgb("#F5D6B7"), mpl.colors.to_rgb(COLORS["compound"])],
    ])
    ax.imshow(cell_colors, aspect="auto")
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]; color = "white" if (i == 1 and j == 1) else COLORS["ink"]
            ax.text(j, i, f"{val:,}\n{100*val/matrix.sum():.1f}%", ha="center", va="center", fontsize=11, fontweight="bold", color=color)
    ax.set_xticks([0,1], ["No ensemble decline", "Decline in ≥2 products"])
    ax.set_yticks([0,1], ["Other water stress", "High / extremely high"])
    ax.set_title("Exposure is the intersection of two independent screens", loc="left", fontweight="bold")
    ax.set_xlabel("Total-water-storage trend"); ax.set_ylabel("Aqueduct baseline water stress")

    ax = axes[0, 1]; panel_label(ax, "b")
    plot_product = product.iloc[[0,1,2,3,4,5]].copy()
    y = np.arange(len(plot_product))
    colors = [COLORS["water"], COLORS["teal"], COLORS["decline"], COLORS["compound"], COLORS["darkgray"], COLORS["gold"]]
    ax.barh(y, plot_product.compound_percent, color=colors, height=.64)
    for yy, val, n in zip(y, plot_product.compound_percent, plot_product.compound_entities):
        ax.text(val+.35, yy, f"{val:.1f}%  ({n:,})", va="center", fontsize=7.2)
    ax.set_yticks(y, plot_product.definition); ax.invert_yaxis(); ax.set_xlim(0, 27)
    ax.axvline(20, color=COLORS["ink"], lw=.7, ls="--")
    ax.set_xlabel("Entities with compound exposure (%)")
    ax.set_title("The conclusion survives processing-centre disagreement", loc="left", fontweight="bold")
    clean_axes(ax, "x")

    ax = axes[1, 0]; panel_label(ax, "c")
    xlabels = ["Entity", "Exact", "0.1 km", "0.5 km", "1 km"]
    x = np.arange(len(cluster))
    for col, label, color, marker in [
        ("high_stress_percent", "High stress", COLORS["stress"], "o"),
        ("significant_decline_percent", "Ensemble decline", COLORS["decline"], "s"),
        ("compound_percent", "Compound", COLORS["compound"], "D")]:
        ax.plot(x, cluster[col], marker=marker, lw=1.8, ms=4.5, color=color, label=label)
    ax.set_xticks(x, xlabels); ax.set_ylabel("Share of equal-weight spatial units (%)")
    ax.set_ylim(14, 40); ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("One-kilometre campus clustering does not create the result", loc="left", fontweight="bold")
    clean_axes(ax)

    ax = axes[1, 1]; panel_label(ax, "d")
    bs = block_summary.loc[block_summary.scheme.str.contains("km")].copy()
    bs["scale"] = bs.scheme.str.extract(r"(\d+)").astype(int)
    bs = bs.sort_values("scale")
    ypos = np.arange(len(bs))
    lows = bs.median_bootstrap_ci95_percent.map(lambda x: x[0]).to_numpy()
    highs = bs.median_bootstrap_ci95_percent.map(lambda x: x[1]).to_numpy()
    point = bs.compound_point_percent.to_numpy()
    ax.errorbar(point, ypos, xerr=[point-lows, highs-point], fmt="o", color=COLORS["compound"], ecolor=COLORS["darkgray"], capsize=3, lw=1.2)
    ax.set_yticks(ypos, [f"{v} km blocks" for v in bs.scale]); ax.invert_yaxis()
    ax.axvline(float(exposure.loc[exposure.measure.str.startswith("High stress and"), "percent"].iloc[0]), color=COLORS["compound"], ls="--", lw=.8)
    ax.set_xlim(8, 28); ax.set_xlabel("Compound exposure (%) with spatial-block 95% interval")
    ax.set_title("Spatial dependence widens uncertainty, not the central estimate", loc="left", fontweight="bold")
    clean_axes(ax, "x")
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save_figure(fig, "Figure_2_objective_1_global_exposure")

    # Figure 3: objective 2.
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2))
    ax = axes[0,0]; panel_label(ax,"a")
    rr = regional.sort_values("compound_percent", ascending=False)
    y = np.arange(len(rr)); height=.22
    ax.barh(y-height, rr.high_stress_percent, height, color=COLORS["stress"], label="High stress")
    ax.barh(y, rr.significant_decline_percent, height, color=COLORS["decline"], label="Ensemble decline")
    ax.barh(y+height, rr.compound_percent, height, color=COLORS["compound"], label="Compound")
    ax.set_yticks(y, rr.region); ax.invert_yaxis(); ax.set_xlabel("Regional share of entities (%)")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.set_title("Compound exposure spans regions but differs sharply in prevalence", loc="left", fontweight="bold")
    clean_axes(ax, "x")

    ax = axes[0,1]; panel_label(ax,"b")
    top = fua_rank.head(12).sort_values("compound_campuses")
    y=np.arange(len(top))
    ax.barh(y, top.all_campuses, color=COLORS["light"], label="Other campuses")
    ax.barh(y, top.compound_campuses, color=COLORS["compound"], label="Compound-exposed campuses")
    for yy, val in zip(y, top.compound_campuses): ax.text(val+.4, yy, f"{int(val)}", va="center", fontsize=6.8)
    ax.set_yticks(y, [f"{n}, {c}" for n,c in zip(top.hub_name, top.hub_country)])
    ax.set_xlabel("Independent 1 km campus units"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Metropolitan rankings merge adjacent urban centres", loc="left", fontweight="bold")
    clean_axes(ax, "x")

    ax = axes[1,0]; panel_label(ax,"c")
    rank = fua_rank.loc[fua_rank.compound_campuses.gt(0)].copy()
    ax.plot(np.arange(1,len(rank)+1), rank.cumulative_share_percent, color=COLORS["compound"], lw=2)
    ax.fill_between(np.arange(1,len(rank)+1), 0, rank.cumulative_share_percent, color=COLORS["compound"], alpha=.12)
    for n in [10,20,50]:
        if n<=len(rank): ax.scatter(n, rank.iloc[n-1].cumulative_share_percent, color=COLORS["ink"], s=18, zorder=3); ax.text(n, rank.iloc[n-1].cumulative_share_percent+3, f"Top {n}: {rank.iloc[n-1].cumulative_share_percent:.0f}%", ha="center", fontsize=6.8)
    ax.set_xscale("log"); ax.set_xlim(1,max(10,len(rank))); ax.set_ylim(0,105)
    ax.set_xlabel("Functional urban areas ranked by exposed campuses (log scale)"); ax.set_ylabel("Cumulative share of exposed campuses (%)")
    ax.set_title("A small set of metropolitan systems concentrates exposure", loc="left", fontweight="bold")
    clean_axes(ax)

    ax = axes[1,1]; panel_label(ax,"d")
    host = pd.read_csv(V4 / "Freeze_updated_v4_host_city_results.csv")
    host = host.loc[host.analysis.eq("matching plus climate")].copy()
    labels=["Inside urban centre","Within 10 km","Within 25 km","Within 50 km"]
    y=np.arange(len(host)); est=host.estimate.to_numpy(); lo=host.ci95_low.to_numpy(); hi=host.ci95_high.to_numpy()
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt="o",color=COLORS["water"],ecolor=COLORS["darkgray"],capsize=3)
    ax.axvline(0,color=COLORS["ink"],lw=.8); ax.axvspan(-5,5,color=COLORS["light"],alpha=.8)
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlabel("Host minus matched-control high-stress prevalence (percentage points)")
    ax.set_title("No excess water stress is detected in data-center host cities", loc="left", fontweight="bold")
    clean_axes(ax,"x")
    fig.tight_layout(h_pad=2.2,w_pad=2.5)
    save_figure(fig,"Figure_3_objective_2_geography_and_hosts")

    # Figure 4: objective 3.
    fig, axes = plt.subplots(2,2,figsize=(10.8,8.2))
    ax=axes[0,0];panel_label(ax,"a")
    ps=population_scenarios.copy(); labels=["10 km","25 km","50 km","Whole Aqueduct units"]
    vals=ps.population_2025/1e6
    bars=ax.bar(labels,vals,color=[COLORS["water"],COLORS["compound"],COLORS["teal"],COLORS["darkgray"]],width=.68)
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+10,f"{v:.0f}m",ha="center",fontsize=7.5,fontweight="bold")
    ax.set_ylabel("Co-located population in 2025 (millions)"); ax.set_ylim(0,max(vals)*1.15)
    ax.set_title("About 482 million people meet the primary 25 km definition",loc="left",fontweight="bold");clean_axes(ax)

    ax=axes[0,1];panel_label(ax,"b")
    pr=product.sort_values("population_25km");y=np.arange(len(pr))
    ax.barh(y,pr.population_25km/1e6,color=[COLORS["darkgray"] if x not in ["At least two of three"] else COLORS["compound"] for x in pr.definition])
    for yy,v in zip(y,pr.population_25km/1e6): ax.text(v+6,yy,f"{v:.0f}m",va="center",fontsize=7)
    ax.set_yticks(y,pr.definition);ax.set_xlabel("Population within 25 km and same catchment (millions)")
    ax.set_title("Population co-exposure remains large across GRACE definitions",loc="left",fontweight="bold");clean_axes(ax,"x")

    ax=axes[1,0];panel_label(ax,"c")
    merged=pop_region.merge(regional,left_on="representative_continent",right_on="region",how="left")
    sizes=30+180*merged.entities/merged.entities.max()
    ax.scatter(merged.compound_campuses,merged.population_2025/1e6,s=sizes,c=merged.compound_percent,cmap="viridis",edgecolor="white",linewidth=.6)
    for _,r in merged.iterrows(): ax.annotate(r.representative_continent,(r.compound_campuses,r.population_2025/1e6),xytext=(4,3),textcoords="offset points",fontsize=7)
    ax.set_xlabel("Compound-exposed 1 km campuses");ax.set_ylabel("Co-located population (millions)")
    ax.set_title("Infrastructure burden and population burden rank differently",loc="left",fontweight="bold");clean_axes(ax)

    ax=axes[1,1];panel_label(ax,"d")
    pc=pop_country.head(12).sort_values("population_2025");y=np.arange(len(pc))
    ax.barh(y,pc.population_2025/1e6,color=COLORS["teal"])
    for yy,popv,camps in zip(y,pc.population_2025/1e6,pc.compound_campuses): ax.text(popv+1.2,yy,f"{popv:.1f}m | {int(camps)} campuses",va="center",fontsize=6.8)
    ax.set_yticks(y,pc.representative_country);ax.set_xlabel("Co-located population (millions)")
    ax.set_title("Megacity countries dominate human co-exposure",loc="left",fontweight="bold");clean_axes(ax,"x")
    fig.tight_layout(h_pad=2.2,w_pad=2.5)
    save_figure(fig,"Figure_4_objective_3_human_coexposure")

    # Figure 5: analytical credibility and secondary weighting.
    fig,axes=plt.subplots(2,2,figsize=(10.8,8.0))
    ax=axes[0,0];panel_label(ax,"a")
    lm=landscape.copy();y=np.arange(len(lm));est=lm.odds_ratio.to_numpy();lo=lm.ci95_low.to_numpy();hi=lm.ci95_high.to_numpy()
    labels=["Raw spatial association","Climate and aridity adjusted","Climate plus country adjusted"]
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt="o",color=COLORS["compound"],ecolor=COLORS["darkgray"],capsize=3)
    ax.axvline(1,color=COLORS["ink"],lw=.8);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xscale("log");ax.set_xlim(.7,6)
    ax.set_xlabel("Odds ratio for ensemble storage decline");ax.set_title("The stress–decline link is a landscape association",loc="left",fontweight="bold");clean_axes(ax,"x")

    ax=axes[0,1];panel_label(ax,"b")
    bs=block_summary.loc[block_summary.scheme.str.contains("km")].copy();bs["scale"]=bs.scheme.str.extract(r"(\d+)").astype(int);bs=bs.sort_values("scale")
    y=np.arange(len(bs));lo=np.array([x[0] for x in bs.median_odds_ratio_bootstrap_ci95]);hi=np.array([x[1] for x in bs.median_odds_ratio_bootstrap_ci95]);est=bs.odds_ratio_point.to_numpy()
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt="o",color=COLORS["water"],ecolor=COLORS["darkgray"],capsize=3)
    ax.axvline(1,color=COLORS["ink"],lw=.8);ax.set_yticks(y,[f"{v} km blocks" for v in bs.scale]);ax.invert_yaxis();ax.set_xscale("log")
    ax.set_xlabel("Spatial-block bootstrap odds ratio (95% interval)");ax.set_title("Spatially robust intervals remain above the null",loc="left",fontweight="bold");clean_axes(ax,"x")

    ax=axes[1,0];panel_label(ax,"c")
    count_share=float(exposure.loc[exposure.measure.str.startswith("High stress and"),"percent"].iloc[0])
    vals=[count_share,capacity["compound_capacity_percent"]];bars=ax.bar(["All entities","Reported-capacity subset"],vals,color=[COLORS["compound"],COLORS["gold"]],width=.62)
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+1,f"{v:.1f}%",ha="center",fontweight="bold")
    ax.set_ylabel("Compound exposure (%)");ax.set_ylim(0,max(vals)*1.28)
    ax.text(1,1.5,f"n = {capacity['entities']:,} ({capacity['coverage_percent_of_inventory']:.1f}% coverage)",ha="center",fontsize=7)
    ax.set_title("Capacity weighting supports direction but has sparse coverage",loc="left",fontweight="bold");clean_axes(ax)

    ax=axes[1,1];panel_label(ax,"d")
    coord=validation["coordinate"].copy();coord["label"]=coord.spatial_tier.map({"satellite_ready":"Satellite-ready","site_approximate":"Site-approximate"}).fillna(coord.spatial_tier)
    vals=coord.compound_percent.to_numpy();bars=ax.bar(coord.label,vals,color=[COLORS["water"],COLORS["darkgray"]],width=.62)
    for b,v,n in zip(bars,vals,coord.entities):ax.text(b.get_x()+b.get_width()/2,v+.8,f"{v:.1f}%\nn = {int(n):,}",ha="center",fontsize=7.2)
    ax.axhline(count_share,color=COLORS["compound"],ls="--",lw=.9,label="All entities")
    ax.set_ylabel("Compound exposure (%)");ax.set_ylim(0,max(vals)*1.25);ax.legend(frameon=False)
    ax.set_title("Both coordinate-quality tiers contribute to the global result",loc="left",fontweight="bold");clean_axes(ax)
    fig.tight_layout(h_pad=2.2,w_pad=2.7)
    save_figure(fig,"Figure_5_spatial_inference_and_weighting")

    # Figure 6: population concentration and campus correction.
    fig,axes=plt.subplots(2,2,figsize=(10.8,8.4))
    ax=axes[0,0];panel_label(ax,"a")
    fp=fua_population.head(12).sort_values("population_reach_25km");labels=[f"{r.hub_name}, {r.hub_country}" for _,r in fp.iterrows()]
    y=np.arange(len(fp));ax.barh(y,fp.population_reach_25km/1e6,color=COLORS["teal"])
    for yy,v,camps in zip(y,fp.population_reach_25km/1e6,fp.compound_campuses):ax.text(v+.5,yy,f"{v:.1f}m | {int(camps)}",va="center",fontsize=6.8)
    ax.set_yticks(y,labels);ax.set_xlabel("Union population within 25 km and same catchment (millions)")
    ax.set_title("Metropolitan population reach is concentrated in megacities",loc="left",fontweight="bold");clean_axes(ax,"x")

    ax=axes[0,1];panel_label(ax,"b")
    ax.plot(cumulative.top_n_campuses,cumulative.share_of_primary_population_percent,color=COLORS["compound"],marker="o",ms=3.5,lw=1.8)
    ax.set_xscale("log");ax.set_ylim(0,105);ax.set_xlabel("Highest-population compound campuses included (log scale)");ax.set_ylabel("Share of 482 million people covered (%)")
    row20=cumulative.loc[cumulative.top_n_campuses.eq(20)]
    if len(row20):
        val=float(row20.share_of_primary_population_percent.iloc[0]);ax.scatter(20,val,s=35,color=COLORS["ink"],zorder=4);ax.annotate(f"Top 20: {val:.1f}%",(20,val),xytext=(8,8),textcoords="offset points",fontsize=7.3,fontweight="bold")
    ax.set_title("Population co-exposure extends well beyond the top 20 campuses",loc="left",fontweight="bold");clean_axes(ax)

    ax=axes[1,0];panel_label(ax,"c")
    raw=pd.read_csv(TABLES/"fua_raw_entity_counts.csv")
    merged=fua_rank.merge(raw,on=["eFUA_ID","eFUA_name","Cntry_name"],how="left")
    names=list(dict.fromkeys(["Phoenix","Abilene","Frankfurt am Main","Moscow","San Antonio"] + merged.head(5).eFUA_name.tolist()))[:7]
    sub=merged.loc[merged.eFUA_name.isin(names)].copy().sort_values("raw_compound_entities",ascending=False)
    x=np.arange(len(sub));w=.36
    ax.bar(x-w/2,sub.raw_compound_entities,w,color=COLORS["darkgray"],label="Raw entity records")
    ax.bar(x+w/2,sub.compound_campuses,w,color=COLORS["compound"],label="1 km campuses")
    for xx,a,b in zip(x,sub.raw_compound_entities,sub.compound_campuses):ax.text(xx-w/2,a+1,str(int(a)),ha="center",fontsize=6.7);ax.text(xx+w/2,b+1,str(int(b)),ha="center",fontsize=6.7)
    ax.set_xticks(x,sub.hub_name,rotation=28,ha="right");ax.set_ylabel("Compound-exposed units");ax.legend(frameon=False,ncol=2)
    ax.set_title("Campus and metro harmonisation remove counting and naming artefacts",loc="left",fontweight="bold");clean_axes(ax)

    ax=axes[1,1];panel_label(ax,"d")
    top_names=fua_rank.head(10).eFUA_name.tolist()
    entity_fua=d.merge(campus_fua[["campus_id","eFUA_name"]],on="campus_id",how="left",validate="many_to_one")
    slopes=["csr_common_seasonal_hac12_slope_cm_per_year","gsfc_common_seasonal_hac12_slope_cm_per_year","jpl_common_seasonal_hac12_slope_cm_per_year"]
    heat=entity_fua.loc[entity_fua.eFUA_name.isin(top_names)].groupby("eFUA_name")[slopes].median().reindex(top_names)
    heat.index=[{"Delhi [New Delhi]":"Delhi","Frankfurt am Main":"Frankfurt Rhine-Main"}.get(x,x) for x in heat.index]
    norm=TwoSlopeNorm(vmin=min(-2,float(np.nanmin(heat.to_numpy()))),vcenter=0,vmax=max(.5,float(np.nanmax(heat.to_numpy()))))
    im=ax.imshow(heat.to_numpy(),cmap="RdBu",norm=norm,aspect="auto")
    for i in range(len(heat)):
        for j in range(3):ax.text(j,i,f"{heat.iloc[i,j]:.2f}",ha="center",va="center",fontsize=6.6,color="white" if abs(norm(heat.iloc[i,j])-.5)>.28 else COLORS["ink"])
    ax.set_xticks(range(3),["CSR","GSFC","JPL"]);ax.set_yticks(range(len(heat)),heat.index)
    ax.set_title("Majority-rule flags retain processing-centre disagreement",loc="left",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04);cb.set_label(r"Median trend (cm yr$^{-1}$)")
    fig.tight_layout(h_pad=2.3,w_pad=2.8)
    save_figure(fig,"Figure_6_concentration_and_campus_audit")

    # Supplementary Figure S1: transparent data construction flow.
    fig,ax=plt.subplots(figsize=(10.5,5.2));ax.set_axis_off()
    stages=[("Open global inventories","28,227 source rows\nbefore reconciliation"),("Spatial and identity resolution","10,522 initial candidates"),("Validation and exclusions","1 false example removed\n3 material coordinates corrected"),("Conservative entity resolution","10,476 entities\nall with coordinates"),("Environmental joins","10,430 Aqueduct-valid\n3 GRACE products"),("Primary analytical layer","1,965 compound-exposed\n482.0 million people")]
    xs=np.linspace(.06,.94,len(stages));
    for i,(title,subtitle) in enumerate(stages):
        ax.add_patch(Rectangle((xs[i]-.075,.35),.15,.30,facecolor="white",edgecolor=COLORS["darkgray"],lw=1.0))
        ax.text(xs[i],.55,title,ha="center",va="center",fontsize=8,fontweight="bold",wrap=True)
        ax.text(xs[i],.43,subtitle,ha="center",va="center",fontsize=7,color=COLORS["muted"])
        if i<len(stages)-1:ax.add_patch(FancyArrowPatch((xs[i]+.078,.50),(xs[i+1]-.078,.50),arrowstyle="-|>",mutation_scale=10,color=COLORS["water"],lw=1.1))
    ax.text(.02,.92,"Inventory construction and analytical sample",fontsize=11,fontweight="bold")
    save_figure(fig,"Figure_S1_data_flow")

    # Supplementary Figure S2: coordinate tiers.
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.2))
    for ax,tier,title,color in zip(axes,["satellite_ready","site_approximate"],["Satellite-ready coordinates","Site-approximate coordinates"],[COLORS["water"],COLORS["darkgray"]]):
        world.plot(ax=ax,color="#F2F4F7",edgecolor="#AAB2BD",linewidth=.25)
        subset=points.loc[points.spatial_tier.eq(tier)];subset.plot(ax=ax,color=color,markersize=2.4,alpha=.5,linewidth=0,rasterized=True)
        ax.set_axis_off();ax.set_title(f"{title}  n = {len(subset):,}",loc="left",fontweight="bold")
    fig.tight_layout();save_figure(fig,"Figure_S2_coordinate_tiers")

    # Supplementary Figure S3: GRACE product maps.
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.8))
    cols=[("CSR","csr_common_seasonal_hac12_significant_decline_flag"),("GSFC","gsfc_common_seasonal_hac12_significant_decline_flag"),("JPL","jpl_common_seasonal_hac12_significant_decline_flag")]
    for ax,(label,col) in zip(axes,cols):
        world.plot(ax=ax,color="#F2F4F7",edgecolor="#AAB2BD",linewidth=.22)
        flag=number(points.aqueduct_high_or_extremely_high_water_stress_flag).eq(1)&number(points[col]).eq(1)
        points.loc[flag].plot(ax=ax,color=COLORS["compound"],markersize=3,alpha=.58,linewidth=0,rasterized=True)
        ax.set_axis_off();ax.set_title(f"{label}: {int(flag.sum()):,} compound entities",loc="left",fontweight="bold")
    fig.tight_layout();save_figure(fig,"Figure_S3_grace_product_maps")


def main() -> None:
    d = pd.read_csv(DATA, keep_default_na=False, low_memory=False)
    d["latitude"] = number(d.latitude); d["longitude"] = number(d.longitude)
    d = apply_land_and_monthly_corrections(d)
    exposure, association = make_primary_tables(d)
    d, campuses = make_campuses(d)

    definitive = load_module("definitive", ROOT / "analysis/run_definitive_entity_analysis.py")
    reviewer = load_module("reviewer", ROOT / "analysis/run_reviewer_robustness.py")
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag)
    sig = number(d[PRIMARY_SIG]); comp = number(d[PRIMARY_COMPOUND])
    cluster = pd.DataFrame(definitive.cluster_sensitivity(d, high, sig, comp))
    cluster.to_csv(TABLES / "ensemble_campus_clustering_sensitivity.csv", index=False)
    capacity = definitive.capacity_summary(d, comp)
    (TABLES / "ensemble_capacity_summary.json").write_text(json.dumps(capacity, indent=2), encoding="utf-8")

    d_for_models = d.copy(); d_for_models["grace_tws_significant_decline_flag"] = d_for_models[PRIMARY_SIG]
    block_rows, _, _ = reviewer.all_spatial_bootstraps(d_for_models)
    blocks = pd.DataFrame(block_rows); blocks.to_csv(TABLES / "ensemble_spatial_block_bootstrap.csv", index=False)
    block_summary = pd.DataFrame(reviewer.summarize_block_origins(block_rows))
    block_summary.to_csv(TABLES / "ensemble_spatial_block_bootstrap_summary.csv", index=False)
    landscape = pd.DataFrame(reviewer.landscape_models(d_for_models))
    landscape.to_csv(TABLES / "ensemble_landscape_models.csv", index=False)

    campus_fua, _ = assign_fua(campuses)
    fua_rank = make_fua_rankings(campus_fua, d)
    regional = regional_summary(d)
    product = product_robustness(d)
    population_scenarios, pop_region, pop_country, campus_pop, cumulative, fua_population = build_population_outputs(d, campus_fua)
    validation = supplemental_validation_tables(d, campuses)

    summary = {
        "inventory_facilities": int(len(d)),
        "inventory_entities": int(len(d)),
        "aqueduct_valid_entities": int(number(d.aqueduct_high_or_extremely_high_water_stress_flag).notna().sum()),
        "high_stress_entities": int(number(d.aqueduct_high_or_extremely_high_water_stress_flag).eq(1).sum()),
        "high_stress_percent": float(100*number(d.aqueduct_high_or_extremely_high_water_stress_flag).mean()),
        "ensemble_significant_decline_entities": int(number(d[PRIMARY_SIG]).eq(1).sum()),
        "ensemble_storage_assessed_facilities": int(number(d[PRIMARY_SIG]).notna().sum()),
        "ensemble_significant_decline_percent": float(100*number(d[PRIMARY_SIG]).mean()),
        "compound_facilities": int(number(d[PRIMARY_COMPOUND]).eq(1).sum()),
        "compound_assessed_facilities": int(number(d[PRIMARY_COMPOUND]).notna().sum()),
        "compound_entities": int(number(d[PRIMARY_COMPOUND]).eq(1).sum()),
        "compound_percent": float(100*number(d[PRIMARY_COMPOUND]).mean()),
        "association": association,
        "one_km_campuses": int(len(campuses)),
        "one_km_compound_campus_percent_equal_weight": float(cluster.loc[cluster.scale.eq("1 km clusters"),"compound_percent"].iloc[0]),
        "population_25km": float(population_scenarios.loc[population_scenarios.radius_km.eq(25),"population_2025"].iloc[0]),
        "top20_population_share_percent": float(cumulative.loc[cumulative.top_n_campuses.eq(20),"share_of_primary_population_percent"].iloc[0]),
        "capacity": capacity,
        "top_fua": fua_rank.head(20).to_dict(orient="records"),
        "abilene": campus_fua.loc[campus_fua.eFUA_name.eq("Abilene"), ["campus_id","entity_count","compound_flag"]].to_dict(orient="records"),
    }
    (TABLES / "nature_water_primary_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    # Final figures are generated only by the scripts stored in the numbered
    # figure folders.  The former all-in-one draft-figure renderer is retained
    # above for provenance but is deliberately not called here, preventing
    # obsolete root-level renders from being recreated during table rebuilds.
    print(json.dumps({k:v for k,v in summary.items() if k not in {"top_fua","abilene","association","capacity"}}, indent=2))
    print("Abilene campus units:", summary["abilene"])
    print("Top FUAs:\n", fua_rank.head(15)[["rank","eFUA_name","Cntry_name","compound_campuses","all_campuses","raw_entities"]].to_string(index=False))


if __name__ == "__main__":
    main()
