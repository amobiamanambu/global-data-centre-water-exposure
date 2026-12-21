#!/usr/bin/env python3
"""Prepare Supplementary Figures 6 and 7 for the storage-first analysis.

Both figures describe the population near facilities in lower-storage, high-stress regions
(the primary storage-first group, 5,170 facilities), with the same footprint
rule as the main population estimate: the union of buffers around qualifying
facility points, clipped to the facility's Aqueduct spatial unit, summed over
units, using GHS-POP 2025 (1 km, Mollweide).

Supplementary Figure 6  distance sensitivity: 10-km and 50-km footprints.
Supplementary Figure 7  concentration of the 25-km population across Aqueduct
                        units and across lower-storage and high-stress campuses.

The work is split into steps so that each step finishes quickly:

    python3 prepare_storage_first_supplementary_population_data.py units
    python3 prepare_storage_first_supplementary_population_data.py cells --radius 25 --chunk 0 --nchunks 4   (repeat for each chunk)
    python3 prepare_storage_first_supplementary_population_data.py cells --radius 10 ...
    python3 prepare_storage_first_supplementary_population_data.py cells --radius 50 ...
    python3 prepare_storage_first_supplementary_population_data.py assemble

Cached intermediate files are written to analysis/_cache_storage_first_population.
The script reads only validated tables; it does not modify the analytical inputs.

Campus rule: a campus counts as a lower-storage and high-stress campus when at least one of its
facilities has lower recent storage (the rule used in every figure).  For the
campus concentration curves, a population cell inside the footprint is credited
to every lower-storage and high-stress campus whose qualifying facilities lie within 25 km of
the cell centre in the same Aqueduct unit.  The union population of the top N
campuses is the population of cells credited to at least one of them, so the
curve reaches the full 25-km total at the last campus.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import mapping
from shapely.ops import unary_union


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
MS = ROOT / "analysis_outputs"
TABLES = MS / "tables"
SF = TABLES / "storage_first"
FIG = MS / "figures"
CACHE = ROOT / "analysis/_cache_storage_first_population"
S06 = FIG / "supplementary/figure_S04_population_sensitivity/figure_S04_population_sensitivity_maps.csv"
S07 = FIG / "supplementary/figure_S04_population_sensitivity/figure_S04_population_sensitivity_concentration.csv"
# Population focus (6 November 2026): the population figures (S6, S7 and main Figures 6 and 7) use facilities
# with lower recent storage AND high annual water stress. Lower storage alone (>900 million people) stays in the
# summary tables but is no longer the population figures' group.
GROUP = "storage_stress_compound"
CAMP_FLAG = "compound_flag"
MAGNITUDE_GROUPS = ["compound_magnitude_pooled_sd", "compound_magnitude_early_sd", "compound_magnitude_robust_mad"]
DISPLAY_CELL_M = 50_000.0
SIMPLIFY_M = {10: 250.0, 25: 500.0, 50: 1_000.0}      # display-only simplification of footprint outlines
THRESHOLDS = [1, 2, 5, 10, 20, 50, 100, 250, 500, 1000]
HUB_NAME_FIXES = {"Minneapolis [Saint Paul]": "Minneapolis–Saint Paul"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def number(x):
    return pd.to_numeric(x, errors="coerce").astype(float)


def exposed_facilities() -> pd.DataFrame:
    layer = pd.read_csv(SF / "storage_first_facility_layer.csv", low_memory=False)
    e = layer[number(layer[GROUP]).eq(1) & layer.aqueduct_string_id.notna()].copy()
    e["aqueduct_string_id"] = e.aqueduct_string_id.astype(str)
    return e


def step_units() -> None:
    """Cache the Aqueduct units that hold lower-storage and high-stress facilities (Mollweide)."""
    nwa = load_module("nwa", ROOT / "analysis/build_nature_water_analysis.py")
    CACHE.mkdir(parents=True, exist_ok=True)
    e = exposed_facilities()
    with rasterio.open(nwa.POPULATION) as ds:
        units = nwa.load_catchments(set(e.aqueduct_string_id), ds.crs)
    units[["string_id", "name_0", "geometry"]].to_parquet(CACHE / "units.parquet")
    print(f"Cached {len(units)} Aqueduct units for {len(e)} lower-storage and high-stress facilities")


def step_cells(radius: int, chunk: int, nchunks: int) -> None:
    """Population cells inside the footprint, unit by unit, for one chunk of units."""
    nwa = load_module("nwa", ROOT / "analysis/build_nature_water_analysis.py")
    e = exposed_facilities()
    units = gpd.read_parquet(CACHE / "units.parquet").set_index("string_id")
    ids = sorted(set(e.aqueduct_string_id) & set(units.index))
    mine = ids[chunk::nchunks]
    cell_parts, cover_parts, foot_rows = [], [], []
    with rasterio.open(nwa.POPULATION) as ds:
        pts = gpd.GeoDataFrame(e, geometry=gpd.points_from_xy(e.longitude, e.latitude), crs=4326).to_crs(ds.crs)
        T = ds.transform
        for unit in mine:
            g = pts[pts.aqueduct_string_id.eq(unit)]
            geom = unary_union([p.buffer(radius * 1000.0) for p in g.geometry]).intersection(units.loc[unit].geometry)
            if geom is None or geom.is_empty:
                continue
            foot_rows.append({"aqueduct_string_id": unit, "radius_km": radius,
                              "geometry_wkt": geom.simplify(SIMPLIFY_M[radius], preserve_topology=True).wkt})
            w = from_bounds(*geom.bounds, transform=T)
            c0 = max(0, int(np.floor(w.col_off))); r0 = max(0, int(np.floor(w.row_off)))
            c1 = min(ds.width, int(np.ceil(w.col_off + w.width))); r1 = min(ds.height, int(np.ceil(w.row_off + w.height)))
            if c1 <= c0 or r1 <= r0:
                continue
            win = Window(c0, r0, c1 - c0, r1 - r0)
            vals = ds.read(1, window=win, masked=False)
            inside = geometry_mask([mapping(geom)], out_shape=vals.shape, transform=ds.window_transform(win), invert=True, all_touched=False)
            valid = inside & np.isfinite(vals) & (vals >= 0)
            rr, cc = np.where(valid)
            if not len(rr):
                continue
            rr = rr + r0; cc = cc + c0
            x = T.c + (cc + 0.5) * T.a; y = T.f + (rr + 0.5) * T.e
            cells = pd.DataFrame({"aqueduct_string_id": unit, "row": rr.astype(np.int32), "col": cc.astype(np.int32),
                                  "x": x, "y": y, "population_2025": vals[valid].astype(np.float64)})
            cell_parts.append(cells)
            if radius == 25:
                # credit each cell to every campus with a qualifying facility within the radius
                fx = g.geometry.x.to_numpy(); fy = g.geometry.y.to_numpy(); camp = g.campus_id.to_numpy()
                lim = (radius * 1000.0) ** 2
                for cid in np.unique(camp):
                    m = camp == cid
                    dmin = np.min((x[:, None] - fx[m][None, :]) ** 2 + (y[:, None] - fy[m][None, :]) ** 2, axis=1)
                    hit = np.where(dmin <= lim * (1 + 1e-9))[0]
                    if len(hit):
                        cover_parts.append(pd.DataFrame({"aqueduct_string_id": unit, "row": rr[hit].astype(np.int32),
                                                         "col": cc[hit].astype(np.int32), "campus_id": cid}))
    tag = f"r{radius}_c{chunk}of{nchunks}"
    (pd.concat(cell_parts, ignore_index=True) if cell_parts else pd.DataFrame()).to_parquet(CACHE / f"cells_{tag}.parquet")
    pd.DataFrame(foot_rows).to_parquet(CACHE / f"footprints_{tag}.parquet")
    if radius == 25:
        (pd.concat(cover_parts, ignore_index=True) if cover_parts else pd.DataFrame()).to_parquet(CACHE / f"cover_{tag}.parquet")
    total = sum(p.population_2025.sum() for p in cell_parts)
    print(f"radius {radius} km chunk {chunk + 1}/{nchunks}: {len(foot_rows)} units, {total / 1e6:.2f} million people")


def read_cached(kind: str, radius: int) -> pd.DataFrame:
    files = sorted(CACHE.glob(f"{kind}_r{radius}_c*.parquet"))
    if not files:
        raise FileNotFoundError(f"No cached {kind} files for radius {radius} km")
    n = {int(f.stem.split("of")[-1]) for f in files}
    if len(n) != 1 or len(files) != n.pop():
        raise RuntimeError(f"Incomplete set of cached {kind} chunks for radius {radius} km")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def display_bins(cells: pd.DataFrame, radius: int) -> pd.DataFrame:
    bx = np.floor(cells.x / DISPLAY_CELL_M) * DISPLAY_CELL_M + DISPLAY_CELL_M / 2
    by = np.floor(cells.y / DISPLAY_CELL_M) * DISPLAY_CELL_M + DISPLAY_CELL_M / 2
    b = cells.assign(x=bx, y=by).groupby(["x", "y"], as_index=False).population_2025.sum()
    return b.assign(record_type="population_bin", display_cell_km=DISPLAY_CELL_M / 1000, radius_km=float(radius))


def campus_table() -> pd.DataFrame:
    camp = pd.read_csv(FIG / "figure_02/data/figure_02_campus_points_1km.csv", low_memory=False)
    # hub_name is already cleaned by prepare_storage_first_main_figure_data.py
    return camp


def unit_labels(e: pd.DataFrame, camp: pd.DataFrame) -> pd.Series:
    """Readable name for each unit: the most common urban-area name of its compound
    campuses, else the Aqueduct first-level administrative name, else the country."""
    core = pd.read_csv(TABLES / "analysis_entities_with_ensemble_and_campus.csv", usecols=["entity_id", "aqueduct_admin1_name"], low_memory=False)
    z = e.merge(core, on="entity_id", how="left").merge(camp[["campus_id", "hub_name"]], on="campus_id", how="left")
    def pick(g):
        for col in ("hub_name", "aqueduct_admin1_name", "country"):
            v = g[col].dropna()
            if len(v):
                return v.mode().iloc[0]
        return np.nan
    return z.groupby("aqueduct_string_id").apply(pick)


DEFINITIONS = ["Any product", "GSFC", "JPL", "At least two of three", "CSR", "All three"]
SHIFT = (ROOT / "outputs/01a16fe7-01ea-7c63-8f50-4519596ea595/Freeze_updated_v4"
         / "storage_level_shift/facility_storage_level_shift.csv")


def definition_flags() -> pd.DataFrame:
    """Lower-recent-storage flag (primary windows) under six product-agreement rules.
    A facility is assessed for a rule when the products the rule needs are available
    (any / all three: at least one / all three products; the primary rule keeps its
    indeterminate class)."""
    layer = pd.read_csv(SF / "storage_first_facility_layer.csv", low_memory=False)
    shift = pd.read_csv(SHIFT, usecols=["entity_id"] + [f"{p}_w0_primary_lower_flag" for p in ("csr", "gsfc", "jpl")])
    d = layer.merge(shift, on="entity_id", how="left", validate="one_to_one")
    f = np.column_stack([number(d[f"{p}_w0_primary_lower_flag"]) for p in ("csr", "gsfc", "jpl")])
    known = np.isfinite(f).sum(axis=1); hits = np.nansum(f == 1, axis=1)
    flags = {"CSR": f[:, 0], "GSFC": f[:, 1], "JPL": f[:, 2],
             "Any product": np.where(known > 0, (hits >= 1).astype(float), np.nan),
             "All three": np.where(known == 3, (hits == 3).astype(float), np.nan),
             "At least two of three": number(d.lower_storage).to_numpy()}
    # compound version of each rule: the rule's lower-storage flag and high annual water stress
    high = number(d.aqueduct_high_or_extremely_high_water_stress_flag).to_numpy()
    for k, v in flags.items():
        v = np.asarray(v, float)
        d[f"def_{k}"] = np.where(np.isfinite(v) & np.isfinite(high), ((v == 1) & (high == 1)).astype(float), np.nan)
    return d


def step_definitions(which: str) -> None:
    """Population within 25 km (same Aqueduct unit) of facilities flagged under one rule."""
    nwa = load_module("nwa", ROOT / "analysis/build_nature_water_analysis.py")
    CACHE.mkdir(parents=True, exist_ok=True)
    d = definition_flags()
    todo = DEFINITIONS if which == "all" else [which]
    with rasterio.open(nwa.POPULATION) as ds:
        units = nwa.load_catchments(set(d.aqueduct_string_id.dropna().astype(str)), ds.crs).set_index("string_id")
        for name in todo:
            v = number(d[f"def_{name}"])
            e = d[v.eq(1) & d.aqueduct_string_id.notna()].copy(); e["aqueduct_string_id"] = e.aqueduct_string_id.astype(str)
            pts = gpd.GeoDataFrame(e, geometry=gpd.points_from_xy(e.longitude, e.latitude), crs=4326).to_crs(ds.crs)
            total, n_units = 0.0, 0
            for unit, grp in pts.groupby("aqueduct_string_id"):
                if unit not in units.index:
                    continue
                geom = unary_union([p.buffer(25_000.0) for p in grp.geometry]).intersection(units.loc[unit].geometry)
                pop, _ = nwa.population_in_geometry(ds, geom); total += pop; n_units += 1
            row = {"definition": name, "facilities": int(v.eq(1).sum()), "assessed": int(v.notna().sum()),
                   "compound_percent": 100 * float(v.eq(1).sum()) / float(v.notna().sum()),
                   "population_25km": total, "aqueduct_units_25km": n_units}
            pd.DataFrame([row]).to_parquet(CACHE / f"definition_{DEFINITIONS.index(name)}.parquet")
            print(row)


def assemble_definitions() -> None:
    parts = [pd.read_parquet(CACHE / f"definition_{i}.parquet") for i in range(len(DEFINITIONS))]
    t = pd.concat(parts, ignore_index=True)
    primary = float(t.loc[t.definition.eq("At least two of three"), "population_25km"].iloc[0])
    pop = pd.read_csv(SF / "storage_first_population_summary.csv")
    expected = float(pop.loc[pop.group.eq(GROUP) & pop.radius_km.eq(25.0), "population_2025"].iloc[0])
    if abs(primary - expected) > 1.0:
        raise SystemExit(f"Primary definition population {primary} does not match {expected}")
    t.to_csv(SF / "storage_first_compound_population_by_definition_25km.csv", index=False)
    print(t.to_string(index=False))


def step_assemble() -> None:
    e = exposed_facilities()
    camp = campus_table()
    summary = pd.read_csv(SF / "storage_first_population_summary.csv")
    expected = summary[summary.group.eq(GROUP)].set_index("radius_km").population_2025
    checks = {}

    # ---------------------------------------------------------------- Supplementary Figure 6
    rows = [camp.assign(record_type="campus", entity_count=camp.facilities)]
    for radius in (10, 50):
        cells = read_cached("cells", radius); feet = read_cached("footprints", radius)
        total = float(cells.population_2025.sum())
        checks[f"S06_{radius}km_matches_population_table"] = abs(total - float(expected.loc[float(radius)])) < 1.0
        rows += [feet.assign(record_type="exposure_footprint"), display_bins(cells, radius)]
        rows.append(pd.DataFrame([{"record_type": "summary", "radius_km": float(radius), "population_2025": total,
                                   "aqueduct_units": len(feet), "compound_facilities": len(e),
                                   "campus_count": len(camp), "compound_campus_count": int(camp[CAMP_FLAG].sum())}]))
    # added from the former main Figure 6: all three storage groups by distance and by country
    groups = [GROUP]
    pop_all = summary[summary.group.isin(groups)]
    rows.append(pop_all.assign(record_type="distance_group")[["record_type", "group", "radius_km", "population_2025",
                                                                   "facilities", "campuses", "aqueduct_units"]])
    cty = pd.read_csv(SF / "storage_first_population_by_country_25km.csv")
    top = cty[cty.group.eq(GROUP)].nlargest(12, "population_million").country.tolist()
    cg = cty[cty.country.isin(top) & cty.group.isin(groups)].assign(record_type="country_group")
    cg["country_rank"] = cg.country.map({c: i + 1 for i, c in enumerate(top)})
    rows.append(cg)
    s6 = pd.concat(rows, ignore_index=True, sort=False)
    s6.to_csv(S06, index=False)

    # ---------------------------------------------------------------- Supplementary Figure 7
    units = pd.read_csv(SF / f"storage_first_population_by_unit_25km_{GROUP}.csv")
    units["aqueduct_string_id"] = units.aqueduct_string_id.astype(str)
    cells = read_cached("cells", 25); cover = read_cached("cover", 25)
    by_unit = cells.groupby("aqueduct_string_id").population_2025.sum()
    checks["S07_unit_totals_match_population_table"] = bool(np.allclose(units.set_index("aqueduct_string_id").population_2025.reindex(by_unit.index), by_unit, atol=1.0))
    units = units.sort_values(["population_2025", "campus_memberships"], ascending=False).reset_index(drop=True)
    labels = unit_labels(e, camp)
    units["record_type"] = "catchment"; units["source_table"] = "catchment_distribution"
    units["unique_exposed_campuses"] = units.campus_memberships
    units["assigned_compound_facilities"] = units.facilities
    units["catchment_label"] = units.aqueduct_string_id.map(labels).fillna(units.representative_country)
    units["population_rank"] = np.arange(1, len(units) + 1)
    units["population_per_campus"] = units.population_2025 / units.unique_exposed_campuses
    units["cumulative_population"] = units.population_2025.cumsum()
    units["cumulative_population_percent"] = 100 * units.cumulative_population / units.population_2025.sum()
    units["cumulative_unique_campuses"] = units.unique_exposed_campuses.cumsum()
    units["cumulative_unique_campuses_percent"] = 100 * units.cumulative_unique_campuses / units.unique_exposed_campuses.sum()
    cont = []
    for continent, g in units.groupby("representative_continent", sort=False):
        v = g.population_per_campus.dropna()
        cont.append({"source_table": "catchment_distribution", "record_type": "continent_summary", "representative_continent": continent,
                     "catchments": len(g), "median_population_per_campus": v.median(),
                     "q25_population_per_campus": v.quantile(0.25), "q75_population_per_campus": v.quantile(0.75)})

    # campus ranking by standalone population and union curves
    pop = cells.set_index(["aqueduct_string_id", "row", "col"]).population_2025
    cover = cover.join(pop, on=["aqueduct_string_id", "row", "col"])
    standalone = cover.groupby("campus_id").population_2025.sum().sort_values(ascending=False)
    region = e.drop_duplicates("campus_id").set_index("campus_id").continent
    conc = []
    geographies = [("Global", standalone.index)] + [(r, standalone.index[standalone.index.map(region).to_numpy() == r])
                                                    for r in sorted(region.dropna().unique())]
    for geo, ids in geographies:
        ids = list(ids)
        if not ids:
            continue
        rank = pd.Series(np.arange(1, len(ids) + 1), index=ids)
        sub = cover[cover.campus_id.isin(ids)].assign(rank=lambda z: z.campus_id.map(rank))
        best = sub.groupby(["aqueduct_string_id", "row", "col"]).agg(rank=("rank", "min"), population_2025=("population_2025", "first"))
        denominator = float(best.population_2025.sum())
        for n in sorted({t for t in THRESHOLDS if t <= len(ids)} | {len(ids)}):
            value = float(best.loc[best["rank"] <= n, "population_2025"].sum())
            conc.append({"source_table": "regional_concentration", "record_type": "concentration_region", "geography": geo,
                         "top_n_campuses": n, "union_population_2025": value, "denominator_population_2025": denominator,
                         "cumulative_share_percent": 100 * value / denominator, "campus_total": len(ids), "radius_km": 25,
                         "ranking_metric": "standalone population within 25 km and the same Aqueduct unit (campuses with lower storage and high stress)",
                         "population_method": "cells credited to campuses with a qualifying facility within 25 km; union at each rank"})
    conc = pd.DataFrame(conc)
    g = conc[conc.geography.eq("Global")]
    checks["S07_global_curve_reaches_25km_total"] = abs(float(g.union_population_2025.iloc[-1]) - float(expected.loc[25.0])) < 1.0
    checks["S07_campus_total_is_compound_campuses"] = int(g.campus_total.iloc[0]) == int(camp[CAMP_FLAG].sum())
    # (c, d) the three 1.5-variability magnitude tests: concentration across areas and regional totals
    extra = []
    for g in MAGNITUDE_GROUPS:
        u = pd.read_csv(SF / f"storage_first_population_by_unit_25km_{g}.csv").sort_values("population_2025", ascending=False).reset_index(drop=True)
        extra.append(pd.DataFrame({"source_table": "group_comparison", "record_type": "area_concentration_group", "group": g,
                                   "rank": np.arange(1, len(u) + 1), "population_2025": u.population_2025,
                                   "cumulative_population_percent": 100 * u.population_2025.cumsum() / u.population_2025.sum()}))
    reg = pd.read_csv(SF / "storage_first_population_by_region_25km.csv")
    reg = reg[reg.group.isin(MAGNITUDE_GROUPS)]
    extra.append(reg.assign(source_table="group_comparison", record_type="region_group"))
    out = pd.concat([units, pd.DataFrame(cont), conc] + extra, ignore_index=True, sort=False)
    out.to_csv(S07, index=False)
    status = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": {k: bool(v) for k, v in checks.items()},
              "population_million": {f"{r}km": float(expected.loc[float(r)]) / 1e6 for r in (10, 25, 50)},
              "compound_campuses": int(camp[CAMP_FLAG].sum()), "aqueduct_units_25km": len(units)}
    (SF / "storage_first_supplementary_population_validation.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    if status["status"] != "PASS":
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["units", "cells", "assemble", "definitions", "assemble-definitions"])
    ap.add_argument("--definition", default="all", help="one of DEFINITIONS or 'all'")
    ap.add_argument("--radius", type=int, choices=[10, 25, 50])
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    a = ap.parse_args()
    if a.step == "units":
        step_units()
    elif a.step == "cells":
        step_cells(a.radius, a.chunk, a.nchunks)
    elif a.step == "definitions":
        step_definitions(a.definition)
    elif a.step == "assemble-definitions":
        assemble_definitions()
    else:
        step_assemble()


if __name__ == "__main__":
    main()
