#!/usr/bin/env python3
"""Print reproducible source counts without modifying the raw bundle."""

from __future__ import annotations

import csv
import json
import sqlite3
import os
from pathlib import Path


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "data/raw/facility_sources"
RAW = ROOT / "raw"


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    osm = load_json(RAW / "osm" / "osm-facilities_2026-09-13.json")
    print(f"OSM snapshot records: {len(osm['records']):,}")

    taginfo = load_json(RAW / "osm" / "taginfo_telecom_data_center_2026-10-24.json")
    current = next(row["count"] for row in taginfo["data"] if row["type"] == "all")
    print(f"OSM Taginfo current count ({taginfo['data_until']}): {current:,}")

    pdb = load_json(RAW / "peeringdb" / "facilities_api_2026-10-24.json")["data"]
    pdb_coords = sum(row.get("latitude") is not None and row.get("longitude") is not None for row in pdb)
    print(f"PeeringDB facilities: {len(pdb):,}; with coordinates: {pdb_coords:,}")

    ring = load_json(
        RAW
        / "ringmast4r"
        / "extracted"
        / "Global-Data-Center-Map-main"
        / "datacenters.json"
    )
    coordinate_rows = [row["city_coords"] for row in ring if isinstance(row.get("city_coords"), list) and len(row["city_coords"]) == 2]
    unique_pairs = {tuple(pair) for pair in coordinate_rows}
    print(
        f"Ringmast4r rows: {len(ring):,}; coordinate rows: {len(coordinate_rows):,}; "
        f"unique coordinate pairs: {len(unique_pairs):,}"
    )

    dca = RAW / "data_center_atlas" / "extracted"
    sites = read_csv(dca / "sites.csv")
    projects = read_csv(dca / "projects.csv")
    evidence = read_csv(dca / "evidence.csv")
    print(
        f"Data Center Atlas: {len(sites):,} sites; {len(projects):,} projects; "
        f"{len(evidence):,} evidence rows"
    )

    epoch = RAW / "epoch_ai" / "extracted"
    for filename in (
        "data_centers.csv",
        "data_center_timelines.csv",
        "data_center_chip_quantities.csv",
        "data_center_chillers.csv",
        "data_center_cooling_towers.csv",
    ):
        print(f"Epoch AI {filename}: {len(read_csv(epoch / filename)):,} rows")

    compute = load_json(RAW / "compute_atlas" / "facilities_main_2026-10-24.json")
    data_centers = sum(row.get("facilityType") == "data_center" for row in compute)
    exact = sum(row.get("location", {}).get("precision") == "exact" for row in compute)
    reported_water = sum(row.get("water", {}).get("reportedMgd") is not None for row in compute)
    print(
        f"Compute Atlas: {len(compute):,} total; {data_centers:,} data centers; "
        f"{exact:,} exact locations; {reported_water:,} with reported water"
    )

    gpkg = RAW / "im3_pnnl" / "im3_us_data_center_locations_v2026.02.09.gpkg"
    with sqlite3.connect(gpkg) as connection:
        for table in ("building", "campus", "point"):
            count = connection.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
            print(f"IM3/PNNL {table}: {count:,}")


if __name__ == "__main__":
    main()
