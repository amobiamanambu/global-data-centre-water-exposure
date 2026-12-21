#!/usr/bin/env python3
"""Normalize and conservatively deduplicate the downloaded data-center sources.

Rosa et al. is deliberately excluded from the merged records and used only as
an aggregate benchmark in the summary output.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "data/raw/facility_sources"
RAW = ROOT / "raw"
WORK = ROOT / "work"
WORK.mkdir(exist_ok=True)

ROSA_BENCHMARK = 9347
NATURAL_EARTH_COUNTRIES = ROOT / "metadata" / "ne_10m_admin_0_countries.geojson"

SOURCE_PRIORITY = {
    "data_center_atlas": 90,
    "epoch_ai": 85,
    "compute_atlas": 80,
    "im3_pnnl": 75,
    "osm": 70,
    "peeringdb": 65,
    "ringmast4r": 40,
    "non_us_registry": 35,
}

# Natural Earth omits or does not contain a few small islands and coastal
# points at this scale. These reviewed fallbacks are keyed to stable master IDs
# and preserve the original coordinates unchanged.
MANUAL_COUNTRY_OVERRIDES = {
    "GDC-5F66A9DB1E9B": "MV",  # Maldives
    "GDC-3B228F377D43": "PH",  # Philippines
    "GDC-569271EA9810": "HK",  # Hong Kong
    "GDC-E0FEAADB7B2A": "NR",  # Nauru
    "GDC-D0D68C5BB1D0": "IR",  # Iran
    "GDC-032BE76B6709": "FR",  # France; coastal landing station
    "GDC-C48C70403BF3": "AU",  # Australia; Hobart
    "GDC-7BF38AE21860": "TV",  # Tuvalu
    "GDC-468F1113FBEA": "PT",  # Portugal
    "GDC-6C4DC6220EDD": "HK",
    "GDC-BCE375BD056D": "HK",
    "GDC-DBF77935A108": "HK",
    "GDC-E721779E030E": "PH",
    "GDC-1F280A494585": "CN",  # Shenzhen, China
    "GDC-C9CB7DEB2D81": "HK",
    "GDC-A44DA6319D14": "HK",
    "GDC-F72D66AD0716": "CA",  # Baie-D'Urfe, Canada
    "GDC-432A3C3B4B43": "YT",  # Mayotte
}

GENERIC_NAMES = {
    "data center",
    "data centre",
    "datacenter",
    "data center campus",
    "data centre campus",
    "facility",
    "campus",
    "server room",
    "unknown",
    "unnamed",
    "unnamed data center",
    "unnamed data centre",
    "unknown data center",
    "unknown data centre",
}

ADDRESS_REPLACEMENTS = {
    "street": "st",
    "road": "rd",
    "avenue": "ave",
    "boulevard": "blvd",
    "drive": "dr",
    "lane": "ln",
    "highway": "hwy",
    "parkway": "pkwy",
    "circle": "cir",
    "court": "ct",
    "place": "pl",
    "terrace": "ter",
    "mount": "mt",
    "saint": "st",
}

COUNTRY_ALIASES = {
    "usa": "US",
    "u s a": "US",
    "us": "US",
    "u s": "US",
    "united states of america": "US",
    "america": "US",
    "uk": "GB",
    "u k": "GB",
    "great britain": "GB",
    "united kingdom": "GB",
    "britain": "GB",
    "england": "GB",
    "south korea": "KR",
    "korea south": "KR",
    "republic of korea": "KR",
    "north korea": "KP",
    "russia": "RU",
    "russian federation": "RU",
    "vietnam": "VN",
    "viet nam": "VN",
    "taiwan": "TW",
    "hong kong": "HK",
    "macao": "MO",
    "macau": "MO",
    "czechia": "CZ",
    "czech republic": "CZ",
    "turkiye": "TR",
    "turkey": "TR",
    "uae": "AE",
    "u a e": "AE",
    "united arab emirates": "AE",
    "bolivia": "BO",
    "venezuela": "VE",
    "tanzania": "TZ",
    "moldova": "MD",
    "iran": "IR",
    "syria": "SY",
    "laos": "LA",
    "brunei": "BN",
    "palestine": "PS",
    "ivory coast": "CI",
    "cote d ivoire": "CI",
    "democratic republic of the congo": "CD",
    "dr congo": "CD",
    "republic of the congo": "CG",
    "congo": "CG",
    "cape verde": "CV",
    "cabo verde": "CV",
    "eswatini": "SZ",
    "swaziland": "SZ",
    "myanmar": "MM",
    "burma": "MM",
    "north macedonia": "MK",
    "macedonia": "MK",
    "micronesia": "FM",
    "timor leste": "TL",
    "east timor": "TL",
    "kosovo": "XK",
    # Common multilingual labels observed in the directory source.
    "canada": "CA",
    "mexico": "MX",
    "espana": "ES",
    "spain": "ES",
    "paises bajos": "NL",
    "nederland": "NL",
    "netherlands": "NL",
    "japon": "JP",
    "japan": "JP",
    "belgica": "BE",
    "belgium": "BE",
    "alemania": "DE",
    "germany": "DE",
    "francia": "FR",
    "france": "FR",
    "italia": "IT",
    "italy": "IT",
    "brasil": "BR",
    "brazil": "BR",
    "suiza": "CH",
    "switzerland": "CH",
    "suecia": "SE",
    "sweden": "SE",
    "dinamarca": "DK",
    "denmark": "DK",
    "noruega": "NO",
    "norway": "NO",
    "norge": "NO",
    "noorwegen": "NO",
    "finlandia": "FI",
    "finland": "FI",
    "suomi": "FI",
    "austria": "AT",
    "australia": "AU",
    "nueva zelanda": "NZ",
    "new zealand": "NZ",
    "singapur": "SG",
    "singapore": "SG",
    "tailandia": "TH",
    "thailand": "TH",
    "indonesia": "ID",
    "malasia": "MY",
    "malaysia": "MY",
    "india": "IN",
    "china": "CN",
    "polonia": "PL",
    "poland": "PL",
    "polska": "PL",
    "irlanda": "IE",
    "ireland": "IE",
    "portugal": "PT",
    "grecia": "GR",
    "greece": "GR",
    "rumania": "RO",
    "romania": "RO",
    "bulgaria": "BG",
    "ucrania": "UA",
    "ukraine": "UA",
    "argentina": "AR",
    "colombia": "CO",
    "chile": "CL",
    "peru": "PE",
    "sudafrica": "ZA",
    "south africa": "ZA",
    "arabia saudita": "SA",
    "saudi arabia": "SA",
    "belgie": "BE",
    "svizzera": "CH",
    "turquia": "TR",
    "sverige": "SE",
    "republica dominicana": "DO",
    "the gambia": "GM",
    "israel": "IL",
    "egipto": "EG",
    "egypt": "EG",
    "marruecos": "MA",
    "morocco": "MA",
    "nigeria": "NG",
    "kenia": "KE",
    "kenya": "KE",
}


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def ascii_fold(value: Any) -> str:
    text = unicodedata.normalize("NFKD", clean_text(value))
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def norm(value: Any) -> str:
    text = ascii_fold(value).lower()
    text = re.sub(r"#[a-z_]+", " ", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def norm_name(value: Any) -> str:
    text = norm(value)
    tokens = [
        token
        for token in text.split()
        if token
        not in {
            "inc",
            "incorporated",
            "llc",
            "ltd",
            "limited",
            "plc",
            "corp",
            "corporation",
            "company",
            "co",
            "gmbh",
            "sa",
            "srl",
            "bv",
            "ag",
            "pty",
        }
    ]
    return " ".join(tokens)


def norm_address(value: Any) -> str:
    tokens = norm(value).split()
    return " ".join(ADDRESS_REPLACEMENTS.get(token, token) for token in tokens)


def is_distinctive_name(value: str) -> bool:
    return bool(value) and value not in GENERIC_NAMES and len(value) >= 5 and any(ch.isalpha() for ch in value)


def as_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def join_nonempty(values: Iterable[Any], separator: str = "; ", limit: int = 30000) -> str:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = clean_text(value)
        if not text or text.lower() in {"unknown", "nan", "none", "null"}:
            continue
        key = norm(text)
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    joined = separator.join(result)
    return joined if len(joined) <= limit else joined[: limit - 14] + " [truncated]"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def source_family(source: str) -> str:
    """Group records that share an underlying coordinate lineage."""
    return "osm_lineage" if source in {"osm", "im3_pnnl"} else source


def point_in_ring(longitude: float, latitude: float, ring: list[list[float]]) -> bool:
    inside = False
    previous = len(ring) - 1
    for index, (x1, y1) in enumerate(ring):
        x2, y2 = ring[previous]
        if (y1 > latitude) != (y2 > latitude):
            intersection = (x2 - x1) * (latitude - y1) / (y2 - y1) + x1
            if longitude < intersection:
                inside = not inside
        previous = index
    return inside


def point_in_polygon(longitude: float, latitude: float, polygon: list[list[list[float]]]) -> bool:
    if not polygon or not point_in_ring(longitude, latitude, polygon[0]):
        return False
    return not any(point_in_ring(longitude, latitude, hole) for hole in polygon[1:])


def geometry_contains_point(geometry: dict[str, Any], longitude: float, latitude: float) -> bool:
    if geometry.get("type") == "Polygon":
        return point_in_polygon(longitude, latitude, geometry.get("coordinates", []))
    if geometry.get("type") == "MultiPolygon":
        return any(
            point_in_polygon(longitude, latitude, polygon)
            for polygon in geometry.get("coordinates", [])
        )
    return False


def load_natural_earth_features() -> list[dict[str, Any]]:
    if not NATURAL_EARTH_COUNTRIES.exists():
        return []
    payload = json.loads(NATURAL_EARTH_COUNTRIES.read_text(encoding="utf-8"))
    return payload.get("features", [])


NATURAL_EARTH_FEATURES = load_natural_earth_features()


def infer_country_iso2(latitude: float, longitude: float) -> str:
    for feature in NATURAL_EARTH_FEATURES:
        if not geometry_contains_point(feature.get("geometry", {}), longitude, latitude):
            continue
        iso = clean_text(feature.get("properties", {}).get("ISO_A2", "")).upper()
        if iso == "CN-TW":
            return "TW"
        if re.fullmatch(r"[A-Z]{2}", iso):
            return iso
    return ""


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    sequence = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    jaccard = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    return max(sequence, jaccard)


def parse_iso_table() -> tuple[dict[str, str], dict[str, str]]:
    name_to_iso: dict[str, str] = {}
    iso_to_name: dict[str, str] = {}
    path = Path("/usr/share/zoneinfo/iso3166.tab")
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            code, name = line.split("\t", 1)
            iso_to_name[code] = name
            name_to_iso[norm(name)] = code
    name_to_iso.update(COUNTRY_ALIASES)
    iso_to_name.update(
        {
            "US": "United States",
            "GB": "United Kingdom",
            "KR": "South Korea",
            "RU": "Russia",
            "TW": "Taiwan",
            "CZ": "Czech Republic",
            "TR": "Turkey",
            "XK": "Kosovo",
        }
    )
    return name_to_iso, iso_to_name


NAME_TO_ISO, ISO_TO_NAME = parse_iso_table()


def country_key(country: Any, iso2: Any = "") -> str:
    iso = clean_text(iso2).upper()
    if re.fullmatch(r"[A-Z]{2}", iso):
        return iso
    raw = clean_text(country)
    if raw in {"香港", "Hong Kong SAR"}:
        return "HK"
    if raw in {"Россия", "Российская Федерация"}:
        return "RU"
    if raw in {"България"}:
        return "BG"
    text = norm(raw)
    if text.startswith("taiwan "):
        return "TW"
    if text.startswith("singapore "):
        return "SG"
    if re.fullmatch(r"[a-z]{2}", text):
        return text.upper()
    return NAME_TO_ISO.get(text, text.upper())


@dataclass
class Record:
    source: str
    source_record_id: str
    name: str = ""
    operator: str = ""
    owner: str = ""
    country: str = ""
    country_iso2: str = ""
    city: str = ""
    state: str = ""
    street_address: str = ""
    postal_code: str = ""
    latitude: float | None = None
    longitude: float | None = None
    location_quality: str = "none"
    location_score: int = 0
    record_scope: str = "facility"
    status: str = ""
    capacity_mw: float | None = None
    cooling_type: str = ""
    water_mgd: float | None = None
    ai_classification: str = ""
    year_announced: int | None = None
    year_start: int | None = None
    investment_usd: float | None = None
    gpu_count: float | None = None
    source_url: str = ""
    notes: str = ""
    osm_id_hint: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def finalize(self) -> "Record":
        self.name_key = norm_name(self.name)
        self.operator_key = norm_name(self.operator)
        self.country_key = country_key(self.country, self.country_iso2)
        self.city_key = norm(self.city)
        address_parts = [self.street_address, self.postal_code, self.city, self.state]
        self.address_key = norm_address(" ".join(part for part in address_parts if clean_text(part)))
        self.distinctive = is_distinctive_name(self.name_key) and self.name_key != self.city_key
        return self


def load_osm() -> list[Record]:
    data = json.loads((RAW / "osm" / "osm-facilities_2026-09-13.json").read_text(encoding="utf-8"))
    records = []
    for row in data["records"]:
        coords = row.get("coordinates") or [None, None]
        kind = row.get("id", "").split("-")[1] if row.get("id", "").startswith("osm-") else "object"
        osm_id = row.get("id", "").split("-")[-1]
        records.append(
            Record(
                source="osm",
                source_record_id=row.get("id", ""),
                name=row.get("name", ""),
                operator=row.get("operator", ""),
                country=row.get("country", ""),
                city=row.get("city", ""),
                latitude=as_float(coords[1]),
                longitude=as_float(coords[0]),
                location_quality="mapped_point" if kind == "node" else "mapped_geometry_center",
                location_score=4,
                record_scope="facility",
                status=row.get("status", ""),
                capacity_mw=as_float(row.get("capacityMW")),
                ai_classification=row.get("aiStatus", ""),
                source_url=(row.get("source") or {}).get("url", ""),
                notes=row.get("statusNote", ""),
                osm_id_hint=osm_id.lstrip("0") or "0",
            ).finalize()
        )
    return records


def load_peeringdb() -> list[Record]:
    data = json.loads((RAW / "peeringdb" / "facilities_api_2026-10-24.json").read_text(encoding="utf-8"))["data"]
    records = []
    for row in data:
        lat, lon = as_float(row.get("latitude")), as_float(row.get("longitude"))
        street = join_nonempty([row.get("address1"), row.get("address2"), row.get("suite")], " ")
        records.append(
            Record(
                source="peeringdb",
                source_record_id=f"fac/{row.get('id')}",
                name=row.get("name", ""),
                operator=row.get("org_name", ""),
                owner=row.get("org_name", ""),
                country_iso2=row.get("country", ""),
                city=row.get("city", ""),
                state=row.get("state", ""),
                street_address=street,
                postal_code=row.get("zipcode", ""),
                latitude=lat,
                longitude=lon,
                location_quality="address_point" if lat is not None and lon is not None else "address_only",
                location_score=3 if lat is not None and lon is not None else 0,
                record_scope="facility",
                status=row.get("status", ""),
                source_url=f"https://www.peeringdb.com/fac/{row.get('id')}",
                notes=join_nonempty([row.get("notes"), row.get("website")]),
            ).finalize()
        )
    return records


def load_ringmast4r() -> list[Record]:
    path = RAW / "ringmast4r" / "extracted" / "Global-Data-Center-Map-main" / "datacenters.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for index, row in enumerate(data, start=1):
        coords = row.get("city_coords")
        lat = as_float(coords[0]) if isinstance(coords, list) and len(coords) == 2 else None
        lon = as_float(coords[1]) if isinstance(coords, list) and len(coords) == 2 else None
        records.append(
            Record(
                source="ringmast4r",
                source_record_id=f"row/{index}",
                name=row.get("name", ""),
                operator=row.get("company", ""),
                country=row.get("country", ""),
                city=row.get("city", ""),
                state=row.get("state", ""),
                street_address=row.get("street", ""),
                postal_code=row.get("zip", ""),
                latitude=lat,
                longitude=lon,
                location_quality="city_centroid" if lat is not None and lon is not None else ("address_only" if row.get("street") else "city_only"),
                location_score=1 if lat is not None and lon is not None else 0,
                record_scope="facility_directory_entry",
                source_url="https://github.com/Ringmast4r/Global-Data-Center-Map",
                notes=row.get("address", ""),
            ).finalize()
        )
    return records


def load_data_center_atlas() -> list[Record]:
    base = RAW / "data_center_atlas" / "extracted"
    with (base / "projects.csv").open(encoding="utf-8", newline="") as handle:
        projects = list(csv.DictReader(handle))
    by_site: dict[str, list[dict[str, str]]] = defaultdict(list)
    for project in projects:
        by_site[project["site_id"]].append(project)

    records = []
    with (base / "sites.csv").open(encoding="utf-8", newline="") as handle:
        for site in csv.DictReader(handle):
            linked = by_site.get(site["site_id"], [])
            operators = join_nonempty(project.get("operator") for project in linked)
            owners = join_nonempty(project.get("owner") for project in linked)
            statuses = join_nonempty(project.get("last_observed_physical_status") for project in linked)
            source_urls = join_nonempty(
                url
                for project in linked
                for url in (project.get("status_source_url"), project.get("geometry_source_url"))
            )
            capacities = []
            investments = []
            gpu_counts = []
            for project in linked:
                try:
                    observations = json.loads(project.get("power_observations_json") or "[]")
                except json.JSONDecodeError:
                    observations = []
                for observation in observations:
                    if clean_text(observation.get("unit")).upper() == "MW":
                        value = as_float(observation.get("base"))
                        if value is not None:
                            capacities.append(value)
                try:
                    details = json.loads(project.get("project_details_json") or "[]")
                except json.JSONDecodeError:
                    details = []
                if isinstance(details, dict):
                    details = [details]
                for detail in details:
                    label = norm(detail.get("metric") or detail.get("label"))
                    value = as_float(detail.get("value") or detail.get("base"))
                    if value is None:
                        continue
                    if "invest" in label or "capital" in label:
                        investments.append(value)
                    if "gpu" in label or "accelerator" in label:
                        gpu_counts.append(value)

            precision_text = " ".join(
                [
                    site.get("geometry_use_scopes_json", ""),
                    site.get("geometry_precision_scopes_json", ""),
                    site.get("geometry_scope_classes_json", ""),
                    site.get("geometry_authority_classes_json", ""),
                ]
            ).lower()
            if any(token in precision_text for token in ("centroid", "admin2", "country_context", "locality")):
                quality, score = "administrative_or_locality_anchor", 1
            elif site.get("geometry_type") in {"Polygon", "MultiPolygon"} or any(
                token in precision_text for token in ("official_boundary", "campus_locator", "site_locator", "cadastral")
            ):
                quality, score = "verified_site_or_boundary", 5
            else:
                quality, score = "sourced_site_point", 4
            records.append(
                Record(
                    source="data_center_atlas",
                    source_record_id=site["site_id"],
                    name=site.get("name", ""),
                    operator=operators,
                    owner=owners,
                    country=site.get("country", ""),
                    country_iso2=site.get("country_iso_a2", ""),
                    latitude=as_float(site.get("latitude")),
                    longitude=as_float(site.get("longitude")),
                    location_quality=quality,
                    location_score=score,
                    record_scope="campus_or_site",
                    status=statuses,
                    capacity_mw=max(capacities) if capacities else None,
                    investment_usd=max(investments) if investments else None,
                    gpu_count=max(gpu_counts) if gpu_counts else None,
                    source_url=source_urls or "https://kiankyars.github.io/datacenter-atlas/",
                    notes=join_nonempty(
                        [
                            site.get("verification_posture"),
                            site.get("geometry_precision_scopes_json"),
                            site.get("horizontal_uncertainty_unknown_reason"),
                        ]
                    ),
                ).finalize()
            )
    return records


def load_compute_atlas() -> list[Record]:
    path = RAW / "compute_atlas" / "facilities_main_2026-10-24.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for row in data:
        if row.get("facilityType") != "data_center":
            continue
        location = row.get("location") or {}
        precision = location.get("precision", "")
        if precision == "exact":
            quality, score = "exact_site", 5
        elif precision == "approximate":
            quality, score = "approximate_site", 3
        else:
            quality, score = "representative_multi_site", 1
        capacity_values = [as_float(value) for value in (row.get("capacityMw") or {}).values()]
        capacity_values = [value for value in capacity_values if value is not None]
        water = row.get("water") or {}
        source_urls = join_nonempty(source.get("url") for source in row.get("sources") or [])
        records.append(
            Record(
                source="compute_atlas",
                source_record_id=row.get("id", ""),
                name=row.get("name", ""),
                operator=row.get("operator", ""),
                country="United States",
                country_iso2="US",
                city=location.get("city", ""),
                state=location.get("state", ""),
                street_address=location.get("street", ""),
                postal_code=location.get("postalCode", ""),
                latitude=as_float(location.get("lat")),
                longitude=as_float(location.get("lon")),
                location_quality=quality,
                location_score=score,
                record_scope="facility",
                status=row.get("status", ""),
                capacity_mw=max(capacity_values) if capacity_values else None,
                cooling_type=water.get("coolingType", ""),
                water_mgd=as_float(water.get("reportedMgd")),
                ai_classification=row.get("aiClassification", ""),
                source_url=source_urls or "https://www.compute-atlas.com/data",
                notes=row.get("notes", ""),
            ).finalize()
        )
    return records


def load_im3() -> list[Record]:
    path = RAW / "im3_pnnl" / "im3_us_data_center_locations_v2026.02.09.gpkg"
    records = []
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        for layer in ("building", "campus", "point"):
            for row in connection.execute(
                f'SELECT id, state, state_abb, county, operator, name, sqft, lon, lat, type FROM "{layer}"'
            ):
                osm_id = clean_text(row["id"]).lstrip("0") or "0"
                quality = "building_polygon" if layer == "building" else ("campus_polygon" if layer == "campus" else "mapped_point")
                score = 5 if layer in {"building", "campus"} else 4
                records.append(
                    Record(
                        source="im3_pnnl",
                        source_record_id=f"{layer}/{row['id']}",
                        name=clean_text(row["name"]),
                        operator=clean_text(row["operator"]),
                        country="United States",
                        country_iso2="US",
                        state=clean_text(row["state_abb"] or row["state"]),
                        city="",
                        latitude=as_float(row["lat"]),
                        longitude=as_float(row["lon"]),
                        location_quality=quality,
                        location_score=score,
                        record_scope=layer,
                        source_url="https://doi.org/10.57931/3017294",
                        notes=join_nonempty([row["county"], f"Footprint square feet: {row['sqft']}" if row["sqft"] else ""]),
                        osm_id_hint=osm_id,
                    ).finalize()
                )
    return records


def load_epoch() -> list[Record]:
    base = RAW / "epoch_ai" / "extracted"
    centers = pd.read_csv(base / "data_centers.csv")
    timelines = pd.read_csv(base / "data_center_timelines.csv")
    timeline_groups = {name: group for name, group in timelines.groupby("Data center")}
    records = []
    for index, row in centers.iterrows():
        name = clean_text(row.get("Name"))
        group = timeline_groups.get(name)
        status = ""
        water = None
        first_year = None
        if group is not None and not group.empty:
            dated = group.copy()
            dated["Date"] = pd.to_datetime(dated["Date"], errors="coerce")
            dated = dated.sort_values("Date")
            valid_dates = dated["Date"].dropna()
            if not valid_dates.empty:
                first_year = int(valid_dates.iloc[0].year)
            latest_status = dated["Construction status"].dropna()
            status = clean_text(latest_status.iloc[-1]) if not latest_status.empty else ""
            water_values = pd.to_numeric(dated["Water use (MGD)"], errors="coerce").dropna()
            if not water_values.empty:
                water = float(water_values.max())
        records.append(
            Record(
                source="epoch_ai",
                source_record_id=f"center/{index + 1}",
                name=name,
                operator=clean_text(row.get("Owner")),
                owner=clean_text(row.get("Owner")),
                country=clean_text(row.get("Country")),
                street_address=clean_text(row.get("Address")),
                location_quality="address_only" if clean_text(row.get("Address")) else "country_only",
                location_score=0,
                record_scope="major_ai_campus",
                status=status,
                capacity_mw=as_float(row.get("Current power (MW)")),
                water_mgd=water,
                ai_classification="major_ai_data_center",
                year_start=first_year,
                investment_usd=(as_float(row.get("Current total capital cost (2025 USD billions)")) or 0) * 1_000_000_000
                if as_float(row.get("Current total capital cost (2025 USD billions)")) is not None
                else None,
                gpu_count=as_float(row.get("Current H100 equivalents")),
                source_url=clean_text(row.get("Selected Sources")) or "https://epoch.ai/data/ai-data-centers",
                notes=join_nonempty([row.get("Project"), row.get("Current chip types"), row.get("All chip types")]),
            ).finalize()
        )
    return records


def load_non_us_registry() -> list[Record]:
    path = RAW / "non_us_registry" / "extracted" / "non-us-data-center-registry-main" / "Non-US Data Center Registry _7_30.xlsx"
    frame = pd.read_excel(path, sheet_name="infrastructure project data")
    frame = frame[frame["project_type"].fillna("").str.contains("Data Center", case=False)]
    records = []
    for _, row in frame.iterrows():
        operator = join_nonempty(
            [
                row.get("domestic_operator"),
                row.get("us_operator_companies"),
                row.get("chinese_operator_companies"),
                row.get("other_operator_company"),
            ]
        )
        status = "reported_roadblock" if bool(row.get("tf_roadblocks")) else "project_reported"
        records.append(
            Record(
                source="non_us_registry",
                source_record_id=clean_text(row.get("p_id")),
                name=clean_text(row.get("description")),
                operator=operator,
                country=clean_text(row.get("country")),
                location_quality="country_only",
                location_score=0,
                record_scope="project_only",
                status=status,
                ai_classification="ai_ml" if bool(row.get("ai_ml")) else "",
                year_announced=int(row.get("year_announced")) if as_float(row.get("year_announced")) else None,
                year_start=int(row.get("year_start")) if as_float(row.get("year_start")) else None,
                investment_usd=as_float(row.get("Total investment")),
                gpu_count=as_float(row.get("gpu_count")),
                source_url=clean_text(row.get("url")),
                notes=join_nonempty([row.get("project_type"), row.get("primary_use_case"), row.get("collaboration_type")]),
            ).finalize()
        )
    return records


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size
        self.methods: dict[int, set[str]] = defaultdict(set)

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int, method: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            self.methods[a].add(method)
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
        self.methods[a].update(self.methods.pop(b, set()))
        self.methods[a].add(method)


def conflicting_locations(a: Record, b: Record, threshold_m: float) -> bool:
    if None in (a.latitude, a.longitude, b.latitude, b.longitude):
        return False
    if a.location_score < 3 or b.location_score < 3:
        return False
    return haversine_m(a.latitude, a.longitude, b.latitude, b.longitude) > threshold_m


def deduplicate(records: list[Record]) -> tuple[UnionFind, dict[int, list[int]]]:
    uf = UnionFind(len(records))

    # Exact OSM object identity links PNNL-derived records to the OSM layer.
    osm_ids: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record.osm_id_hint:
            osm_ids[record.osm_id_hint].append(index)
    for indices in osm_ids.values():
        for index in indices[1:]:
            uf.union(indices[0], index, "shared_osm_id")

    # Exact standardized address. Require a street number or a long street label.
    address_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record.address_key and (re.search(r"\b\d+\b", record.address_key) or len(record.address_key) >= 16):
            address_groups[(record.country_key, record.address_key)].append(index)
    for indices in address_groups.values():
        for index in indices[1:]:
            if not conflicting_locations(records[indices[0]], records[index], 2_500):
                uf.union(indices[0], index, "exact_standardized_address")

    # Exact distinctive name within the same city/country.
    name_city_groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    name_country_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if not record.distinctive:
            continue
        if record.city_key:
            name_city_groups[(record.country_key, record.city_key, record.name_key)].append(index)
        else:
            name_country_groups[(record.country_key, record.name_key)].append(index)
    for indices in name_city_groups.values():
        for index in indices[1:]:
            if not conflicting_locations(records[indices[0]], records[index], 2_000):
                uf.union(indices[0], index, "exact_name_city_country")
    for indices in name_country_groups.values():
        for index in indices[1:]:
            if not conflicting_locations(records[indices[0]], records[index], 1_000):
                uf.union(indices[0], index, "exact_name_country_no_city")

    # Close spatial matches. City centroids and administrative anchors never enter this step.
    grid_size = 0.005
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    spatial_indices = []
    for index, record in enumerate(records):
        if record.location_score >= 3 and record.latitude is not None and record.longitude is not None:
            cell = (math.floor(record.latitude / grid_size), math.floor(record.longitude / grid_size))
            grid[cell].append(index)
            spatial_indices.append(index)

    examined: set[tuple[int, int]] = set()
    for index in spatial_indices:
        a = records[index]
        cell = (math.floor(a.latitude / grid_size), math.floor(a.longitude / grid_size))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((cell[0] + dx, cell[1] + dy), []):
                    if other <= index or (index, other) in examined:
                        continue
                    examined.add((index, other))
                    b = records[other]
                    if a.country_key and b.country_key and a.country_key != b.country_key:
                        continue
                    distance = haversine_m(a.latitude, a.longitude, b.latitude, b.longitude)
                    name_sim = similarity(a.name_key, b.name_key)
                    operator_sim = similarity(a.operator_key, b.operator_key)
                    if a.distinctive and b.distinctive and a.name_key == b.name_key and distance <= 1_000:
                        uf.union(index, other, "exact_name_within_1km")
                    elif distance <= 500 and a.distinctive and b.distinctive and name_sim >= 0.88 and operator_sim >= 0.72:
                        uf.union(index, other, "fuzzy_name_operator_within_500m")
                    elif distance <= 250 and a.distinctive and b.distinctive and name_sim >= 0.95:
                        uf.union(index, other, "very_close_fuzzy_name")
                    elif (
                        distance <= 75
                        and a.operator_key
                        and b.operator_key
                        and a.operator_key not in {"unknown", "unnamed"}
                        and b.operator_key not in {"unknown", "unnamed"}
                        and operator_sim >= 0.92
                        and (not a.distinctive or not b.distinctive)
                    ):
                        uf.union(index, other, "same_operator_within_75m")

    clusters: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        clusters[uf.find(index)].append(index)
    return uf, clusters


def choose_text(component: list[Record], field_name: str, prefer_longer: bool = False) -> str:
    candidates = []
    for record in component:
        value = clean_text(getattr(record, field_name))
        if not value or value.lower() in {"unknown", "unnamed", "none", "nan"}:
            continue
        priority = SOURCE_PRIORITY[record.source]
        if prefer_longer:
            priority += min(len(value), 80) / 100
        candidates.append((priority, value))
    return max(candidates, default=(0, ""))[1]


def choose_location(component: list[Record]) -> Record | None:
    candidates = [record for record in component if record.latitude is not None and record.longitude is not None]
    if not candidates:
        return None
    return max(candidates, key=lambda record: (record.location_score, SOURCE_PRIORITY[record.source]))


def numeric_max(component: list[Record], field_name: str) -> float | None:
    values = [getattr(record, field_name) for record in component]
    values = [value for value in values if value is not None and math.isfinite(float(value))]
    return max(values) if values else None


def numeric_min(component: list[Record], field_name: str) -> int | None:
    values = [getattr(record, field_name) for record in component]
    values = [int(value) for value in values if value is not None]
    return min(values) if values else None


def master_rows(records: list[Record], uf: UnionFind, clusters: dict[int, list[int]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    masters = []
    crosswalk = []
    ordered_clusters = sorted(clusters.items(), key=lambda item: min(item[1]))
    for root, indices in ordered_clusters:
        component = [records[index] for index in indices]
        stable_text = "|".join(sorted(f"{record.source}:{record.source_record_id}" for record in component))
        master_id = "GDC-" + hashlib.sha1(stable_text.encode("utf-8")).hexdigest()[:12].upper()
        methods = sorted(uf.methods.get(uf.find(root), set()))
        sources = sorted({record.source for record in component})
        facility_records = [record for record in component if record.record_scope != "project_only"]
        candidate_class = "physical_facility_candidate" if facility_records else "project_only"
        location = choose_location(component)
        address = choose_text(component, "street_address", prefer_longer=True)
        if location:
            spatial_tier = (
                "satellite_ready"
                if location.location_score >= 4
                else "site_approximate"
                if location.location_score == 3
                else "city_centroid"
            )
        elif address:
            spatial_tier = "address_only"
        elif choose_text(component, "city"):
            spatial_tier = "city_only"
        else:
            spatial_tier = "country_only"

        if not methods:
            confidence = "single_source_unmatched"
        elif any("fuzzy" in method or "same_operator" in method for method in methods):
            confidence = "medium"
        else:
            confidence = "high"

        country_iso = next((record.country_key for record in component if re.fullmatch(r"[A-Z]{2}", record.country_key)), "")
        country_assignment_method = "source_reported" if country_iso else "unresolved"
        if not country_iso and location:
            inferred_country = infer_country_iso2(location.latitude, location.longitude)
            if inferred_country:
                country_iso = inferred_country
                country_assignment_method = "natural_earth_point_in_polygon"
        if not country_iso and master_id in MANUAL_COUNTRY_OVERRIDES:
            country_iso = MANUAL_COUNTRY_OVERRIDES[master_id]
            country_assignment_method = "manual_coordinate_review"
        country_display = ISO_TO_NAME.get(country_iso, "") or choose_text(component, "country") or country_iso
        status = join_nonempty(record.status for record in sorted(component, key=lambda r: -SOURCE_PRIORITY[r.source]))
        source_urls = join_nonempty(record.source_url for record in component)
        source_ids = join_nonempty(f"{record.source}:{record.source_record_id}" for record in component)
        source_names = "; ".join(sources)
        scopes = join_nonempty(record.record_scope for record in component)
        operator_display = join_nonempty(
            record.operator for record in sorted(component, key=lambda r: -SOURCE_PRIORITY[r.source])
        )
        canonical_name = choose_text(component, "name", prefer_longer=True) or operator_display
        if not canonical_name:
            first_record = min(component, key=lambda r: (r.source, r.source_record_id))
            canonical_name = f"Unnamed data center ({first_record.source}:{first_record.source_record_id})"
        notes = join_nonempty(
            (record.notes for record in sorted(component, key=lambda r: -SOURCE_PRIORITY[r.source])),
            limit=8000,
        )
        coordinate_source = location.source if location else ""
        coordinate_validation_status = "no_coordinate"
        coordinate_validation_distance_km = None
        coordinate_validation_sources = ""
        if location:
            independent_locations = [
                record
                for record in component
                if record.latitude is not None
                and record.longitude is not None
                and record.location_score >= 3
                and source_family(record.source) != source_family(location.source)
            ]
            if independent_locations:
                nearest = min(
                    independent_locations,
                    key=lambda record: haversine_m(
                        location.latitude,
                        location.longitude,
                        record.latitude,
                        record.longitude,
                    ),
                )
                coordinate_validation_distance_km = haversine_m(
                    location.latitude,
                    location.longitude,
                    nearest.latitude,
                    nearest.longitude,
                ) / 1000
                coordinate_validation_sources = "; ".join(
                    sorted({record.source for record in independent_locations})
                )
                if coordinate_validation_distance_km <= 0.1:
                    coordinate_validation_status = "corroborated_within_100m"
                elif coordinate_validation_distance_km <= 1:
                    coordinate_validation_status = "corroborated_within_1km"
                elif coordinate_validation_distance_km <= 5:
                    coordinate_validation_status = "corroborated_within_5km"
                else:
                    coordinate_validation_status = "cross_source_conflict_over_5km"
            else:
                coordinate_validation_status = "single_source_or_shared_lineage"

        coordinate_use_recommendation = {
            "satellite_ready": "parcel_or_imagery_screening",
            "site_approximate": "basin_scale_screening",
            "city_centroid": "country_or_regional_screening",
            "address_only": "geocode_before_spatial_analysis",
            "city_only": "geocode_before_spatial_analysis",
            "country_only": "not_for_point_spatial_analysis",
        }[spatial_tier]
        manual_review = bool(
            confidence == "medium"
            or len(component) >= 6
            or len([record for record in component if record.source == "ringmast4r"]) > 1
            or coordinate_validation_status == "cross_source_conflict_over_5km"
        )

        masters.append(
            {
                "master_id": master_id,
                "canonical_name": canonical_name,
                "operator": operator_display,
                "owner": join_nonempty(record.owner for record in sorted(component, key=lambda r: -SOURCE_PRIORITY[r.source])),
                "country": country_display,
                "country_iso2": country_iso,
                "country_assignment_method": country_assignment_method,
                "city": choose_text(component, "city"),
                "state": choose_text(component, "state"),
                "street_address": address,
                "postal_code": choose_text(component, "postal_code"),
                "latitude": location.latitude if location else None,
                "longitude": location.longitude if location else None,
                "location_quality": location.location_quality if location else ("address_only" if address else "none"),
                "coordinate_source": coordinate_source,
                "spatial_tier": spatial_tier,
                "coordinate_validation_status": coordinate_validation_status,
                "coordinate_validation_distance_km": coordinate_validation_distance_km,
                "coordinate_validation_sources": coordinate_validation_sources,
                "coordinate_use_recommendation": coordinate_use_recommendation,
                "candidate_class": candidate_class,
                "record_scope": scopes,
                "status_values": status,
                "capacity_mw_max_reported": numeric_max(component, "capacity_mw"),
                "cooling_type": join_nonempty(record.cooling_type for record in component),
                "water_mgd_max_reported": numeric_max(component, "water_mgd"),
                "ai_classification": join_nonempty(record.ai_classification for record in component),
                "year_announced_min": numeric_min(component, "year_announced"),
                "year_start_min": numeric_min(component, "year_start"),
                "investment_usd_max_reported": numeric_max(component, "investment_usd"),
                "gpu_count_max_reported": numeric_max(component, "gpu_count"),
                "source_count": len(sources),
                "source_names": source_names,
                "source_record_count": len(component),
                "duplicate_records_collapsed": len(component) - 1,
                "dedup_confidence": confidence,
                "dedup_methods": "; ".join(methods),
                "manual_review": manual_review,
                "source_record_ids": source_ids,
                "source_urls": source_urls,
                "notes": notes,
            }
        )
        for record in component:
            crosswalk.append(
                {
                    "master_id": master_id,
                    "source": record.source,
                    "source_record_id": record.source_record_id,
                    "source_name": record.name,
                    "source_operator": record.operator,
                    "source_country": record.country or record.country_iso2,
                    "source_city": record.city,
                    "source_latitude": record.latitude,
                    "source_longitude": record.longitude,
                    "source_location_quality": record.location_quality,
                    "source_scope": record.record_scope,
                    "source_url": record.source_url,
                }
            )
    masters.sort(key=lambda row: (row["country"], row["city"], row["canonical_name"], row["master_id"]))
    crosswalk.sort(key=lambda row: (row["master_id"], row["source"], row["source_record_id"]))
    return masters, crosswalk


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    loaders = [
        load_osm,
        load_peeringdb,
        load_ringmast4r,
        load_data_center_atlas,
        load_epoch,
        load_compute_atlas,
        load_im3,
        load_non_us_registry,
    ]
    records: list[Record] = []
    source_raw_counts: dict[str, int] = {}
    for loader in loaders:
        loaded = loader()
        records.extend(loaded)
        source_raw_counts[loaded[0].source if loaded else loader.__name__] = len(loaded)

    uf, clusters = deduplicate(records)
    masters, crosswalk = master_rows(records, uf, clusters)

    facility = [row for row in masters if row["candidate_class"] == "physical_facility_candidate"]
    projects = [row for row in masters if row["candidate_class"] == "project_only"]
    research_ready = [
        row
        for row in facility
        if row["spatial_tier"] in {"satellite_ready", "site_approximate"}
    ]
    country_corrections = [
        {
            "master_id": row["master_id"],
            "canonical_name": row["canonical_name"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "corrected_country": row["country"],
            "corrected_country_iso2": row["country_iso2"],
            "correction_method": row["country_assignment_method"],
            "correction_note": "Country was absent from the source record and was assigned from the retained coordinate; the coordinate itself was not changed.",
        }
        for row in research_ready
        if row["country_assignment_method"] != "source_reported"
    ]
    tiers = Counter(row["spatial_tier"] for row in facility)
    confidence = Counter(row["dedup_confidence"] for row in masters)
    coordinate_validation = Counter(row["coordinate_validation_status"] for row in research_ready)
    source_presence = Counter()
    for row in masters:
        for source in row["source_names"].split("; "):
            source_presence[source] += 1
    duplicate_records_collapsed = sum(row["duplicate_records_collapsed"] for row in masters)
    site_coordinate_candidates = tiers.get("satellite_ready", 0) + tiers.get("site_approximate", 0)
    address_resolvable_candidates = site_coordinate_candidates + tiers.get("address_only", 0)
    attribute_coverage = {
        "reported_capacity_mw": sum(bool(row["capacity_mw_max_reported"]) for row in facility),
        "reported_cooling_type": sum(bool(row["cooling_type"]) for row in facility),
        "reported_water_mgd": sum(bool(row["water_mgd_max_reported"]) for row in facility),
        "reported_ai_classification": sum(bool(row["ai_classification"]) for row in facility),
    }
    summary = {
        "generated_at": "2026-10-24",
        "counting_unit": "deduplicated physical site/campus candidate; project-only rows reported separately",
        "rosa_included_in_merge": False,
        "rosa_benchmark": ROSA_BENCHMARK,
        "raw_input_records": len(records),
        "source_raw_counts": source_raw_counts,
        "deduplicated_master_records": len(masters),
        "unique_physical_facility_candidates": len(facility),
        "project_only_records": len(projects),
        "duplicate_records_collapsed": duplicate_records_collapsed,
        "dedup_reduction_percent": duplicate_records_collapsed / len(records) if records else 0,
        "facility_spatial_tiers": dict(sorted(tiers.items())),
        "site_coordinate_candidates": site_coordinate_candidates,
        "research_ready_coordinate_records": len(research_ready),
        "research_records_with_country_iso2": sum(bool(row["country_iso2"]) for row in research_ready),
        "country_corrections_applied": len(country_corrections),
        "coordinate_validation_status_research": dict(sorted(coordinate_validation.items())),
        "coordinate_cross_source_validated": sum(
            count for status, count in coordinate_validation.items() if status.startswith("corroborated_")
        ),
        "coordinate_conflicts_over_5km": coordinate_validation.get("cross_source_conflict_over_5km", 0),
        "coordinate_records_removed_by_correction": 0,
        "satellite_ready_candidates": tiers.get("satellite_ready", 0),
        "address_resolvable_candidates": address_resolvable_candidates,
        "dedup_confidence": dict(sorted(confidence.items())),
        "master_records_containing_source": dict(sorted(source_presence.items())),
        "difference_from_rosa": len(facility) - ROSA_BENCHMARK,
        "ratio_to_rosa": len(facility) / ROSA_BENCHMARK,
        "site_coordinate_difference_from_rosa": site_coordinate_candidates - ROSA_BENCHMARK,
        "site_coordinate_ratio_to_rosa": site_coordinate_candidates / ROSA_BENCHMARK,
        "attribute_coverage_facilities": attribute_coverage,
        "manual_review_records": sum(bool(row["manual_review"]) for row in masters),
        "multi_source_facilities": sum(row["source_count"] > 1 for row in facility),
        "comparison_warning": "The open-source union includes directory and interconnection records with heterogeneous scope. A larger count does not establish greater completeness than Rosa et al.; spatial-tier counts and manual review govern comparability.",
    }

    normalized_rows = []
    for record in records:
        normalized_rows.append(
            {
                "source": record.source,
                "source_record_id": record.source_record_id,
                "name": record.name,
                "operator": record.operator,
                "owner": record.owner,
                "country": record.country,
                "country_iso2": record.country_iso2,
                "city": record.city,
                "state": record.state,
                "street_address": record.street_address,
                "postal_code": record.postal_code,
                "latitude": record.latitude,
                "longitude": record.longitude,
                "location_quality": record.location_quality,
                "location_score": record.location_score,
                "record_scope": record.record_scope,
                "status": record.status,
                "capacity_mw": record.capacity_mw,
                "cooling_type": record.cooling_type,
                "water_mgd": record.water_mgd,
                "ai_classification": record.ai_classification,
                "year_announced": record.year_announced,
                "year_start": record.year_start,
                "investment_usd": record.investment_usd,
                "gpu_count": record.gpu_count,
                "source_url": record.source_url,
                "notes": record.notes,
            }
        )

    write_csv(WORK / "normalized_records.csv", normalized_rows)
    write_csv(WORK / "deduplicated_master.csv", masters)
    write_csv(WORK / "source_crosswalk.csv", crosswalk)
    write_csv(WORK / "research_ready_master.csv", research_ready)
    write_csv(WORK / "country_corrections.csv", country_corrections)
    (WORK / "deduplicated_master.json").write_text(json.dumps(masters, ensure_ascii=False) + "\n", encoding="utf-8")
    (WORK / "source_crosswalk.json").write_text(json.dumps(crosswalk, ensure_ascii=False) + "\n", encoding="utf-8")
    (WORK / "research_ready_master.json").write_text(json.dumps(research_ready, ensure_ascii=False) + "\n", encoding="utf-8")
    (WORK / "country_corrections.json").write_text(json.dumps(country_corrections, ensure_ascii=False) + "\n", encoding="utf-8")
    (WORK / "dedup_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
