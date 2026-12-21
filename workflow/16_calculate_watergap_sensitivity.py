#!/usr/bin/env python3
"""Independent WaterGAP 2.2e sensitivity analysis for the frozen inventory.

The primary WaterGAP screening indicator follows the published zero-order-basin
logic: long-term potential total water withdrawals accumulated over a river
basin are divided by naturalized discharge at its terminal cell.  A second,
higher-resolution diagnostic divides routed upstream withdrawals by
naturalized discharge at every grid cell.  Neither indicator changes the
frozen Aqueduct + GRACE headline analysis.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import math
import os
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from pyproj import Transformer
from scipy.spatial import cKDTree


ROOT = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
PROJECT = ROOT.parents[1]
RAW_H = ROOT / "raw" / "histsoc"
RAW_N = ROOT / "raw" / "naturalized"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

WITHDRAWAL_FILE = RAW_H / "watergap22e_gswp3-w5e5_ptotww_histsoc_monthly_1901_2019.nc"
DISCHARGE_FILE = RAW_N / "watergap22e_gswp3-w5e5_dis_nosoc_monthly_1901_2019.nc"
FLOW_FILE = RAW_H / "watergap22e_flowdirection_static.nc"
AREA_FILE = RAW_H / "watergap22e_gswp3-w5e5_continentalarea_histsoc_static.nc"

FACILITY_FILE = PROJECT / "analysis_outputs" / "tables" / "analysis_entities_with_ensemble_and_campus.csv"
CAMPUS_FILE = PROJECT / "analysis_outputs" / "tables" / "campus_units_1km.csv"

START_YEAR = 1979
END_YEAR = 2019
HIGH_WSI = 0.4
MAX_MATCH_KM = 100.0
BOOT_REPS = 5000
RNG_SEED = 20261028

EXPECTED = {
    WITHDRAWAL_FILE: (334551446, "126351ec166edca6fcd3f86ddb3063d7"),
    DISCHARGE_FILE: (375466616, "ecfbf37efe6e218d274fcaa481e8da37"),
    FLOW_FILE: (None, "588c2e5702a9d4ffa00dd2b8e5aa05e7"),
    AREA_FILE: (None, "7d1bfa8f7200b0a627dfd079335083f3"),
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs() -> dict:
    checks = {}
    for path, (size, md5) in EXPECTED.items():
        if not path.exists():
            raise FileNotFoundError(path)
        actual_size = path.stat().st_size
        actual_md5 = md5sum(path)
        if size is not None and actual_size != size:
            raise RuntimeError(f"Wrong size for {path.name}: {actual_size} != {size}")
        if actual_md5 != md5:
            raise RuntimeError(f"Wrong MD5 for {path.name}: {actual_md5} != {md5}")
        checks[path.name] = {"bytes": actual_size, "md5": actual_md5}
    return checks


def find_data_variable(ds: netCDF4.Dataset, preferred: str) -> str:
    if preferred in ds.variables:
        return preferred
    excluded = {"lat", "latitude", "lon", "longitude", "time", "crs"}
    candidates = [n for n, v in ds.variables.items() if n not in excluded and v.ndim >= 2]
    if len(candidates) != 1:
        raise RuntimeError(f"Could not identify {preferred}; candidates={candidates}")
    return candidates[0]


def weighted_time_mean(path: Path, preferred: str, start_year: int = START_YEAR,
                       end_year: int = END_YEAR) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    with netCDF4.Dataset(path) as ds:
        name = find_data_variable(ds, preferred)
        var = ds.variables[name]
        lat_name = "lat" if "lat" in ds.variables else "latitude"
        lon_name = "lon" if "lon" in ds.variables else "longitude"
        lat = np.asarray(ds.variables[lat_name][:], dtype=float)
        lon = np.asarray(ds.variables[lon_name][:], dtype=float)
        tvar = ds.variables["time"]
        calendar_name = getattr(tvar, "calendar", "standard")
        dates = netCDF4.num2date(tvar[:], tvar.units, calendar=calendar_name,
                                only_use_cftime_datetimes=True)
        keep = np.array([start_year <= d.year <= end_year for d in dates])
        idx = np.where(keep)[0]
        if len(idx) == 0:
            raise RuntimeError(f"No {start_year}-{end_year} data in {path.name}")
        numerator = np.zeros((len(lat), len(lon)), dtype=np.float64)
        denominator = np.zeros_like(numerator)
        for i in idx:
            d = dates[i]
            if calendar_name in {"360_day", "360"}:
                days = 30
            elif calendar_name in {"noleap", "365_day"}:
                days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][d.month - 1]
            else:
                days = calendar.monthrange(int(d.year), int(d.month))[1]
            raw = var[i, ...]
            arr = np.asarray(np.ma.filled(raw, np.nan), dtype=np.float64)
            valid = np.isfinite(arr) & (np.abs(arr) < 1e19)
            numerator[valid] += arr[valid] * days
            denominator[valid] += days
        mean = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                         where=denominator > 0)
        meta = {
            "variable": name,
            "units": getattr(var, "units", ""),
            "long_name": getattr(var, "long_name", ""),
            "calendar": calendar_name,
            "first_month": str(dates[idx[0]]),
            "last_month": str(dates[idx[-1]]),
            "months": int(len(idx)),
        }
    return mean, meta, lat, lon


def normalize_lon(values: np.ndarray) -> np.ndarray:
    return ((values + 180.0) % 360.0) - 180.0


def load_static() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with netCDF4.Dataset(FLOW_FILE) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        flow = np.asarray(np.ma.filled(ds.variables["flowdirection"][0], np.nan), dtype=float)
    with netCDF4.Dataset(AREA_FILE) as ds:
        area = np.asarray(np.ma.filled(ds.variables["continentalarea"][0], np.nan), dtype=float)
    flow[np.abs(flow) >= 1e19] = np.nan
    area[np.abs(area) >= 1e19] = np.nan
    return lat, lon, flow, area


def align_grid(arr: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
               target_lat: np.ndarray, target_lon: np.ndarray) -> np.ndarray:
    out = arr
    lat_now = np.asarray(src_lat)
    lon_now = normalize_lon(np.asarray(src_lon))
    target_lon_norm = normalize_lon(np.asarray(target_lon))
    if not np.allclose(lat_now, target_lat):
        if np.allclose(lat_now[::-1], target_lat):
            out = out[::-1, :]
            lat_now = lat_now[::-1]
        else:
            raise RuntimeError("Latitude grids do not align")
    order = np.argsort(lon_now)
    target_order = np.argsort(target_lon_norm)
    if np.allclose(lon_now[order], target_lon_norm[target_order]):
        inv_target = np.empty_like(target_order)
        inv_target[target_order] = np.arange(len(target_order))
        out = out[:, order][:, inv_target]
    elif not np.allclose(lon_now, target_lon_norm):
        raise RuntimeError("Longitude grids do not align")
    return out


def build_routing(flow: np.ndarray, area: np.ndarray, lat: np.ndarray, lon: np.ndarray):
    nlat, nlon = flow.shape
    land = np.isfinite(flow) & np.isfinite(area) & (area > 0)
    flat_land = np.where(land.ravel())[0]
    pos = np.full(nlat * nlon, -1, dtype=np.int64)
    pos[flat_land] = np.arange(len(flat_land))
    downstream = np.full(len(flat_land), -1, dtype=np.int64)

    # Offsets are expressed for increasing latitude, then adjusted to the file order.
    inc_lat_offsets = {
        1: (0, 1), 2: (-1, 1), 4: (-1, 0), 8: (-1, -1),
        16: (0, -1), 32: (1, -1), 64: (1, 0), 128: (1, 1),
    }
    lat_ascending = lat[-1] > lat[0]
    for k, flat in enumerate(flat_land):
        r, c = divmod(int(flat), nlon)
        code = int(round(flow[r, c]))
        if code not in inc_lat_offsets:
            continue
        dlat, dc = inc_lat_offsets[code]
        dr = dlat if lat_ascending else -dlat
        rr = r + dr
        cc = (c + dc) % nlon
        if 0 <= rr < nlat:
            q = pos[rr * nlon + cc]
            if q >= 0:
                downstream[k] = q

    indegree = np.zeros(len(flat_land), dtype=np.int64)
    for d in downstream:
        if d >= 0:
            indegree[d] += 1
    queue = deque(np.where(indegree == 0)[0].tolist())
    topo = []
    while queue:
        u = queue.popleft()
        topo.append(u)
        d = downstream[u]
        if d >= 0:
            indegree[d] -= 1
            if indegree[d] == 0:
                queue.append(int(d))
    unresolved = np.where(indegree > 0)[0]
    if len(unresolved):
        # WaterGAP routing should be acyclic. Break any numerical/encoding cycles
        # at their first member and rebuild once, retaining a diagnostic count.
        downstream[unresolved] = -1
        indegree[:] = 0
        for d in downstream:
            if d >= 0:
                indegree[d] += 1
        queue = deque(np.where(indegree == 0)[0].tolist())
        topo = []
        while queue:
            u = queue.popleft()
            topo.append(u)
            d = downstream[u]
            if d >= 0:
                indegree[d] -= 1
                if indegree[d] == 0:
                    queue.append(int(d))
    if len(topo) != len(flat_land):
        raise RuntimeError("Could not form complete routing order")

    root = np.full(len(flat_land), -1, dtype=np.int64)
    for u in reversed(topo):
        d = downstream[u]
        root[u] = u if d < 0 else root[d]
    return land, flat_land, pos, downstream, np.asarray(topo, dtype=np.int64), root, int(len(unresolved))


def convert_withdrawal_to_m3s(mean: np.ndarray, units: str, area_km2: np.ndarray) -> tuple[np.ndarray, str]:
    u = units.lower().replace(" ", "")
    if ("kg" in u and ("m-2" in u or "m**-2" in u or "m^-2" in u)
            and ("s-1" in u or "s**-1" in u or "s^-1" in u)):
        # 1 kg m-2 = 1 mm water; area_km2 * 1000 converts to m3.
        return mean * area_km2 * 1000.0, "kg m-2 s-1 converted with continental area to m3 s-1"
    if "m3" in u and ("s-1" in u or "s**-1" in u or "s^-1" in u):
        return mean, "already m3 s-1"
    if "km3" in u and ("month" in u or "mon-1" in u):
        # The input is a long-term monthly flux; use mean Gregorian month length.
        return mean * 1e9 / (365.2425 / 12.0 * 86400.0), "km3 month-1 converted to m3 s-1"
    raise RuntimeError(f"Unrecognized ptotww units: {units!r}")


def ensure_discharge_m3s(mean: np.ndarray, units: str) -> tuple[np.ndarray, str]:
    u = units.lower().replace(" ", "")
    if "m3" in u and ("s-1" in u or "s**-1" in u or "s^-1" in u):
        return mean, "already m3 s-1"
    if "km3" in u and ("month" in u or "mon-1" in u):
        return mean * 1e9 / (365.2425 / 12.0 * 86400.0), "km3 month-1 converted to m3 s-1"
    raise RuntimeError(f"Unrecognized discharge units: {units!r}")


def watergap_indicators(withdrawal: np.ndarray, discharge: np.ndarray,
                        land: np.ndarray, flat_land: np.ndarray,
                        downstream: np.ndarray, topo: np.ndarray, root: np.ndarray):
    w = np.asarray(withdrawal.ravel()[flat_land], dtype=float)
    q = np.asarray(discharge.ravel()[flat_land], dtype=float)
    w[~np.isfinite(w)] = 0.0
    w[w < 0] = 0.0
    q[~np.isfinite(q)] = np.nan
    q[q < 0] = np.nan
    accumulated = w.copy()
    for u in topo:
        d = downstream[u]
        if d >= 0:
            accumulated[d] += accumulated[u]

    # The standard exported discharge is zero at inland-sink cells because no
    # river flow leaves those cells.  WaterGAP's basin WSI nevertheless uses
    # streamflow *at* the inland sink. Reconstruct that terminal inflow as the
    # sum of the immediately upstream naturalized river discharges. This step
    # is essential for reproducing the published 1981-2010 area distribution.
    terminal_inflow = np.zeros(len(flat_land), dtype=float)
    for u, d in enumerate(downstream):
        if d >= 0 and np.isfinite(q[u]) and q[u] > 0:
            terminal_inflow[d] += q[u]
    roots = np.unique(root)
    replace_terminal = roots[(~np.isfinite(q[roots]) | (q[roots] <= 1e-12))
                             & (terminal_inflow[roots] > 1e-12)]
    q[replace_terminal] = terminal_inflow[replace_terminal]

    routed = np.full(len(flat_land), np.nan)
    valid_q = np.isfinite(q) & (q > 1e-12)
    routed[valid_q] = accumulated[valid_q] / q[valid_q]
    routed[(~valid_q) & (accumulated > 0)] = np.inf

    root_wsi = np.full(len(flat_land), np.nan)
    for r in roots:
        if np.isfinite(q[r]) and q[r] > 1e-12:
            root_wsi[r] = accumulated[r] / q[r]
        elif accumulated[r] > 0:
            root_wsi[r] = np.inf
    basin = root_wsi[root]

    basin_grid = np.full(land.size, np.nan)
    routed_grid = np.full(land.size, np.nan)
    basin_grid[flat_land] = basin
    routed_grid[flat_land] = routed
    return (basin_grid.reshape(land.shape), routed_grid.reshape(land.shape),
            accumulated, q, roots, int(len(replace_terminal)))


def xyz_from_lonlat(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lam = np.radians(lon)
    phi = np.radians(lat)
    cp = np.cos(phi)
    return np.column_stack((cp * np.cos(lam), cp * np.sin(lam), np.sin(phi)))


def match_points(df: pd.DataFrame, lat_grid: np.ndarray, lon_grid: np.ndarray,
                 land: np.ndarray, basin_wsi: np.ndarray, routed_wsi: np.ndarray) -> pd.DataFrame:
    rr, cc = np.where(land)
    cell_lat = lat_grid[rr]
    cell_lon = normalize_lon(lon_grid[cc])
    tree = cKDTree(xyz_from_lonlat(cell_lon, cell_lat))
    point_lon = normalize_lon(pd.to_numeric(df["longitude"], errors="coerce").to_numpy(float))
    point_lat = pd.to_numeric(df["latitude"], errors="coerce").to_numpy(float)
    finite = np.isfinite(point_lon) & np.isfinite(point_lat)
    distance_km = np.full(len(df), np.nan)
    cell_idx = np.full(len(df), -1, dtype=int)
    if finite.any():
        chord, ix = tree.query(xyz_from_lonlat(point_lon[finite], point_lat[finite]), k=1)
        arc = 2.0 * np.arcsin(np.minimum(1.0, chord / 2.0))
        distance_km[finite] = 6371.0088 * arc
        cell_idx[finite] = ix
    accepted = finite & (distance_km <= MAX_MATCH_KM)
    grid_r = np.full(len(df), -1, dtype=int)
    grid_c = np.full(len(df), -1, dtype=int)
    grid_r[accepted] = rr[cell_idx[accepted]]
    grid_c[accepted] = cc[cell_idx[accepted]]

    out = df.copy()
    out["watergap_match_distance_km"] = distance_km
    out["watergap_grid_latitude"] = np.where(accepted, lat_grid[np.maximum(grid_r, 0)], np.nan)
    out["watergap_grid_longitude"] = np.where(accepted, normalize_lon(lon_grid[np.maximum(grid_c, 0)]), np.nan)
    bw = np.full(len(df), np.nan)
    rw = np.full(len(df), np.nan)
    bw[accepted] = basin_wsi[grid_r[accepted], grid_c[accepted]]
    rw[accepted] = routed_wsi[grid_r[accepted], grid_c[accepted]]
    out["watergap_basin_wsi"] = bw
    out["watergap_routed_cell_wsi"] = rw
    out["watergap_basin_assessed_flag"] = np.isfinite(bw) | np.isinf(bw)
    out["watergap_routed_assessed_flag"] = np.isfinite(rw) | np.isinf(rw)
    out["watergap_basin_high_stress_flag"] = np.where(out["watergap_basin_assessed_flag"], bw >= HIGH_WSI, np.nan)
    out["watergap_routed_high_stress_flag"] = np.where(out["watergap_routed_assessed_flag"], rw >= HIGH_WSI, np.nan)
    return out


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def prevalence(df: pd.DataFrame, assessed: str, flag: str, label: str) -> dict:
    a = df[assessed].fillna(False).astype(bool)
    f = df.loc[a, flag].fillna(False).astype(bool)
    n = int(a.sum())
    k = int(f.sum())
    lo, hi = wilson(k, n)
    return {"indicator": label, "n_assessed": n, "n_exposed": k,
            "share_percent": 100 * k / n if n else np.nan,
            "wilson_low": lo, "wilson_high": hi}


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    po = np.mean(a == b)
    pa = np.mean(a)
    pb = np.mean(b)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def block_bootstrap(df: pd.DataFrame, flag_col: str, assessed_col: str, label: str) -> pd.DataFrame:
    a = df[assessed_col].fillna(False).astype(bool)
    d = df.loc[a, ["longitude", "latitude", flag_col]].copy()
    d[flag_col] = d[flag_col].fillna(False).astype(int)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    x, y = transformer.transform(d["longitude"].to_numpy(), d["latitude"].to_numpy())
    size = 300_000.0
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for ox in (0.0, 1/3, 2/3):
        for oy in (0.0, 1/3, 2/3):
            gx = np.floor((x + ox * size) / size).astype(np.int64)
            gy = np.floor((y + oy * size) / size).astype(np.int64)
            groups = pd.DataFrame({"gx": gx, "gy": gy, "y": d[flag_col].to_numpy()})
            g = groups.groupby(["gx", "gy"], sort=False)["y"].agg(["sum", "count"])
            sums = g["sum"].to_numpy(float)
            counts = g["count"].to_numpy(float)
            estimates = np.empty(BOOT_REPS, dtype=float)
            for start in range(0, BOOT_REPS, 250):
                m = min(250, BOOT_REPS - start)
                ix = rng.integers(0, len(g), size=(m, len(g)))
                estimates[start:start+m] = 100 * sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
            rows.append({
                "indicator": label, "origin_x_fraction": ox, "origin_y_fraction": oy,
                "n_facilities": int(len(d)), "n_blocks": int(len(g)),
                "point_percent": 100 * d[flag_col].mean(),
                "ci_low": float(np.percentile(estimates, 2.5)),
                "ci_high": float(np.percentile(estimates, 97.5)),
            })
    return pd.DataFrame(rows)


def paired_block_difference(df: pd.DataFrame, left_col: str, right_col: str,
                            label: str) -> pd.DataFrame:
    """Spatial block bootstrap of a paired percentage-point difference."""
    d = df[["longitude", "latitude", left_col, right_col]].dropna().copy()
    d["difference"] = d[left_col].astype(float) - d[right_col].astype(float)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True)
    x, y = transformer.transform(d["longitude"].to_numpy(), d["latitude"].to_numpy())
    size = 300_000.0
    rng = np.random.default_rng(RNG_SEED + 19)
    rows = []
    for ox in (0.0, 1/3, 2/3):
        for oy in (0.0, 1/3, 2/3):
            gx = np.floor((x + ox * size) / size).astype(np.int64)
            gy = np.floor((y + oy * size) / size).astype(np.int64)
            g = pd.DataFrame({"gx": gx, "gy": gy, "difference": d["difference"].to_numpy()}).groupby(
                ["gx", "gy"], sort=False)["difference"].agg(["sum", "count"])
            sums = g["sum"].to_numpy(float)
            counts = g["count"].to_numpy(float)
            estimates = np.empty(BOOT_REPS, dtype=float)
            for start in range(0, BOOT_REPS, 250):
                m = min(250, BOOT_REPS - start)
                ix = rng.integers(0, len(g), size=(m, len(g)))
                estimates[start:start+m] = 100 * sums[ix].sum(axis=1) / counts[ix].sum(axis=1)
            rows.append({"contrast": label, "origin_x_fraction": ox, "origin_y_fraction": oy,
                         "n_facilities": int(len(d)), "n_blocks": int(len(g)),
                         "point_difference_percentage_points": 100 * d["difference"].mean(),
                         "ci_low": float(np.percentile(estimates, 2.5)),
                         "ci_high": float(np.percentile(estimates, 97.5))})
    return pd.DataFrame(rows)


def regional_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, g in df.groupby("continent", dropna=False):
        for method, assessed, high, compound_assessed, compound_flag in [
            ("Aqueduct", "aqueduct_core_data_available_flag", "aqueduct_high_or_extremely_high_water_stress_flag",
             None, "ensemble_compound_flag"),
            ("WaterGAP basin", "watergap_basin_assessed_flag", "watergap_basin_high_stress_flag",
             "watergap_basin_compound_assessed_flag", "watergap_basin_compound_flag"),
            ("WaterGAP routed cell", "watergap_routed_assessed_flag", "watergap_routed_high_stress_flag",
             "watergap_routed_compound_assessed_flag", "watergap_routed_compound_flag"),
        ]:
            a = g[assessed].fillna(False).astype(bool)
            h = g.loc[a, high].fillna(False).astype(bool)
            if compound_assessed is None:
                ca = g["ensemble_compound_flag"].notna()
            else:
                ca = g[compound_assessed].fillna(False).astype(bool)
            compound = pd.to_numeric(g.loc[ca, compound_flag], errors="coerce").eq(1)
            rows.append({"continent": region, "method": method, "n_assessed": int(a.sum()),
                         "n_high": int(h.sum()), "high_percent": 100 * h.mean() if len(h) else np.nan,
                         "n_compound_assessed": int(ca.sum()),
                         "n_compound": int(compound.sum()),
                         "compound_percent": 100 * compound.mean() if len(compound) else np.nan})
    return pd.DataFrame(rows)


def land_area_validation(basin_wsi: np.ndarray, area: np.ndarray) -> pd.DataFrame:
    """Area shares for comparison with WaterGAP's published basin example."""
    valid = (np.isfinite(basin_wsi) | np.isinf(basin_wsi)) & np.isfinite(area) & (area > 0)
    total = float(area[valid].sum())
    classes = [
        ("none_or_minor", -np.inf, 0.2),
        ("mild", 0.2, 0.4),
        ("severe_below_extreme", 0.4, 1.0),
        ("extreme", 1.0, np.inf),
    ]
    rows = []
    for label, low, high in classes:
        if np.isinf(high):
            mask = valid & (basin_wsi >= low)
        else:
            mask = valid & (basin_wsi >= low) & (basin_wsi < high)
        rows.append({"wsi_class": label, "lower_bound": low, "upper_bound": high,
                     "area_km2": float(area[mask].sum()),
                     "share_of_assessed_land_percent": 100 * float(area[mask].sum()) / total})
    return pd.DataFrame(rows)


def make_figure(prevalence_df: pd.DataFrame, regional_df: pd.DataFrame,
                common: pd.DataFrame, bootstrap_df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.titlesize": 10,
                         "axes.labelsize": 9, "figure.dpi": 180})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.55, 1.0]})
    rust = "#9E3F27"
    teal = "#407F78"
    dark = "#2B2B2B"
    pale = "#D9D9D6"

    # a: directly comparable fleet-wide prevalence.
    lookup = prevalence_df.set_index("indicator")
    stress_names = ["Aqueduct high stress", "WaterGAP basin high stress", "WaterGAP routed high stress"]
    compound_names = ["Aqueduct + storage decline", "WaterGAP basin + storage decline", "WaterGAP routed + storage decline"]
    stress = lookup.loc[stress_names]
    compound = lookup.loc[compound_names]
    x = np.arange(3)
    bars_stress = axes[0].bar(x - 0.20, stress["share_percent"], color=teal, width=0.38, label="High stress")
    bars_compound = axes[0].bar(x + 0.20, compound["share_percent"], color=rust, width=0.38,
                                label="High stress + storage decline")
    axes[0].set_xticks(x, ["Aqueduct", "WaterGAP\nbasin", "WaterGAP\nrouted cell"], fontsize=8)
    axes[0].set_ylabel("Share of assessed facilities (%)")
    axes[0].set_ylim(0, 50)
    for bars, table in ((bars_stress, stress), (bars_compound, compound)):
        for b, val, n in zip(bars, table["share_percent"], table["n_exposed"]):
            axes[0].text(b.get_x()+b.get_width()/2, b.get_height()-1.2, f"{val:.1f}%\n({n:,})",
                         ha="center", va="top", fontsize=7.4, color="white", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0].set_title("a  Alternative stress definitions", loc="left", fontweight="bold")

    # b: regions, showing the non-headline sensitivity without hiding heterogeneity.
    r = regional_df[regional_df["method"].isin(["Aqueduct", "WaterGAP basin"])].copy()
    pivot = r.pivot(index="continent", columns="method", values="compound_percent")
    preferred = [x for x in ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"] if x in pivot.index]
    pivot = pivot.loc[preferred]
    y = np.arange(len(pivot))
    axes[1].barh(y + 0.18, pivot["Aqueduct"], height=0.34, color=dark, label="Aqueduct + storage decline")
    axes[1].barh(y - 0.18, pivot["WaterGAP basin"], height=0.34, color=rust, label="WaterGAP basin + storage decline")
    axes[1].set_yticks(y, pivot.index)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Compound-exposed facilities (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].set_title("b  Regional sensitivity", loc="left", fontweight="bold")

    # c: direct high-stress classification concordance on common coverage.
    aq = common["aqueduct_high_or_extremely_high_water_stress_flag"].astype(bool).to_numpy()
    wg = common["watergap_basin_high_stress_flag"].astype(bool).to_numpy()
    matrix = np.array([[np.sum(~aq & ~wg), np.sum(~aq & wg)],
                       [np.sum(aq & ~wg), np.sum(aq & wg)]])
    im = axes[2].imshow(matrix, cmap="Greys", vmin=0, vmax=matrix.max())
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            axes[2].text(j, i, f"{val:,}\n{100*val/matrix.sum():.1f}%", ha="center", va="center",
                         color="white" if val > matrix.max()*0.52 else "black", fontsize=9)
    axes[2].set_xticks([0, 1], ["Not high", "High"])
    axes[2].set_yticks([0, 1], ["Not high", "High"])
    axes[2].set_xlabel("WaterGAP basin classification")
    axes[2].set_ylabel("Aqueduct classification")
    kappa = cohen_kappa(aq, wg)
    agreement = 100 * np.mean(aq == wg)
    boot = bootstrap_df[bootstrap_df["indicator"] == "WaterGAP basin + storage decline"]
    envelope = (boot["ci_low"].min(), boot["ci_high"].max())
    axes[2].text(0.5, -0.32, f"Agreement {agreement:.1f}%; κ = {kappa:.2f}\n300-km bootstrap envelope {envelope[0]:.1f}–{envelope[1]:.1f}%",
                 transform=axes[2].transAxes, ha="center", va="top", fontsize=8)
    axes[2].set_title("c  High-stress concordance", loc="left", fontweight="bold")

    for ax in axes[:2]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is axes[1] else "y", color="#E6E6E6", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("WaterGAP process-model sensitivity of global data-center water exposure", x=0.04, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.25, wspace=0.45)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"watergap_sensitivity.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    checks = verify_inputs()
    lat, lon, flow, area = load_static()
    withdrawal_mean, withdrawal_meta, wlat, wlon = weighted_time_mean(WITHDRAWAL_FILE, "ptotww")
    discharge_mean, discharge_meta, qlat, qlon = weighted_time_mean(DISCHARGE_FILE, "dis")
    withdrawal_mean = align_grid(withdrawal_mean, wlat, wlon, lat, lon)
    discharge_mean = align_grid(discharge_mean, qlat, qlon, lat, lon)
    withdrawal, withdrawal_conversion = convert_withdrawal_to_m3s(withdrawal_mean, withdrawal_meta["units"], area)
    discharge, discharge_conversion = ensure_discharge_m3s(discharge_mean, discharge_meta["units"])

    land, flat_land, _, downstream, topo, root, cycle_count = build_routing(flow, area, lat, lon)
    basin_wsi, routed_wsi, accumulated, q_land, roots, reconstructed_terminals = watergap_indicators(
        withdrawal, discharge, land, flat_land, downstream, topo, root)

    # Independent reconstruction check against the 1981-2010 period used in
    # WaterGAP's published zero-order-basin example (version/forcing differ).
    w_val, _, wvlat, wvlon = weighted_time_mean(WITHDRAWAL_FILE, "ptotww", 1981, 2010)
    q_val, _, qvlat, qvlon = weighted_time_mean(DISCHARGE_FILE, "dis", 1981, 2010)
    w_val = align_grid(w_val, wvlat, wvlon, lat, lon)
    q_val = align_grid(q_val, qvlat, qvlon, lat, lon)
    w_val, _ = convert_withdrawal_to_m3s(w_val, withdrawal_meta["units"], area)
    q_val, _ = ensure_discharge_m3s(q_val, discharge_meta["units"])
    basin_val, _, _, _, _, reconstructed_terminals_validation = watergap_indicators(
        w_val, q_val, land, flat_land, downstream, topo, root)
    published_period_validation = land_area_validation(basin_val, area)
    published_period_validation["period"] = "1981-2010"
    published_reference = {
        "none_or_minor": 73.6, "mild": 9.7,
        "severe_below_extreme": 6.9, "extreme": 9.9,
    }
    published_period_validation["published_watergap22d_percent"] = published_period_validation["wsi_class"].map(published_reference)

    facilities = pd.read_csv(FACILITY_FILE, low_memory=False)
    campuses = pd.read_csv(CAMPUS_FILE, low_memory=False)
    fac = match_points(facilities, lat, lon, land, basin_wsi, routed_wsi)
    camp = match_points(campuses, lat, lon, land, basin_wsi, routed_wsi)

    storage_valid_fac = fac["common_hac12_at_least_two_significant_decline_flag"].notna()
    storage_valid_camp = camp["sig_flag"].notna()
    decline_fac = fac["common_hac12_at_least_two_significant_decline_flag"].fillna(False).astype(bool)
    decline_camp = camp["sig_flag"].fillna(False).astype(bool)
    fac["aqueduct_compound_assessed_flag"] = fac["ensemble_compound_flag"].notna()
    for prefix in ("basin", "routed"):
        assessed = fac[f"watergap_{prefix}_assessed_flag"].fillna(False).astype(bool)
        high = fac[f"watergap_{prefix}_high_stress_flag"].fillna(False).astype(bool)
        fac[f"watergap_{prefix}_compound_assessed_flag"] = assessed & storage_valid_fac
        fac[f"watergap_{prefix}_compound_flag"] = np.where(assessed & storage_valid_fac, high & decline_fac, np.nan)
        assessed_c = camp[f"watergap_{prefix}_assessed_flag"].fillna(False).astype(bool)
        high_c = camp[f"watergap_{prefix}_high_stress_flag"].fillna(False).astype(bool)
        camp[f"watergap_{prefix}_compound_assessed_flag"] = assessed_c & storage_valid_camp
        camp[f"watergap_{prefix}_compound_flag"] = np.where(assessed_c & storage_valid_camp, high_c & decline_camp, np.nan)

    rows = []
    rows.append(prevalence(fac, "aqueduct_core_data_available_flag", "aqueduct_high_or_extremely_high_water_stress_flag", "Aqueduct high stress"))
    rows.append(prevalence(fac, "aqueduct_compound_assessed_flag", "ensemble_compound_flag", "Aqueduct + storage decline"))
    for prefix, pretty in (("basin", "WaterGAP basin"), ("routed", "WaterGAP routed")):
        rows.append(prevalence(fac, f"watergap_{prefix}_assessed_flag", f"watergap_{prefix}_high_stress_flag", f"{pretty} high stress"))
        rows.append(prevalence(fac, f"watergap_{prefix}_compound_assessed_flag", f"watergap_{prefix}_compound_flag", f"{pretty} + storage decline"))
        rows.append(prevalence(camp, f"watergap_{prefix}_assessed_flag", f"watergap_{prefix}_high_stress_flag", f"{pretty} high stress, 1-km campuses"))
        rows.append(prevalence(camp, f"watergap_{prefix}_compound_assessed_flag", f"watergap_{prefix}_compound_flag", f"{pretty} + storage decline, 1-km campuses"))
    prevalence_df = pd.DataFrame(rows)

    common_mask = (fac["aqueduct_core_data_available_flag"].fillna(False).astype(bool)
                   & fac["watergap_basin_assessed_flag"].fillna(False).astype(bool))
    common = fac.loc[common_mask].copy()
    aq = common["aqueduct_high_or_extremely_high_water_stress_flag"].fillna(False).astype(bool)
    wg = common["watergap_basin_high_stress_flag"].fillna(False).astype(bool)
    concordance = pd.DataFrame({
        "Aqueduct": [False, False, True, True],
        "WaterGAP_basin": [False, True, False, True],
        "n_facilities": [int((~aq & ~wg).sum()), int((~aq & wg).sum()), int((aq & ~wg).sum()), int((aq & wg).sum())],
    })
    concordance["percent_common_coverage"] = 100 * concordance["n_facilities"] / len(common)
    jaccard = float((aq & wg).sum() / (aq | wg).sum()) if (aq | wg).sum() else np.nan
    agreement = float((aq == wg).mean())
    kappa = float(cohen_kappa(aq.to_numpy(), wg.to_numpy()))

    region = regional_summary(fac)
    land_validation = land_area_validation(basin_wsi, area)
    boot = pd.concat([
        block_bootstrap(fac, "watergap_basin_compound_flag", "watergap_basin_compound_assessed_flag", "WaterGAP basin + storage decline"),
        block_bootstrap(fac, "watergap_routed_compound_flag", "watergap_routed_compound_assessed_flag", "WaterGAP routed + storage decline"),
    ], ignore_index=True)
    common_compound = common.loc[
        common["ensemble_compound_flag"].notna()
        & common["watergap_basin_compound_flag"].notna()
    ].copy()
    paired_boot = pd.concat([
        paired_block_difference(common, "aqueduct_high_or_extremely_high_water_stress_flag",
                                "watergap_basin_high_stress_flag",
                                "Aqueduct minus WaterGAP basin: high stress"),
        paired_block_difference(common_compound, "ensemble_compound_flag",
                                "watergap_basin_compound_flag",
                                "Aqueduct minus WaterGAP basin: compound"),
    ], ignore_index=True)

    fac.to_csv(OUT / "watergap_facility_sensitivity.csv", index=False)
    camp.to_csv(OUT / "watergap_campus_sensitivity.csv", index=False)
    prevalence_df.to_csv(OUT / "watergap_prevalence_summary.csv", index=False)
    region.to_csv(OUT / "watergap_regional_summary.csv", index=False)
    land_validation.to_csv(OUT / "watergap_land_area_validation.csv", index=False)
    published_period_validation.to_csv(OUT / "watergap_published_period_validation.csv", index=False)
    concordance.to_csv(OUT / "watergap_concordance.csv", index=False)
    boot.to_csv(OUT / "watergap_block_bootstrap.csv", index=False)
    paired_boot.to_csv(OUT / "watergap_paired_difference_bootstrap.csv", index=False)

    summary = {
        "status": "complete",
        "period": f"{START_YEAR}-01 to {END_YEAR}-12",
        "threshold": HIGH_WSI,
        "match_max_km": MAX_MATCH_KM,
        "checksums": checks,
        "withdrawal_metadata": withdrawal_meta,
        "discharge_metadata": discharge_meta,
        "withdrawal_conversion": withdrawal_conversion,
        "discharge_conversion": discharge_conversion,
        "routing": {"land_cells": int(land.sum()), "terminal_basins": int(len(roots)),
                    "cycle_cells_broken": cycle_count,
                    "terminal_flows_reconstructed": reconstructed_terminals,
                    "terminal_flows_reconstructed_validation_period": reconstructed_terminals_validation},
        "land_area_wsi_class_shares": land_validation.to_dict(orient="records"),
        "published_period_validation": published_period_validation.to_dict(orient="records"),
        "facility_matching": {"n_total": int(len(fac)),
                              "n_within_100km": int((fac["watergap_match_distance_km"] <= MAX_MATCH_KM).sum()),
                              "median_distance_km": float(fac["watergap_match_distance_km"].median()),
                              "p95_distance_km": float(fac["watergap_match_distance_km"].quantile(.95)),
                              "max_accepted_distance_km": float(fac.loc[fac["watergap_match_distance_km"] <= MAX_MATCH_KM, "watergap_match_distance_km"].max())},
        "concordance": {"n_common": int(len(common)), "agreement_percent": 100 * agreement,
                        "cohen_kappa": kappa, "jaccard_high": jaccard},
        "prevalence": prevalence_df.to_dict(orient="records"),
        "watergap_basin_block_bootstrap": {
            "point_percent": float(boot.loc[boot["indicator"] == "WaterGAP basin + storage decline", "point_percent"].iloc[0]),
            "median_ci_low": float(boot.loc[boot["indicator"] == "WaterGAP basin + storage decline", "ci_low"].median()),
            "median_ci_high": float(boot.loc[boot["indicator"] == "WaterGAP basin + storage decline", "ci_high"].median()),
            "origin_envelope_low": float(boot.loc[boot["indicator"] == "WaterGAP basin + storage decline", "ci_low"].min()),
            "origin_envelope_high": float(boot.loc[boot["indicator"] == "WaterGAP basin + storage decline", "ci_high"].max()),
        },
        "paired_difference_block_bootstrap": {
            label: {
                "point_difference_percentage_points": float(g["point_difference_percentage_points"].iloc[0]),
                "median_ci_low": float(g["ci_low"].median()),
                "median_ci_high": float(g["ci_high"].median()),
                "origin_envelope_low": float(g["ci_low"].min()),
                "origin_envelope_high": float(g["ci_high"].max()),
            }
            for label, g in paired_boot.groupby("contrast", sort=False)
        },
    }
    with (OUT / "watergap_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, allow_nan=True)
    make_figure(prevalence_df, region, common, boot)
    print(json.dumps(summary, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
