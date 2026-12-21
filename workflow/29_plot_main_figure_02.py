#!/usr/bin/env python3
"""Figure 2 (Nature Water, 180 mm wide), mineral palette, Arial.

(a) Hydrological context on a 0.5-degree display grid (Miller cylindrical, white background): high water
    stress only (Aqueduct 4.0 baseline High or Extremely High), lower recent total water storage only,
    both conditions, or neither. Every data-center facility is shown at its coordinate; facilities meeting
    both conditions are dark red, and lower-storage facilities without high-stress classification are teal.
    Below the world map: enlarged views of the contiguous United States, Europe and eastern China.
(b) All facilities with both an Aqueduct stress class and a storage result, in one ring: continents (inner), countries (middle, arc length =
    facilities) and each country's split across the four contexts (outer).
(c) The twelve countries with the most facilities where lower storage coincides with high water stress.

Every number is computed from the files in ./data:
    figure_02_facility_points.csv     (11,438 facilities; storage and stress classes from the storage-first layer)
    figure_02_campus_points_1km.csv   (6,914 one-kilometre campuses; used only for the campus column in c)
    figure_02_context_grid_0p5deg.csv (0.5-degree display grid: Aqueduct 4.0 stress class at each cell
                                       centre and the three-product lower-recent-storage result, at least
                                       two of three products)
All three CSV files are written by analysis/prepare_storage_first_main_figure_data.py; the grid is built
directly from Aqueduct 4.0 and the GRACE/GRACE-FO files, not from an earlier version of itself.
    figure_02_country_boundaries.gpkg (Natural Earth 1:10m countries, simplified to about 500 m)
Run from anywhere; outputs are saved in the same folder as this script:
       python figure_02.py            (saves PDF, SVG and PNG at 1200 dpi, then pops the figure up)
       python figure_02.py --no-show
Needs: numpy, pandas, matplotlib, geopandas, pyproj, shapely
The 0.5-degree grid is a display grid; GRACE's effective resolution is much coarser. GRACE measures total
water storage, not groundwater alone.
"""
from __future__ import annotations

import argparse
import sys
import warnings
import os
from pathlib import Path

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Patch, Rectangle, Wedge
from pyproj import Transformer

warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_02"
DATA = HERE / "data"
MM = 1 / 25.4
W_MM = 180.0
PROJ = "+proj=mill +datum=WGS84 +units=m"
TR = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
LAT0, LAT1 = -56.0, 78.0

INK, MAIN, SECOND, LIGHT = "#1F2423", "#1E3F3A", "#4E7F76", "#9DBDB3"
ACCENT, MUTED, GRID, PALE = "#B5603F", "#5E6663", "#E6E4DF", "#EEF2EF"
COMP = "#5A160C"            # compound facilities (dark tint of the compound colour, drawn on the fills)
LOW_DK = "#21504B"          # lower storage without high-stress classification (dark tint, drawn on the fills)
NODATA = "#7E8582"          # facilities without Aqueduct coverage
# paper-wide category colours (24 November 2026): same meaning, same colour in every figure
CTX_COL = {-1: "#D2D2CF", 0: "#E9E7E2", 1: "#E2BD82", 2: "#4F8D86", 3: "#A8321F"}
CTX_LAB = {3: "Lower storage + high stress", 1: "High stress only", 2: "Lower storage only", 0: "Neither",
           -1: "No Aqueduct data"}
CONTEXT = [(2, "Lower storage only"), (3, "Lower storage + high stress"), (1, "High stress only"), (0, "Neither")]
RING_COL = {3: CTX_COL[3], 1: CTX_COL[1], 2: CTX_COL[2], 0: CTX_COL[0]}
# map cells use light tints of the same category colours so that facility points stay visible
CTX_FILL = {-1: "#D9D9D6", 0: "#EFEDE9", 1: "#F0DAB2", 2: "#A8CCC7", 3: "#DB8A73"}

# zoom windows: name, lon0, lon1, lat0, lat1
ZOOMS = [("Contiguous United States", -125.0, -66.0, 24.0, 50.0),
         ("Europe", -11.0, 33.0, 35.0, 61.0),
         ("Eastern China", 97.0, 124.0, 18.0, 45.0)]

CONT_ORDER = ["North America", "Europe", "Asia", "Oceania", "South America", "Africa"]
CONT_FILL = {"North America": "#3A4542", "Europe": "#4C5653", "Asia": "#3A4542", "Oceania": "#4C5653",
             "South America": "#3A4542", "Africa": "#4C5653"}
SHORT = {"United States": "US", "United Kingdom": "UK", "United Arab Emirates": "UAE",
         "North America": "N. America", "South America": "S. America"}


def short(n):
    return SHORT.get(n, n)


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 6.5, "axes.linewidth": 0.5, "axes.edgecolor": INK, "text.color": INK,
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    })


# ------------------------------------------------------------------ data
def load():
    g = pd.read_csv(DATA / "figure_02_context_grid_0p5deg.csv")
    g = g[(g.latitude >= LAT0) & (g.latitude <= LAT1)]
    f = pd.read_csv(DATA / "figure_02_facility_points.csv", low_memory=False)
    # four-way context per facility: 3 both, 1 high stress only, 2 lower storage only, 0 neither;
    # facilities with no Aqueduct class or an indeterminate storage result get no class
    ls = f.lower_storage == 1
    hs = f.aqueduct_high_or_extremely_high_water_stress_flag == 1
    ok = (f.aqueduct_core_data_available_flag == 1) & f.lower_storage.notna()
    f["hydrological_context_code"] = np.where(ok, np.select([ls & hs, hs & ~ls, ls & ~hs], [3, 1, 2], 0), np.nan)
    cp = pd.read_csv(DATA / "figure_02_campus_points_1km.csv")
    w = gpd.read_file(DATA / "figure_02_country_boundaries.gpkg")
    w = w[w.name != "Antarctica"].copy()
    w["geometry"] = w.geometry.make_valid().buffer(0)
    buf = w.geometry.buffer(0.01)
    land = buf.union_all() if hasattr(buf, "union_all") else buf.unary_union     # works on old and new geopandas
    coast = gpd.GeoSeries([land], crs=w.crs).boundary.clip_by_rect(
        -179.999, -89, 179.999, 89)
    return g, f, cp, w, coast


def country_table(f, cp):
    """Per-country counts of Aqueduct-assessed facilities by hydrological context and campuses meeting both conditions."""
    v = f[f.hydrological_context_code.notna()]
    t = (v.groupby(["continent", "country"]).hydrological_context_code.value_counts()
         .unstack(fill_value=0).reindex(columns=[0, 1, 2, 3], fill_value=0))
    t.columns = [f"ctx{k}" for k in t.columns]
    t["facilities"] = t.sum(axis=1)
    t = t.reset_index()
    cc = cp[cp.compound_flag == 1].groupby("country").size().rename("campuses_compound")
    t = t.merge(cc, left_on="country", right_index=True, how="left").fillna({"campuses_compound": 0})
    t["compound_pct"] = 100 * t.ctx3 / t.facilities
    return t


# ------------------------------------------------------------------ map helpers
def lines(geoms):
    """Lon/lat lines -> projected segments, split where they jump across the 180-degree meridian."""
    out = []
    for geom in geoms:
        for ln in getattr(geom, "geoms", [geom]):
            c = np.asarray(ln.coords)[:, :2]
            if len(c) < 2:
                continue
            for seg in np.split(c, np.where(np.abs(np.diff(c[:, 0])) > 180)[0] + 1):
                if len(seg) < 2 or np.all(np.abs(seg[:, 0]) >= 179.9):
                    continue
                x, y = TR.transform(seg[:, 0], seg[:, 1])
                out.append(np.column_stack([x, y]))
    return out


def cells(g):
    h = 0.25
    lon, lat = g.longitude.to_numpy(), g.latitude.to_numpy()
    x, y = TR.transform(np.stack([lon - h, lon + h, lon + h, lon - h], 1).ravel(),
                        np.stack([lat - h, lat - h, lat + h, lat + h], 1).ravel())
    verts = np.stack([x.reshape(-1, 4), y.reshape(-1, 4)], -1)
    cols = [CTX_FILL[int(k)] for k in g.hydrological_context_code]
    return verts, cols


def draw_map(ax, g, f, blines, clines, dot, bw, cw):
    verts, cols = cells(g)
    ax.add_collection(PolyCollection(verts, facecolors=cols, edgecolors=cols, linewidths=0.08,
                                     rasterized=True, zorder=1))
    ax.add_collection(LineCollection(blines, colors="#5F6764", linewidths=bw, zorder=3))
    ax.add_collection(LineCollection(clines, colors=INK, linewidths=cw, zorder=3.1))
    px, py = TR.transform(f.longitude.to_numpy(), f.latitude.to_numpy())
    a = (f.aqueduct_core_data_available_flag == 1).to_numpy()
    c = (f.storage_stress_compound == 1).to_numpy()
    m = (f.storage_stress_mismatch == 1).to_numpy()
    o = a & ~c
    ax.scatter(px[o], py[o], s=dot, color=INK, alpha=0.5, lw=0, zorder=4, rasterized=True)
    ax.scatter(px[m], py[m], s=dot * 1.15, color=LOW_DK, alpha=0.85, lw=0, zorder=4.1, rasterized=True)
    ax.scatter(px[c], py[c], s=dot * 1.2, color=COMP, alpha=0.85, lw=0, zorder=4.2, rasterized=True)
    ax.scatter(px[~a], py[~a], s=dot * 3.5, facecolor="none", edgecolor=NODATA, lw=0.3, zorder=4.4,
               rasterized=True)


def window(z):
    _, lo0, lo1, la0, la1 = z
    (x0, x1), (y0, y1) = TR.transform([lo0, lo1], [la0, la1])
    return x0, x1, y0, y1


# ------------------------------------------------------------------ (a) world map
def panel_a(fig, rect, g, f, w, coast, blines, clines):
    ax = fig.add_axes(rect)
    (xmin, xmax), (ymin, ymax) = TR.transform([-180, 180], [LAT0, LAT1])
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal"); ax.axis("off")
    draw_map(ax, g, f, blines, clines, dot=0.6, bw=0.3, cw=0.45)
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fc="none", ec=MUTED, lw=0.6, zorder=6))
    for k, z in enumerate(ZOOMS):
        x0, x1, y0, y1 = window(z)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=INK, lw=0.6, zorder=5))
        ax.text(x0, y1, f" {k + 1}", fontsize=5.8, fontweight="bold", va="bottom", ha="left", zorder=5)
    # key on a white card flush in the lower-left corner of the map (as in Figure 1)
    sx = (xmax - xmin) / 180 * 3.6
    sy, rowh = sx * 0.45, sx * 0.62
    pad = sx * 0.55
    kx = xmin + pad
    ky = ymin + pad + 10.4 * rowh                               # the last key row sits one pad above the frame
    ax.text(kx, ky + sy * 1.6, "Hydrological context", fontsize=6.4, fontweight="bold", va="bottom", zorder=8)
    for k, code in enumerate((2, 3, 1, 0, -1)):
        yy = ky - k * rowh
        ax.add_patch(Rectangle((kx, yy), sx, sy, fc=CTX_FILL[code], ec=INK, lw=0.3, zorder=8))
        ax.text(kx + sx * 1.3, yy + sy / 2, CTX_LAB[code], fontsize=6.0, va="center", zorder=8)
    a = f.aqueduct_core_data_available_flag == 1
    c = f.storage_stress_compound == 1
    m = f.storage_stress_mismatch == 1
    rows = [(5.3, dict(s=5, color=INK, alpha=0.6, lw=0), f"Data-center facilities, n = {len(f):,}"),
            (6.4, dict(s=6, color=COMP, lw=0), f"Lower storage + high stress, n = {int(c.sum()):,}"),
            (7.4, dict(s=6, color=LOW_DK, lw=0), "Lower storage without high-stress"),       # wrapped so the
            (8.3, None, f"classification, n = {int(m.sum()):,}"),                              # card stays clear
            (9.3, None, f"of {int(a.sum()):,} stress-assessed facilities"),                    # of South America
            (10.4, dict(s=9, facecolor="none", edgecolor=NODATA, lw=0.5),
             f"Aqueduct coverage unavailable, n = {int((~a).sum()):,}")]
    for r, kw, lab in rows:
        yy = ky - r * rowh
        if kw:
            ax.scatter(kx + sx / 2, yy + sy / 2, zorder=8, **kw)
        ax.text(kx + sx * 1.3, yy + sy / 2, lab, fontsize=6.0, va="center", zorder=8)
    # card size from the drawn key text, so it always fits with even padding
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    right = max(inv.transform((t.get_window_extent(rr).x1, 0))[0] for t in ax.texts if t.get_zorder() == 8)
    top = max(inv.transform((0, t.get_window_extent(rr).y1))[1] for t in ax.texts if t.get_zorder() == 8)
    ax.add_patch(Rectangle((xmin, ymin), right + pad - xmin, top + pad * 0.8 - ymin, fc="white", ec=MUTED, lw=0.6,
                           zorder=7.5))
    return ax


def zoom_strip(fig, y_mm, h_mm, H_MM, g, f, blines, clines, gap_mm=4.0):
    asp = []
    for z in ZOOMS:
        x0, x1, y0, y1 = window(z)
        asp.append((x1 - x0) / (y1 - y0))
    widths = [h_mm * a for a in asp]
    x = (W_MM - sum(widths) - gap_mm * (len(ZOOMS) - 1)) / 2
    for k, (z, wd) in enumerate(zip(ZOOMS, widths)):
        ax = fig.add_axes([x / W_MM, y_mm / H_MM, wd / W_MM, h_mm / H_MM])
        x0, x1, y0, y1 = window(z)
        _, lo0, lo1, la0, la1 = z
        sel = g.longitude.between(lo0 - 1, lo1 + 1) & g.latitude.between(la0 - 1, la1 + 1)
        m = f.longitude.between(lo0, lo1) & f.latitude.between(la0, la1)
        draw_map(ax, g[sel], f[m], blines, clines, dot=1.0, bw=0.35, cw=0.5)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(INK); s.set_linewidth(0.6)
        ax.text(0, 1.03, f"{k + 1}  {z[0]}", transform=ax.transAxes, fontsize=6.6, fontweight="bold",
                va="bottom", ha="left")
        ax.text(1, 1.03, f"{int(m.sum()):,} facilities", transform=ax.transAxes, fontsize=6.3, color=INK,
                va="bottom", ha="right")
        x += wd + gap_mm


# ------------------------------------------------------------------ (b) ring of all assessed facilities
def arc_text(ax, text, r, mid_deg, size, pt_per_unit):
    """Write text along a circle of radius r, centred on mid_deg, upright on both halves of the ring."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    prop = FontProperties(family=plt.rcParams["font.serif"], weight="bold", size=size)
    t2p = TextToPath()
    widths = [t2p.get_text_width_height_descent(ch if ch != " " else "n", prop, ismath=False)[0]
              * (0.55 if ch == " " else 1.0) for ch in text]
    widths = np.array(widths) / pt_per_unit / r          # each character as an angle (radians)
    top = np.sin(np.deg2rad(mid_deg)) >= 0
    sign = -1 if top else 1                               # clockwise on top, anticlockwise below
    ang = np.deg2rad(mid_deg) - sign * widths.sum() / 2
    for ch, wch in zip(text, widths):
        a = ang + sign * wch / 2
        rot = np.rad2deg(a) - 90 if top else np.rad2deg(a) + 90
        ax.text(r * np.cos(a), r * np.sin(a), ch, rotation=rot, rotation_mode="anchor", ha="center",
                va="center", fontsize=size, fontweight="bold", color="white")
        ang += sign * wch


def panel_b(fig, rect, t):
    ax = fig.add_axes(rect)
    ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.56, 1.36); ax.set_aspect("equal"); ax.axis("off")
    total = t.facilities.sum()
    big = 70                                               # countries drawn individually
    rows = []
    for cont in CONT_ORDER:
        sub = t[t.continent == cont].sort_values("facilities", ascending=False)
        keep, rest = sub[sub.facilities >= big], sub[sub.facilities < big]
        for r in keep.itertuples():
            rows.append((cont, short(r.country), r.facilities, [getattr(r, f"ctx{k}") for k, _ in CONTEXT]))
        if len(rest):
            rows.append((cont, "other", rest.facilities.sum(), [rest[f"ctx{k}"].sum() for k, _ in CONTEXT]))
    gap, start = 0.35, 90.0
    scale = (360 - gap * len(rows)) / total
    r_in, r_mid, r_out, r_ctx = 0.50, 0.66, 0.70, 0.98
    cont_span = {}
    a = start
    for cont, name, n, ctx in rows:
        span = n * scale
        a0, a1 = a - span, a
        cont_span.setdefault(cont, [a1, a0]); cont_span[cont][1] = a0
        ax.add_patch(Wedge((0, 0), r_mid, a0, a1, width=r_mid - r_in - 0.02, fc=PALE, ec="none"))
        b = a1
        for (k, _), v in zip(CONTEXT, ctx):
            s = v * scale
            if s > 0:
                ax.add_patch(Wedge((0, 0), r_ctx, b - s, b, width=r_ctx - r_out, fc=RING_COL[k], ec="none"))
            b -= s
        mid = np.deg2rad((a0 + a1) / 2)
        if span > 3.0 and name != "other":
            rot = np.rad2deg(mid)
            rot = rot - 180 if 90 < (rot % 360) < 270 else rot
            ax.text(1.03 * np.cos(mid), 1.03 * np.sin(mid), name, rotation=rot, rotation_mode="anchor",
                    ha="left" if np.cos(mid) >= 0 else "right", va="center", fontsize=6.0, fontweight="bold")
        a = a0 - gap
    pt = (rect[3] * fig.get_figheight() * 72) / (ax.get_ylim()[1] - ax.get_ylim()[0])   # points per data unit
    for cont, (a1, a0) in cont_span.items():
        ax.add_patch(Wedge((0, 0), r_in - 0.03, a0, a1, width=0.11, fc=CONT_FILL[cont], ec="white", lw=0.6))
        if a1 - a0 > 30:
            arc_text(ax, short(cont), 0.415, (a0 + a1) / 2, 6.2, pt)
    comp = t.ctx3.sum()
    ax.text(0, 0.12, f"{int(total):,}", ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(0, 0.035, "facilities", ha="center", va="center", fontsize=5.8, color=INK)
    ax.text(0, -0.085, f"{100 * comp / total:.1f}%", ha="center", va="center", fontsize=8, fontweight="bold",
            color=INK)
    ax.text(0, -0.185, "lower storage +\nhigh stress", ha="center", va="center", fontsize=5.6, color=INK,
            linespacing=1.05)
    return ax


# ------------------------------------------------------------------ (c) top 12 by compound burden
def panel_c(fig, rect, t):
    d = t.sort_values(["ctx3", "facilities"], ascending=False).head(12).reset_index(drop=True)
    ax = fig.add_axes(rect)
    n = len(d)
    ax.set_xlim(0, 100); ax.set_ylim(n - 0.4, -1.5); ax.axis("off")
    cx = {"name": 0, "cnt": 27, "camp": 45, "bar": 49, "share": 100}
    bw = 40                                               # bar width (x units) = 100% of facilities
    hdr = [(cx["name"], "Country", "left"), (cx["cnt"], "Facilities", "right"), (cx["camp"], "Campuses", "right"),
           (cx["bar"], "All facilities, by context", "left"), (cx["share"], "Share", "right")]
    for x, s, ha in hdr:
        ax.text(x, -1.0, s, fontsize=6.8, color=INK, ha=ha, va="center", fontweight="bold")
    ax.text((cx["cnt"] - 11 + cx["camp"]) / 2, -1.75, "In compound areas", fontsize=6.4, color=INK,
            ha="center", va="center")
    ax.plot([cx["cnt"] - 11, cx["camp"]], [-1.45, -1.45], color=INK, lw=0.4)
    ax.plot([0, 100], [-0.6, -0.6], color=INK, lw=0.5)
    for i, r in d.iterrows():
        ax.text(cx["name"], i, short(r.country), fontsize=7.2, va="center")
        ax.text(cx["cnt"], i, f"{int(r.ctx3):,}", fontsize=7.2, va="center", ha="right", fontweight="bold")
        ax.text(cx["camp"], i, f"{int(r.campuses_compound):,}", fontsize=7.2, va="center", ha="right",
                color=INK)
        x = cx["bar"]
        for k, _ in CONTEXT:
            v = r[f"ctx{k}"] / r.facilities * bw
            ax.add_patch(Rectangle((x, i - 0.3), v, 0.6, fc=RING_COL[k], ec="white", lw=0.3))
            x += v
        ax.text(cx["share"], i, f"{r.compound_pct:.0f}%", fontsize=7.2, va="center", ha="right",
                color=INK, fontweight="bold")
    ax.plot([0, 100], [n - 0.55, n - 0.55], color=INK, lw=0.5)
    return ax


# ------------------------------------------------------------------ assemble
def plot(output: Path) -> plt.Figure:
    set_style()
    g, f, cp, w, coast = load()
    t = country_table(f, cp)
    blines, clines = lines(w.boundary), lines(coast)

    (xmin, xmax), (ymin, ymax) = TR.transform([-180, 180], [LAT0, LAT1])
    map_h = W_MM * (ymax - ymin) / (xmax - xmin)
    zoom_h, bc_h = 38.0, 88.0
    # vertical stack (mm from the bottom)
    y_bc = 1.0
    y_zoom = y_bc + bc_h + 8.0
    y_map = y_zoom + zoom_h + 6.0
    H_MM = y_map + map_h + 1.0

    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    panel_a(fig, [0.0, y_map / H_MM, 1.0, map_h / H_MM], g, f, w, coast, blines, clines)
    zoom_strip(fig, y_zoom, zoom_h, H_MM, g, f, blines, clines)
    panel_b(fig, [0.0, y_bc / H_MM, 0.52, bc_h / H_MM], t)
    panel_c(fig, [0.52 - 2 / W_MM, (y_bc + 9) / H_MM, 0.475, (bc_h - 12) / H_MM], t)
    h = [Patch(fc=RING_COL[k], ec="none", label=lab) for k, lab in CONTEXT]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.7575 - 2 / W_MM, (y_bc + 2.5) / H_MM), ncol=4,
               frameon=False, fontsize=6.6, handlelength=1.0, handleheight=0.8, handletextpad=0.3,
               columnspacing=0.7, borderaxespad=0)
    for x, y, s in ((0.004, (y_map + map_h - 3.5) / H_MM, "(a)"), (0.004, (y_bc + bc_h - 1.0) / H_MM, "(b)"),
                    (0.52 - 2 / W_MM, (y_bc + bc_h - 1.0) / H_MM, "(c)")):
        fig.text(x, y, s, fontsize=9, fontweight="bold", va="baseline")
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(ext), dpi=1200, facecolor="white")
    fig.savefig(output.with_name(output.stem + "_preview.png"), dpi=250, facecolor="white")
    print(f"Saved {output.stem}.pdf, .svg and .png (1200 dpi); {W_MM:.0f} x {H_MM:.0f} mm")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "figure_02.png")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    fig = plot(a.output)
    if not a.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
