#!/usr/bin/env python3
"""Figure 1: global storage-first exposure with water stress as the second layer.

(a) Every mapped facility at its own coordinate, coloured by the primary
    recent-versus-early classification: lower storage with high annual water stress,
    lower storage without high-stress classification, other lower storage, not lower storage,
    and no storage result. Large rings mark the twelve leading functional urban areas;
    smaller rings identify eight additional labelled urban areas.
(b) Regional inventories split by the lower-recent-storage and stress classes. The
    percentage at each bar end is the share of storage-assessed facilities with
    lower recent storage. Ticks mark the facilities with a declining 2002-2026 trend
    (black) and with a declining trend + high stress (rust).

Inputs (same folder): figure_01.csv, figure_01_extra_labels.csv, figure_02_country_boundaries.gpkg
Run:  python figure_01.py            saves figure_01.pdf, .svg, .png (1200 dpi), then shows it
      python figure_01.py --no-show  saves files only
"""
from __future__ import annotations

import sys
import warnings
import os
from pathlib import Path

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from pyproj import Transformer

warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")
HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_01"
MM = 1 / 25.4
W_MM = 180.0
PROJ = "+proj=mill +datum=WGS84 +units=m"
TR = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
LAT0, LAT1 = -56.0, 76.0

# ---------------------------------------------------------------------------
# palette (atlas style, kept from the approved version)
# ---------------------------------------------------------------------------
INK = "#1F2423"
OCEAN = "#F2F5F4"
LAND = "#FFFFFF"
BORDER = "#D3D7D4"
COAST = "#3E4744"
GRAT = "#FFFFFF"
# paper-wide category colours (24 November 2026): the same meaning has the same colour in every figure
BASE = "#B3B3AF"      # mapped facility, not lower storage (map dots)
BASE_BAR = "#E9E7E2"  # not lower storage (bar remainder) = "neither" colour used across the paper
COMP = "#A8321F"      # lower storage + high annual stress
MISM = "#4F8D86"      # lower storage without high-stress classification
OTHER = "#A9CCC7"     # other lower storage (lighter tint of the lower-storage colour)
NO_RESULT = "#DADAD7"

# hub label positions (lon, lat of the text anchor) and side. Leaders run from the ring to a short
# horizontal tick beside the text; labels are stacked so no leader crosses another.
LABEL_AT = {
    "Salt Lake City": (-131.0, 47.0, "right"), "San Jose": (-131.0, 41.0, "right"),
    "Los Angeles": (-131.0, 34.5, "right"), "Phoenix": (-131.0, 27.0, "right"),
    "Denver": (-116.0, 56.0, "right"), "Minneapolis–Saint Paul": (-80.0, 55.0, "left"),
    "Paris": (-16.0, 44.5, "right"), "Frankfurt Rhine-Main": (-16.0, 57.5, "right"),
    "Moscow": (48.0, 64.0, "left"), "Beijing": (127.0, 50.0, "left"),
    "Bangkok": (111.0, 4.0, "left"), "São Paulo": (-31.0, -32.0, "left"),
}
# extra labelled urban areas (display only): read from figure_01_extra_labels.csv; text anchors below
EXTRA_AT = {
    "Cairo": (25.0, 17.0, "right"), "Milan": (-16.0, 38.0, "right"), "Warsaw": (10.0, 66.0, "right"),
    "Taiyuan": (100.0, 46.0, "right"), "Tel Aviv": (18.0, 34.5, "right"), "Dubai": (63.0, 14.0, "left"),
    "Santiago": (-44.0, -52.0, "left"), "Buenos Aires": (-44.0, -44.0, "left"),
}
SHORT = {"Frankfurt Rhine-Main": "Frankfurt", "Minneapolis–Saint Paul": "Minneapolis"}


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 7, "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True,
    })


def load():
    d = pd.read_csv(HERE / "figure_01.csv", low_memory=False)
    f = d[d.record_type.eq("facility")].copy()
    hubs = d[d.record_type.eq("hub")].sort_values("rank")
    w = gpd.read_file(HERE / "figure_02_country_boundaries.gpkg")
    w = w[w.name != "Antarctica"].copy()
    w["geometry"] = w.geometry.make_valid().buffer(0)
    buf = w.geometry.buffer(0.01)
    land = buf.union_all() if hasattr(buf, "union_all") else buf.unary_union
    coast = gpd.GeoSeries([land], crs=w.crs).boundary.clip_by_rect(-179.999, -89, 179.999, 89)
    return f, hubs, w, coast


def lines(geoms):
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


def polys(w):
    out = []
    for geom in w.geometry:
        for pg in getattr(geom, "geoms", [geom]):
            c = np.asarray(pg.exterior.coords)[:, :2]
            if np.ptp(c[:, 0]) > 300:                      # skip ring artefacts that wrap the dateline
                continue
            x, y = TR.transform(c[:, 0], c[:, 1])
            out.append(np.column_stack([x, y]))
    return out


def region_table(f):
    v = f[f.lower_storage.notna() & f.continent.notna()].copy()
    t = v.groupby("continent").agg(
        assessed=("entity_id", "size"), lower=("lower_storage", "sum"),
        compound=("storage_stress_compound", "sum"), mismatch=("storage_stress_mismatch", "sum"),
        trend=("trend_storage_decline", "sum"), trend_compound=("trend_compound", "sum"),
    )
    t["other_lower"] = t.lower - t.compound - t.mismatch
    t["pct"] = 100 * t.lower / t.assessed
    return t.sort_values("assessed", ascending=False)


def classes(f):
    """Primary facility class: 3 compound, 2 without high-stress classification, 1 other lower storage,
    0 not lower storage and -1 no storage result."""
    lower = pd.to_numeric(f.lower_storage, errors="coerce").to_numpy()
    compound = pd.to_numeric(f.storage_stress_compound, errors="coerce").to_numpy()
    mismatch = pd.to_numeric(f.storage_stress_mismatch, errors="coerce").to_numpy()
    cls = np.full(len(f), -1)
    cls[lower == 0] = 0
    cls[lower == 1] = 1
    cls[(lower == 1) & (mismatch == 1)] = 2
    cls[(lower == 1) & (compound == 1)] = 3
    return cls


def base_layers(ax, LANDP, BLINES, CLINES, xr, yr, grat=True, coast_w=0.5):
    ax.add_patch(Rectangle((xr[0], yr[0]), xr[1] - xr[0], yr[1] - yr[0], fc=OCEAN, ec="none", zorder=0))
    if grat:
        for lo in range(-150, 181, 30):
            la = np.linspace(LAT0, LAT1, 60)
            x, y = TR.transform(np.full_like(la, lo), la)
            ax.plot(x, y, color=GRAT, lw=0.6, zorder=0.5)
        for la in (-30, 0, 30, 60):
            lo = np.linspace(-180, 180, 200)
            x, y = TR.transform(lo, np.full_like(lo, la))
            ax.plot(x, y, color=GRAT, lw=0.6, zorder=0.5)
    ax.add_collection(PolyCollection(LANDP, facecolors=LAND, edgecolors="none", zorder=1))
    ax.add_collection(LineCollection(BLINES, colors=BORDER, linewidths=0.25, zorder=2))
    ax.add_collection(LineCollection(CLINES, colors=COAST, linewidths=coast_w, zorder=2.1))


def points(ax, px, py, cls, scale=1.0):
    for k, col, sz, a, z in (
        (-1, NO_RESULT, 0.8, 0.9, 2.9),
        (0, BASE, 0.8, 0.55, 3.0),
        (1, OTHER, 2.0, 0.92, 3.3),
        (2, MISM, 2.2, 0.95, 3.4),
    ):
        m = cls == k
        ax.scatter(px[m], py[m], s=sz * scale, color=col, alpha=a, lw=0, zorder=z, rasterized=True)
    m = cls == 3
    ax.scatter(px[m], py[m], s=3.0 * scale, color=COMP, lw=0.2 * scale ** 0.5, edgecolor="white",
               zorder=4, rasterized=True)


def halo_text(ax, x, y, s, ha, size=6.6):
    t = ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=INK, zorder=8)
    t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white", alpha=0.95)])


def label_hub(ax, lon, lat, name, spec, size=6.6, ring=26, rlw=0.8):
    lx, ly, ha = spec
    side = -1 if ha == "right" else 1               # text lies to the left (-1) or right (+1) of the elbow
    ex = lx - side * 3.0                            # elbow longitude
    # start on the ring edge, in degrees
    vx, vy = ex - lon, ly - lat
    n = np.hypot(vx, vy)
    sx, sy = lon + 1.9 * vx / n, lat + 1.9 * vy / n
    X, Y = TR.transform([sx, ex, lx - side * 0.8], [sy, ly, ly])
    ax.plot(X, Y, color=INK, lw=0.45, zorder=6, solid_capstyle="butt", solid_joinstyle="miter")
    x0, y0 = TR.transform(lon, lat)
    ax.scatter([x0], [y0], s=ring, facecolor="none", edgecolor=INK, lw=rlw, zorder=6)
    tx, ty = TR.transform(lx, ly)
    halo_text(ax, tx, ty, name, ha, size)


def map_panel(fig, rect, f, hubs, LANDP, BLINES, CLINES):
    ax = fig.add_axes(rect)
    (xmin, xmax), (ymin, ymax) = TR.transform([-180, 180], [LAT0, LAT1])
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal"); ax.axis("off")
    base_layers(ax, LANDP, BLINES, CLINES, (xmin, xmax), (ymin, ymax))
    px, py = TR.transform(f.longitude.to_numpy(), f.latitude.to_numpy())
    points(ax, px, py, classes(f))
    for _, r in hubs.iterrows():
        label_hub(ax, r.longitude, r.latitude, SHORT.get(r.hub_name, r.hub_name), LABEL_AT[r.hub_name])
    extra = pd.read_csv(HERE / "figure_01_extra_labels.csv")
    for _, r in extra.iterrows():
        label_hub(ax, r.longitude, r.latitude, r.label, EXTRA_AT[r.label], size=6.2, ring=16, rlw=0.6)
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fc="none", ec=COAST, lw=0.6, zorder=9))
    return ax


def region_panel(fig, rect, t):
    ax = fig.add_axes(rect)
    y = np.arange(len(t))
    hgt = 0.64
    ax.barh(y, t.assessed, height=hgt, color=BASE_BAR, lw=0, zorder=2)
    ax.barh(y, t.compound, height=hgt, color=COMP, lw=0, zorder=3)
    ax.barh(y, t.mismatch, left=t.compound, height=hgt, color=MISM, lw=0, zorder=3)
    ax.barh(y, t.other_lower, left=t.compound + t.mismatch, height=hgt, color=OTHER, lw=0, zorder=3)
    # 2002-2026 declining-trend check: black tick = facilities with a significant declining trend;
    # white-edged rust tick = declining trend and high annual stress (compare with the bar segments)
    for yi, (_, r) in enumerate(t.iterrows()):
        ax.plot([r.trend, r.trend], [yi - hgt / 2 - 0.08, yi + hgt / 2 + 0.08], color=INK, lw=1.1, solid_capstyle="butt", zorder=5)
        ax.plot([r.trend_compound, r.trend_compound], [yi - hgt / 2 - 0.08, yi + hgt / 2 + 0.08], color="white", lw=2.2, solid_capstyle="butt", zorder=5)
        ax.plot([r.trend_compound, r.trend_compound], [yi - hgt / 2 - 0.08, yi + hgt / 2 + 0.08], color=COMP, lw=1.1, solid_capstyle="butt", zorder=6)
        ax.text(r.assessed + 70, yi, f"{r.pct:.1f}%", va="center", ha="left", fontsize=6.4)
    ax.set_yticks(y, [s.replace("North America", "N. America").replace("South America", "S. America")
                      for s in t.index], fontsize=6.8)
    ax.set_ylim(len(t) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 5000)
    ax.set_xticks(range(0, 5001, 1000))
    ax.set_xticklabels([f"{v:,}" for v in range(0, 5001, 1000)], fontsize=6.6)
    ax.tick_params(axis="x", length=2.5, width=0.6, direction="out", pad=2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.xaxis.grid(True, color="#E6E8E7", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Storage-assessed facilities", fontsize=6.8, labelpad=3)
    return ax


def draw(f, hubs, LANDP, BLINES, CLINES, t):
    (xmin, xmax), (ymin, ymax) = TR.transform([-180, 180], [LAT0, LAT1])
    map_h = W_MM * (ymax - ymin) / (xmax - xmin)
    low_h = 36.0
    gap = 2.0
    H = map_h + gap + low_h
    fig = plt.figure(figsize=(W_MM * MM, H * MM))
    map_panel(fig, [0, (low_h + gap) / H, 1, map_h / H], f, hubs, LANDP, BLINES, CLINES)
    region_panel(fig, [17 / W_MM, 9.5 / H, 92 / W_MM, (low_h - 13.5) / H], t)

    cls = classes(f)
    n = {k: int((cls == k).sum()) for k in (-1, 0, 1, 2, 3)}
    dot = dict(ls="none", marker="o", ms=4.2, mew=0)
    ha = [Line2D([], [], color=COMP, **dot, label=f"Lower storage + high stress ({n[3]:,})"),
          Line2D([], [], color=MISM, **dot, label=f"Lower storage, no high-stress classification ({n[2]:,})"),
          Line2D([], [], color=OTHER, **dot, label=f"Other lower storage ({n[1]:,})"),
          Line2D([], [], color=BASE, **dot, label=f"Not lower storage ({n[0]:,})"),
          Line2D([], [], color=NO_RESULT, **dot, label=f"No storage result ({n[-1]:,})"),
          Line2D([], [], ls="none", marker="o", ms=5.2, mfc="none", mec=INK, mew=0.8,
                 label="Top 12 urban areas"),
          Line2D([], [], ls="none", marker="o", ms=4.0, mfc="none", mec=INK, mew=0.6,
                 label="Other labelled urban areas")]
    # (a) key in the empty South Pacific, lower-left corner of the map
    # white card under the key, flush in the lower-left corner of the map: square corners, even padding
    lg = fig.legend(handles=ha, loc="lower left", bbox_to_anchor=(0.0, (low_h + gap) / H), fontsize=6.0,
                    frameon=True, fancybox=False, framealpha=1.0, facecolor="white", edgecolor=COAST,
                    handletextpad=0.35, labelspacing=0.35, borderaxespad=0, borderpad=0.75, handlelength=1.0,
                    title="Primary storage classification at each facility", title_fontsize=6.2, alignment="left")
    lg.get_frame().set_linewidth(0.6)                    # same line as the map frame, so the card reads as a corner inset
    lg.set_zorder(20)
    # (b) key to the right of the bars
    sq = dict(ls="none", marker="s", ms=4.6, mew=0)
    tick = dict(lw=1.1, marker="|", ms=7, mew=1.1, ls="none")
    hb = [Line2D([], [], color=COMP, **sq, label="Lower storage + high stress"),
          Line2D([], [], color=MISM, **sq, label="Lower storage, no high-stress classification"),
          Line2D([], [], color=OTHER, **sq, label="Other lower storage"),
          Line2D([], [], color=BASE_BAR, **sq, label="Not lower storage"),
          Line2D([], [], color=INK, **tick, label="Declining storage, 2002–2026"),
          Line2D([], [], color=COMP, **tick, label="Declining storage + high stress")]
    fig.legend(handles=hb, loc="upper left", bbox_to_anchor=(122 / W_MM, (low_h - 2.0) / H), ncol=1, fontsize=6.4,
               frameon=False, handletextpad=0.4, labelspacing=0.55, borderaxespad=0, borderpad=0, handlelength=1.0)
    fig.text(2.0 / W_MM, (low_h + gap + map_h - 2.0) / H, "(a)", fontsize=9, fontweight="bold", va="top", ha="left",
             color=INK, zorder=10)
    fig.text(2.0 / W_MM, (low_h - 1.2) / H, "(b)", fontsize=9, fontweight="bold", va="top", ha="left")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"figure_01.{ext}", dpi=1200, facecolor="white")
    print("saved figure_01", f"({W_MM:.0f} x {H:.0f} mm)")
    return fig


def main():
    set_style()
    f, hubs, w, coast = load()
    LANDP, BLINES, CLINES = polys(w), lines(w.boundary), lines(coast)
    t = region_table(f)
    draw(f, hubs, LANDP, BLINES, CLINES, t)
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
