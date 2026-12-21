#!/usr/bin/env python3
"""Figure 7 (Nature Water, 180 mm wide): people and facilities in the 25-km compound-exposure footprint.

(a) Miller world map. Every mapped facility is shown. Compound-exposed facilities are highlighted.
    Shaded cells show population (GHS-POP 2025) inside the primary analytical footprint, the union of 25-km buffers
    around compound-exposed campuses clipped to the same water-stress area, summed to 50-km display cells.
(b-f) The five corridors that hold most of the nearby population, enlarged, with footprint outlines.
Boxes and numbers on (a) mark the insets; inset titles give each window's nearby population and its share.

Inputs (same folder): figure_07.csv (population cells, footprints, summary), figure_02_facility_points.csv,
                      figure_02_country_boundaries.gpkg
Run:   python figure_07.py           final figure (ember style): figure_07.pdf, .svg, .png (1200 dpi) + pop-up
       python figure_07.py 1         other styles (1 atlas, 3 night lights, 4 plum, 5 ink) go to ./styles
       python figure_07.py --no-show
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
from matplotlib.patches import Patch, Rectangle
from pyproj import Transformer
from shapely import wkt

warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")
HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_07"
MM = 1 / 25.4
W_MM = 180.0
INK = "#1F2423"
TR = Transformer.from_crs("EPSG:4326", "+proj=mill +datum=WGS84 +units=m", always_xy=True)
MOLL2LL = Transformer.from_crs("ESRI:54009", "EPSG:4326", always_xy=True)
LAT0, LAT1 = -56.0, 78.0
STYLES = {
    1: dict(name="atlas", ocean="#F2F5F4", land="#FFFFFF", border="#D3D7D4", coast="#3E4744", other="#8C9590",
            oa=0.7, comp="#8E2F1C", halo="#FFFFFF", fp="#1E3F3A", grat="#FFFFFF", box="#1F2423",
            pop=["#E1EBE7", "#B5CEC5", "#7FA396", "#4E7F76", "#1E3F3A"]),
    # 2 = final (24 November 2026, paper-wide colours): facilities with lower storage + high stress in brick red,
    # nearby population in the plum ramp used for population throughout the paper
    2: dict(name="ember", ocean="#F3F2EF", land="#FFFFFF", border="#DDDBD6", coast="#4A4A48", other="#9A9A97",
            oa=0.65, comp="#A8321F", halo="#FFFFFF", fp="#3A3A3A", grat="#FFFFFF", box="#1F2423",
            pop=["#F1E7EF", "#D9BFD6", "#B98DB5", "#8A5A8C", "#552E5C"]),
    3: dict(name="night_lights", ocean="#0F1716", land="#25312E", border="#34413D", coast="#4F5E59", other="#6F7F7A",
            oa=0.8, comp="#F07F5A", halo="#25312E", fp="#F5D36B", grat="#16211F", box="#E9EEEC",
            pop=["#4A5A3E", "#8A8237", "#C9A43A", "#F2CF5B", "#FFF4C2"]),
    4: dict(name="plum", ocean="#F4F2F3", land="#FFFFFF", border="#DCD6DA", coast="#4A3F47", other="#9A959A",
            oa=0.65, comp="#1E3F3A", halo="#FFFFFF", fp="#4A2742", grat="#FFFFFF", box="#1F2423",
            pop=["#EFE5EE", "#D3B9D0", "#AC85A4", "#7A4A71", "#4A2742"]),
    5: dict(name="ink", ocean="#FFFFFF", land="#F3F3F1", border="#FFFFFF", coast="#2B2B2B", other="#9C9C9C",
            oa=0.6, comp="#C0272D", halo="#FFFFFF", fp="#1A1A1A", grat=None, box="#1A1A1A",
            pop=["#E4E4E2", "#BDBDBA", "#8E8E8A", "#55554F", "#1A1A1A"]),
}
S = STYLES[1]
POP_EDGES = [0, 1e4, 1e5, 1e6, 5e6, np.inf]
POP_LABS = ["<10 k", "10–100 k", "0.1–1 M", "1–5 M", ">5 M"]
INSETS = [("Europe", -11, 33, 35, 61), ("Nile, Levant and Gulf", 28, 58, 22, 38),
          ("North China Plain", 108, 124, 28, 43), ("US West and Mexico", -124, -94, 16, 42),
          ("Indo-Gangetic Plain", 66, 93, 19, 34)]
ROWS = [[0, 1, 2], [3, 4]]                                   # inset rows; legend fills the rest of row 2
LABEL_CORNER = {"Nile, Levant and Gulf": "below_right"}


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 7, "text.color": INK, "axes.edgecolor": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


# ------------------------------------------------------------------ data
def load():
    d = pd.read_csv(HERE / "figure_07.csv", low_memory=False)
    summ = d[d.record_type.eq("summary")].iloc[0]
    pop = d[d.record_type.eq("population_bin")].copy()
    pop["lon"], pop["lat"] = MOLL2LL.transform(pop.x.to_numpy(), pop.y.to_numpy())
    pop = pop.sort_values("population_2025").reset_index(drop=True)      # largest drawn last
    km = pop.display_cell_km.iloc[0]

    def squares(scale):
        hy = scale * km / 111.32 / 2
        hx = hy / np.cos(np.deg2rad(pop.lat.to_numpy()))
        lo, la = pop.lon.to_numpy(), pop.lat.to_numpy()
        cs = [TR.transform(lo + sx * hx, la + sy * hy) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return np.stack([np.column_stack(c) for c in cs], axis=1)
    pop_verts = {"exact": squares(1.0), "world": squares(3.0)}
    pop["cls"] = np.digitize(pop.population_2025, POP_EDGES[1:-1])
    fp = d[d.record_type.eq("exposure_footprint")]
    fp_lines = []
    for g in fp.geometry_wkt.map(wkt.loads):
        for pg in getattr(g, "geoms", [g]):
            for ring in [pg.exterior, *pg.interiors]:
                c = np.asarray(ring.coords)
                lo, la = MOLL2LL.transform(c[:, 0], c[:, 1])
                fp_lines.append(np.column_stack(TR.transform(lo, la)))
    f = pd.read_csv(HERE / "figure_02_facility_points.csv")
    w = gpd.read_file(HERE / "figure_02_country_boundaries.gpkg")
    w = w[w.name != "Antarctica"].copy()
    w["geometry"] = w.geometry.make_valid().buffer(0)
    buf = w.geometry.buffer(0.01)
    land = buf.union_all() if hasattr(buf, "union_all") else buf.unary_union
    coast = gpd.GeoSeries([land], crs=w.crs).boundary.clip_by_rect(-179.999, -89, 179.999, 89)
    assert len(f) == int(summ.entity_count_total)
    assert int((f.storage_stress_compound == 1).sum()) == int(summ.compound_entity_count)
    assert int((f.storage_stress_mismatch == 1).sum()) == int(summ.mismatch_entity_count)
    assert int((f.lower_storage == 1).sum()) == int(summ.lower_storage_entity_count)
    assert abs(pop.population_2025.sum() - summ.population_2025) < 2.0
    return summ, pop, pop_verts, fp_lines, f, w, coast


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
            if np.ptp(c[:, 0]) > 300:
                continue
            out.append(np.column_stack(TR.transform(c[:, 0], c[:, 1])))
    return out


# ------------------------------------------------------------------ drawing
def draw_layers(ax, G, dot, comp_dot, outlines, cells="exact"):
    ax.add_collection(PolyCollection(G["land"], facecolors=S["land"], edgecolors="none", zorder=1))
    ax.add_collection(LineCollection(G["borders"], colors=S["border"], linewidths=0.25, zorder=2))
    ax.add_collection(LineCollection(G["coast"], colors=S["coast"], linewidths=0.45, zorder=2.1))
    cols = [S["pop"][c] for c in G["pop"].cls]
    ax.add_collection(PolyCollection(G["pop_verts"][cells], facecolors=cols, edgecolors=cols, linewidths=0.1, zorder=3,
                                     rasterized=True))
    if outlines:
        ax.add_collection(LineCollection(G["fp_lines"], colors=S["fp"], linewidths=0.35, zorder=3.2))
    comp, mismatch, lower = G["comp"], G["mismatch"], G["lower"]
    other_lower = lower & ~comp & ~mismatch
    background = ~lower
    ax.scatter(G["px"][background], G["py"][background], s=dot, color=S["other"], alpha=S["oa"], lw=0,
               zorder=4, rasterized=True)
    ax.scatter(G["px"][mismatch], G["py"][mismatch], s=comp_dot * 0.88, color="#2C7F78", lw=0.18,
               edgecolor=S["halo"], zorder=4.4, rasterized=True)
    ax.scatter(G["px"][other_lower], G["py"][other_lower], s=comp_dot * 0.82, color="#C58B2A", lw=0.18,
               edgecolor=S["halo"], zorder=4.6, rasterized=True)
    ax.scatter(G["px"][comp], G["py"][comp], s=comp_dot, color=S["comp"], lw=0.2, edgecolor=S["halo"], zorder=5,
               rasterized=True)


def window(z):
    _, lo0, lo1, la0, la1 = z
    (x0, x1), (y0, y1) = TR.transform([lo0, lo1], [la0, la1])
    return x0, x1, y0, y1


def window_pop(pop, z):
    _, lo0, lo1, la0, la1 = z
    m = pop.lon.between(lo0, lo1) & pop.lat.between(la0, la1)
    return pop.population_2025[m].sum()


def main(k=1):
    global S, STEM, OUTD
    S = STYLES[k]
    STEM, OUTD = ("figure_07", HERE) if k == 2 else (f"figure_07_style{k}_{S['name']}", HERE / "styles")
    OUTD.mkdir(exist_ok=True)
    set_style()
    summ, pop, pop_verts, fp_lines, f, w, coast = load()
    px, py = TR.transform(f.longitude.to_numpy(), f.latitude.to_numpy())
    G = dict(land=polys(w), borders=lines(w.boundary), coast=lines(coast), pop=pop, pop_verts=pop_verts,
             fp_lines=fp_lines, px=px, py=py,
             # population focus: only facilities with lower storage and high stress are highlighted
             lower=(f.storage_stress_compound == 1).to_numpy(),
             comp=(f.storage_stress_compound == 1).to_numpy(),
             mismatch=np.zeros(len(f), dtype=bool))
    total = summ.population_2025

    (xmin, xmax), (ymin, ymax) = TR.transform([-180, 180], [LAT0, LAT1])
    map_h = W_MM * (ymax - ymin) / (xmax - xmin)
    asp = [(window(z)[1] - window(z)[0]) / (window(z)[3] - window(z)[2]) for z in INSETS]
    gap_mm = 3.5
    hh = (W_MM - gap_mm * (len(ROWS[0]) - 1)) / sum(asp[i] for i in ROWS[0])     # row 1 fills the width
    top_pad, row_gap, bot = 6.0, 7.5, 5.0
    H = map_h + top_pad + hh + row_gap + hh + bot
    fig = plt.figure(figsize=(W_MM * MM, H * MM))

    # (a) world
    ax = fig.add_axes([0, (H - map_h) / H, 1, map_h / H])
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fc=S["ocean"], ec="none", zorder=0))
    for lo in (range(-150, 181, 30) if S["grat"] else []):
        la = np.linspace(LAT0, LAT1, 60); x, y = TR.transform(np.full_like(la, lo), la)
        ax.plot(x, y, color=S["grat"], lw=0.6, zorder=0.5)
    for la in ((-30, 0, 30, 60) if S["grat"] else []):
        lo = np.linspace(-180, 180, 200); x, y = TR.transform(lo, np.full_like(lo, la))
        ax.plot(x, y, color=S["grat"], lw=0.6, zorder=0.5)
    draw_layers(ax, G, dot=0.8, comp_dot=2.4, outlines=False, cells="world")
    letters = "bcdef"
    for z, s in zip(INSETS, letters):
        x0, x1, y0, y1 = window(z)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=S["box"], lw=0.7, zorder=6))
        # letter just outside the box: top-left, or below the right corner where the top-left is crowded
        if LABEL_CORNER.get(z[0]) == "below_right":
            t = ax.text(x1, y0, " " + s, ha="left", va="top", fontsize=7.5, fontweight="bold", zorder=8,
                        color=S["box"])
        else:
            t = ax.text(x0, y1, s, ha="left", va="bottom", fontsize=7.5, fontweight="bold", zorder=8,
                        color=S["box"])
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fc="none", ec="#3E4744", lw=0.6, zorder=7))
    fig.text(0.004, (H - 4.2) / H, "(a)", fontsize=9, fontweight="bold", va="baseline", color=S["box"])

    # (b-f) insets in two rows of equal height
    row_y = [H - map_h - top_pad - hh, H - map_h - top_pad - hh - row_gap - hh]
    x_end = 0
    for r, idxs in enumerate(ROWS):
        x = 0.0
        for i in idxs:
            z, s, wd = INSETS[i], letters[i], hh * asp[i]
            a2 = fig.add_axes([x / W_MM, row_y[r] / H, wd / W_MM, hh / H])
            x0, x1, y0, y1 = window(z)
            a2.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=S["ocean"], ec="none", zorder=0))
            draw_layers(a2, G, dot=1.4, comp_dot=3.6, outlines=True)
            a2.set_xlim(x0, x1); a2.set_ylim(y0, y1); a2.set_aspect("equal")
            a2.set_xticks([]); a2.set_yticks([])
            for sp in a2.spines.values():
                sp.set_color(INK); sp.set_linewidth(0.6)
            wp = window_pop(pop, z)
            a2.text(0, 1.025, f"({s})", transform=a2.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
            a2.text(5.6 / wd, 1.025, z[0], transform=a2.transAxes, fontsize=6.6, va="bottom", ha="left")
            a2.text(1, 1.025, f"{wp / 1e6:.0f} million ({100 * wp / total:.0f}%)", transform=a2.transAxes,
                    fontsize=6.4, va="bottom", ha="right")
            x += wd + gap_mm
        x_end = x

    # legend in the free space of row 2
    lx = x_end + 1.0
    ly = row_y[1] + hh
    h1 = [
        Line2D([], [], ls="none", marker="o", ms=2.6, color=S["other"],
               label=f"Other facility (n = {int((~G['lower']).sum()):,})"),
        Line2D([], [], ls="none", marker="o", ms=3.4, color=S["comp"], mec="white", mew=0.3,
               label=f"Lower storage + high stress (n = {int(G['comp'].sum()):,})"),
        Line2D([], [], color=S["fp"], lw=0.8, label="25-km compound-exposure footprint"),
    ]
    fig.legend(handles=h1, loc="upper left", bbox_to_anchor=(lx / W_MM, ly / H), ncol=1, fontsize=6.6,
               frameon=False, handletextpad=0.4, labelspacing=0.5, borderaxespad=0, borderpad=0)
    h2 = [Patch(fc=c, ec="#BBBBBB" if S["name"] == "night_lights" else "none", lw=0.3, label=l) for c, l in zip(S["pop"], POP_LABS)]
    fig.legend(handles=h2, loc="upper left", bbox_to_anchor=(lx / W_MM, (ly - 22.5) / H), ncol=1, fontsize=6.6,
               frameon=False, handlelength=1.2, handleheight=0.9, handletextpad=0.4, labelspacing=0.3,
               borderaxespad=0, borderpad=0, title="Nearby population\nper 50-km cell", title_fontsize=6.6,
               alignment="left")
    fig.text((lx + 27.0) / W_MM, (ly - 22.5) / H,
             f"Total\n{total / 1e6:.1f} million\nin {int(summ.compound_area_count):,}\nwater-stress areas",
             fontsize=6.6, va="top", ha="left", linespacing=1.25)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUTD / f"{STEM}.{ext}", dpi=1200, facecolor="white")
    print(f"Saved {STEM} (1200 dpi); {W_MM:.0f} x {H:.0f} mm")


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[1:] if a.isdigit()] or [2]           # style 2 (ember) is the final design
    for k in picks:
        main(k)
    if "--no-show" not in sys.argv:
        plt.show()
