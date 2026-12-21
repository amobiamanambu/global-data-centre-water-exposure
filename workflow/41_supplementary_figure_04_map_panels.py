# Helper module for Supplementary Fig. S4 (a, b maps). Formerly figure_S06_distance_maps.py; panels c-d of the old S6 were dropped (they repeat Fig. 6a and 6d).
#!/usr/bin/env python3
"""Map panels for Supplementary Figure S4: population near compound-exposed facilities at 10 km and 50 km.

Two Miller-projection maps, one above the other. Each shows all 1-km campuses (dark dots, area by facility
count), compound-exposed campuses (rust rings), the analytical footprint (pale green: union of buffers around
qualifying facilities, clipped to the same water-stress area), and the 2025 population inside that footprint summed to 50-km display cells
(filled squares, sequential green ramp, log scale). The 25-km primary footprint is shown in Figure 7.

Reads figure_S04_population_sensitivity_maps.csv (former figure_S06_distance_maps.csv) (campus points, footprint polygons, population bins, summaries) and the
Natural Earth 1:50m countries file used for the main map. CHE house style, mineral palette.

Used by figure_S04_population_sensitivity.py. Run that script to draw Supplementary Figure 4; running this file on its
own draws only the two maps, for checking.
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely import wkt
from shapely.geometry import LineString, MultiPolygon

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S04_population_sensitivity"
MM = 1 / 25.4
W_MM, H_MM = 180.0, 222.0
PROJ = "+proj=mill"
SOURCE_CRS = "ESRI:54009"                       # footprints and population bins are stored in Mollweide metres
WORLD = HERE / "figure_02_country_boundaries.gpkg"
RADII = (10, 50)

# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
INK, MAIN, SECOND, LIGHT = "#1F2423", "#2B2B2B", "#4F8D86", "#A9CCC7"
ACCENT, MUTED, GRID, PALE, OTHER = "#A8321F", "#5E6663", "#E6E4DF", "#EFEDE9", "#E9E7E2"
LAND, COAST = "#F2F2EE", "#C9CBC6"
FOOT, FOOT_EDGE = "#EADCE8", "#B98DB5"          # footprint and population in the plum used for population (Figs 6, 7)
POP_CMAP = LinearSegmentedColormap.from_list("plum_seq", ["#F1E7EF", "#B98DB5", "#8A5A8C", "#552E5C"])


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "font.size": 7.0, "axes.labelsize": 7.2, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
        "axes.linewidth": 0.9, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def clean_projected(gdf):
    """Drop dateline sliver polygons that Miller can produce from the split Natural Earth rings."""
    g = gdf.to_crs(PROJ).copy()
    xmin, _, xmax, _ = g.total_bounds; limit = 0.5 * (xmax - xmin)
    def keep(geom):
        parts = list(geom.geoms) if geom.geom_type in ("MultiPolygon", "GeometryCollection") else [geom]
        ok = [p for p in parts if p.geom_type == "Polygon" and (p.bounds[2] - p.bounds[0]) < limit]
        return MultiPolygon(ok) if ok else None
    g["geometry"] = g.geometry.apply(keep)
    return g[g.geometry.notna()]


def graticule(step=30):
    lines = [LineString([(x, y) for y in np.linspace(-89, 89, 90)]) for x in range(-180, 181, step)]
    lines += [LineString([(x, y) for x in np.linspace(-180, 180, 180)]) for y in range(-60, 91, step)]
    return gpd.GeoSeries(lines, crs=4326).to_crs(PROJ)


def marker_area(n):
    return 0.9 + 0.7 * np.sqrt(np.clip(np.asarray(n, float), 1, 50))


def frame_limits():
    box = gpd.GeoSeries([LineString([(-180, -58), (180, 84)])], crs=4326).to_crs(PROJ).total_bounds
    return (box[0], box[2]), (box[1], box[3])


def draw_map(ax, data, world, radius, campuses, exposed, norm):
    xlim, ylim = frame_limits()
    world.plot(ax=ax, color=LAND, edgecolor=COAST, linewidth=0.25, zorder=1)
    graticule().plot(ax=ax, color=GRID, linewidth=0.3, zorder=2)
    fr = data[data.record_type.eq("exposure_footprint") & data.radius_km.eq(radius)]
    foot = gpd.GeoDataFrame(geometry=fr.geometry_wkt.map(wkt.loads), crs=SOURCE_CRS).to_crs(PROJ)
    foot.plot(ax=ax, color=FOOT, edgecolor=FOOT_EDGE, linewidth=0.2, alpha=0.9, zorder=3)
    pb = data[data.record_type.eq("population_bin") & data.radius_km.eq(radius)]
    pts = gpd.GeoSeries(gpd.points_from_xy(pb.x, pb.y), crs=SOURCE_CRS).to_crs(PROJ)
    other = campuses[campuses.compound_flag.ne(1)]
    ax.scatter(other.px, other.py, s=marker_area(other.entity_count), c="#3A4442", linewidths=0, alpha=0.55, zorder=4,
               rasterized=True)
    size = 6 + 30 * np.sqrt(pb.population_2025 / norm.vmax)
    sc = ax.scatter(pts.x, pts.y, c=pb.population_2025, s=size, marker="s", cmap=POP_CMAP, norm=norm, linewidths=0.2,
                    edgecolors="white", alpha=0.92, zorder=5, rasterized=True)
    ax.scatter(exposed.px, exposed.py, s=marker_area(exposed.entity_count), c=ACCENT, linewidths=0, alpha=0.9,
               zorder=6, rasterized=True)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values(): sp.set_linewidth(0.9)
    return sc


def letter(ax, s, text):
    ax.text(0.0, 1.015, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")
    ax.text(0.045, 1.015, text, transform=ax.transAxes, fontsize=7.4, ha="left", va="bottom")


GROUPS = [("storage_stress_compound", "Lower storage + high stress", ACCENT, "D")]


def group_panels(fig, data):
    """(c) population by distance and (d) top countries for compound exposure."""
    c = fig.add_axes([18 / W_MM, 10.0 / H_MM, 70.0 / W_MM, 38.0 / H_MM])
    dg = data[data.record_type.eq("distance_group")].copy()
    dg["order"] = dg.radius_km.fillna(1e9)
    x = np.arange(4)
    comp = dg[dg.group.eq("storage_stress_compound")].sort_values("order").population_2025.to_numpy() / 1e6
    c.fill_between(x, 0, comp, color=ACCENT, alpha=0.88, zorder=3)
    c.plot(x, comp, color=ACCENT, lw=1.2, marker="D", ms=3.4, mec="white", mew=0.5, zorder=4)
    c.set_xticks(x, ["10 km", "25 km", "50 km", "Whole area"]); c.set_xlim(0, 3)
    c.set_ylabel("Nearby population (millions)"); c.set_ylim(0, 900)
    c.yaxis.set_major_locator(plt.MultipleLocator(200)); c.yaxis.set_minor_locator(plt.MultipleLocator(100))
    c.grid(axis="y", color=GRID, lw=0.6); c.set_axisbelow(True)
    c.set_xlabel("Distance to a compound-exposed facility")
    c.text(0.0, 1.03, "(c)", transform=c.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")
    c.legend(handles=[Patch(facecolor=ACCENT, label="Lower storage + high stress")], loc="upper left", fontsize=6.0, frameon=False, handlelength=1.2, handleheight=0.8,
             borderaxespad=0.5, labelspacing=0.3)
    c.set_axisbelow(False); c.grid(axis="y", color="white", lw=0.5, alpha=0.6)
    d = fig.add_axes([103.0 / W_MM, 10.0 / H_MM, 65.0 / W_MM, 38.0 / H_MM])
    cg = data[data.record_type.eq("country_group")]
    order = cg[cg.group.eq("storage_stress_compound")].sort_values("country_rank").country.tolist()
    y = np.arange(len(order)); h = 0.52
    for k, (g, lab, col, _) in enumerate(GROUPS):
        z = cg[cg.group.eq(g)].set_index("country").reindex(order).population_million.fillna(0)
        d.barh(y, z, height=h, color=col, edgecolor="none", zorder=3)
    d.set_yticks(y, [o.replace("United States", "USA").replace("United Kingdom", "UK") for o in order], fontsize=6.0)
    d.set_ylim(len(order) - 0.5, -0.6); d.tick_params(axis="y", length=0, right=False)
    d.set_xlabel("Nearby population within 25 km (millions)")
    d.grid(axis="x", color=GRID, lw=0.6); d.set_axisbelow(True)
    d.legend(handles=[Patch(facecolor=col, label=lab)
                      for _, lab, col, _ in GROUPS], loc="lower right", fontsize=6.0, frameon=False,
             handlelength=1.2, handleheight=0.8, borderaxespad=0.5, labelspacing=0.3)
    d.text(0.0, 1.03, "(d)", transform=d.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")


def plot(data_path: Path, output: Path) -> plt.Figure:
    set_style()
    data = pd.read_csv(data_path, low_memory=False)
    world = clean_projected(gpd.read_file(WORLD).set_crs(4326, allow_override=True))
    campuses = data[data.record_type.eq("campus")].copy()
    # display only: drop campus points that fall in the sea (outside land buffered by ~2 km)
    land_ll = gpd.read_file(WORLD).set_crs(4326, allow_override=True)
    land_ll = land_ll.geometry.make_valid().buffer(0.02)
    land_ll = land_ll.union_all() if hasattr(land_ll, "union_all") else land_ll.unary_union
    pts_ll = gpd.GeoSeries(gpd.points_from_xy(campuses.longitude, campuses.latitude), crs=4326)
    on_land = pts_ll.within(land_ll).to_numpy()
    print(f"Campuses hidden from the maps (at sea): {int((~on_land).sum())} of {len(campuses)}")
    campuses = campuses[on_land]
    cp = gpd.GeoSeries(gpd.points_from_xy(campuses.longitude, campuses.latitude), crs=4326).to_crs(PROJ)
    campuses["px"], campuses["py"] = cp.x.values, cp.y.values
    exposed = campuses[campuses.compound_flag.eq(1)]
    summ = data[data.record_type.eq("summary")].set_index("radius_km")
    pop_all = data[data.record_type.eq("population_bin")].population_2025
    norm = LogNorm(vmin=1e3, vmax=float(pop_all.max()))

    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    MAP_A = [18 / W_MM, 140.0 / H_MM, 150 / W_MM, 75.13 / H_MM]; MAP_B = [18 / W_MM, 59.0 / H_MM, 150 / W_MM, 75.13 / H_MM]
    axes = [fig.add_axes(MAP_A), fig.add_axes(MAP_B)]
    for ax, r, L in zip(axes, RADII, "ab"):
        sc = draw_map(ax, data, world, r, campuses, exposed, norm)
        letter(ax, L, f"{r} km radius: {summ.loc[r].population_2025 / 1e6:,.0f} million people near compound-exposed facilities")

    # keys inside each map's frame, in the empty South Pacific (lower left of the frame)
    n_all = int(summ.iloc[0].campus_count); n_exp = int(summ.iloc[0].compound_campus_count)
    handles = [
        Line2D([], [], ls="none", marker="o", mfc="#3A4442", mec="white", ms=4.2, label=f"Other campuses (n = {n_all - n_exp:,})"),
        Line2D([], [], ls="none", marker="o", mfc=ACCENT, mec="white", ms=4.2, label=f"Compound-exposed campuses (n = {n_exp:,})"),
        Patch(facecolor=FOOT, edgecolor=FOOT_EDGE, lw=0.5, label="Footprint within the same water-stress area"),
    ]
    for ax in axes:
        leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.02), fontsize=6.4, handlelength=1.4,
                  handletextpad=0.5, labelspacing=0.3, borderaxespad=0, borderpad=0.3, frameon=True, framealpha=1,
                  edgecolor="none", facecolor="white")
        leg.set_zorder(20)
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0 + 0.555 * pos.width, pos.y0 + 0.085 * pos.height, 0.16 * pos.width, 0.028 * pos.height])
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
        cb.set_label("People per 50-km cell", fontsize=6.2, labelpad=1.5); cb.ax.xaxis.set_label_position("top")
        cb.set_ticks([1e3, 1e4, 1e5, 1e6, 1e7]); cb.set_ticklabels(["1,000", r"$10^4$", r"$10^5$", r"$10^6$", r"$10^7$"])
        cb.ax.tick_params(labelsize=5.8, length=2.0, width=0.6); cb.ax.minorticks_off(); cb.outline.set_linewidth(0.6)
    axes[0].set_position(MAP_A); axes[1].set_position(MAP_B)
    group_panels(fig, data)

    output.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(ext), **kw)
    print(f"Saved {output.stem}.pdf, .svg and .png (600 dpi) in {output.parent}")
    return fig


def main():
    ap = argparse.ArgumentParser(description="Map panels of Supplementary Figure 4, drawn on their own for checking.")
    ap.add_argument("--data", type=Path, default=HERE / "figure_S04_population_sensitivity_maps.csv")
    ap.add_argument("--output", type=Path, default=HERE / "figure_S04_maps_standalone.png")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    fig = plot(args.data, args.output)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
