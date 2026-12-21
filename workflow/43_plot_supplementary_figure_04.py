#!/usr/bin/env python3
"""Supplementary Figure S4: sensitivity of the population near compound-exposed facilities
(lower recent storage + high annual water stress).

Merged on 7 November 2026 from the former Supplementary Figs. S6 (distance maps) and S7 (population concentration).
Panels that repeated main Figure 6 were dropped: the population-by-distance curve (Fig. 6a), the leading countries
(Fig. 6d) and the ranked water-stress areas (Fig. 6e).

(a, b) 10-km and 50-km footprints: all 1-km campuses, compound-exposed campuses, the footprint inside the same
       water-stress area and the 2025 population summed to 50-km display cells (log scale).
(c)    Cumulative share of each region's nearby population captured by its highest-population compound-exposed
       campuses (log x); the global curve is marked at 20, 100 and 500 campuses.
(d)    Cumulative share of the 25-km population across ranked water-stress areas under three 1.5-variability
       magnitude tests.
(e)    Regional 25-km population under the same three tests.

Inputs (same folder): figure_S04_population_sensitivity_maps.csv (a, b), figure_S04_population_sensitivity_concentration.csv
(c-e), figure_02_country_boundaries.gpkg, and the helper modules figure_S04_maps.py and
figure_S04_concentration_helpers.py.
Run:  python figure_S04_population_sensitivity.py            saves PDF, SVG and PNG (600 dpi), then shows it
      python figure_S04_population_sensitivity.py --no-show
"""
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
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S04_population_sensitivity"
sys.path.insert(0, str(HERE))
import figure_S04_maps as M  # noqa: E402
import figure_S04_concentration_helpers as F  # noqa: E402

MM = 1 / 25.4
W, H = 180.0, 232.0
MAPS = HERE / "figure_S04_population_sensitivity_maps.csv"
CONC = HERE / "figure_S04_population_sensitivity_concentration.csv"
# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
INK = "#1F2423"
GROUPS = [("compound_magnitude_pooled_sd", "Pooled annual SD ≥1.5", "#6E1D12"),
          ("compound_magnitude_early_sd", "Early-period annual SD ≥1.5", "#A8321F"),
          ("compound_magnitude_robust_mad", "Robust annual MAD ≥1.5", "#D7806B")]
REGIONS = ["Asia", "Europe", "North America", "South America", "Africa", "Oceania"]
SHORT = {"North America": "N. America", "South America": "S. America"}
# regional population curves: plum shades (population) with distinct markers; global in black
RSTYLE = {"Africa": ("#D2A869", "D"), "South America": ("#4F8D86", "v"), "Asia": ("#8A5A8C", "^"),
          "North America": ("#B98DB5", "o"), "Europe": ("#2F6661", "s"), "Global": ("#552E5C", "o")}
LEG = dict(loc="lower left", fontsize=6.2, handlelength=1.5, handleheight=0.8, handletextpad=0.4,
           columnspacing=0.9, labelspacing=0.25, borderaxespad=0, borderpad=0, frameon=False)
box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]


def maps(fig):
    data = pd.read_csv(MAPS, low_memory=False)
    world = M.clean_projected(gpd.read_file(M.WORLD).set_crs(4326, allow_override=True))
    campuses = data[data.record_type.eq("campus")].copy()
    land = gpd.read_file(M.WORLD).set_crs(4326, allow_override=True).geometry.make_valid().buffer(0.02)
    land = land.union_all() if hasattr(land, "union_all") else land.unary_union
    on_land = gpd.GeoSeries(gpd.points_from_xy(campuses.longitude, campuses.latitude), crs=4326).within(land).to_numpy()
    campuses = campuses[on_land]                       # display only: campus points at sea are hidden
    cp = gpd.GeoSeries(gpd.points_from_xy(campuses.longitude, campuses.latitude), crs=4326).to_crs(M.PROJ)
    campuses["px"], campuses["py"] = cp.x.values, cp.y.values
    exposed = campuses[campuses.compound_flag.eq(1)]
    summ = data[data.record_type.eq("summary")].set_index("radius_km")
    norm = LogNorm(vmin=1e3, vmax=float(data[data.record_type.eq("population_bin")].population_2025.max()))
    rects = [box(18, 151.5, 150, 75.13), box(18, 70.0, 150, 75.13)]
    n_all = int(summ.iloc[0].campus_count); n_exp = int(summ.iloc[0].compound_campus_count)
    handles = [Line2D([], [], ls="none", marker="o", mfc="#3A4442", mec="white", ms=4.2, label=f"Other campuses (n = {n_all - n_exp:,})"),
               Line2D([], [], ls="none", marker="o", mfc=M.ACCENT, mec="white", ms=4.2, label=f"Compound-exposed campuses (n = {n_exp:,})"),
               Patch(facecolor=M.FOOT, edgecolor=M.FOOT_EDGE, lw=0.5, label="Footprint within the same water-stress area")]
    for rect, r, L in zip(rects, M.RADII, "ab"):
        ax = fig.add_axes(rect)
        sc = M.draw_map(ax, data, world, r, campuses, exposed, norm)
        M.letter(ax, L, f"{r} km radius: {summ.loc[r].population_2025 / 1e6:,.0f} million people near compound-exposed facilities")
        leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.02), fontsize=6.4, handlelength=1.4,
                        handletextpad=0.5, labelspacing=0.3, borderaxespad=0, borderpad=0.3, frameon=True, framealpha=1,
                        edgecolor="none", facecolor="white")
        leg.set_zorder(20)
        cax = fig.add_axes([rect[0] + 0.555 * rect[2], rect[1] + 0.085 * rect[3], 0.16 * rect[2], 0.028 * rect[3]])
        cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
        cb.set_label("People per 50-km cell", fontsize=6.2, labelpad=1.5); cb.ax.xaxis.set_label_position("top")
        cb.set_ticks([1e3, 1e4, 1e5, 1e6, 1e7]); cb.set_ticklabels(["1,000", r"$10^4$", r"$10^5$", r"$10^6$", r"$10^7$"])
        cb.ax.tick_params(labelsize=5.8, length=2.0, width=0.6); cb.ax.minorticks_off(); cb.outline.set_linewidth(0.6)
        ax.set_position(rect)


def panel_c(ax, conc):
    hh = []
    for g in ["Africa", "South America", "Asia", "North America", "Europe", "Global"]:
        z = conc[conc.geography.eq(g)].sort_values("top_n_campuses")
        if z.empty:
            continue
        col, mk = RSTYLE[g]
        glob = g == "Global"
        ax.plot(z.top_n_campuses, z.cumulative_share_percent, color=col, lw=2.0 if glob else 1.0, marker=mk,
                ms=3.4 if glob else 3.8, mfc=col if glob else "white", mec=col, mew=0.9, zorder=4 if glob else 3)
        tot = z.campus_total.iloc[0]; pop = z.denominator_population_2025.iloc[0] / 1e6
        hh.append(Line2D([], [], color=col, lw=2.0 if glob else 1.0, marker=mk, ms=3.6, mfc=col if glob else "white",
                         mec=col, mew=0.9, label=f"{SHORT.get(g, g)}  {int(tot):,} | {pop:,.1f} m"))
        if glob:
            for n, dx, dy in ((20, -3, 10), (100, 6, -3), (500, 6, -3)):
                v = float(z.loc[z.top_n_campuses.eq(n), "cumulative_share_percent"].iloc[0])
                ax.annotate(f"{v:.0f}%", (n, v), xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left",
                            va="top", fontsize=6.2, fontweight="bold", color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.8, 4500); ax.set_ylim(0, 103)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Highest-population compound-\nexposed campuses")
    ax.set_ylabel("Cumulative share of\nnearby population (%)")
    F.grid(ax, "both")
    return hh


def panel_d(ax, g):
    for key_, lab, col in GROUPS:
        z = g[g.record_type.eq("area_concentration_group") & g.group.eq(key_)].sort_values("rank")
        ax.plot(z["rank"], z.cumulative_population_percent, color=col, lw=1.4, label=f"{lab} ({len(z):,} areas)")
    ax.set_xscale("log"); ax.set_ylim(0, 103); ax.set_xlim(0.9, 1500)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlabel("Water-stress areas ranked\nby nearby population"); ax.set_ylabel("Cumulative share of\npopulation (%)")
    F.grid(ax, "both")
    return ax.get_legend_handles_labels()


def panel_e(ax, g):
    rg = g[g.record_type.eq("region_group")]
    regs = [r for r in REGIONS if rg[rg.region.eq(r)].population_million.sum() >= 0.5]   # Oceania has none
    y = np.arange(len(regs)); h = 0.28
    for k, (key_, lab, col) in enumerate(GROUPS):
        z = rg[rg.group.eq(key_)].set_index("region").reindex(regs).population_million.fillna(0)
        ax.barh(y + (k - 1) * h, z, height=h, color=col, edgecolor="none", zorder=3)
        for yi, v in zip(y + (k - 1) * h, z):
            ax.text(v + 6, yi, f"{v:.0f}", va="center", fontsize=5.4)
    ax.set_yticks(y, [SHORT.get(r, r) for r in regs])
    ax.set_ylim(len(regs) - 0.5, -0.5); ax.tick_params(axis="y", length=0, right=False)
    ax.set_xlim(0, 400); ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.set_xlabel("Population within 25 km\n(millions)")
    F.grid(ax, "x")


def main():
    F.set_style()
    fig = plt.figure(figsize=(W * MM, H * MM))
    maps(fig)
    d = pd.read_csv(CONC, low_memory=False)
    conc = d[d.source_table.eq("regional_concentration")]
    g = d[d.source_table.eq("group_comparison")]
    c = fig.add_axes(box(16, 12, 46, 36))
    dd = fig.add_axes(box(78, 12, 42, 36))
    e = fig.add_axes(box(140, 12, 38, 36))
    hc = panel_c(c, conc); hd = panel_d(dd, g); panel_e(e, g)
    top = 48 / H
    fig.legend(handles=hc, bbox_to_anchor=(c.get_position().x0 - 2 / W, top + 1.5 / H), ncol=2, **{**LEG, "fontsize": 5.8, "columnspacing": 0.6})
    fig.legend(*hd, bbox_to_anchor=(dd.get_position().x0 - 2 / W, top + 1.5 / H), ncol=1, **LEG)
    for ax, s in ((c, "c"), (dd, "d"), (e, "e")):
        fig.text(ax.get_position().x0 - (14 / W if s != "c" else 12 / W), top + 11.5 / H, f"({s})", fontsize=9,
                 fontweight="bold", ha="left", va="bottom")
    fig.text(e.get_position().x0, top + 1.5 / H, "Same three tests as (d)", fontsize=6.2, ha="left", va="bottom")
    stem = HERE / "figure_S04_population_sensitivity"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    print(f"Saved {stem.name}.pdf, .svg and .png (600 dpi); {W:.0f} x {H:.0f} mm")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
