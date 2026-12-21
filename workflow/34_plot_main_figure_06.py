#!/usr/bin/env python3
"""Figure 6: population near facilities with compound water exposure (self-contained, CHE style as Figures 3-5).

  a  population within 10, 25 and 50 km and the whole water-stress area; second line: persistent compound exposure
  b  25-km population under six product-agreement rules for compound exposure (bars, left axis) and the share of
     facilities flagged (line, right axis)
  c  regional shares of compound-exposed campuses and of the nearby (25 km) population
  d  countries with the largest nearby populations (millions)
  e  cumulative share of nearby people and of compound-exposed campuses across water-stress areas ranked by population
  f  nearby people per compound-exposed campus in each water-stress area, by region (median in millions at right)

Every value is read from figure_06_data.csv (same folder).
Run:  python figure_06.py            saves figure_06.pdf, .svg and .png (1200 dpi), then shows the figure
      python figure_06.py --no-show  saves only
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FixedLocator, NullLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_06"
D = pd.read_csv(HERE / "figure_06_data.csv", low_memory=False)
SUM = D[D.source_table.eq("population_summary")]
CAT = D[D.record_type.eq("catchment")].sort_values("population_rank")
CON = D[D.record_type.eq("continent_summary")].set_index("representative_continent")

MM = 1 / 25.4
W, H = 180.0, 150.0

INK, GRID, PALE = "#1F2423", "#E6E4DF", "#E3E7E5"
DARK, TEAL, LTEAL, RUST, GOLD, GREY = "#1E3F3A", "#4E7F76", "#9DBDB3", "#B5603F", "#C9A66B", "#8C9290"
# 24 November 2026: aligned with the paper-wide colours. Lower storage + high stress (facilities, campuses, primary
# definition) = brick red COMP, as in Figures 1-5 and 7; nearby population keeps the deep green of the original design;
# region colours avoid red so that red always means the compound condition.
COMP, SAND = "#A8321F", "#C9A66B"
CONT_COL = {"Asia": DARK, "Europe": TEAL, "North America": SAND, "South America": LTEAL,
            "Africa": SAND, "Oceania": LTEAL}
SHORT = {"North America": "N. America", "South America": "S. America", "United States": "USA"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.6, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
LEG = dict(loc="lower left", fontsize=6.6, handlelength=1.5, handleheight=0.9, handletextpad=0.4,
           columnspacing=1.0, labelspacing=0.3, borderaxespad=0.0, borderpad=0.0, frameon=False)
EDGE = dict(edgecolor=INK, lw=0.45)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def box(x, y, w, h):
    return [x / W, y / H, w / W, h / H]


# ---------------------------------------------------------------- (a)
def panel_a(ax):
    dist = SUM[SUM.record_type.eq("distance")]
    x = np.arange(4)
    ticks = ["10\nkm", "25\nkm", "50\nkm", "Whole\narea"]

    def series(g):
        s = dist[dist.group.eq(g)].copy()
        s["k"] = s.radius_km.fillna(999)
        return s.sort_values("k").population_2025.to_numpy() / 1e6

    ls, comp = series("storage_stress_compound"), series("persistent_compound")
    ax.fill_between(x, 0, ls, step="mid", color=PALE, lw=0, zorder=1)
    ax.step(x, ls, where="mid", color=COMP, lw=1.6, zorder=3)
    ax.step(x, comp, where="mid", color=SAND, lw=1.3, ls=(0, (4, 1.5)), zorder=3)
    ax.plot(x, ls, ls="none", marker="o", ms=5, color=COMP, mec="white", mew=0.6, zorder=4)
    ax.plot(x, comp, ls="none", marker="D", ms=4.2, color=SAND, mec="white", mew=0.6, zorder=4)
    for xi, v, w in zip(x, ls, comp):                     # both values stacked above each step: primary on top
        top = max(v, w)
        ax.text(xi, top + 92, f"{v:,.0f}", ha="center", va="bottom", fontsize=6.6,
                fontweight="bold" if xi == 1 else "normal", zorder=5)
        ax.text(xi, top + 30, f"{w:,.0f}", ha="center", va="bottom", fontsize=6.6, color=INK, zorder=5)
    ax.set_xticks(x, ticks, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 1000)
    ax.yaxis.set_major_locator(MultipleLocator(200)); ax.yaxis.set_minor_locator(MultipleLocator(100))
    ax.set_ylabel("Nearby population, 2025 (millions)")
    ax.set_xlabel("Distance to a compound-exposed facility")
    grid(ax)
    return [Line2D([], [], color=COMP, lw=1.6, marker="o", ms=4.5, mec="white", label="Compound exposure (primary)"),
            Line2D([], [], color=SAND, lw=1.3, ls=(0, (4, 1.5)), marker="D", ms=4, mec="white",
                   label="Persistent compound exposure")]


# ---------------------------------------------------------------- (b)
DEF = [("Any product", "Any"), ("GSFC", "GSFC"), ("JPL", "JPL"), ("At least two of three", "2 of 3"),
       ("CSR", "CSR"), ("All three", "All 3")]


def panel_b(ax):
    p = SUM[SUM.record_type.eq("product")].set_index("definition").loc[[k for k, _ in DEF]]
    x = np.arange(len(p))
    pop = p.population_25km.to_numpy() / 1e6
    cols = [COMP if k == "At least two of three" else LTEAL for k, _ in DEF]
    ax.bar(x, pop, width=0.66, color=cols, zorder=3, **EDGE)
    for xi, v in zip(x, pop):
        ax.text(xi, v + 30, f"{v:,.0f}", ha="center", va="bottom", fontsize=6.6,
                fontweight="bold" if xi == 3 else "normal", zorder=5)
    ax.set_xticks(x, [s for _, s in DEF])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, len(x) - 0.45)
    ax.set_ylim(0, 800)
    ax.yaxis.set_major_locator(MultipleLocator(200)); ax.yaxis.set_minor_locator(MultipleLocator(100))
    ax.tick_params(axis="y", right=False)
    ax.set_ylabel("Population within 25 km (millions)")
    ax.set_xlabel("Storage products used with high water stress")
    grid(ax)
    tw = ax.twinx()
    tw.plot(x, p.compound_percent, color=DARK, lw=1.3, marker="o", ms=4.5, mec="white", mew=0.6, zorder=6)
    tw.set_ylim(0, 100)
    tw.yaxis.set_major_locator(MultipleLocator(25)); tw.yaxis.set_minor_locator(NullLocator())
    tw.set_ylabel("Facilities with compound exposure (%)", color=INK)
    tw.tick_params(axis="y", colors=INK, direction="in")
    return [Patch(facecolor=COMP, **EDGE, label="Primary compound definition (two of three)"),
            Line2D([], [], color=DARK, lw=1.3, marker="o", ms=4.5, mec="white", label="Compound-exposed facilities")]


# ---------------------------------------------------------------- (c)
REGIONS = ["Asia", "Europe", "North America", "South America", "Africa"]


def panel_c(ax):
    r = SUM[SUM.record_type.eq("region")].set_index("representative_continent")
    camp = 100 * r.compound_campuses / r.compound_campuses.sum()
    pop = 100 * r.population_2025 / r.population_2025.sum()
    y = np.arange(len(REGIONS))
    h = 0.36
    for yi, g in zip(y, REGIONS):
        for dy, v, col in ((-h / 2 - 0.02, camp[g], COMP), (h / 2 + 0.02, pop[g], DARK)):
            ax.barh(yi + dy, v, height=h, color=col, zorder=3, **EDGE)
            ax.text(v + 1.2, yi + dy, f"{v:.0f}", va="center", ha="left", fontsize=6.6)
    ax.set_yticks(y, [SHORT.get(g, g) for g in REGIONS])
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 68)
    ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Share of global total (%)")
    grid(ax, "x")
    return [Patch(facecolor=COMP, **EDGE, label="Compound-exposed campuses"),
            Patch(facecolor=DARK, **EDGE, label="Nearby population")]


# ---------------------------------------------------------------- (d)
def panel_d(ax):
    c = SUM[SUM.record_type.eq("country")].sort_values("population_2025", ascending=False)
    v = c.population_2025.to_numpy() / 1e6
    n = len(c)
    theta = np.pi / 2 - 2 * np.pi * np.arange(n) / n               # clockwise from the top
    width = 2 * np.pi / n * 0.82
    inner = 0.42 * v.max()
    ax.set_theta_zero_location("E"); ax.set_theta_direction(1)
    ax.set_rorigin(-inner)
    ax.bar(theta, v, width=width, bottom=0, color=[CONT_COL[k] for k in c.continent], zorder=3, **EDGE)
    for t, r, name in zip(theta, v, c.representative_country):
        deg = np.degrees(t) % 360
        flip = 90 < deg < 270
        if abs(deg - 90) < 1:                                  # top bar: horizontal label just above it
            ax.text(t, r + 0.05 * v.max(), f"{SHORT.get(name, name)} {r:.0f}", rotation=0, ha="center",
                    va="bottom", fontsize=6.6, zorder=5)
            continue
        ax.text(t, r + 0.07 * v.max(), f"{SHORT.get(name, name)} {r:.0f}", rotation=deg + (180 if flip else 0),
                rotation_mode="anchor", ha="right" if flip else "left", va="center", fontsize=6.6, zorder=5)
    for rr in (50, 100, 150):
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, rr), color=GRID, lw=0.5, zorder=0)
    ax.set_ylim(0, 1.30 * v.max())
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)
    ax.text(0, -inner, "people\n(millions)", ha="center", va="center", fontsize=6.2, color="#5E6663",
            linespacing=1.0)
    return []


# ---------------------------------------------------------------- (e)
def panel_e(ax):
    r = CAT.population_rank.to_numpy()
    pp = CAT.cumulative_population_percent.to_numpy()
    cp = CAT.cumulative_unique_campuses_percent.to_numpy()
    r0, pp0, cp0 = np.r_[0, r], np.r_[0, pp], np.r_[0, cp]
    ax.fill_between(r0, cp0, pp0, color=PALE, lw=0, zorder=1)
    ax.plot([0, r.max()], [0, 100], color="#7A807E", lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.plot(r0, pp0, color=DARK, lw=1.6, zorder=3)
    ax.plot(r0, cp0, color=COMP, lw=1.3, zorder=3)
    lines = []
    for k in (20, 100, 250):
        i = int(np.where(r == k)[0][0])
        ax.plot([k, k], [cp[i], pp[i]], color=SAND, lw=0.9, zorder=4)
        ax.plot(k, pp[i], ls="none", marker="o", ms=4.2, color=DARK, mec="white", mew=0.6, zorder=5)
        ax.plot(k, cp[i], ls="none", marker="o", ms=3.6, color=COMP, mec="white", mew=0.6, zorder=5)
        lines.append((k, pp[i], cp[i]))
    # small table in the empty corner below the diagonal (columns right-aligned)
    cols = (0.51, 0.70, 0.97)
    y0 = 0.245
    for xc, t in zip(cols, ("Top units", "People", "Campuses")):  # columns right-aligned
        ax.text(xc, y0, t, transform=ax.transAxes, fontsize=6.4, ha="right", va="bottom", color=INK,
                fontstyle="italic")
    for j, (k, a, b) in enumerate(lines):
        yy = y0 - 0.07 * (j + 1)
        for xc, t in zip(cols, (f"{k}", f"{a:.0f}%", f"{b:.0f}%")):
            ax.text(xc, yy, t, transform=ax.transAxes, fontsize=6.4, ha="right", va="bottom", color=INK)
    ax.set_xlim(0, r.max()); ax.set_ylim(0, 102)
    ax.xaxis.set_major_locator(MultipleLocator(250)); ax.xaxis.set_minor_locator(MultipleLocator(125))
    ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Water-stress area rank")
    ax.set_ylabel("Cumulative share (%)")
    grid(ax, "both")
    return [Line2D([], [], color=DARK, lw=1.6, label="Nearby population"),
            Line2D([], [], color=COMP, lw=1.3, label="Compound-exposed campuses")]


# ---------------------------------------------------------------- (f)
FCOL = {"Africa": SAND, "Asia": DARK, "South America": "#B8893D", "Europe": TEAL, "North America": LTEAL,
        "Oceania": GOLD}


def kde(v, g):
    """Gaussian kernel density of log10 values; Silverman bandwidth, at least 0.18 log10 units (as pop_panels_06)."""
    bw = max(0.18, 1.06 * np.std(v) * len(v) ** -0.2)
    z = (g[:, None] - v[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(v) * bw * np.sqrt(2 * np.pi))


def panel_f(ax):
    order = CON.sort_values("median_population_per_campus", ascending=False).index.tolist()
    rng = np.random.default_rng(20261024)
    g = np.linspace(-4.0, 1.4, 400)
    half = 0.36
    for i, cont in enumerate(order):
        v = CAT.loc[CAT.representative_continent.eq(cont), "population_per_campus"].dropna()
        v = np.log10(v[v > 0].to_numpy() / 1e6)                 # units with no nearby people cannot go on a log axis
        f = kde(v, g)
        f[(g < v.min() - 0.2) | (g > v.max() + 0.2)] = 0
        w = f / f.max() * half
        col = FCOL[cont]
        ax.fill_between(g, i - w, i + w, where=w > 0, color=col, alpha=0.30, lw=0, zorder=2)
        ax.plot(g[w > 0], i + w[w > 0], color=col, lw=0.8, zorder=3)
        ax.plot(g[w > 0], i - w[w > 0], color=col, lw=0.8, zorder=3)
        ax.scatter(v, i + rng.uniform(-0.09, 0.09, len(v)), s=3.0, color=col, lw=0, alpha=0.9, zorder=4,
                   rasterized=True)
        s_ = CON.loc[cont]
        ax.plot(np.log10([s_.q25_population_per_campus / 1e6, s_.q75_population_per_campus / 1e6]), [i, i],
                color=INK, lw=2.4, solid_capstyle="butt", zorder=5)
        ax.plot(np.log10(s_.median_population_per_campus / 1e6), i, ls="none", marker="o", ms=5, mfc="white",
                mec=COMP, mew=1.3, zorder=6)
        ax.text(1.03, i, f"{s_.median_population_per_campus / 1e6:.2f}m", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.6, color=INK, fontweight="bold")
    ax.set_yticks(range(len(order)), [f"{SHORT.get(o, o)}\nn = {int(CON.loc[o, 'catchments']):,}" for o in order],
                  linespacing=1.0)
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(np.log10(8e-5), np.log10(20))
    ax.xaxis.set_major_locator(FixedLocator([-3, -2, -1, 0, 1]))
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("People per compound campus (millions)")
    grid(ax, "x")
    return [Line2D([], [], color=INK, lw=2.4, label="Middle half"),
            Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=COMP, mew=1.3, label="Median")]


# ---------------------------------------------------------------- assemble
def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    a = fig.add_axes(box(15, 88, 37, 46))
    b = fig.add_axes(box(66, 88, 40, 46))
    c = fig.add_axes(box(134, 88, 40, 46))
    d = fig.add_axes(box(0, 0, 66, 66), projection="polar")
    e = fig.add_axes(box(74, 14, 42, 46))
    f = fig.add_axes(box(134, 14, 34, 46))
    ha, hb, hc = panel_a(a), panel_b(b), panel_c(c)
    hd, he, hf = panel_d(d), panel_e(e), panel_f(f)

    row1 = (88 + 46) / H
    row2 = (14 + 46) / H
    for ax, hh, top, nc, x0 in ((a, ha, row1, 1, None), (b, hb, row1, 1, None), (c, hc, row1, 1, None),
                                (e, he, row2, 1, None), (f, hf, row2, 1, None)):
        p = ax.get_position()
        fig.legend(handles=hh, bbox_to_anchor=(x0 if x0 is not None else p.x0, top + 1.4 / H), ncol=nc, **LEG)
    for ax, s, top, x0 in ((a, "a", row1, None), (b, "b", row1, None), (c, "c", row1, None),
                           (d, "d", row2, 8 / W), (e, "e", row2, None), (f, "f", row2, None)):
        p = ax.get_position()
        fig.text(x0 if x0 is not None else p.x0, top + 9.0 / H, f"({s})", fontsize=9, fontweight="bold",
                 ha="left", va="bottom")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"figure_06.{ext}", dpi=1200, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved figure_06.pdf, .svg and .png (1200 dpi), {W:.0f} mm wide")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
