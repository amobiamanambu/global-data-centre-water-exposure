# Helper module for Supplementary Fig. S4 (style, load, grid). Formerly figure_S07_catchment_panel.py.
#!/usr/bin/env python3
"""Water-stress-area panel functions used by Supplementary Figure S4 (compound exposure).

(a) Barcode of all water-stress areas with compound-exposed facilities, ranked by the population within 25 km in the
    same area: people above the line, compound-exposed campuses below it. The 20 most-populated areas are in rust.
(b) Cumulative share of people and of lower-storage campuses across the ranked units; the shaded gap
    shows how much faster people concentrate. Top 20, 50 and 100 units are marked.
(c) Nearby population per lower-storage campus, by continent: violins show the density of units
    (log scale), dots are catchments, the dark bar is the middle half (25th to 75th percentile) and the
    open rust circle is the median.

Every value comes from figure_S04_population_sensitivity_concentration.csv (former figure_S07_population_concentration.csv).
CHE house style and "mineral" palette, as in Figures 2-4.

Supplementary Figure 4 is drawn by figure_S04_population_sensitivity.py, which uses only set_style() and grid() from
this file; panels a-c above are older panel functions kept for reference.
"""
from __future__ import annotations

import argparse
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
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S04_population_sensitivity"
MM = 1 / 25.4
W_MM, H_MM = 189.0, 74.0                     # 180 mm + 0.3 cm per panel

# CHE "mineral" palette
# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
INK, MAIN, SECOND, LIGHT = "#1F2423", "#2B2B2B", "#4F8D86", "#A9CCC7"
ACCENT, MUTED, GRID, PALE, OTHER = "#A8321F", "#5E6663", "#E6E4DF", "#EFEDE9", "#E9E7E2"
ACCENT_PALE = "#D9A792"                      # rust, lightened, for the top-20 campus bars
CONT_COL = {"Asia": MAIN, "Europe": SECOND, "North America": LIGHT, "South America": MUTED, "Africa": ACCENT,
            "Oceania": "#C9A86A"}
SHORT = {"North America": "N. America", "South America": "S. America"}
TOP = 20                                     # highlighted catchments in (a)
MARKS = (20, 100, 250)                       # ranks marked in (b)


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "font.size": 7.0, "axes.labelsize": 7.2, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
        "axes.linewidth": 0.9, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "axes.spines.top": True, "axes.spines.right": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def load(path: Path):
    d = pd.read_csv(path, low_memory=False)
    if "source_table" in d.columns:
        d = d[d.source_table.eq("catchment_distribution")].drop(columns="source_table")
    c = d[d.record_type == "catchment"].copy()
    c = c.sort_values(["population_2025", "unique_exposed_campuses"], ascending=False).reset_index(drop=True)
    c["catchment_label"] = c["catchment_label"].replace({"宝坻区": "Baodi", "市中区": "Shizhong"})
    s = d[d.record_type == "continent_summary"].set_index("representative_continent")
    return c, s


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def letter(ax, s):
    ax.text(0.0, 1.03, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")


def key(fig, ax, handles, ncol=1, drop=0.165):
    """Key hanging from one baseline under its panel (same helper as Figures 2-4)."""
    box = ax.get_position()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(box.x0 - 0.004, box.y0 - drop), ncol=ncol,
               fontsize=6.6, handlelength=1.5, handleheight=0.9, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.32, borderaxespad=0.0, borderpad=0.0)


# ------------------------------------------------------------------ (a) barcode
def panel_a(ax, c):
    n = len(c)
    x = np.arange(1, n + 1)
    pop = c.population_2025.to_numpy() / 1e6
    cam = c.unique_exposed_campuses.to_numpy()
    k = 30.0 / cam.max()                                  # campuses share the visual height of people
    top = x <= TOP
    # bars drawn slightly wider than one rank so the barcode reads as solid bars, not hairlines
    ax.bar(x, pop, width=1.25, color=np.where(top, ACCENT, MAIN), lw=0, zorder=3)
    ax.bar(x, -cam * k, width=1.25, color=np.where(top, ACCENT_PALE, SECOND), lw=0, zorder=3)
    ax.axhline(0, color=INK, lw=0.7, zorder=4)
    ax.set_xlim(0, n + 1); ax.set_ylim(-33, 33)
    top_c = cam.max()
    step = next(s_ for s_ in (100, 50, 25, 10, 5, 2, 1) if 2 * s_ <= top_c)
    camt = [2 * step, step]
    ax.set_yticks([-v * k for v in camt] + [0, 10, 20, 30], [str(v) for v in camt] + ["0", "10", "20", "30"])
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    major = 200 if n > 600 else 50
    ax.set_xticks([1] + list(range(major, n, major))); ax.xaxis.set_minor_locator(MultipleLocator(major / 2))
    ax.set_xlabel(f"{n} water-stress areas with compound exposure, ranked by nearby population")
    ax.text(-0.075, 0.75, "Population (millions)", transform=ax.transAxes, rotation=90, ha="center", va="center")
    ax.text(-0.075, 0.25, "Compound-exposed campuses", transform=ax.transAxes, rotation=90, ha="center", va="center")
    grid(ax, "y")
    # the five most-populated catchments, labelled on a column of evenly spaced rows
    ty = [29.5, 25.5, 21.5, 17.5, 13.5]
    for i in range(5):
        ax.annotate(c.catchment_label[i], (x[i] + 0.6, pop[i]), xytext=(0.035 * n, ty[i]), textcoords="data",
                    fontsize=6.0, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkA=1, shrinkB=0))
    # the three catchments with the most campuses in compound areas
    for i in c.unique_exposed_campuses.nlargest(3).index:
        ax.annotate(c.catchment_label[i], (x[i], -cam[i] * k), xytext=(8, -2), textcoords="offset points",
                    fontsize=6.0, va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED))
    p = 100 * c.population_2025.iloc[:TOP].sum() / c.population_2025.sum()
    q = 100 * c.unique_exposed_campuses.iloc[:TOP].sum() / c.unique_exposed_campuses.sum()
    ax.text(0.33, 0.85, f"Top {TOP} areas (rust):\n{p:.1f}% of nearby population\n{q:.1f}% of compound campuses",
            transform=ax.transAxes, fontsize=6.6, color=ACCENT, va="center", linespacing=1.15)
    return [Patch(facecolor=MAIN, label="Population"), Patch(facecolor=SECOND, label="Compound-exposed campuses"),
            Patch(facecolor=ACCENT, label=f"Top {TOP} areas")]


# ------------------------------------------------------------------ (b) concentration curves
def panel_b(ax, c):
    n = len(c)
    x = np.r_[0, np.arange(1, n + 1)]
    p = np.r_[0, 100 * c.population_2025.cumsum() / c.population_2025.sum()]
    k = np.r_[0, 100 * c.unique_exposed_campuses.cumsum() / c.unique_exposed_campuses.sum()]
    ax.fill_between(x, k, p, color=PALE, lw=0, zorder=1)
    ax.plot([0, n], [0, 100], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, p, color=MAIN, lw=1.6, zorder=3)
    ax.plot(x, k, color=SECOND, lw=1.2, zorder=3)
    for r in MARKS:
        ax.plot([r, r], [k[r], p[r]], color=ACCENT, lw=0.9, zorder=4)
        ax.scatter([r, r], [p[r], k[r]], s=[16, 12], color=[MAIN, SECOND], zorder=5, lw=0.6, edgecolor="white")
        ax.text(r + 0.012 * n, max(k[r] - 3, 17), f"top {r}\n{p[r]:.0f}% vs {k[r]:.0f}%", fontsize=6.0,
                va="top", ha="left", color=ACCENT, linespacing=1.05, zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.set_xlim(0, n); ax.set_ylim(0, 102)
    major = 200 if n > 600 else 100
    ax.set_xticks(list(range(0, n, major))); ax.xaxis.set_minor_locator(MultipleLocator(major / 2))
    ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Unit rank by nearby population")
    ax.set_ylabel("Cumulative share (%)", labelpad=1.5)
    grid(ax, "both")
    return [Line2D([], [], color=MAIN, lw=1.6, label="Population"), Line2D([], [], color=SECOND, lw=1.2, label="Campuses")]


# ------------------------------------------------------------------ (c) people per campus by continent
def kde(v, grid):
    """Gaussian kernel density of log10 values; Silverman bandwidth, at least 0.18 log10 units."""
    bw = max(0.18, 1.06 * np.std(v) * len(v) ** -0.2)
    z = (grid[:, None] - v[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(v) * bw * np.sqrt(2 * np.pi))


def panel_c(ax, c, s):
    rng = np.random.default_rng(20261024)
    order = s.sort_values("median_population_per_campus").index.tolist()
    g = np.linspace(-4.0, 1.4, 400)                       # log10(millions)
    half = 0.36                                           # half-height of each violin at its widest
    dens = {}
    for cont in order:
        v = c.loc[c.representative_continent == cont, "population_per_campus"].dropna()
        v = np.log10(v[v > 0].to_numpy() / 1e6)
        f = kde(v, g)
        f[(g < v.min() - 0.2) | (g > v.max() + 0.2)] = 0     # stop the shape just past the data
        dens[cont] = (v, f)
    for i, cont in enumerate(order):
        v, f = dens[cont]
        w = f / f.max() * half                            # each violin scaled to its own peak
        x = 10 ** g
        col = CONT_COL[cont]
        ax.fill_between(x, i - w, i + w, where=w > 0, color=col, alpha=0.30, lw=0, zorder=2)
        ax.plot(x[w > 0], i + w[w > 0], color=col, lw=0.8, zorder=3)
        ax.plot(x[w > 0], i - w[w > 0], color=col, lw=0.8, zorder=3)
        ax.scatter(10 ** v, i + rng.uniform(-0.09, 0.09, len(v)), s=3.0, color=col, lw=0, alpha=0.9, zorder=4)
        lo = s.loc[cont, "q25_population_per_campus"] / 1e6
        hi = s.loc[cont, "q75_population_per_campus"] / 1e6
        med = s.loc[cont, "median_population_per_campus"] / 1e6
        ax.plot([lo, hi], [i, i], color=INK, lw=2.2, solid_capstyle="butt", zorder=5)
        ax.scatter([med], [i], s=20, color="white", edgecolor=ACCENT, lw=1.2, zorder=6)
        ax.text(1.02, i, f"{med:.2f}m", transform=ax.get_yaxis_transform(), fontsize=6.4, color=ACCENT,
                ha="left", va="center", fontweight="bold")
    ax.set_yticks(range(len(order)), [f"{SHORT.get(o, o)}\nn = {int(s.loc[o, 'catchments'])}" for o in order],
                  linespacing=1.1)
    ax.set_xscale("log"); ax.set_xlim(1.2e-4, 20); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"]); ax.minorticks_off()
    ax.set_xlabel("Nearby population per lower-storage campus (millions)")
    ax.tick_params(axis="y", length=0, right=False)
    grid(ax, "x")
    af = s.loc["Africa", "median_population_per_campus"]
    na = s.loc["North America", "median_population_per_campus"]
    return [Line2D([], [], color=INK, lw=2.2, label="Middle half"),
            Line2D([], [], marker="o", color="none", mfc="white", mec=ACCENT, mew=1.2, ms=5, label="Median")], af / na


def plot(data: Path, output: Path) -> plt.Figure:
    set_style()
    c, s = load(data)
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    # positions in figure fraction; widths = original panel + 3 mm each, gaps kept close
    a = fig.add_axes([0.055, 0.225, 0.385, 0.70])
    b = fig.add_axes([0.505, 0.225, 0.205, 0.70])
    cc = fig.add_axes([0.788, 0.225, 0.182, 0.70])
    ha = panel_a(a, c)
    hb = panel_b(b, c)
    hc, ratio = panel_c(cc, c, s)
    for ax, L in ((a, "a"), (b, "b"), (cc, "c")): letter(ax, L)
    key(fig, b, hb, ncol=2, drop=0.14); key(fig, cc, hc, ncol=2, drop=0.14)
    print(f"Africa / North America median people per campus: {ratio:.1f}x")

    output.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(ext), **kw)
    print(f"Saved {output.stem}.pdf, .svg and .png (600 dpi) in {output.parent}")
    return fig


def main():
    ap = argparse.ArgumentParser(description="Older water-stress-area panels, drawn on their own for checking (not part of Supplementary Figure 4).")
    ap.add_argument("--data", type=Path, default=HERE / "figure_S04_population_sensitivity_concentration.csv")
    ap.add_argument("--output", type=Path, default=HERE / "figure_S04_concentration_standalone.png")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    fig = plot(a.data, a.output)
    if not a.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
