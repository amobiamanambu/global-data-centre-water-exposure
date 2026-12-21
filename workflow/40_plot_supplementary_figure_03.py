#!/usr/bin/env python3
"""Supplementary Figure 3 (formerly Supplementary Figure 5) (Nature Water, 180 mm): sensitivity of exposure estimates to the water model.
Compact supplementary style: serif type, thin boxed axes with inward ticks, values printed on the bars,
dashed line for the baseline global estimate; dark green, mid green and rust.

  a  global share of assessed facilities with high water stress and with high stress plus lower recent storage,
     for Aqueduct 4.0, WaterGAP 2.2e basin and WaterGAP 2.2e routed cell; whiskers are the spatial-block
     intervals of the storage–stress compound share
  b  share with high stress and lower recent storage by continent for the same three estimates

The dashed line in both panels is the Aqueduct 4.0 global compound share, read from the CSV.
Every value is read from figure_S03_watergap_sensitivity.csv (same folder).
Run:   python figure_S03_watergap_sensitivity.py            saves PDF, SVG, PNG (1200 dpi) and shows the figure
       python figure_S03_watergap_sensitivity.py --no-show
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
from matplotlib.ticker import AutoMinorLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S03_watergap_sensitivity"
DATA = HERE / "figure_S03_watergap_sensitivity.csv"
STEM = "figure_S03_watergap_sensitivity"
MM = 1 / 25.4
W, H = 180.0, 59.0
INK = "#1F2423"
REF = "#5E6663"          # baseline reference line (muted grey, distinct from the rust bars)
# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
# the three water-stress models in the sand (water-stress) family, darkest = Aqueduct (primary)
METHOD_COL = {"Aqueduct 4.0": "#7A5420", "WaterGAP 2.2e basin": "#B8893D", "WaterGAP 2.2e routed cell": "#E2BD82"}
METHODS = list(METHOD_COL)
REGIONS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
FS = 6.6


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": FS, "text.color": INK, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.minor.size": 1.3, "ytick.minor.size": 1.3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.labelsize": FS + 0.2, "legend.fontsize": FS - 0.4,
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def bar_kw(m):
    return dict(color=METHOD_COL[m], edgecolor=INK, lw=0.4, zorder=2)


def load():
    d = pd.read_csv(DATA)
    g = d[d.panel == "a"]
    ref = float(g[(g.method == "Aqueduct 4.0") & (g.outcome == "High stress and lower recent storage")].percent.iloc[0])
    return d, g, ref


def panel_a(ax, g, ref):
    outcomes = ["High stress", "High stress and lower recent storage"]
    x = np.arange(len(outcomes))
    bw = 0.24
    for k, m in enumerate(METHODS):
        rows = g[g.method == m].set_index("outcome").loc[outcomes]
        xx = x + (k - 1) * (bw + 0.02)
        ax.bar(xx, rows.percent, bw, **bar_kw(m))
        c = rows.loc["High stress and lower recent storage"]
        ax.errorbar(xx[1], c.percent, yerr=[[c.percent - c.block_ci_low], [c.block_ci_high - c.percent]],
                    fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
        tops = [rows.percent.iloc[0], c.block_ci_high]
        for xi, top, v in zip(xx, tops, rows.percent):
            ax.text(xi, top + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=FS - 1.0, rotation=90)
    ax.axhline(ref, color=REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(["High stress", "High stress +\nlower storage"])
    ax.tick_params(axis="x", which="both", top=False, bottom=False, pad=3)
    ax.set_xlim(-0.5, len(outcomes) - 0.5)
    ax.set_ylim(0, 60); ax.set_yticks(range(0, 61, 10)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylabel("Share of assessed facilities (%)", labelpad=2)
    h = [Patch(fc=METHOD_COL[m], ec=INK, lw=0.4, label=m) for m in METHODS]
    h += [Line2D([], [], color=INK, lw=0.6, label="Spatial-block interval"),
          Line2D([], [], color=REF, lw=0.7, ls=(0, (3, 2)), label=f"Aqueduct 4.0 global ({ref:.1f}%)")]
    ax.legend(handles=h, loc="upper right", frameon=False, handlelength=1.3, handleheight=0.8,
              handletextpad=0.4, labelspacing=0.22, borderaxespad=0.4, borderpad=0)


def panel_b(ax, d, ref):
    b = d[d.panel == "b"].pivot(index="geography", columns="method", values="percent").loc[REGIONS, METHODS]
    y = np.arange(len(REGIONS))
    bh = 0.25
    for k, m in enumerate(METHODS):
        yy = y + (k - 1) * (bh + 0.02)
        ax.barh(yy, b[m], bh, **bar_kw(m))
    for i, r in enumerate(REGIONS):
        if (b.loc[r] == 0).all():
            ax.text(0.4, i, "0 in all three estimates", ha="left", va="center", fontsize=FS - 0.6)
    ax.axvline(ref, color=REF, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(REGIONS)
    ax.tick_params(axis="y", which="both", left=False, right=False, pad=3)
    ax.set_ylim(len(REGIONS) - 0.45, -0.55)
    ax.set_xlim(0, 30); ax.set_xticks(range(0, 31, 5)); ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.set_xlabel("Facilities with high stress and lower storage (%)", labelpad=2)


def main():
    set_style()
    d, g, ref = load()
    fig = plt.figure(figsize=(W * MM, H * MM))
    a = fig.add_axes([12 / W, 9 / H, 62 / W, 46.5 / H])
    b = fig.add_axes([97 / W, 9 / H, 80 / W, 46.5 / H])
    panel_a(a, g, ref)
    panel_b(b, d, ref)
    fig.text(1.5 / W, 1 - 0.8 / H, "(a)", fontsize=8.5, fontweight="bold", ha="left", va="top")
    fig.text(79.0 / W, 1 - 0.8 / H, "(b)", fontsize=8.5, fontweight="bold", ha="left", va="top")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=1200)
    print(f"Saved {STEM}.pdf, .svg and .png (1200 dpi); {W:.0f} x {H:.0f} mm")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
