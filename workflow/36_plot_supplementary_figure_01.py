#!/usr/bin/env python3
"""Supplementary Figure S1. Projected water-stress exposure (CHE house style, mineral palette).

(a) Share of assessed facilities in high or extremely high stress, current and under three Aqueduct CMIP6
    pathways (2030, 2050, 2080 are 30-year means centred on those years).
(b) 2050 transitions into and out of high stress by pathway (100 % stacked bars).
(c) Regional high-stress share, current and in 2050 under SSP3-7.0 (paired bars).

Reads figure_S01_future_stress.csv. Exports PDF, SVG and 600 dpi PNG
and pops the figure up (--no-show saves only).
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

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S01_future_stress"
MM = 1 / 25.4
W_MM, H_MM = 180.0, 58.0

# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
INK, MAIN, SECOND, LIGHT = "#1F2423", "#5E3D14", "#D2A869", "#F0DAB2"
ACCENT, MUTED, GRID, PALE, OTHER = "#A27024", "#5E6663", "#E6E4DF", "#EFEDE9", "#E9E7E2"
SSP = [("opt", "SSP1-2.6", SECOND, "o"), ("bau", "SSP3-7.0", ACCENT, "s"), ("pes", "SSP5-8.5", MAIN, "^")]
REGIONS = ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"]
REGION_LAB = ["Africa", "Asia", "Europe", "N. America", "Oceania", "S. America"]


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "font.size": 7.0, "axes.labelsize": 7.2, "xtick.labelsize": 6.6, "ytick.labelsize": 6.6,
        "axes.linewidth": 0.9, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def grid(ax, axis):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def letter(ax, s):
    ax.text(0.0, 1.03, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")


def key(fig, ax, handles, ncol=1, drop=0.17):
    box = ax.get_position()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(box.x0 - 0.004, box.y0 - drop), ncol=ncol,
               fontsize=6.4, handlelength=1.5, handleheight=0.9, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.3, borderaxespad=0.0, borderpad=0.0)


# ------------------------------------------------------------------ (a) trajectories on a real time axis
def panel_a(ax, d):
    t = d[d.panel.eq("a_trajectory")]
    base = t[t.year.eq(2019)].iloc[0]
    ax.axhline(base.high_stress_percent, color=MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.text(2089, base.high_stress_percent - 0.35, f"current {base.high_stress_percent:.1f}", color=MUTED, fontsize=5.9, va="top", ha="right")
    handles = []
    ends = {}
    for code, lab, col, mk in SSP:
        s = t[t.scenario_code.eq(code)].sort_values("year")
        ax.plot(s.year, s.high_stress_percent, color=col, lw=1.4, zorder=3, solid_capstyle="round")
        ax.plot(s.year, s.high_stress_percent, ls="none", marker=mk, ms=4.4, color=col, mec="white", mew=0.7, zorder=4)
        ends[code] = (float(s.iloc[-1].high_stress_percent), col)
        handles.append(Line2D([], [], color=col, marker=mk, mec="white", mew=0.7, ms=4.4, lw=1.4, label=lab))
    for code, (v, col) in ends.items():
        ax.text(2083.5, v, f"{v:.1f}", color=col, fontsize=6.2, va="center", ha="left", fontweight="bold")
    ax.scatter([2019], [base.high_stress_percent], s=22, color=INK, edgecolor="white", lw=0.7, zorder=5)
    ax.set_xlim(2014, 2092); ax.set_xticks([2019, 2030, 2050, 2080], ["2019", "2030", "2050", "2080"]); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_ylim(35, 51); ax.yaxis.set_major_locator(MultipleLocator(4)); ax.yaxis.set_minor_locator(MultipleLocator(2))
    ax.set_ylabel("Facilities in high stress (%)"); ax.set_xlabel("Centre of 30-year period")
    grid(ax, "both")
    return handles


# ------------------------------------------------------------------ (b) 2050 transitions
def panel_b(ax, d):
    t = d[d.panel.eq("b_transition_2050")]
    cats = [("remain_below", "Below high now and in 2050", OTHER), ("leave_high", "Leaves high by 2050", LIGHT),
            ("remain_high", "High now and in 2050", SECOND), ("new_high", "Newly high by 2050", ACCENT)]
    y = np.arange(3); left = np.zeros(3)
    for cat, lab, col in cats:
        v = np.array([float(t[t.scenario_code.eq(c) & t.transition_category.eq(cat)].transition_percent.iloc[0]) for c, *_ in SSP])
        ax.barh(y, v, left=left, height=0.70, color=col, edgecolor="black", lw=0.4, zorder=3)
        for yi, (st, vi) in enumerate(zip(left, v)):
            if vi >= 5: ax.text(st + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=6.0, color="white" if col in (ACCENT, MAIN) else INK, zorder=5)
        left += v
    ax.set_yticks(y, [lab for _, lab, *_ in SSP]); ax.set_ylim(2.5, -0.5); ax.tick_params(axis="y", length=0, right=False, pad=3)
    ax.set_xlim(0, 100); ax.xaxis.set_major_locator(MultipleLocator(25)); ax.xaxis.set_minor_locator(MultipleLocator(12.5))
    ax.set_xlabel("Share of assessed facilities (%)")
    grid(ax, "x")
    return [Patch(facecolor=col, edgecolor="black", lw=0.4, label=lab) for _, lab, col in cats]


# ------------------------------------------------------------------ (c) regional change, SSP3-7.0
def panel_c(ax, d):
    r = d[d.panel.eq("c_region_ssp3_2050")].set_index("region").loc[REGIONS]
    y = np.arange(len(r)); h = 0.38
    ax.barh(y - h / 2 - 0.02, r.baseline_high_percent, height=h, color=LIGHT, edgecolor="black", lw=0.4, zorder=3)
    ax.barh(y + h / 2 + 0.02, r.high_stress_percent, height=h, color=ACCENT, edgecolor="black", lw=0.4, zorder=3)
    for yi, (_, q) in zip(y, r.iterrows()):
        ax.text(q.baseline_high_percent + 1.2, yi - h / 2 - 0.02, f"{q.baseline_high_percent:.0f}", va="center", ha="left", fontsize=6.0)
        ax.text(q.high_stress_percent + 1.2, yi + h / 2 + 0.02, f"{q.high_stress_percent:.0f}", va="center", ha="left", fontsize=6.0)
    ax.set_yticks(y, REGION_LAB); ax.set_ylim(len(r) - 0.5, -0.5); ax.tick_params(axis="y", length=0, right=False, pad=3)
    ax.set_xlim(0, 75); ax.xaxis.set_major_locator(MultipleLocator(25)); ax.xaxis.set_minor_locator(MultipleLocator(12.5))
    ax.set_xlabel("Facilities in high stress (%)")
    grid(ax, "x")
    return [Patch(facecolor=LIGHT, edgecolor="black", lw=0.4, label="Current"),
            Patch(facecolor=ACCENT, edgecolor="black", lw=0.4, label="2050, SSP3-7.0")]


def plot(data: Path, output: Path) -> plt.Figure:
    set_style()
    d = pd.read_csv(data)
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    # mm layout: frames share one baseline and height; legends and letters sit just above each frame
    y0, hh = 10.0, 36.0
    box = lambda x, w: [x / W_MM, y0 / H_MM, w / W_MM, hh / H_MM]
    a = fig.add_axes(box(11, 48)); b = fig.add_axes(box(78, 49)); c = fig.add_axes(box(146, 32))
    ha, hb, hc = panel_a(a, d), panel_b(b, d), panel_c(c, d)
    top = (y0 + hh) / H_MM
    kw = dict(loc="lower left", fontsize=6.4, handlelength=1.4, handleheight=0.8, handletextpad=0.4,
              columnspacing=0.9, labelspacing=0.25, borderaxespad=0.0, borderpad=0.0, frameon=False)
    for ax, hh_, nc in ((a, ha, 3), (b, hb, 2), (c, hc, 2)):
        p = ax.get_position()
        fig.legend(handles=hh_, bbox_to_anchor=(p.x0, top + 1.2 / H_MM), ncol=nc, **kw)
    for ax, L in ((a, "a"), (b, "b"), (c, "c")):
        fig.text(ax.get_position().x0, top + 8.2 / H_MM, f"({L})", fontsize=9, fontweight="bold", ha="left", va="bottom")

    output.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(ext), **kw)
    print(f"Saved {output.stem}.pdf, .svg and .png (600 dpi) in {output.parent}")
    return fig


def main():
    ap = argparse.ArgumentParser(description="Supplementary Figure 6: projected water stress.")
    ap.add_argument("--data", type=Path, default=HERE / "figure_S01_future_stress.csv")
    ap.add_argument("--output", type=Path, default=HERE / "figure_S01_future_stress.png")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    fig = plot(args.data, args.output)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
