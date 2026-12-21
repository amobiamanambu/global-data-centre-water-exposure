#!/usr/bin/env python3
"""Figure 5: country variation in seasonal stress, lower storage and population.

(a) Each country's assessed facilities split by months per year in high or extremely high stress among
    facilities with lower storage, then stress only, lower storage with no stressed month, and neither.
(b) Population living within 25 km of each country's lower-storage data centres (millions), split into lower
    storage + high stress, lower storage without high-stress classification, and other lower storage (the remainder).
(c) Facilities with lower storage, split into those with at least one stressed month and those without.

Style matches Figures 3 and 4 (serif, full frames, inward ticks, white gaps between bar segments).
Data: figure_05_data.csv (same folder). Every value comes from that file.
Run:  python figure_05.py            saves PDF, SVG and 1200 dpi PNG, then shows the figure
      python figure_05.py --no-show  saves only
"""
import os
from pathlib import Path
import sys

import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_05"
D = pd.read_csv(HERE / "figure_05_data.csv")
MM = 1 / 25.4
W, H = 183.0, 133.0                                    # mm, same width as Figure 4

INK = "#1F2423"
GRID = "#E6E4DF"
# paper-wide colours (24 November 2026): lower storage + high stress = brick red (darker = more stressed months),
# lower storage = teal, high stress only = sand, neither = light warm grey
DARKR, MIDR, LIGHTR = "#6E1D12", "#A8321F", "#D7806B"
RUST = "#A8321F"
TEAL, LTEAL = "#4F8D86", "#A9CCC7"
GOLD = "#E2BD82"
PALE = "#E9E7E2"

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
LEG = dict(loc="lower left", fontsize=6.6, handlelength=1.3, handleheight=0.9, handletextpad=0.4,
           columnspacing=1.2, labelspacing=0.3, borderaxespad=0.0, borderpad=0.0, frameon=False)
SEG = dict(edgecolor="white", lw=0.6)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def rows(ax, labels, n):
    ax.set_yticks(np.arange(n), labels)
    ax.set_ylim(n - 0.45, -0.55)
    ax.tick_params(axis="y", which="both", length=0, pad=3)


# ------------------------------------------------------------------ (a)
def panel_a(ax):
    c = D[D.record_type.eq("country")].sort_values("monthly_compound_percent", ascending=False)
    parts = [("compound_9_12", DARKR, "Lower storage + stress, 9–12 months"),
             ("compound_5_8", MIDR, "Lower storage + stress, 5–8 months"),
             ("compound_1_4", LIGHTR, "Lower storage + stress, 1–4 months"),
             ("stress_only", GOLD, "Stress only"),
             ("lower_storage_no_stressed_month", TEAL, "Lower storage, no stressed month"),
             ("neither", PALE, "Neither")]
    y = np.arange(len(c))
    left = np.zeros(len(c))
    n = c.assessed_facilities.to_numpy(float)
    for col, color, _ in parts:
        v = 100 * c[col].to_numpy(float) / n
        ax.barh(y, v, left=left, height=0.74, color=color, zorder=3, **SEG)
        left += v
    rows(ax, [f"{r.country.replace('United States', 'US').replace('United Kingdom', 'UK')} ({int(r.assessed_facilities):,})"
              for r in c.itertuples()], len(c))
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Share of assessed facilities (%)")
    grid(ax)
    return [Patch(facecolor=col, edgecolor="none", label=lab) for _, col, lab in parts]


# ------------------------------------------------------------------ (b)
def panel_b(ax):
    p = D[D.record_type.eq("population_country")].sort_values("lower_storage", ascending=False)
    y = np.arange(len(p))
    other = (p.lower_storage - p.storage_stress_compound - p.storage_stress_mismatch).clip(lower=0)
    left = np.zeros(len(p))
    for v, col in ((p.storage_stress_compound, RUST), (p.storage_stress_mismatch, TEAL), (other, LTEAL)):
        v = v.to_numpy(float)
        ax.barh(y, v, left=left, height=0.78, color=col, zorder=3, **SEG)
        left += v
    rows(ax, p.country.str.replace("United States", "US"), len(p))
    ax.set_xlim(0, 20 * np.ceil(p.lower_storage.max() / 20))
    ax.xaxis.set_major_locator(MultipleLocator(40)); ax.xaxis.set_minor_locator(MultipleLocator(20))
    ax.set_xlabel("Population within 25 km of lower-storage facilities (millions)")
    grid(ax)
    return [Patch(facecolor=RUST, edgecolor="none", label="Lower storage + high stress"),
            Patch(facecolor=TEAL, edgecolor="none", label="Lower storage, no high-stress classification"),
            Patch(facecolor=LTEAL, edgecolor="none", label="Other lower storage")]


# ------------------------------------------------------------------ (c)
def panel_c(ax):
    c = D[D.record_type.eq("country")].sort_values("lower_storage_percent", ascending=False).head(12)
    y = np.arange(len(c))
    with_month = np.minimum(c.lower_storage_percent, c.monthly_compound_percent).to_numpy(float)
    without = np.maximum(c.lower_storage_percent - c.monthly_compound_percent, 0).to_numpy(float)
    ax.barh(y, with_month, height=0.74, color=RUST, zorder=3, **SEG)
    ax.barh(y, without, left=with_month, height=0.74, color=TEAL, zorder=3, **SEG)
    rows(ax, c.country.str.replace("United States", "US"), len(c))
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Share of assessed facilities (%)")
    grid(ax)
    return [Patch(facecolor=RUST, edgecolor="none", label="Lower storage, stressed month(s)"),
            Patch(facecolor=TEAL, edgecolor="none", label="Lower storage, no stressed month")]


# ------------------------------------------------------------------ assemble
def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    L, R = 30 / W, 1 - 2 / W                           # left edge leaves room for country labels
    ax_a = fig.add_axes([L, 67 / H, R - L, 52 / H])
    xb1 = L + (R - L) * 0.44
    ax_b = fig.add_axes([L, 11 / H, xb1 - L, 34 / H])
    xc0 = xb1 + 24 / W
    ax_c = fig.add_axes([xc0, 11 / H, R - xc0, 34 / H])

    ha, hb, hc = panel_a(ax_a), panel_b(ax_b), panel_c(ax_c)
    for ax, hh, nc in ((ax_a, ha, 3), (ax_b, hb, 2), (ax_c, hc, 1)):
        p = ax.get_position()
        fig.legend(handles=hh, bbox_to_anchor=(p.x0, p.y1 + 1.6 / H), ncol=nc, **LEG)
    # panel letters sit on the left edge of each frame, just above its legend, all at the same offset
    for ax, s_ in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        p = ax.get_position()
        fig.text(p.x0, p.y1 + 9.0 / H, f"({s_})", fontsize=9, fontweight="bold", ha="left", va="bottom")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"figure_05.{ext}", dpi=1200, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print("Saved figure_05.pdf / .svg / .png")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
