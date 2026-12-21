#!/usr/bin/env python3
"""Supplementary Figure S5 (formerly S8): robustness of the lower-storage classification and its water-stress partition.

(a) Number of GRACE products (0-3) with lower recent storage, by Aqueduct stress class (determinate results only).
(b) Share of each stress class with lower storage, split into lower storage + high stress, lower storage without
    high-stress classification, and other lower storage; whisker = Wilson 95% interval on the lower-storage total.
(c) Counting-unit sensitivity (grouped bars): facilities, 1-km campuses and storage footprints (unique GRACE cell
    triplets). Whiskers are the 300-km spatial block bootstrap envelope computed on each unit (the facility row is the
    300-km block envelope used throughout).
(d) Window and persistence sensitivity (grouped bars): change from the primary window, in percentage points.
(e) High stress, lower storage and both across campus definitions (moved from Figure 3).
(f) Counting units retained and facilities grouped in campuses (moved from Figure 3).
(g) Baseline water stress against the three-product mean storage change; facilities with lower storage and high stress
    coloured by the number of agreeing products (moved from Figure 3).

CHE house style (serif, full frames, inward ticks), mineral palette, matched to Figures 3-6.
Data (same folder): figure_S05_lower_storage_robustness.csv (a-d), figure_S05_lower_storage_robustness_campus.csv (e, f),
figure_S05_lower_storage_robustness_stress_change.csv (g); panel code for e-g in figure_S05_moved_panels.py.
Run:  python figure_S05_lower_storage_robustness.py            saves PDF, SVG and 1200 dpi PNG, then shows it
      python figure_S05_lower_storage_robustness.py --no-show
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S05_lower_storage_robustness"
STEM = "figure_S05_lower_storage_robustness"
D = pd.read_csv(HERE / f"{STEM}.csv")
MM = 1 / 25.4
W, H = 180.0, 132.0

INK, GRID = "#1F2423", "#E6E4DF"
# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
DARK, TEAL, LTEAL, RUST, GOLD = "#2F6661", "#4F8D86", "#A9CCC7", "#A8321F", "#A9CCC7"
SEQ = ["#EFEDE9", "#C4DCD8", "#7FB0AA", DARK]                 # 0-3 products, as in Figure 3a
OUT = [("lower_storage", "Lower storage", DARK, "o"),
       ("storage_stress_compound", "Lower storage + high stress", RUST, "D"),
       ("storage_stress_mismatch", "No high-stress classification", TEAL, "s")]
SHORT = ["Arid", "Low", "L–M", "M–H", "High", "Extr."]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.2, "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "legend.fontsize": 6.3, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
LEG = dict(loc="lower left", handlelength=1.2, handleheight=0.8, handletextpad=0.35, columnspacing=0.8,
           labelspacing=0.25, borderaxespad=0, borderpad=0, frameon=False)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)


def stress_axis(ax):
    ax.set_xticks(range(6), SHORT, rotation=35, ha="right", rotation_mode="anchor"); ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.55, 5.55); ax.set_xlabel("Water-stress class")


# ---------------------------------------------------------------- (a)
def panel_a(ax):
    a = D[D.record_type.eq("stress_agreement")]
    order = list(dict.fromkeys(a.stress_category))
    bottom = np.zeros(6)
    for n in range(4):
        z = a[a.products_lower.eq(n)].set_index("stress_category").reindex(order)
        v = 100 * z.facilities.to_numpy() / z.row_total.to_numpy()
        ax.bar(range(6), v, bottom=bottom, width=0.66, color=SEQ[n], edgecolor="white", lw=0.6, zorder=3)
        bottom += v
    stress_axis(ax)
    ax.set_ylim(0, 100); ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.set_ylabel("Facilities in class (%)")
    return [Patch(facecolor=SEQ[n], edgecolor="#9AA39E" if n == 0 else "none", lw=0.4, label=str(n)) for n in range(4)], order


# ---------------------------------------------------------------- (b)
def panel_b(ax, order):
    s = D[D.record_type.eq("stress_share")]
    get = lambda o: s[s.outcome.eq(o)].set_index("stress_category").reindex(order)
    low, comp, mis = get("lower_storage"), get("storage_stress_compound"), get("storage_stress_mismatch")
    other = (low.percent - comp.percent - mis.percent).clip(lower=0).to_numpy()
    x = np.arange(6); bottom = np.zeros(6)
    for v, col in ((comp.percent.to_numpy(), RUST), (mis.percent.to_numpy(), TEAL), (other, GOLD)):
        ax.bar(x, v, bottom=bottom, width=0.66, color=col, edgecolor="white", lw=0.6, zorder=3)
        bottom += v
    ax.errorbar(x, low.percent, yerr=[low.percent - low.ci_low, low.ci_high - low.percent], fmt="none",
                ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
    stress_axis(ax)
    ax.set_ylim(0, 85); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_ylabel("Facilities in class (%)")
    grid(ax)
    return [Patch(facecolor=RUST, label="Lower storage + high stress"), Patch(facecolor=TEAL, label="Lower storage, no high-stress classification"),
            Patch(facecolor=GOLD, label="Other lower storage")]


# ---------------------------------------------------------------- (c)
UNITS = [("Facilities", "Facilities", 0.0), ("1-km campuses", "Campuses", 0.35), ("Storage footprints", "Footprints", 0.62)]


def _tint(hex_col, f):
    r, g, b = (int(hex_col[k:k + 2], 16) for k in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(int(v + (255 - v) * f) for v in (r, g, b))


def panel_c(ax):
    """Grouped bars: one group per outcome, one bar per counting unit (darker = facilities)."""
    c = D[D.record_type.eq("counting_unit")]
    w = 0.26
    for i, (o, lab, col, _) in enumerate(OUT):
        for k, (u, _, f) in enumerate(UNITS):
            r = c[c.outcome.eq(o) & c.unit.eq(u)].iloc[0]
            x = i + (k - 1) * (w + 0.02)
            ax.bar(x, r.percent, width=w, color=_tint(col, f), edgecolor="white", lw=0.6, zorder=3)
            ax.errorbar(x, r.percent, yerr=[[r.percent - r.ci_low], [r.ci_high - r.percent]], fmt="none",
                        ecolor=INK, elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=4)
    ax.set_xticks(range(3), ["Lower\nstorage", "+ high\nstress", "No high-\nstress class"], linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 60); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_ylabel("Share of units (%)")
    grid(ax)
    return [Patch(facecolor=_tint("#5E6663", f), label=ul) for _, ul, f in UNITS]


# ---------------------------------------------------------------- (d)
WIN = [("w1_equal_five_years", "Equal 5 y"), ("w2_complete_years", "Calendar"),
       ("w3_all_grace_fo", "All FO"), ("w4_all_grace_pre2017", "To 2016"),
       ("w5_drop_last_year", "Drop last"), ("persistent_6_of_7_years", "Persistent")]


def panel_d(ax):
    """Grouped bars: change from the primary window, one group per alternative window."""
    e = D[D.record_type.eq("window")]
    w = 0.26
    ax.axhspan(-2, 2, color="#EFEDE9", lw=0, zorder=0)
    for k, (o, lab, col, _) in enumerate(OUT):
        base = float(e[e.window.eq("w0_primary") & e.outcome.eq(o)].percent.iloc[0])
        v = [float(e[e.window.eq(wn) & e.outcome.eq(o)].percent.iloc[0]) - base for wn, _ in WIN]
        ax.bar(np.arange(len(WIN)) + (k - 1) * (w + 0.02), v, width=w, color=col, edgecolor="white", lw=0.5, zorder=3)
    ax.axhline(0, color=INK, lw=0.8, zorder=4)
    ax.set_xticks(range(len(WIN)), [l for _, l in WIN], rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.55, len(WIN) - 0.45)
    ax.set_ylim(-4, 2); ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_ylabel("Change from primary (points)")
    grid(ax)
    labs = ["Lower storage", "+ high stress", "No high-stress classification"]
    return [Patch(facecolor=col, label=l) for (_, _, col, _), l in zip(OUT, labs)] + \
           [Patch(facecolor="#EFEDE9", edgecolor="#C9C9C5", lw=0.4, label="Within ±2 points")]


def main():
    sys.path.insert(0, str(HERE))
    import figure_S05_moved_panels as MV
    fig = plt.figure(figsize=(W * MM, H * MM))
    y0, hh = 81.0, 36.0                                   # row 1 (a-d)
    box = lambda x, w: [x / W, y0 / H, w / W, hh / H]
    a = fig.add_axes(box(11, 32)); b = fig.add_axes(box(53, 32)); c = fig.add_axes(box(96, 28)); d = fig.add_axes(box(139, 39))
    ha, order = panel_a(a); hb = panel_b(b, order); hc = panel_c(c); hd = panel_d(d)
    top = (y0 + hh) / H
    for ax, h_, nc, ttl in ((a, ha, 4, "GRACE products with lower storage"), (b, hb, 1, None), (c, hc, 1, None),
                            ):
        fig.legend(handles=h_, bbox_to_anchor=(ax.get_position().x0, top + 1.2 / H), ncol=nc, title=ttl,
                   title_fontsize=6.3, alignment="left", **LEG)
    pd_ = d.get_position()                                  # d's key centred over d
    fig.legend(handles=hd, bbox_to_anchor=((pd_.x0 + pd_.x1) / 2, top + 1.2 / H), ncol=2,
               **{**LEG, "loc": "lower center"})
    for ax, s in ((a, "a"), (b, "b"), (c, "c"), (d, "d")):
        fig.text(ax.get_position().x0, top + 10.5 / H, f"({s})", fontsize=9, fontweight="bold", ha="left", va="bottom")
    # row 2 (e-g): panels moved from Figure 3
    y1, h1 = 11.0, 44.0
    box2 = lambda x, w: [x / W, y1 / H, w / W, h1 / H]
    e = fig.add_axes(box2(11, 44)); f = fig.add_axes(box2(70, 40)); g = fig.add_axes(box2(126, 52))
    he = MV.campus_lines(e); hf = MV.counting_units(f); hg = MV.stress_change(g)
    top2 = (y1 + h1) / H
    for ax, h_, nc, ttl in ((e, he, 1, None), (f, hf, 1, None), (g, hg, 2, "Lower storage + high stress")):
        fig.legend(handles=h_, bbox_to_anchor=(ax.get_position().x0, top2 + 9.8 / H), ncol=nc, title=ttl,
                   title_fontsize=6.3, alignment="left", **{**LEG, "loc": "upper left"})   # row-2 keys share one top line
    for ax, s in ((e, "e"), (f, "f"), (g, "g")):
        fig.text(ax.get_position().x0, top2 + 12.0 / H, f"({s})", fontsize=9, fontweight="bold", ha="left", va="bottom")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=1200, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    print(f"Saved {STEM}.pdf, .svg and .png (1200 dpi); {W:.0f} x {H:.0f} mm")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
