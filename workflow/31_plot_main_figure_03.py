#!/usr/bin/env python3
"""Nature Water Figure 3: lower recent storage across water-stress classes, seasons, continents and countries.

  a  water-stress class x number of GRACE products (0-3) with significantly lower recent storage
     (April 2021-March 2026 vs April 2002-March 2011); boxed cells = lower storage and high stress
  b  share of each stress class with lower storage in 2 or more products, Wilson 95% interval, against all classified
     facilities
  c  annual versus monthly stress: share with high stress, and with lower storage and high stress, when high or
     extremely high stress is required in at least k months (k = 1..12), against the annual definition
  d  yearly median storage anomaly (relative to April 2002-March 2011) at the unique satellite footprints under the
     facilities of the world and of each continent, one bar row per region (rust below, teal above the reference);
     right: 2021-2025 median anomaly (cm)
  e  country storage stripes (countries with >= 50 facilities with a storage result and >= 15 footprints), ordered by
     the 2021-2025 anomaly, with a continent tag; right: share of facilities with lower recent storage

Moved to Supplementary Fig. 5 (then numbered 8) on 7 November 2026: the campus-definition panel, the counting-unit panel and the
stress-versus-storage-change scatter.
Data: figure_03.csv (a, b), figure_03_e_months.csv (c), figure_03_f_decline.csv (d, e), all written by
analysis/prepare_storage_first_main_figure_data.py. Panel code for d and e: figure_03_storage_panels.py.
Run: python figure_03.py            saves PDF, SVG and 1200 dpi PNG, then shows the figure
     python figure_03.py --no-show  saves only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_03"
sys.path.insert(0, str(HERE))
OUT = HERE
MM = 1 / 25.4
D = pd.read_csv(HERE / "figure_03.csv")
EM = pd.read_csv(HERE / "figure_03_e_months.csv")
_STRESS = D[D.record_type.eq("stress_agreement")]
_ROW_TOTALS = _STRESS.groupby("stress_category").row_total.first()
_MAJORITY = _STRESS.groupby("stress_category").majority_n.first()
ALL_DECLINE = 100 * _MAJORITY.sum() / _ROW_TOTALS.sum()
_HIGH_CATEGORIES = ["High (40-80%)", "Extremely High (>80%)"]
COMPOUND_N = int(_MAJORITY.reindex(_HIGH_CATEGORIES).sum())
PRIMARY = 100 * COMPOUND_N / _ROW_TOTALS.sum()

ORDER = ["Arid and Low Water Use", "Low (<10%)", "Low - Medium (10-20%)", "Medium - High (20-40%)", "High (40-80%)", "Extremely High (>80%)"]
SHORT = ["Arid / low use", "Low", "Low to medium", "Medium to high", "High", "Extremely high"]

PAL = {7: dict(name="final", ink="#1F2423", muted="#5E6663", grid="#E6E4DF", pale="#EEF2EF",
               seq=["#EFEDE9", "#C4DCD8", "#7FB0AA", "#2F6661"], stress="#B8893D", decline="#A8321F", compound="#A8321F",
               accent="#A8321F", a="#1E3F3A", b="#4F8D86", ref="#222222")}
# 24 November 2026: paper-wide colours. Lower storage = teal family (#4F8D86), lower storage + high stress = brick
# red (#A8321F), high stress = sand (dark #B8893D for lines), neither = light warm grey; reference lines in black.


def configure(P):
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.6, "text.color": P["ink"], "axes.labelcolor": P["ink"], "axes.edgecolor": P["ink"],
        "xtick.color": P["ink"], "ytick.color": P["ink"], "axes.linewidth": 0.9,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def grid(ax, P, axis="both"):
    ax.grid(axis=axis, color=P["grid"], lw=0.5); ax.set_axisbelow(True)


def letter(ax, s, title=None):
    ax.text(0.0, 1.04, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")
    if title:
        ax.text(0.09, 1.04, title, transform=ax.transAxes, fontsize=7.4, ha="left", va="bottom")


def stress_table():
    d = D[D.record_type.eq("stress_agreement")]
    M = np.zeros((6, 4)); C = np.zeros((6, 4), int); tot = []; maj = []
    for i, s in enumerate(ORDER):
        r = d[d.stress_category.eq(s)]; tot.append(int(r.row_total.iloc[0]))
        maj.append((float(r.majority_percent.iloc[0]), float(r.majority_ci_low.iloc[0]), float(r.majority_ci_high.iloc[0])))
        for j in range(4):
            q = r[r.products_lower.eq(j)].iloc[0]; M[i, j] = q.row_percent; C[i, j] = int(q.n)
    return M, C, tot, maj




# =============================================================================== panel a


def a_stacked_v(ax, P):
    M, C, tot, _ = stress_table(); x = np.arange(6); bottom = np.zeros(6)
    for j in range(4):
        ax.bar(x, M[:, j], bottom=bottom, width=0.62, color=P["seq"][j], edgecolor="black", lw=0.45, zorder=3)
        for xi in range(6):
            if M[xi, j] >= 9:
                ax.text(xi, bottom[xi] + M[xi, j] / 2, f"{M[xi, j]:.0f}", ha="center", va="center", fontsize=6.3, color="white" if j >= 2 else P["ink"])
        bottom += M[:, j]
    for xi in (4, 5):
        y0 = M[xi, 0] + M[xi, 1]
        ax.add_patch(plt.Rectangle((xi - 0.36, y0), 0.72, 100 - y0, fill=False, ec=P["accent"], lw=1.6, zorder=6))
    ax.set_xticks(x, ["Arid", "Low", "L–M", "M–H", "High", "Extr."], fontsize=6.2, rotation=45, ha="right")
    ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100]); ax.yaxis.set_minor_locator(MultipleLocator(12.5))
    ax.set_ylabel("Share of facilities in class (%)"); ax.set_xlabel("Water-stress class", fontsize=7); ax.tick_params(axis="x", length=0)
    return [Patch(facecolor=P["seq"][j], edgecolor="black", lw=0.45, label=f"{j}") for j in range(4)]


def a_box_handle(P):
    return Patch(facecolor="none", edgecolor=P["accent"], lw=1.4,
                 label="Boxed: lower storage + high stress")




# =============================================================================== panel b
def b_bar_whisker(ax, P, vertical=False, diverging=False):
    _, _, tot, maj = stress_table(); v = np.array([m[0] for m in maj]); lo = np.array([m[1] for m in maj]); hi = np.array([m[2] for m in maj])
    cols = [P["decline"] if i >= 4 else P["b"] for i in range(6)]
    if diverging:
        y = np.arange(6); dv = v - ALL_DECLINE
        ax.barh(y, dv, height=0.62, color=cols, edgecolor="black", lw=0.45, zorder=3)
        ax.errorbar(dv, y, xerr=[v - lo, hi - v], fmt="none", ecolor=P["ink"], elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
        ax.axvline(0, color=P["ink"], lw=0.9)
        for yi, d_, lo_, hi_ in zip(y, dv, lo - ALL_DECLINE, hi - ALL_DECLINE): ax.text((hi_ + 1.0) if d_ >= 0 else (lo_ - 1.0), yi, f"{d_:+.0f}", ha="left" if d_ >= 0 else "right", va="center", fontsize=6.4)
        ax.set_yticks(y, [""] * 6); ax.set_ylim(5.6, -0.6); ax.tick_params(axis="y", length=0)
        ax.text(1.0, 1.015, "rows as in (a)", transform=ax.transAxes, fontsize=5.8, color=P["muted"], ha="right", va="bottom")
        ax.set_xlim(-18, 32); ax.xaxis.set_major_locator(MultipleLocator(10)); ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.set_xlabel("Difference from\nall facilities (points)"); grid(ax, P, "x")
        return
    if vertical:
        x = np.arange(6)
        ax.bar(x, v, width=0.62, color=cols, edgecolor="black", lw=0.45, zorder=3)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor=P["ink"], elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
        ax.axhline(ALL_DECLINE, color=P["ref"], lw=0.9, ls=(0, (4, 2)))
        for xi, vi in enumerate(v): ax.text(xi, 3.0, f"{vi:.0f}", ha="center", va="bottom", fontsize=6.3, color="white", zorder=6)
        ax.set_xticks(x, ["Arid", "Low", "L–M", "M–H", "High", "Extr."], fontsize=6.2, rotation=45, ha="right"); ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 88); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
        ax.set_ylabel("Lower storage in 2 or more products (%)"); grid(ax, P, "y")
        return
    y = np.arange(6)
    ax.barh(y, v, height=0.62, color=cols, edgecolor="black", lw=0.45, zorder=3)
    ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=P["ink"], elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
    ax.axvline(ALL_DECLINE, color=P["ref"], lw=0.9, ls=(0, (4, 2)))
    ax.text(ALL_DECLINE, -0.55, f" all {ALL_DECLINE:.1f}", color=P["ref"], fontsize=6.2, va="bottom", ha="left")
    for yi, (vi, hi_) in enumerate(zip(v, hi)): ax.text(hi_ + 1.5, yi, f"{vi:.0f}", ha="left", va="center", fontsize=6.4)
    ax.set_yticks(y, [""] * 6); ax.set_ylim(5.6, -0.6); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 85); ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("Decline in 2 or more\nproducts (%)"); grid(ax, P, "x")
    ax.text(1.0, 1.015, "rows as in (a)", transform=ax.transAxes, fontsize=5.8, color=P["muted"], ha="right", va="bottom")




# =============================================================================== panel c








# =============================================================================== panel d






# =============================================================================== panel e (second row)
def e_ladder(ax, P):
    """Two lines with white-edged markers; the band between them is stressed facilities without storage decline."""
    m = EM[EM.record_type.eq("monthly")].sort_values("min_months")
    ann = EM[EM.record_type.eq("annual")].iloc[0]
    k = m.min_months.to_numpy()
    vs, vc = m.stressed_percent.to_numpy(), m.compound_percent.to_numpy()
    ax.fill_between(k, vc, vs, color="#E2BD82", alpha=0.30, lw=0, zorder=1)
    ax.fill_between(k, 0, vc, color=P["compound"], alpha=0.14, lw=0, zorder=1)
    for v, c, mk, a in ((vs, P["stress"], "o", ann.stressed_percent), (vc, P["compound"], "D", ann.compound_percent)):
        ax.plot([0.6, 12.4], [a, a], color=c, lw=0.8, ls=(0, (4, 2)), zorder=2)
        ax.plot(k, v, color=c, lw=1.6, zorder=3, solid_capstyle="round")
        ax.plot(k, v, ls="none", marker=mk, ms=4.6 if mk == "o" else 4.2, color=c, mec="white", mew=0.7, zorder=4)
        ax.text(0.75, v[0], f"{v[0]:.1f}", ha="right", va="center", fontsize=6.4, color=P["ink"])
        ax.text(12.25, v[-1], f"{v[-1]:.1f}", ha="left", va="center", fontsize=6.4, color=P["ink"])
        ax.text(12.4, a + 0.7, f"annual {a:.1f}%", ha="right", va="bottom", fontsize=6.4, color=P["ink"])
    # labels inside the two bands
    ax.text(1.3, 32.0, "High stress only\n(no lower storage)", ha="left", va="center", fontsize=6.6, linespacing=1.1,
            color=P["ink"])
    ax.text(1.3, 10.5, "Lower storage and\nhigh stress", ha="left", va="center", fontsize=6.6, linespacing=1.1,
            color=P["ink"])
    ax.set_xlim(0.0, 13.0); ax.set_xticks(range(1, 13)); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylim(0, 52); ax.yaxis.set_major_locator(MultipleLocator(10)); ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_xlabel("Minimum months per year in high or extremely high stress")
    ax.set_ylabel("Share of assessed facilities (%)"); grid(ax, P, "y")


# =============================================================================== panel f (second row)




# =============================================================================== assembly








def make(show: bool):
    import figure_03_storage_panels as SP
    P = PAL[7]; configure(P)
    W = 190.0
    TOP, H1, GAP1, H3, BOT = 18.0, 48.0, 27.5, 74.0, 11.0
    H = TOP + H1 + GAP1 + H3 + BOT
    L, R, RCOL = 13.0, 4.0, 34.0                       # left / right margins and right key column (mm)
    fig = plt.figure(figsize=(W * MM, H * MM))
    y1 = (H - TOP - H1) / H
    xa, wa, xb, wb, xc = L, 40.0, L + 56.0, 38.0, L + 108.0
    wc = W - xc - R
    a = fig.add_axes([xa / W, y1, wa / W, H1 / H]); ha = a_stacked_v(a, P)
    b = fig.add_axes([xb / W, y1, wb / W, H1 / H]); b_bar_whisker(b, P, vertical=True)
    c = fig.add_axes([xc / W, y1, wc / W, H1 / H]); e_ladder(c, P); c.set_xlim(-0.6, 13.4)   # room for end labels
    lkw = dict(loc="lower left", fontsize=6.6, handlelength=1.5, handleheight=0.9, handletextpad=0.4,
               columnspacing=1.0, labelspacing=0.3, borderaxespad=0.0, borderpad=0.0, frameon=False,
               title_fontsize=6.6, alignment="left")
    hb = [Line2D([], [], color=P["ref"], lw=0.9, ls=(0, (4, 2)), label=f"All classified facilities ({ALL_DECLINE:.1f}%)"),
          Patch(facecolor=P["b"], edgecolor="black", lw=0.45, label="Below high stress"),
          Patch(facecolor=P["decline"], edgecolor="black", lw=0.45, label="High or extremely high stress")]
    fig.legend(handles=[a_box_handle(P)], bbox_to_anchor=(xa / W, y1 + H1 / H + 1.4 / H), ncol=1, **lkw)
    fig.legend(handles=ha, bbox_to_anchor=(xa / W, y1 + H1 / H + 5.4 / H), ncol=len(ha), title="GRACE products with lower recent storage", **lkw)
    fig.legend(handles=hb, bbox_to_anchor=(xb / W, y1 + H1 / H + 1.4 / H), ncol=1, **lkw)
    for ax_, s_ in ((a, "a"), (b, "b"), (c, "c")):
        fig.text(ax_.get_position().x0, y1 + H1 / H + 13.2 / H, f"({s_})", fontsize=9, fontweight="bold", ha="left", va="bottom")
    # (d) yearly storage anomaly by region, small bar rows; (e) country stripes + share with lower storage
    ts, ag = SP.load()
    yb, hb3 = BOT / H, H3 / H
    SP.panel_anomaly_rows(fig, [(L + 15.0) / W, yb, 53.0 / W, hb3], ts, ag)
    xe0 = L + 98.0; we = 58.0
    e = fig.add_axes([xe0 / W, yb, we / W, hb3])
    er = fig.add_axes([(xe0 + we + 3.0) / W, yb, 14.0 / W, hb3])
    SP.panel_stripes_bars(e, er, ts, ag)
    # keys above the bottom row
    top3 = (BOT + H3) / H
    kd = [Patch(facecolor=SP.RUST, label="Below 2002–2011 reference"), Patch(facecolor=SP.TEAL, label="Above reference (ticks at \u00b110 cm)"),
          Patch(facecolor="#EFEDE9", edgecolor="#C9C9C5", lw=0.4, label="Reference and recent periods")]
    fig.legend(handles=kd, bbox_to_anchor=(L / W, top3 + 1.6 / H), ncol=1, **lkw)
    cb_ax = fig.add_axes([xe0 / W, top3 + 5.5 / H, 40.0 / W, 2.0 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=SP.NORM, cmap=SP.CMAP), cax=cb_ax, orientation="horizontal",
                      extend="both", ticks=[-15, -10, -5, 0, 5, 10, 15])
    cb.ax.tick_params(labelsize=5.8, length=1.6, width=0.5); cb.outline.set_linewidth(0.5)
    cb.ax.xaxis.set_label_position("top"); cb.set_label("Storage anomaly (cm, vs 2002–2011)", fontsize=6.4, labelpad=2)
    kt = [Patch(facecolor=c, label=k.replace("North America", "N. America").replace("South America", "S. America"))
          for k, c in SP.TAG.items() if k != "Africa"]
    fig.legend(handles=kt, bbox_to_anchor=((xe0 + 44.0) / W, top3 + 1.6 / H), ncol=2, handlelength=0.9,
               **{k_: v_ for k_, v_ in lkw.items() if k_ != "handlelength"})
    fig.text(L / W, top3 + 13.2 / H, "(d)", fontsize=9, fontweight="bold", ha="left", va="bottom")
    fig.text((xe0 - 16.0) / W, top3 + 13.2 / H, "(e)", fontsize=9, fontweight="bold", ha="left", va="bottom")
    kw = dict(bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(OUT / "figure_03.pdf", **kw); fig.savefig(OUT / "figure_03.svg", **kw); fig.savefig(OUT / "figure_03.png", dpi=1200, **kw)
    print(f"Saved figure_03.pdf / .svg / .png ({W:.0f} x {H:.0f} mm)")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    make(show="--no-show" not in sys.argv)
