#!/usr/bin/env python3
"""Panels moved from Figure 3 to Supplementary Fig. 5 (formerly 8) on 7 November 2026 (imported by
figure_S05_lower_storage_robustness.py). Drawing code is unchanged from Figure 3.

  campus_lines     high stress, lower storage and both across five campus definitions (a unit counts when any
                   facility qualifies); bands = 300-km spatial block bootstrap envelope
  counting_units   counting units retained and facilities grouped in multi-facility campuses
  stress_change    baseline water-stress ratio against the three-product mean storage change (cm); facilities with
                   lower storage and high stress coloured by the number of agreeing products

Data (same folder): figure_S05_lower_storage_robustness_campus.csv, figure_S05_lower_storage_robustness_stress_change.csv
"""
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S05_lower_storage_robustness"
C = pd.read_csv(HERE / "figure_S05_lower_storage_robustness_campus.csv")
FP = pd.read_csv(HERE / "figure_S05_lower_storage_robustness_stress_change.csv")
# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
P = dict(ink="#1F2423", grid="#E6E4DF", stress="#B8893D", decline="#4F8D86", compound="#A8321F", a="#2F6661", b="#B8893D")
CLUST = ["Facility", "Exact", "0.1 km", "0.5 km", "1 km"]
CLUST_LAB = ["None", "Exact", "0.1", "0.5", "1.0"]
SER = [("high_stress", "High water stress", "stress", "o"), ("lower_storage", "Lower recent storage", "decline", "s"),
       ("compound", "Lower storage + high stress", "compound", "D")]
X_CAP = 12.0                                  # stress ratios above 10 (incl. Aqueduct's 9999 cap) drawn here
Y_LO, Y_HI = -40.0, 20.0                      # storage change (cm); larger changes drawn at the edge


def grid(ax, axis="both"):
    ax.grid(axis=axis, color=P["grid"], lw=0.5); ax.set_axisbelow(True)


def clustering():
    c = C[C.record_type.eq("clustering")].set_index("cluster_definition").loc[CLUST].reset_index()
    s = C[C.record_type.eq("clustering_structure")].set_index("cluster_definition").loc[CLUST]
    return c, s


def campus_lines(ax):
    c, _ = clustering(); x = np.arange(5)
    for f, lab, key, mk in SER:
        v = c[f"{f}_percent"].to_numpy(); lo = c[f"{f}_ci_low"].to_numpy(); hi = c[f"{f}_ci_high"].to_numpy(); col = P[key]
        ax.fill_between(x, lo, hi, color=col, alpha=0.14, lw=0, step="mid")
        ax.step(x, v, color=col, lw=1.4, zorder=3, where="mid")
        ax.plot(x, v, ls="none", marker=mk, ms=4.2, color=col, mec="white", mew=0.6, zorder=4)
        ax.text(4.2, v[-1], f"{v[-1]:.1f}", color=P["ink"], fontsize=6.2, va="center", ha="left", fontweight="bold" if key == "compound" else "normal")
        ax.text(-0.2, v[0], f"{v[0]:.1f}", color=P["ink"], fontsize=6.2, va="center", ha="right", fontweight="bold" if key == "compound" else "normal")
    ax.set_xticks(x, CLUST_LAB); ax.set_xlim(-1.1, 5.1); ax.tick_params(axis="x", length=0, pad=3)
    lo_all = min(c[f"{f}_ci_low"].min() for f, *_ in SER); hi_all = max(c[f"{f}_ci_high"].max() for f, *_ in SER)
    ax.set_ylim(5 * np.floor((lo_all - 2) / 5), 5 * np.ceil((hi_all + 2) / 5)); ax.yaxis.set_major_locator(MultipleLocator(10)); ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_ylabel("Facilities or campuses (%)"); ax.set_xlabel("Campus-clustering distance (km)"); grid(ax, "y")
    return [Line2D([], [], color=P[k], marker=m, mec="white", lw=1.4, label=l) for _, l, k, m in SER]


def counting_units(ax):
    _, s = clustering(); x = np.arange(5); ret = s.retained_percent.to_numpy(); multi = s.entities_in_multi_record_units_percent.to_numpy()
    ax.fill_between(x, 0, ret, color=P["a"], alpha=0.18, lw=0); ax.plot(x, ret, color=P["a"], lw=1.6, marker="s", ms=4, mec="white", mew=0.6, zorder=3)
    ax.fill_between(x, 0, multi, color=P["b"], alpha=0.25, lw=0); ax.plot(x, multi, color=P["b"], lw=1.6, marker="o", ms=4, mec="white", mew=0.6, zorder=3)
    for xi, (r, m) in enumerate(zip(ret, multi)):
        ax.text(xi, r + 3.5, f"{r:.0f}", ha="center", va="bottom", fontsize=6.2, color=P["ink"], zorder=6)
        if m > 0:
            if m < 12: ax.text(xi - 0.10, m + 1.8, f"{m:.0f}", ha="right", va="bottom", fontsize=6.2, color=P["ink"], zorder=6)
            else: ax.text(xi, m - 4.5, f"{m:.0f}", ha="center", va="top", fontsize=6.2, color=P["ink"], zorder=6)
    ax.set_xticks(x, CLUST_LAB); ax.set_xlim(-0.4, 4.4); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100]); ax.yaxis.set_minor_locator(MultipleLocator(12.5))
    ax.set_ylabel("Share (%)", labelpad=1.5); ax.set_xlabel("Campus-clustering distance (km)"); grid(ax, "y")
    return [Patch(facecolor=P["a"], alpha=0.5, label="Counting units retained"), Patch(facecolor=P["b"], alpha=0.6, label="Facilities grouped in campuses")]


def stress_change(ax):
    F = FP.dropna(subset=["stress_ratio", "mean_storage_shift_cm"])
    x = F.stress_ratio.clip(0.003, None).to_numpy(); x = np.where(x > 10, X_CAP, x)
    y = F.mean_storage_shift_cm.clip(Y_LO, Y_HI).to_numpy()
    comp = F.compound.eq(1).to_numpy(); n3 = F.products_lower.eq(3).to_numpy()
    c2, c3, cg = "#D7806B", P["compound"], "#C9C9C5"
    ax.scatter(x[~comp], y[~comp], s=2.0, color=cg, lw=0, zorder=1, rasterized=True)
    ax.scatter(x[comp & ~n3], y[comp & ~n3], s=3.0, color=c2, lw=0, zorder=2, rasterized=True)
    ax.scatter(x[comp & n3], y[comp & n3], s=3.0, color=c3, lw=0, zorder=3, rasterized=True)
    ax.axvline(0.4, color=P["stress"], lw=0.9, ls=(0, (4, 2)), zorder=4)
    ax.axvline(0.8, color=P["stress"], lw=0.9, ls=(0, (1, 1.5)), zorder=4)
    ax.axhline(0, color=P["ink"], lw=0.7, zorder=4)
    ax.text(0.4 * 0.93, Y_HI - 1.0, "40%", ha="right", va="top", fontsize=6.6, color=P["ink"])
    ax.text(0.8 * 1.07, Y_HI - 1.0, "80%", ha="left", va="top", fontsize=6.6, color=P["ink"])
    ax.set_xscale("log"); ax.set_xlim(0.003, 15); ax.set_ylim(Y_LO - 2, Y_HI + 2)
    ax.set_xticks([0.01, 0.1, 1, X_CAP], ["1", "10", "100", "≥1,000"])
    ax.xaxis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.yaxis.set_major_locator(MultipleLocator(10)); ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_xlabel("Baseline water stress (% of supply withdrawn)")
    ax.set_ylabel("Recent minus 2002–2011 storage (cm)")
    n3c, n2c = int((comp & n3).sum()), int((comp & ~n3).sum())
    return [Line2D([], [], ls="none", marker="o", ms=3.5, color=c3, label=f"3 products (n = {n3c:,})"),
            Line2D([], [], ls="none", marker="o", ms=3.5, color=c2, label=f"2 products (n = {n2c:,})"),
            Line2D([], [], ls="none", marker="o", ms=3.5, color=cg, label="Other facilities")]
