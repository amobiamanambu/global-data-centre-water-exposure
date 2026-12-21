#!/usr/bin/env python3
"""Panel functions for Figure 3 (d, e): storage decline through time (imported by figure_03.py).
 lines   median yearly storage anomaly (cm, relative to April 2002-March 2011) at the unique satellite footprints
         under each continent's facilities; band = interquartile range of the global footprints
 stripes country storage stripes: one row per country (>= 50 facilities with a storage result, >= 15 footprints),
         one column per year, coloured by the median anomaly; rows ordered by the 2021-2025 mean; right column
         gives the share of facilities with a significant 2002-2026 decline / with lower recent storage
Input: figure_03_f_decline.csv (same folder).
"""
import sys
import os
from pathlib import Path
import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_03"
MM = 1 / 25.4
INK, MUTED, GRID = "#1F2423", "#5E6663", "#E6E4DF"
CONT = {"Europe": ("#1E3F3A", 1.6), "South America": ("#C9A227", 1.1), "North America": ("#35658A", 1.1),
        "Asia": ("#B5603F", 1.1), "Africa": ("#7B5BA6", 0.9), "Oceania": ("#8C9290", 0.9)}
SHORT = {"United States": "USA", "United Kingdom": "UK", "Netherlands": "Netherlands", "New Zealand": "New Zealand"}
# diverging: rust (storage lower than reference) -> pale -> teal (higher)
CMAP = mcolors.LinearSegmentedColormap.from_list(
    "storage", ["#5C3317", "#8C5A2B", "#D2B48E", "#F3F0EB", "#BBC9DA", "#4A6F96", "#26425F"])
NORM = mcolors.TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 7.0, "axes.labelsize": 7.0, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
        "axes.linewidth": 0.8, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white", "mathtext.fontset": "stix"})


def load():
    d = pd.read_csv(HERE / "figure_03_f_decline.csv")
    return d[d.record_type.eq("timeseries")].copy(), d[d.record_type.eq("agreement")].copy()


def periods(ax, ymin, ymax, labels=True):
    for x0, x1, lab in ((2002.25, 2011.25, "Reference period"), (2021.25, 2026.25, "Recent\\nperiod")):
        ax.axvspan(x0, x1, color="#EFEDE9", zorder=0, lw=0)
        if labels:
            ax.text((x0 + x1) / 2, ymax - 0.8, lab.replace("\\n", "\n"), ha="center", va="top", fontsize=5.6, color=MUTED, linespacing=0.95)
    ax.axvspan(2017.5, 2018.4, color="none", hatch="////", ec="#C9C6BF", lw=0, zorder=0)


def panel_lines(ax, ts, bottom_labels=False):
    years = np.arange(2002, 2027)
    g = ts[ts.geography.eq("Global")].set_index("year").reindex(years)
    x = years + 0.5
    x[0] = 2002 + 0.625; x[-1] = 2026.125          # 2002 from April, 2026 Jan-Mar only
    ax.fill_between(x, g.q25_anomaly_cm, g.q75_anomaly_cm, color="#D9DED9", lw=0, zorder=1)
    ax.plot(x, g.median_anomaly_cm, color=INK, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
    handles = [Line2D([], [], color=INK, lw=1.0, ls=(0, (3, 1.5)), label="Global median"),
               Patch(facecolor="#D9DED9", label="Global middle half")]
    for c, (col, lw) in CONT.items():
        z = ts[ts.geography.eq(c)].set_index("year").reindex(years)
        ax.plot(x, z.median_anomaly_cm, color=col, lw=lw, zorder=5 if c == "Europe" else 3, solid_capstyle="round")
        handles.append(Line2D([], [], color=col, lw=lw, label=c))
    ax.axhline(0, color=MUTED, lw=0.5, zorder=2)
    ax.set_xlim(2002, 2026.5); ax.set_ylim(-12, 12)
    periods(ax, -12, 12)
    ax.yaxis.set_major_locator(MultipleLocator(5)); ax.yaxis.set_minor_locator(MultipleLocator(2.5))
    ax.xaxis.set_major_locator(MultipleLocator(4)); ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(labelbottom=bottom_labels, top=True, right=True, which="both")
    ax.set_ylabel("Storage anomaly (cm)")
    return handles


def panel_stripes(ax, axr, ts, ag):
    years = np.arange(2002, 2027)
    cty = ag[ag.geography_type.eq("country")].sort_values("median_anomaly_2021_2025_cm")
    names = cty.geography.tolist()
    M = np.full((len(names), len(years)), np.nan)
    for i, c in enumerate(names):
        z = ts[ts.geography.eq(c)].set_index("year").reindex(years).median_anomaly_cm.to_numpy()
        M[i] = z
    edges = np.r_[2002.25, np.arange(2003, 2027), 2026.25]
    ax.pcolormesh(edges, np.arange(len(names) + 1), M, cmap=CMAP, norm=NORM, edgecolors="white", linewidth=0.15, rasterized=True)
    ax.set_ylim(len(names), 0)
    ax.set_yticks(np.arange(len(names)) + 0.5, [SHORT.get(n, n) for n in names], fontsize=6.4)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xlim(2002, 2026.5)
    ax.xaxis.set_major_locator(MultipleLocator(4)); ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(axis="x", top=False, which="both")
    for sp in ax.spines.values():
        sp.set_visible(False)
    for x0 in (2011.25, 2021.25):
        ax.axvline(x0, color=INK, lw=0.5, ls=(0, (2, 1.5)))
    ax.set_xlabel("Year")
    # right column: % trend decline / % lower recent storage
    axr.set_xlim(0, 1); axr.set_ylim(len(names), 0); axr.axis("off")
    axr.text(0.0, -0.4, "Trend | Lower (%)", fontsize=6.0, color=MUTED, ha="left", va="bottom")
    for i, (_, r) in enumerate(cty.iterrows()):
        t, l = r.trend_decline_percent, r.lower_recent_storage_percent
        col = "#B5603F" if abs(t - l) >= 20 else INK
        axr.text(0.0, i + 0.5, f"{t:3.0f} | {l:3.0f}", fontsize=6.0, va="center", ha="left", color=col, family="serif")


# ============================================================================ redesigned panels (Nov 2026)
# storage anomaly: brown = below the 2002-2011 reference, slate blue = above (24 November 2026; kept apart from the
# category colours so that "lower storage" teal is not read as "wetter")
RUST, TEAL = "#8C5A2B", "#4A6F96"
ROWS_D = ["Global", "Europe", "South America", "Asia", "North America", "Oceania", "Africa"]
CONTINENT_OF = {
    "United States": "North America", "Canada": "North America", "Mexico": "North America",
    "Brazil": "South America", "Argentina": "South America", "Chile": "South America",
    "China": "Asia", "India": "Asia", "Japan": "Asia", "Indonesia": "Asia", "Turkey": "Asia",
    "Australia": "Oceania", "New Zealand": "Oceania",
}                                                   # every other country in the table is in Europe
TAG = {"Europe": "#2F6661", "Asia": "#8A5A8C", "North America": "#35658A", "South America": "#7FB0AA",
       "Oceania": "#D9BFD6", "Africa": "#D2A869"}


def _year_x(years):
    x = years + 0.5
    x = x.astype(float); x[0] = 2002 + 0.625; x[-1] = 2026.125
    w = np.full(len(years), 0.78); w[0] = 0.55; w[-1] = 0.2
    return x, w


def panel_anomaly_rows(fig, rect, ts, ag):
    """(d) one small bar row per region: yearly median storage anomaly, rust below the reference, teal above."""
    x0, y0, w, h = rect
    years = np.arange(2002, 2027)
    xs, ws = _year_x(years)
    n = len(ROWS_D); rh = h / n
    axes = []
    for i, g in enumerate(ROWS_D):
        ax = fig.add_axes([x0, y0 + h - (i + 1) * rh, w, rh * 0.86])
        z = ts[ts.geography.eq(g)].set_index("year").reindex(years).median_anomaly_cm.to_numpy()
        for a0, a1 in ((2002.25, 2011.25), (2021.25, 2026.25)):
            ax.axvspan(a0, a1, color="#EFEDE9", lw=0, zorder=0)
        ax.bar(xs, z, width=ws, color=np.where(z < 0, RUST, TEAL), lw=0, zorder=3)
        ax.axhline(0, color=INK, lw=0.5, zorder=4)
        ax.set_xlim(2002, 2026.5); ax.set_ylim(-11, 11)
        ax.set_yticks([-10, 0, 10]); ax.set_yticklabels([])
        ax.tick_params(axis="y", which="both", length=1.8, right=False, left=True)
        ax.xaxis.set_major_locator(MultipleLocator(4)); ax.xaxis.set_minor_locator(MultipleLocator(1))
        last = i == n - 1
        ax.tick_params(axis="x", which="both", top=False, bottom=last, labelbottom=last,
                       length=2 if last else 0, direction="out")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_linewidth(0.6); ax.spines["bottom"].set_visible(False)
        ax.text(-0.04, 0.5, SHORT.get(g, g).replace("North America", "N. America").replace("South America", "S. America"),
                transform=ax.transAxes, ha="right", va="center", fontsize=6.6,
                fontweight="bold" if g == "Global" else "normal")
        v = float(ag[ag.geography.eq(g)].median_anomaly_2021_2025_cm.iloc[0])
        ax.text(1.02, 0.5, f"{v:+.1f}", transform=ax.transAxes, ha="left", va="center", fontsize=6.6,
                color=INK, fontweight="bold")
        axes.append(ax)
    axes[0].text(1.02, 1.12, "2021–25", transform=axes[0].transAxes, ha="left", va="bottom", fontsize=5.8, color=MUTED)
    axes[-1].set_xlabel("Year")
    axes[0].text(2006.75, 9.5, "Reference", ha="center", va="top", fontsize=5.6, color=MUTED)
    axes[0].text(2023.75, 9.5, "Recent", ha="center", va="top", fontsize=5.6, color=MUTED)
    return axes


def panel_stripes_bars(ax, axr, ts, ag):
    """(e) country stripes with a continent tag, and a bar of the share of facilities with lower recent storage."""
    years = np.arange(2002, 2027)
    cty = ag[ag.geography_type.eq("country")].sort_values("median_anomaly_2021_2025_cm")
    names = cty.geography.tolist(); n = len(names)
    M = np.array([ts[ts.geography.eq(c)].set_index("year").reindex(years).median_anomaly_cm.to_numpy() for c in names])
    edges = np.r_[2002.25, np.arange(2003, 2027), 2026.25]
    ax.pcolormesh(edges, np.arange(n + 1), M, cmap=CMAP, norm=NORM, edgecolors="white", linewidth=0.25, rasterized=True)
    ax.set_ylim(n, 0); ax.set_xlim(2001.4, 2026.5)
    for i, c in enumerate(names):                                  # continent tag
        ax.add_patch(Rectangle((2001.55, i + 0.18), 0.55, 0.64, color=TAG[CONTINENT_OF.get(c, "Europe")], lw=0,
                               clip_on=False))
    ax.set_yticks(np.arange(n) + 0.5, [SHORT.get(c, c) for c in names], fontsize=6.4)
    ax.tick_params(axis="y", length=0, pad=1.5, right=False)
    ax.xaxis.set_major_locator(MultipleLocator(4)); ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(axis="x", top=False, which="both", length=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xv in (2011.25, 2021.25):
        ax.axvline(xv, color=INK, lw=0.5, ls=(0, (2, 1.5)))
    ax.set_xlabel("Year")
    v = cty.lower_recent_storage_percent.to_numpy()
    axr.barh(np.arange(n) + 0.5, v, height=0.68, color="#4F8D86",
             lw=0, zorder=3)
    axr.set_ylim(n, 0); axr.set_xlim(0, 100)
    axr.set_xticks([0, 50, 100]); axr.set_yticks([])
    axr.tick_params(axis="x", top=False, length=2, labelsize=6.0)
    axr.grid(axis="x", color=GRID, lw=0.5); axr.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        axr.spines[sp].set_visible(False)
    axr.set_xlabel("Lower recent\nstorage (%)", fontsize=6.6)
    return names
