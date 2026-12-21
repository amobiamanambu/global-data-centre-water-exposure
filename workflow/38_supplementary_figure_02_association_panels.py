# Helper module for Supplementary Fig. S2 (d, e). Formerly figure_S04_robustness.py; its panels c and d are kept below but are not used in Supplementary Fig. 2 (coordinate precision and reported capacity are given in the Supplementary Tables).
#!/usr/bin/env python3
"""Association panels for Supplementary Figure 2 (d, e). The four panels below are those of the former Supplementary
Figure 4; only the association panels (a, b) are used in the current figure.

(a) Odds ratio for storage decline given high stress across spatial block-bootstrap schemes: thin grey lines
    are the nine block origins, the dark line their median 95 % interval, the rust diamond the point estimate.
(b) The same association from spatially clustered logistic models: unadjusted, adjusted for climate and
    aridity, and adjusted for climate plus country.
(c) Share of facilities in high stress, storage decline and compound areas by coordinate precision class,
    with Wilson 95 % intervals.
(d) The same shares for facilities with reported capacity, equal weight and capacity weighted.

Reads figure_S02_trend_sensitivity_odds_ratios.csv (former figure_S04_robustness.csv; rows with panel "a" and "b" feed S2 d and e; the "panel" column says which
panel each row feeds). CHE house style, mineral palette. Exports PDF, SVG and 600 dpi PNG and pops the figure
up (--no-show saves only).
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

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S02_trend_sensitivity"
MM = 1 / 25.4
W_MM, H_MM = 183.0, 66.0

# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
INK, MAIN, SECOND, LIGHT = "#1F2423", "#2F6661", "#4F8D86", "#A9CCC7"
ACCENT, MUTED, GRID, PALE, OTHER = "#A8321F", "#5E6663", "#E6E4DF", "#EFEDE9", "#E9E7E2"
SCHEMES = ["GRACE grid ID", "100 km equal-area block", "200 km equal-area block", "300 km equal-area block", "500 km equal-area block"]
SCHEME_LAB = ["GRACE cells", "100 km", "200 km", "300 km", "500 km"]
MODELS = ["raw intersection association", "climate and aridity proxy adjusted", "climate plus country adjusted"]
MODEL_LAB = ["Unadjusted", "Climate +\naridity", "Climate +\ncountry"]
ENDPOINTS = ["High stress", "Storage decline", "Compound"]
XLAB = ["High\nstress", "Storage\ndecline", "Compound"]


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
               fontsize=6.3, handlelength=1.4, handleheight=0.9, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.3, borderaxespad=0.0, borderpad=0.0)


def _or_axis(ax, xlabel):
    ax.axvline(1, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set_xlim(0.5, 4.5); ax.xaxis.set_major_locator(MultipleLocator(1)); ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.set_xlabel(xlabel); ax.tick_params(axis="y", length=0, right=False, pad=3); grid(ax, "x")


WHITE = dict(boxstyle="square,pad=0.08", fc="white", ec="none")


# ------------------------------------------------------------------ (a) block-bootstrap odds ratios
def panel_a(ax, d):
    b = d[d.panel.eq("a")]
    for yi, sch in enumerate(SCHEMES):
        q = b[b.scheme.eq(sch)].reset_index(drop=True)
        offs = np.linspace(-0.22, 0.22, len(q)) if len(q) > 1 else [0.0]
        for o, (_, r) in zip(offs, q.iterrows()):
            ax.plot([r.or_ci_low, r.or_ci_high], [yi + o, yi + o], color=OTHER, lw=0.8, zorder=2)
        lo, hi = q.or_ci_low.median(), q.or_ci_high.median()
        ax.plot([lo, hi], [yi, yi], color=MAIN, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.scatter([q.odds_ratio_point.median()], [yi], s=28, marker="D", color=ACCENT, edgecolor="white", lw=0.6, zorder=5)
        ax.text(lo - 0.06, yi, f"{lo:.2f}", ha="right", va="center", fontsize=5.8, zorder=6, bbox=WHITE)
        ax.text(hi + 0.06, yi, f"{hi:.2f}", ha="left", va="center", fontsize=5.8, zorder=6)
    ax.set_yticks(range(5), SCHEME_LAB); ax.set_ylim(4.6, -0.6)
    _or_axis(ax, "Odds ratio, decline given high stress")
    pt = float(b.odds_ratio_point.median())
    return [Line2D([], [], color=MAIN, lw=2.2, label="Median 95% interval"),
            Line2D([], [], color=OTHER, lw=0.8, label="Each block origin"),
            Line2D([], [], ls="none", marker="D", color=ACCENT, mec="white", ms=4.5, label=f"Point estimate ({pt:.2f})")]


# ------------------------------------------------------------------ (b) covariate-adjusted odds ratios
def panel_b(ax, d):
    m = d[d.panel.eq("b")].set_index("model").loc[MODELS]
    y = np.arange(len(m))
    ax.hlines(y, m.ci95_low, m.ci95_high, color=MAIN, lw=2.2, zorder=3)
    ax.scatter(m.odds_ratio, y, s=28, color=ACCENT, edgecolor="white", lw=0.6, zorder=5)
    for yi, (_, r) in zip(y, m.iterrows()):
        ax.text(r.ci95_low - 0.06, yi, f"{r.ci95_low:.2f}", ha="right", va="center", fontsize=5.8, zorder=6, bbox=WHITE)
        ax.text(r.ci95_high + 0.06, yi, f"{r.ci95_high:.2f}", ha="left", va="center", fontsize=5.8)
        ax.text(r.odds_ratio, yi - 0.2, f"{r.odds_ratio:.2f}", ha="center", va="bottom", fontsize=5.8, color=INK, fontweight="bold")
    ax.set_yticks(y, MODEL_LAB); ax.set_ylim(len(m) - 0.4, -0.6)
    _or_axis(ax, "Spatially clustered odds ratio")
    return [Line2D([], [], color=MAIN, lw=2.2, label="95% interval"),
            Line2D([], [], ls="none", marker="o", color=ACCENT, mec="white", ms=4.5, label="Odds ratio")]


# ------------------------------------------------------------------ (c), (d) grouped share bars
def grouped(ax, series, colors, labels, with_ci):
    x = np.arange(3); w = 0.34
    for k, (s, col) in enumerate(zip(series, colors)):
        v = s.loc[ENDPOINTS]; xp = x + (k - 0.5) * (w + 0.02)
        ax.bar(xp, v.estimate_percent, width=w, color=col, edgecolor="black", lw=0.45, zorder=3)
        if with_ci[k]:
            ax.errorbar(xp, v.estimate_percent, yerr=[v.estimate_percent - v.ci95_low, v.ci95_high - v.estimate_percent],
                        fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4)
            top = v.ci95_high
        else:
            top = v.estimate_percent
        for xi, (vi, ti) in enumerate(zip(v.estimate_percent, top)):
            ax.text(xp[xi], ti + 1.0, f"{vi:.1f}", ha="center", va="bottom", fontsize=5.8, zorder=6)
    ax.set_xticks(x, XLAB, fontsize=6.4); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 52); ax.yaxis.set_major_locator(MultipleLocator(10)); ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_ylabel("Share of facilities (%)"); grid(ax, "y")
    return [Patch(facecolor=c, edgecolor="black", lw=0.45, label=l) for c, l in zip(colors, labels)]


def panel_c(ax, d):
    cp = d[d.panel.eq("c")]
    return grouped(ax, [cp[cp.coordinate_class.eq(c)].set_index("endpoint") for c in ("Facility-scale", "Approximate site")],
                   [MAIN, SECOND], ["Facility-scale coordinates", "Approximate site coordinates"], [True, True])


def panel_d(ax, d):
    cw = d[d.panel.eq("d")]; n = int(cw.n_facilities.iloc[0])
    return grouped(ax, [cw[cw.weighting.eq(w_)].set_index("endpoint") for w_ in ("Facilities with reported capacity", "Reported-capacity weighted")],
                   [SECOND, ACCENT], [f"Equal facility weight (n = {n:,})", "Weighted by reported capacity"], [True, False])


# ------------------------------------------------------------------ S2 (d), (e): grouped bound bars
BAR_LO, BAR_PT, BAR_HI = "#A9CCC7", ACCENT, MAIN


def _bound_bars(ax, rows, labels):
    """Three bars per group: lower 95% bound, odds ratio, upper 95% bound. Whiskers on the bound bars give the
    range across block origins where there is more than one origin. Dashed line = no association (odds ratio 1)."""
    w = 0.26
    for i, r in enumerate(rows):
        for k, (key_, col) in enumerate((("lo", BAR_LO), ("pt", BAR_PT), ("hi", BAR_HI))):
            x = i + (k - 1) * (w + 0.02)
            ax.bar(x, r[key_], width=w, color=col, edgecolor="black", lw=0.4, zorder=3)
            rng = r.get(key_ + "_rng")
            if rng is not None:
                ax.errorbar(x, r[key_], yerr=[[r[key_] - rng[0]], [rng[1] - r[key_]]], fmt="none", ecolor=INK,
                            elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=4)
    ax.axhline(1, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=5)
    ax.set_xticks(range(len(rows)), labels, linespacing=1.0); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 4); ax.yaxis.set_major_locator(MultipleLocator(1)); ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    grid(ax, "y")


def bars_block(ax, d):
    b = d[d.panel.eq("a")]
    rows = []
    for sch in SCHEMES:
        q = b[b.scheme.eq(sch)]
        r = dict(lo=q.or_ci_low.median(), pt=q.odds_ratio_point.median(), hi=q.or_ci_high.median())
        if len(q) > 1:
            r["lo_rng"] = (q.or_ci_low.min(), q.or_ci_low.max()); r["hi_rng"] = (q.or_ci_high.min(), q.or_ci_high.max())
        rows.append(r)
    _bound_bars(ax, rows, ["GRACE\ncells", "100 km\nblocks", "200 km\nblocks", "300 km\nblocks", "500 km\nblocks"])
    ax.set_ylabel("Odds ratio, decline given high stress")
    ax.set_xlabel("Spatial block-bootstrap unit")


def bars_models(ax, d):
    m = d[d.panel.eq("b")].set_index("model").loc[MODELS]
    rows = [dict(lo=r.ci95_low, pt=r.odds_ratio, hi=r.ci95_high) for _, r in m.iterrows()]
    _bound_bars(ax, rows, ["Unadjusted", "Climate +\naridity", "Climate +\ncountry"])
    ax.set_ylabel("Spatially clustered odds ratio")
    ax.set_xlabel("Logistic model")


def radial_d(ax, d):
    import figure_S02_diagnostics_panels as DG
    b = d[d.panel.eq("a")]
    rows = [b[b.scheme.eq(s)][["or_ci_low", "or_ci_high"]].to_numpy() for s in SCHEMES]
    DG.radial(ax, rows, float(b.odds_ratio_point.median()), 3.8, [3], "{:.2f}", "", null=1, centre="odds ratio")


def bound_key(ranges=True):
    return [Patch(facecolor=BAR_LO, edgecolor="black", lw=0.4, label="Lower 95% bound"),
            Patch(facecolor=BAR_PT, edgecolor="black", lw=0.4, label="Odds ratio"),
            Patch(facecolor=BAR_HI, edgecolor="black", lw=0.4, label="Upper 95% bound"),
            *([Line2D([], [], ls="none", marker="|", ms=7, mew=0.8, color=INK, label="Range across block origins")] if ranges else []),
            Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label="No association (1)")]


def plot(data: Path, output: Path) -> plt.Figure:
    set_style()
    d = pd.read_csv(data)
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    a = fig.add_axes([0.075, 0.30, 0.185, 0.64])
    b = fig.add_axes([0.335, 0.30, 0.165, 0.64])
    c = fig.add_axes([0.565, 0.30, 0.185, 0.64])
    dd = fig.add_axes([0.805, 0.30, 0.185, 0.64])
    ha, hb, hc, hd = panel_a(a, d), panel_b(b, d), panel_c(c, d), panel_d(dd, d)
    for ax, L in ((a, "a"), (b, "b"), (c, "c"), (dd, "d")): letter(ax, L)
    for ax, h in ((a, ha), (b, hb), (c, hc), (dd, hd)): key(fig, ax, h)

    output.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(ext), **kw)
    print(f"Saved {output.stem}.pdf, .svg and .png (600 dpi) in {output.parent}")
    return fig


def main():
    ap = argparse.ArgumentParser(description="Association panels of Supplementary Figure 2, drawn on their own for checking.")
    ap.add_argument("--data", type=Path, default=HERE / "figure_S02_trend_sensitivity_odds_ratios.csv")
    ap.add_argument("--output", type=Path, default=HERE / "figure_S02_association_standalone.png")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    fig = plot(args.data, args.output)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
