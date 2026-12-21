# Helper module for Supplementary Fig. S2 (a-c). Formerly figure_S03_product_spatial_diagnostics.py; its panel d was dropped.
#!/usr/bin/env python3
"""Diagnostic panels for Supplementary Figure S2 (trend-based sensitivity; CHE house style).
All panels use the earlier 2002-2026 trend definition; they are not the primary lower-recent-storage measure.

(a) Twelve GRACE product / period / estimator specifications: share of facilities with significant decline
    against share in compound areas; the "at least two products" ensemble is the diamond.
(b) Exact product intersections: all facilities (grey) with the high-stress subset in colour
    (mid green: fewer than two products; rust: two or more, i.e. compound).
(c) 95 % block-bootstrap intervals for compound exposure by spatial unit (thin grey: each block origin;
    thick: median across origins; open circle: point estimate).
(d) Interval width against effective spatial units, by scheme (kept here; not used in Supplementary Fig. 2).

Reads figure_S02_trend_sensitivity_diagnostics.csv (former figure_S03_product_spatial_diagnostics.csv). Exports PDF, SVG, 1200 dpi PNG and pops the figure up
(use --no-show to save only).
"""
from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S02_trend_sensitivity"
MM = 1 / 25.4
W_MM, H_MM = 180.0, 80.0
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]   # keeps lines from running through numbers

# paper-wide colours (24 November 2026): lower storage + high stress = brick red #A8321F, lower storage = teal #4F8D86,
# high stress = sand #E2BD82 (dark #B8893D for lines), neither = #E9E7E2, population = plum; in-graph text black
INK, MAIN, SECOND, LIGHT = "#1F2423", "#2F6661", "#4F8D86", "#A9CCC7"
ACCENT, MUTED, GRID, PALE, OTHER = "#A8321F", "#5E6663", "#E6E4DF", "#EFEDE9", "#E9E7E2"
TRAJ_COL = {"CSR full": "#D2A869", "CSR common": "#B8893D", "GSFC common": "#4F8D86", "JPL common": "#2F6661"}   # products
TRAJ_LAB = {"CSR full": "CSR full", "CSR common": "CSR common", "GSFC common": "GSFC", "JPL common": "JPL"}
EST_MK = {"OLS": "o", "seasonal HAC12": "s", "seasonal HAC24": "^"}
SCHEMES = ["GRACE grid ID", "100 km equal-area block", "200 km equal-area block", "300 km equal-area block", "500 km equal-area block"]
SCHEME_LAB = ["GRACE cells", "100 km", "200 km", "300 km", "500 km"]
SCHEME_COL = {"GRACE grid ID": "#B8893D", "100 km equal-area block": "#2F6661", "200 km equal-area block": "#4F8D86",
              "300 km equal-area block": "#7FB0AA", "500 km equal-area block": "#A9CCC7"}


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


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def letter(ax, s):
    ax.text(0.0, 1.03, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")


def key(fig, ax, handles, ncol=1, drop=0.15, fontsize=6.6):
    box = ax.get_position()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(box.x0 - 0.004, box.y0 - drop), ncol=ncol,
               fontsize=fontsize, handlelength=1.5, handleheight=0.9, handletextpad=0.4, columnspacing=1.0,
               labelspacing=0.32, borderaxespad=0.0, borderpad=0.0)


# ------------------------------------------------------------------ (a) specifications
def _mix(hex_col, f):
    """Blend a colour toward white by fraction f (0 = colour, 1 = white)."""
    r, g, b = (int(hex_col[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(int(v + (255 - v) * f) for v in (r, g, b))


def panel_a(ax, d):
    """Grouped bars: compound share for each product/period (groups) and estimator (bars in a group)."""
    m = d[d.record_type.eq("grace_model")].copy()
    traj_order = ["CSR full", "CSR common", "GSFC common", "JPL common"]
    est_order = ["OLS", "seasonal HAC12", "seasonal HAC24"]
    shade = {"OLS": 0.0, "seasonal HAC12": 0.35, "seasonal HAC24": 0.6}
    w = 0.26
    for i, traj in enumerate(traj_order):
        for k, est in enumerate(est_order):
            r = m[m.trajectory.eq(traj) & m.estimator.eq(est)].iloc[0]
            col = _mix(TRAJ_COL[traj], shade[est]) if TRAJ_COL[traj] != LIGHT else _mix(SECOND, 0.25 + shade[est] * 0.9)
            x = i + (k - 1) * (w + 0.02)
            ax.bar(x, r.compound_percent, width=w, color=col, edgecolor="black", lw=0.4, zorder=3)
    c = d[d.record_type.eq("product_combination")]
    tot = c.entities.sum(); maj = c[c.products_agreeing.ge(2)]
    ey = 100 * maj.high_stress_entities.sum() / tot
    ax.set_xticks(range(4), ["CSR\nfull", "CSR\ncommon", "GSFC", "JPL"], fontsize=6.4, linespacing=1.0); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(0, 27); ax.yaxis.set_major_locator(MultipleLocator(5)); ax.yaxis.set_minor_locator(MultipleLocator(2.5))
    ax.set_ylabel("Trend-based compound facilities (%)")
    grid(ax, "y")
    return [Patch(facecolor=_mix(INK, shade[e]), edgecolor="black", lw=0.4, label=l) for e, l in zip(est_order, ["OLS", "Seasonal HAC12", "Seasonal HAC24"])]


# ------------------------------------------------------------------ (b) exact intersections
def panel_b(ax, d):
    order = ["No product", "CSR", "GSFC", "JPL", "CSR+GSFC", "CSR+JPL", "GSFC+JPL", "CSR+GSFC+JPL"]
    q = d[d.record_type.eq("product_combination")].set_index("combination").loc[order].reset_index()
    x = np.arange(len(q))
    ax.bar(x, q.entities, width=0.8, color=OTHER, edgecolor="black", lw=0.4, zorder=3)
    cols = [ACCENT if n >= 2 else SECOND for n in q.products_agreeing]
    ax.bar(x, q.high_stress_entities, width=0.8, color=cols, edgecolor="black", lw=0.4, zorder=4)
    for xi, (_, r) in zip(x, q.iterrows()):
        ax.text(xi, r.entities + 70, f"{int(r.entities):,}", ha="center", va="bottom", fontsize=5.8, zorder=6)
        if r.high_stress_entities >= 400:
            ax.text(xi, r.high_stress_entities / 2, f"{int(r.high_stress_entities):,}", ha="center", va="center", fontsize=5.0, color="white", rotation=90, zorder=6)
    ax.set_xticks(x, ["None", "C", "G", "J", "C+G", "C+J", "G+J", "All 3"], fontsize=6.1); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(q) - 0.4)
    ax.set_ylim(0, 5200); ax.yaxis.set_major_locator(MultipleLocator(1000)); ax.yaxis.set_minor_locator(MultipleLocator(500))
    ax.set_yticks([0, 1000, 2000, 3000, 4000, 5000], ["0", "1,000", "2,000", "3,000", "4,000", "5,000"])
    ax.set_xlabel("Products indicating significant decline"); ax.set_ylabel("Facilities")
    grid(ax, "y")
    return [Patch(facecolor=OTHER, edgecolor="black", lw=0.4, label="All facilities"),
            Patch(facecolor=SECOND, edgecolor="black", lw=0.4, label="High stress, fewer than two products"),
            Patch(facecolor=ACCENT, edgecolor="black", lw=0.4, label="Trend-based compound (two or more)")]


# ------------------------------------------------------------------ (c) block-bootstrap intervals
def panel_c(ax, d):
    b = d[d.record_type.eq("block_origin")].copy()
    pt = float(b.compound_point_percent.median())
    for yi, sch in enumerate(SCHEMES):
        rows = b[b.scheme.eq(sch)].reset_index(drop=True)
        offs = np.linspace(-0.22, 0.22, len(rows)) if len(rows) > 1 else [0.0]
        for off, (_, r) in zip(offs, rows.iterrows()):
            ax.plot([r.compound_ci_low, r.compound_ci_high], [yi + off, yi + off], color=OTHER, lw=0.8, zorder=2)
        lo, hi = rows.compound_ci_low.median(), rows.compound_ci_high.median()
        ax.plot([lo, hi], [yi, yi], color=MAIN, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.scatter([pt], [yi], s=26, facecolor="white", edgecolor=ACCENT, lw=1.2, zorder=4)
        ax.text(rows.compound_ci_low.min() - 0.35, yi, f"{lo:.1f}", ha="right", va="center", fontsize=6.0, zorder=5)
        ax.text(rows.compound_ci_high.max() + 0.35, yi, f"{hi:.1f}", ha="left", va="center", fontsize=6.0, zorder=5)
    ax.axvline(pt, color=ACCENT, ls=(0, (4, 2)), lw=0.8, zorder=1)
    ax.set_yticks(range(5), SCHEME_LAB); ax.set_ylim(4.6, -0.6); ax.tick_params(axis="y", length=0, right=False, pad=3)
    ax.set_xlim(9, 31); ax.xaxis.set_major_locator(MultipleLocator(5)); ax.xaxis.set_minor_locator(MultipleLocator(2.5))
    ax.set_xlabel("Compound exposure,\n95% interval (%)")
    grid(ax, "x")
    return [Line2D([], [], color=MAIN, lw=2.2, label="Median across block origins"),
            Line2D([], [], color=OTHER, lw=0.8, label="Each block origin"),
            Line2D([], [], ls=(0, (4, 2)), marker="o", color=ACCENT, mfc="white", mec=ACCENT, mew=1.2, ms=4.5, lw=0.8, label=f"Point estimate ({pt:.1f}%)")]


# ------------------------------------------------------------------ (d) width vs effective units
def panel_d(ax, d):
    """Interval width by spatial unit, same rows as (c): bar = median across block origins, dots = each origin;
    the median number of effective spatial units is written at the right of each row."""
    b = d[d.record_type.eq("block_origin")].copy()
    rng = np.random.default_rng(3)
    for yi, sch in enumerate(SCHEMES):
        g = b[b.scheme.eq(sch)]
        med = g.compound_ci_width.median()
        ax.barh(yi, med, height=0.56, color=SCHEME_COL[sch], edgecolor="black", lw=0.4, zorder=3)
        if len(g) > 1:
            ax.scatter(g.compound_ci_width, yi + rng.uniform(-0.14, 0.14, len(g)), s=7, color="white",
                       edgecolor=INK, lw=0.5, zorder=4)
        ax.text(1.04, yi, f"{g.effective_units.median():,.0f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.0)
    ax.text(1.04, -0.75, "Units", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.0,
            fontstyle="italic")
    ax.set_yticks(range(5), [""] * 5); ax.set_ylim(4.6, -0.6); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 14); ax.xaxis.set_major_locator(MultipleLocator(4)); ax.xaxis.set_minor_locator(MultipleLocator(2))
    ax.set_xlabel("95% interval\nwidth (points)")
    grid(ax, "x")
    return [Patch(facecolor=LIGHT, edgecolor="black", lw=0.4, label="Median across origins"),
            Line2D([], [], ls="none", marker="o", mfc="white", mec=INK, mew=0.5, ms=3.5, label="Each block origin"),
            Line2D([], [], ls="none", label="Units: effective spatial units")]


# ------------------------------------------------------------------ radial bars (S2 c, d)
def radial(ax, rows, pt, top, rings, fmt, unit="", null=None, centre="estimate"):
    """One bar per block origin, grouped and coloured by block size. Full colour = lower 95% bound,
    pale = upper 95% bound; dashed rust ring = point estimate; dashed black ring = no association."""
    labs = ["GRACE cells", "100 km", "200 km", "300 km", "500 km"]
    # three empty slots at the top (one before, two after 0) hold the ring values; GRACE cells starts after them
    k = sum(len(r) for r in rows) + len(rows) + 2; th = 2 * np.pi * np.arange(k) / k; w = 2 * np.pi / k * 0.8; j = 2
    inner = 0.42 * top
    tt = np.linspace(0, 2 * np.pi, 400)
    mids = []
    for rr in rings:
        ax.plot(tt, np.full(400, rr), color=GRID, lw=0.5, zorder=1)
    for i, (sch, r) in enumerate(zip(SCHEMES, rows)):
        col = SCHEME_COL[sch]; j0 = j
        for lo, hi in r:
            ax.bar(th[j], hi, w, bottom=0, color=_mix(col, 0.5), ec="white", lw=0.25, zorder=3)
            ax.bar(th[j], lo, w, bottom=0, color=col, ec="white", lw=0.25, zorder=4); j += 1
        mids.append((th[j0:j].mean(), labs[i]))
        j += 1
    tg = th[0]                                               # empty sector at the top: ring values go here
    for rr in rings:
        ax.text(tg, rr, f"{rr:g}", ha="center", va="center", fontsize=6.4, fontweight="bold", color=MUTED, zorder=6)
    ax.plot(tt, np.full(400, pt), color=ACCENT, lw=0.9, ls=(0, (3, 1.5)), zorder=5)
    if null is not None:
        ax.plot(tt, np.full(400, null), color=INK, lw=0.7, ls=(0, (3, 1.5)), zorder=5)
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1); ax.set_rorigin(-inner); ax.set_ylim(0, top)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines["polar"].set_visible(False); ax.grid(False)
    for tm, lab in mids:
        if lab == "GRACE cells":                              # single short bar near the top: straight label
            ax.text(tm, top * 1.04, lab, ha="left", va="bottom", fontsize=6.6, fontweight="bold", zorder=6)
        else:
            curved(ax, lab, tm, top * 1.05, -inner)
    ax.text(0, -inner, f"{centre}\n{fmt.format(pt)}{unit}", ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.0)


def curved(ax, text, theta_c, r, r_centre, size=6.6):
    """Write text letter by letter along the circle at radius r, centred on angle theta_c (clockwise from north).
    Top half reads clockwise, bottom half is flipped so it still reads left to right."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    fig = ax.figure
    prop = FontProperties(family=plt.rcParams["font.family"], size=size, weight="bold")
    ttp = TextToPath()
    widths = [ttp.get_text_width_height_descent(ch, prop, ismath=False)[0] for ch in text]   # points
    c = ax.transData.transform((0, r_centre)); p = ax.transData.transform((0, r))
    r_in = np.hypot(*(p - c)) / fig.dpi
    ang = [w / 72 / r_in for w in widths]; total = sum(ang)
    bottom = np.pi / 2 < (theta_c % (2 * np.pi)) < 3 * np.pi / 2
    cum = 0.0
    for ch, a in zip(text, ang):
        t = theta_c - total / 2 + cum + a / 2 if not bottom else theta_c + total / 2 - cum - a / 2
        deg = np.degrees(t)
        ax.text(t, r, ch, rotation=(-deg if not bottom else 180 - deg), rotation_mode="anchor", ha="center", va="center",
                fontsize=size, fontweight="bold", zorder=6)
        cum += a


def radial_key(null=False):
    h = [Patch(facecolor=MUTED, label="Lower 95% bound\n(full colour)"), Patch(facecolor=_mix(MUTED, 0.5), label="Upper 95% bound\n(pale)"),
         Line2D([], [], color=ACCENT, lw=0.9, ls=(0, (3, 1.5)), label="Point estimate")]
    if null:
        h.append(Line2D([], [], color=INK, lw=0.7, ls=(0, (3, 1.5)), label="No association (1)"))
    return h


def radial_c(ax, d):
    b = d[d.record_type.eq("block_origin")]
    rows = [b[b.scheme.eq(s)][["compound_ci_low", "compound_ci_high"]].to_numpy() for s in SCHEMES]
    radial(ax, rows, float(b.compound_point_percent.median()), 28, [10, 25], "{:.1f}", "%")


def plot(data: Path, output: Path) -> plt.Figure:
    set_style()
    d = pd.read_csv(data)
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    mm = lambda x, y, w, h: [x / W_MM, y / H_MM, w / W_MM, h / H_MM]
    a = fig.add_axes(mm(11, 29, 33, 45))
    b = fig.add_axes(mm(58, 29, 38, 45))
    c = fig.add_axes(mm(114, 29, 27, 45))
    dd = fig.add_axes(mm(146, 29, 25, 45))
    ha = panel_a(a, d); hb = panel_b(b, d); hc = panel_c(c, d); hd = panel_d(dd, d)
    for ax, L in ((a, "a"), (b, "b"), (c, "c"), (dd, "d")): letter(ax, L)
    for ax, h, n in ((a, ha, 1), (b, hb, 1), (c, hc, 1), (dd, hd, 1)):
        key(fig, ax, h, ncol=n, drop=12.5 / H_MM, fontsize=6.3)

    output.parent.mkdir(parents=True, exist_ok=True)
    # This figure is a sensitivity analysis of the earlier trend definition, not the primary storage measure.
    kw = dict(dpi=1200, facecolor="white")
    for ext in (".pdf", ".svg", ".png"):
        fig.savefig(output.with_suffix(ext), **kw)
    print(f"Saved {output.stem}.pdf, .svg and .png (1200 dpi); {W_MM:.0f} x {H_MM:.0f} mm")
    return fig


def main():
    ap = argparse.ArgumentParser(description="Diagnostic panels of Supplementary Figure 2, drawn on their own for checking.")
    ap.add_argument("--data", type=Path, default=HERE / "figure_S02_trend_sensitivity_diagnostics.csv")
    ap.add_argument("--output", type=Path, default=HERE / "figure_S02_diagnostics_standalone.png")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    fig = plot(args.data, args.output)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
