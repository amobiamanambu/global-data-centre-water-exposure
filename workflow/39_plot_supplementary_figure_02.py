#!/usr/bin/env python3
"""Supplementary Figure S2: sensitivity of the 2002-2026 storage-trend classification
(the direction-of-change measure retained as ticks in Figure 1b and summarized in Figure 3d,e).

Merged on 7 November 2026 from the former Supplementary Figs. S2 (product maps), S3 (product and spatial
diagnostics) and S4 (trend diagnostics and capacity). Dropped: the product maps, interval-width panel,
coordinate-precision panel and capacity panel; capacity is reported in the Supplementary Tables.

(a) Trend-based compound share (significant decline + high annual stress) for each product, period and estimator;
    dashed = two or more of three products (primary trend rule).
(b) Facilities by the exact combination of products indicating significant decline; high-stress subset in colour.
(c) 95% spatial block-bootstrap intervals for the trend-based compound share by spatial unit.
(d) Odds ratio of storage decline given high stress across spatial block-bootstrap schemes: grouped bars of the
    lower 95% bound, the odds ratio and the upper 95% bound (median across block origins); whiskers = range across
    the nine block origins; dashed line = no association.
(e) The same association from spatially clustered logistic models, unadjusted and covariate adjusted (same bars).

Inputs (same folder): figure_S02_trend_sensitivity_diagnostics.csv (a-c), figure_S02_trend_sensitivity_odds_ratios.csv
(d, e; rows with panel = "a" and "b"), helper modules figure_S02_diagnostics_panels.py and figure_S02_odds_panels.py.
Run:  python figure_S02_trend_sensitivity.py            saves PDF, SVG and PNG (600 dpi), then shows it
      python figure_S02_trend_sensitivity.py --no-show
"""
import sys
import os
from pathlib import Path

import matplotlib

if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/supplementary/figure_S02_trend_sensitivity"
sys.path.insert(0, str(HERE))
import figure_S02_diagnostics_panels as D  # noqa: E402
import figure_S02_odds_panels as O  # noqa: E402

MM = 1 / 25.4
W, H = 180.0, 135.0
box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
LEG = dict(loc="lower left", fontsize=6.3, handlelength=1.4, handleheight=0.9, handletextpad=0.4, columnspacing=1.1,
           labelspacing=0.3, borderaxespad=0.0, borderpad=0.0, frameon=False)


GAP = 3.5                                                # white space between every pair of panels (mm)


def build(r1, dg, od):
    fig = plt.figure(figsize=(W * MM, H * MM))
    h1 = 42.0                                            # row 1 (a-c)
    r2, h2 = 15.0, 42.0                                  # row 2 (d, e)
    a = fig.add_axes(box(12, r1, 40, h1))
    b = fig.add_axes(box(64, r1, 46, h1))
    c = fig.add_axes(box(126, r1 - 5, 50, 50), projection="polar")
    d = fig.add_axes(box(12, r2 - 5, 50, 50), projection="polar")   # same size as c
    e = fig.add_axes(box(110, r2, 62, h2))               # d-e gap closed by 2 mm (right edge kept)
    ha = D.panel_a(a, dg); hb = D.panel_b(b, dg)
    D.radial_c(c, dg); O.radial_d(d, od); O.bars_models(e, od)
    # row 1: 2 mm of white space between a and b and between b and c, measured on the drawn labels;
    # a keeps its left edge, c stays where it is, a and b share the freed width (40:46)
    fig.canvas.draw(); rr = fig.canvas.get_renderer(); px = 25.4 / fig.dpi
    def over(ax):
        bb = ax.get_tightbbox(rr); p_ = ax.get_position()
        return p_.x0 * W - bb.x0 * px, bb.x1 * px - p_.x1 * W
    (_, a_ro), (b_lo, b_ro) = over(a), over(b)
    c_lo = c.get_position().x0 * W - min(t.get_window_extent(rr).x0 for t in c.patches + c.texts) * px   # c's drawn bars and labels
    gap = GAP
    free = (126 - c_lo - gap - b_ro) - 12 - a_ro - gap - b_lo
    wa, wb = free * 40 / 86, free * 46 / 86
    a.set_position(box(12, r1, wa, h1))
    b.set_position(box(12 + wa + a_ro + gap + b_lo, r1, wb, h1))
    # row 1 keys sit on the frame tops at one baseline; c's key is below its circle
    t1 = (r1 + h1) / H
    for ax, h in ((a, ha), (b, hb)):
        fig.legend(handles=h, bbox_to_anchor=(ax.get_position().x0, t1 + 1.2 / H), ncol=1, **LEG)
    t2 = (r2 + h2) / H
    # c and d share one key (same encoding), placed under d
    # c and d key sits in the space between d and e, centred on the circle's height
    kd = fig.legend(handles=D.radial_key(null=True), bbox_to_anchor=(65 / W, (r2 - 5 + 23) / H), ncol=1,
                    **{**LEG, "loc": "center left", "labelspacing": 0.7})
    # d-e: 2 mm from the right edge of d's key to e's axis title; e keeps its right edge
    fig.canvas.draw()
    k_right = kd.get_window_extent(rr).x1 * px
    e_lo, _ = over(e)
    e_x0 = k_right + GAP + e_lo
    e.set_position(box(e_x0, r2, 172 - e_x0, h2))
    fig.legend(handles=O.bound_key(ranges=False), bbox_to_anchor=(e.get_position().x0, t2 + 1.2 / H), ncol=2, **LEG)   # e's key above, like a and b
    for x, L, t in ((a.get_position().x0, "a", t1), (b.get_position().x0, "b", t1), (126 / W, "c", t1),
                    (a.get_position().x0, "d", t2), (e.get_position().x0, "e", t2)):
        fig.text(x, t + (11.0 if t == t1 else 9.0) / H, f"({L})", fontsize=9, fontweight="bold", ha="left", va="bottom")
    # vertical white space between the lowest drawn item of row 1 and the highest of row 2
    fig.canvas.draw()
    lo1 = min([a.get_tightbbox(rr).y0, b.get_tightbbox(rr).y0] + [t.get_window_extent(rr).y0 for t in c.patches + c.texts]) * px
    row2 = [t for t in fig.texts if t.get_text() in ("(d)", "(e)")] + [fig.legends[-1]] + d.texts
    hi2 = max(t.get_window_extent(rr).y1 for t in row2) * px
    return fig, lo1 - hi2


def main():
    global H
    D.set_style()
    dg = pd.read_csv(HERE / "figure_S02_trend_sensitivity_diagnostics.csv")
    od = pd.read_csv(HERE / "figure_S02_trend_sensitivity_odds_ratios.csv")
    r1 = 79.0
    fig, vgap = build(r1, dg, od)
    shift = vgap - GAP                                   # move row 1 down so the row gap is also GAP
    plt.close(fig); H -= shift; r1 -= shift
    fig, vgap = build(r1, dg, od)
    print(f"row gap {vgap:.2f} mm")
    stem = HERE / "figure_S02_trend_sensitivity"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    print(f"Saved {stem.name}.pdf, .svg and .png (600 dpi); {W:.0f} x {H:.0f} mm")
    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
