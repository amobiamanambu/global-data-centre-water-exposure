#!/usr/bin/env python3
"""Nature Water Figure 4 (storage-first results in the original Figure 4 design).

  a  global and regional split of facilities with both results into four classes: lower storage and high stress,
     high stress only, lower storage only, neither; only the lower storage + high stress share is printed
  b  twelve leading urban areas: all 1-km campuses (grey) and lower-storage campuses split by stress classification
  c  cumulative share of lower-storage campuses across ranked functional urban areas
  d  host-city matching: host minus matched control for four outcomes; filled = global standardization
     (published specification), open = within-country standardization with a 1.8 caliper; +/-5 point margin
  e  months per year in high or extremely high stress for facilities with lower storage and high stress, by region
  f  hydrological context: the same four classes across Aqueduct variability and drought-risk classes

Data: figure_04.csv (a-d) and figure_04_ef.csv (e-f), written by analysis/prepare_storage_first_main_figure_data.py.
Run: python figure_04.py  (final design = style 3: classic frame, serif, white bar gaps; --style 1/2/4 for the others). Exports PDF, SVG, 1200 dpi PNG and pops the figure up.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, LogLocator, NullLocator

HERE = Path(os.environ.get("DCW_PROJECT_ROOT", Path(__file__).resolve().parents[1])) / "analysis_outputs/figures/figure_04"
OUT = HERE
MM = 1 / 25.4
D = pd.read_csv(HERE / "figure_04.csv")
REG = D[D.record_type.eq("region")].copy()
HUB = D[D.record_type.eq("hub")].sort_values("rank").reset_index(drop=True)
HM = D[D.record_type.eq("host_matching")].copy()
EF = pd.read_csv(HERE / "figure_04_ef.csv")
MON = EF[EF.record_type.eq("months")].set_index("group")
CTXF = EF[EF.record_type.eq("context")].copy()
REG_ORDER = ["Global", "Europe", "Asia", "North America", "South America", "Africa", "Oceania"]
REG = REG.set_index("region").loc[REG_ORDER].reset_index()
DEFS = ["inside urban-centre polygon", "nearest same-country centre within 10 km", "nearest same-country centre within 25 km", "nearest same-country centre within 50 km"]
DEF_LAB = ["Inside centre", "Within 10 km", "Within 25 km", "Within 50 km"]
OUTC = ["high annual stress (current outcome)", "lower storage", "storage-stress compound", "storage-stress mismatch"]
OUTC_LAB = ["High stress", "Lower storage", "Both conditions", "No high-stress classification"]
OUTC_KEY = ["stress", "decline", "compound", "light"]
OUTC_MK = ["o", "s", "D", "^"]

PAL = {
    # 1 = paper-wide colours (24 November 2026): lower storage + high stress = brick red, lower storage = teal,
    # high stress = sand, neither = light warm grey; the same meaning has the same colour in every figure
    1: dict(name="mineral", ink="#1F2423", muted="#5E6663", grid="#E6E4DF", pale="#EFEDE9",
            stress="#E2BD82", decline="#4F8D86", compound="#A8321F", other="#E9E7E2", accent="#A8321F",
            light="#A9CCC7", spec=["#B8893D", "#4F8D86", "#A8321F", "#7FB0AA"]),
    2: dict(name="plum", ink="#241E22", muted="#66606A", grid="#E8E4E6", pale="#F1EDEF",
            stress="#8A9A3B", decline="#7A4F6D", compound="#4A2742", other="#E3DCE0", accent="#C9A227",
            spec=["#A89FA5", "#8A9A3B", "#7A4F6D", "#4A2742"]),
    3: dict(name="che", ink="#000000", muted="#555555", grid="#ECECEC", pale="#DCE6EC",
            stress="#C8692A", decline="#1F4E79", compound="#6E625B", other="#DCE6EC", accent="#C8692A",
            spec=["#B5B5B5", "#8FA9C4", "#1F4E79", "#C8692A"]),
    4: dict(name="print", ink="#000000", muted="#555555", grid="#E6E6E6", pale="#F0F0F0",
            stress="#B5B5B5", decline="#6E6E6E", compound="#000000", other="#EDEDED", accent="#000000",
            spec=["#C0C0C0", "#8A8A8A", "#4A4A4A", "#000000"]),
    5: dict(name="wine", ink="#23242A", muted="#696B73", grid="#E4E5E9", pale="#EFF0F3",
            stress="#C7A24A", decline="#1F4F5B", compound="#7B2D3A", other="#E2E4E9", accent="#7B2D3A",
            spec=["#A3A6AE", "#C7A24A", "#1F4F5B", "#7B2D3A"]),
    6: dict(name="forest", ink="#1D2621", muted="#5F6B64", grid="#E2E7E3", pale="#EDF1EE",
            stress="#C85A54", decline="#3F7F62", compound="#0F3D2E", other="#DDE5DF", accent="#C85A54",
            spec=["#9FAAA3", "#78AA91", "#3F7F62", "#C85A54"]),
}

for _p in PAL.values():
    _p.setdefault("light", "#9DBDB3")


STYLES = {
    1: dict(name="framed", serif=True, frame=True, edge="black", elw=0.45),        # current look
    2: dict(name="open_sans", serif=False, frame=False, edge="white", elw=0.6),    # Nature-style open axes, Arial
    3: dict(name="framed_soft", serif=True, frame=True, edge="white", elw=0.6),    # classic frame, no black edges
    4: dict(name="open_sans_forest", serif=False, frame=False, edge="white", elw=0.6, pal=6),
}
STY = STYLES[3]                                  # final: classic frame, serif, no black bar edges


def configure(P):
    mpl.rcParams.update({
        "font.family": "serif" if STY["serif"] else "sans-serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.6, "text.color": P["ink"], "axes.labelcolor": P["ink"], "axes.edgecolor": P["ink"],
        "xtick.color": P["ink"], "ytick.color": P["ink"], "axes.linewidth": 0.9 if STY["frame"] else 0.6,
        "xtick.direction": "in" if STY["frame"] else "out", "ytick.direction": "in" if STY["frame"] else "out",
        "xtick.top": STY["frame"], "ytick.right": STY["frame"],
        "axes.spines.top": STY["frame"], "axes.spines.right": STY["frame"],
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def grid(ax, P, axis="both"):
    ax.grid(axis=axis, color=P["grid"], lw=0.5); ax.set_axisbelow(True)


def letter(ax, s):
    ax.text(0.0, 1.04, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")


# =============================================================================== a
CLS4 = [("compound", "Lower storage + high stress", "compound", "white"), ("stress_only", "High stress only", "stress", None),
        ("lower_only", "Lower storage only", "decline", "white"), ("neither", "Neither", "other", None)]


def a_four_class(ax, P):
    """Global row plus regions: 100 % stacked four-class split; stress and storage totals printed at the right."""
    y = np.array([0] + [i + 1.35 for i in range(len(REG) - 1)])
    for yi, (_, r) in zip(y, REG.iterrows()):
        x = 0.0
        for k, _, ck, tc in CLS4:
            w = float(r[f"{k}_percent"]) if r.n > 0 else 0.0
            ax.barh(yi, w, left=x, height=0.72, color=P[ck], edgecolor="white", lw=0.6, zorder=3)
            if k == "compound" and w >= 5:
                ax.text(x + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=6.4, color="white", zorder=4,
                        fontweight="bold" if r.region == "Global" else "normal")
            x += w
    ax.axhline(0.68, color=P["ink"], lw=0.5)
    lab = [(f"{n}\nn = {int(e):,}") for n, e in zip(REG.region.str.replace("North America", "N. America").str.replace("South America", "S. America"), REG.n)]
    ax.set_yticks(y, lab, fontsize=6.4); ax.set_ylim(y[-1] + 0.6, -0.6); ax.tick_params(axis="y", length=0, pad=3)
    for t in ax.get_yticklabels()[:1]:
        t.set_fontweight("bold")
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.xaxis.set_minor_locator(MultipleLocator(12.5))
    ax.set_xlabel("Share of facilities with both results (%)"); grid(ax, P, "x")
    return [Patch(facecolor=P[ck], edgecolor="none", label=lab) for _, lab, ck, _ in CLS4]


# =============================================================================== b
def b_bar_in_bar(ax, P, n=12, hatch=False):
    h = HUB.head(n); y = np.arange(n)
    ax.barh(y, h.all_campuses, height=0.66, color=P["other"], edgecolor=STY["edge"], lw=STY["elw"], zorder=2)
    left = np.zeros(n)
    for col, key_ in (("compound_campuses", "compound"), ("mismatch_campuses", "decline"), ("other_lower_campuses", "light")):
        v = h[col].to_numpy(float)
        ax.barh(y, v, left=left, height=0.66, color=P[key_], edgecolor=STY["edge"], lw=STY["elw"], zorder=3)
        left += v
    ax.set_yticks(y, h.hub_name.str.replace("Frankfurt Rhine-Main", "Frankfurt").str.replace("Minneapolis\u2013Saint Paul", "Minneapolis"), fontsize=6.6)
    ax.set_ylim(n - 0.4, -0.6); ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 10 * np.ceil(1.05 * float(h.all_campuses.max()) / 10)); ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("1-km campus units"); grid(ax, P, "x")
    return [Patch(facecolor=P["other"], edgecolor=STY["edge"], lw=STY["elw"], label="All campuses"),
            Patch(facecolor=P["compound"], edgecolor=STY["edge"], lw=STY["elw"], label="Lower storage + high stress"),
            Patch(facecolor=P["decline"], edgecolor=STY["edge"], lw=STY["elw"], label="Lower storage, no high-stress classification"),
            Patch(facecolor=P["light"], edgecolor=STY["edge"], lw=STY["elw"], label="Other lower storage")]


def b_lollipop(ax, P, n=12):
    h = HUB.head(n); y = np.arange(n)
    ax.hlines(y, 0, h.all_campuses, color=P["grid"], lw=2.2, zorder=1)
    ax.hlines(y, 0, h.compound_campuses, color=P["compound"], lw=2.2, zorder=2)
    ax.scatter(h.compound_campuses, y, s=28, color=P["compound"], edgecolor="white", lw=0.6, zorder=3)
    for yi, (c, a, p) in enumerate(zip(h.compound_campuses, h.all_campuses, h.compound_percent)):
        ax.text(a + 1.5, yi, f"{p:.0f}%", va="center", ha="left", fontsize=6.2, color=P["ink"])
    ax.set_yticks(y, h.hub_name.str.replace("Frankfurt Rhine-Main", "Frankfurt"), fontsize=6.6); ax.set_ylim(n - 0.4, -0.6); ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 85); ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("1-km campus units (compound areas in colour)"); grid(ax, P, "x")
    return [Line2D([], [], color=P["grid"], lw=2.2, label="All campuses"), Line2D([], [], color=P["compound"], lw=2.2, marker="o", mec="white", label="Campuses in compound areas")]


def b_bars_share(ax, P, n=12):
    h = HUB.head(n); y = np.arange(n)
    ax.barh(y, h.compound_campuses, height=0.62, color=P["compound"], edgecolor=STY["edge"], lw=STY["elw"], zorder=3)
    for yi, (c, a, p) in enumerate(zip(h.compound_campuses, h.all_campuses, h.compound_percent)):
        ax.text(c + 1, yi, f"{int(c)} of {int(a)}", va="center", ha="left", fontsize=6.0)
    ax.set_yticks(y, h.hub_name.str.replace("Frankfurt Rhine-Main", "Frankfurt"), fontsize=6.6); ax.set_ylim(n - 0.4, -0.6); ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(0, 90); ax.xaxis.set_major_locator(MultipleLocator(20)); ax.xaxis.set_minor_locator(MultipleLocator(10))
    ax.set_xlabel("1-km campuses in compound areas"); grid(ax, P, "x")
    return []


# =============================================================================== c
def c_curve(ax, P, log=True, fill=True, step=False, marks=(10, 100)):
    r = HUB["rank"].to_numpy(); s = HUB.cumulative_share_percent.to_numpy()
    if fill: ax.fill_between(r, 0, s, color=P["decline"], alpha=0.10, lw=0, step="post" if step else None)
    (ax.step if step else ax.plot)(r, s, color=P["decline"], lw=1.6, zorder=3, **({"where": "post"} if step else {}))
    for k in marks:
        v = s[k - 1]; ax.scatter(k, v, s=22, color=P["decline"], edgecolor="white", lw=0.6, zorder=4)
        if log:                                  # two-line label in the white space above-left of the point
            right = k <= 10                       # the first mark is labelled below-right, clear of the frame
            ax.annotate(f"top {k}\n{v:.0f}%", (k, v), xytext=(5, -3) if right else (-4, 4), textcoords="offset points",
                        ha="left" if right else "right", va="top" if right else "bottom", fontsize=6.0, linespacing=0.95, zorder=6)
        else:
            ax.annotate(f"top {k}: {v:.0f}%", (k, v), xytext=(-4, 3), textcoords="offset points", ha="right",
                        va="bottom", fontsize=6.0, zorder=6)
    if log:
        ax.set_xscale("log"); ax.set_xlim(0.9, 2500); ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"]); ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        ax.set_xlabel("Urban areas ranked by\nlower-storage campuses")
    else:
        ax.set_xlim(0, 300); ax.xaxis.set_major_locator(MultipleLocator(100)); ax.xaxis.set_minor_locator(MultipleLocator(50))
        ax.set_xlabel("Urban areas, ranked\n(first 300 of 1,178)")
    ax.set_ylim(0, 105); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
    ax.set_ylabel("Cumulative share of\nlower-storage campuses (%)"); grid(ax, P)
    return []


# =============================================================================== d
def d_forest(ax, P, markers=True):
    y = np.arange(4)
    ax.axvspan(-5, 5, color=P["pale"], zorder=0)
    ax.axvline(0, color=P["ink"], lw=0.8, zorder=2)
    lo_all, hi_all = [], []
    for yi, df in enumerate(DEFS):
        for k, oc in enumerate(OUTC):
            for spec, dy, filled in (("primary", -0.045, True), ("sensitivity", 0.045, False)):
                r = HM[HM.host_definition.eq(df) & HM.outcome.eq(oc) & HM.specification.eq(spec)].iloc[0]
                off = (k - 1.5) * 0.2 + dy; c = P["spec"][k]
                lo_all.append(r.ci95_low); hi_all.append(r.ci95_high)
                ax.plot([r.ci95_low, r.ci95_high], [yi + off, yi + off], color=c, lw=1.0 if filled else 0.7, zorder=3)
                ax.scatter(r.difference_points, yi + off, s=18 if filled else 15, marker=OUTC_MK[k], color=c if filled else "white",
                           edgecolor=c if not filled else "white", lw=0.5 if filled else 0.8, zorder=4)
    ax.set_yticks(y, DEF_LAB, fontsize=6.6); ax.set_ylim(3.7, -0.7); ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlim(5 * np.floor(min(lo_all) / 5) - 1, 5 * np.ceil(max(hi_all) / 5) + 1)
    ax.xaxis.set_major_locator(MultipleLocator(5)); ax.xaxis.set_minor_locator(MultipleLocator(2.5))
    ax.set_xlabel("Host minus matched control (points)"); grid(ax, P, "x")
    return [Line2D([], [], color=P["spec"][k], marker=OUTC_MK[k], mec="white", lw=1.0, ms=4.5, label=l) for k, l in enumerate(OUTC_LAB)] + \
           [Line2D([], [], color=P["ink"], marker="o", mec="white", lw=0, ms=4.5, label="Global match"),
            Line2D([], [], color=P["ink"], marker="o", mfc="white", mec=P["ink"], lw=0, ms=4.2, label="Within country"),
            Patch(facecolor=P["pale"], edgecolor="none", label="\u00b15 points")]


# =============================================================================== e
LABEL_PAD_E = LABEL_PAD_F = 1.5                      # set in make() so both equal 1 mm
MBINS = [("months_1-3", "1–3"), ("months_4-6", "4–6"), ("months_7-9", "7–9"), ("months_10-11", "10–11"),
         ("months_12", "12 (year-round)")]
MCOL = ["#F5EBD8", "#E9D1A6", "#D6AE6C", "#B8893D", "#7A5420"]   # months in high stress: sand (stress) ramp
MTXT = [None, None, "black", "white", "white"]


def e_months(ax, P):
    groups = ["All regions", "Europe", "Asia", "North America", "South America", "Africa", "Oceania"]
    y = np.array([0, 1.4, 2.4, 3.4, 4.4, 5.4, 6.4])
    for yi, g in zip(y, groups):
        r = MON.loc[g]
        n = int(r.n)
        lab = g.replace("North America", "N. America").replace("South America", "S. America")
        ax.text(-LABEL_PAD_E, yi, lab if n == 0 else f"{lab}\nn = {n:,}", ha="right", va="center", fontsize=7.0,
                linespacing=1.05, fontweight="bold" if g == "All regions" else "normal")
        if n == 0:
            ax.text(1, yi, "no facilities with lower storage and high stress", ha="left", va="center", fontsize=6.6, style="italic")
            continue
        x = 0.0
        for (col, _), fc, tc in zip(MBINS, MCOL, MTXT):
            w = 100 * r[col] / n
            ax.barh(yi, w, left=x, height=0.74, color=fc, edgecolor="white", lw=0.6, zorder=3)
            if col == "months_12" and w >= 4.5:
                ax.text(x + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=6.6,
                        color="white", zorder=4, fontweight="bold" if g == "All regions" else "normal")
            x += w
    ax.axhline(0.7, color=P["ink"], lw=0.5, xmin=0, xmax=1)
    ax.set_xlim(0, 100); ax.set_ylim(6.85, -0.6)
    return finish_stack(ax, "Share of facilities with lower storage and high stress (%)", [Patch(facecolor=fc, edgecolor="none", label=lab)
                                                              for (_, lab), fc in zip(MBINS, MCOL)])


def finish_stack(ax, xlabel, handles):
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_xticks([10, 30, 50, 70, 90], minor=True)
    ax.set_yticks([])
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.tick_params(axis="x", which="both", top=False)
    ax.set_xlabel(xlabel)
    return handles


# =============================================================================== f
FCTX = [("compound", "Lower storage + high stress", "compound"), ("stress_only", "High stress only", "stress"),
        ("lower_only", "Lower storage only", "decline_light"), ("neither", "Neither", "other")]
F_BAR = 0.92                                          # f bar thickness (fraction of row spacing)
FLAB = {"interannual_variability": "Year-to-year variability", "drought_risk": "Drought risk"}


SHORT_CLASS = {"Low (<0.25)": "Low", "Low - Medium (0.25-0.50)": "Low–medium",
               "Medium - High (0.50-0.75)": "Medium–high", "High (0.75-1.00)": "High",
               "Extremely High (>1.00)": "Extremely high", "Low (0.0-0.2)": "Low",
               "Low - Medium (0.2-0.4)": "Low–medium", "Medium (0.4-0.6)": "Medium",
               "Medium - High (0.6-0.8)": "Medium–high", "High (0.8-1.0)": "High"}


def f_classes(ax, P):
    col = dict(compound=P["compound"], stress=P["stress"], decline_light=P["decline"], other=P["other"])
    txt = dict(compound="white", stress=P["ink"], decline_light="white", other=P["ink"])
    yi = 0.0
    for gi, ind in enumerate(["interannual_variability", "drought_risk"]):
        ax.text(50, yi, FLAB[ind], ha="center", va="center", fontsize=7.0, fontweight="bold", clip_on=False)
        yi += 0.78
        sub = CTXF[CTXF.group.eq(ind) & ~CTXF.class_label.eq("No Data")].sort_values("class_order")
        for _, r in sub.iterrows():
            ax.text(-LABEL_PAD_F, yi, SHORT_CLASS[r.class_label], ha="right", va="center", fontsize=7.0)
            x = 0.0
            for key_, _, ck in FCTX:
                w = 100 * r[key_] / r.n
                ax.barh(yi, w, left=x, height=F_BAR, color=col[ck], edgecolor="white", lw=0.6, zorder=3)
                if key_ == "compound" and w >= 4.5:
                    ax.text(x + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=6.6, color="white",
                            zorder=4)
                x += w
            yi += 1.0
        yi += 0.12
    # the first heading sits above the frame (level with the panel letter); the first bar's top and the last
    # bar's bottom are placed at the same heights as e's first bar top and e's last row
    y_first_top = 0.78 - F_BAR / 2
    y_last_bottom = (yi - 1.12) + F_BAR / 2
    e_gap = (0.6 - 0.37) / 7.45                              # e: space above its first bar, as a fraction of height
    span = (y_last_bottom - y_first_top) / (1 - 2 * e_gap)
    ax.set_xlim(0, 100); ax.set_ylim(y_last_bottom + e_gap * span, y_first_top - e_gap * span)
    return finish_stack(ax, "Share of facilities with both results in each class (%)",
                        [Patch(facecolor=col[ck], edgecolor="none", label=lab) for _, lab, ck in FCTX])


# =============================================================================== assembly
def key(fig, ax, handles, ncol=1, drop=0.165, title=None):
    if not handles: return
    box = ax.get_position()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(box.x0 - 0.004, box.y0 - drop), ncol=ncol, fontsize=6.6, handlelength=1.5,
               handleheight=0.9, handletextpad=0.4, columnspacing=1.0, labelspacing=0.32, borderaxespad=0.0, borderpad=0.0,
               title=title, title_fontsize=6.6, alignment="left")


def make(variant: int, show: bool, style: int = 1):
    global STY
    STY = STYLES[style]
    P = PAL[STY.get("pal", variant)]; configure(P)
    H = 156.0                                               # figure height (mm)
    fig = plt.figure(figsize=(183 * MM, H * MM))
    ROW1_TOP, ROW1_H = H - 22.5, 50.0                       # mm: room above row 1 for letters and legends
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.0, 0.78, 1.22], left=0.085, right=0.985,
                          bottom=(ROW1_TOP - ROW1_H) / H, top=ROW1_TOP / H, wspace=0.72)
    axes = [fig.add_subplot(gs[0, k]) for k in range(4)]
    pa, pb, pc, pd = (ax.get_position() for ax in axes)
    y0_row2, h_row2 = 17.5 / H, 49 / H
    ax_e = fig.add_axes([pa.x0, y0_row2, pb.x1 - pa.x0, h_row2])      # e spans a-b
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    lab_w = max(TextToPath().get_text_width_height_descent(t, FontProperties(family=mpl.rcParams["font.serif"] if STY["serif"] else mpl.rcParams["font.sans-serif"],
                size=7.0), ismath=False)[0] for t in SHORT_CLASS.values()) * 25.4 / 72          # widest f label, mm
    f_x0 = pb.x1 + (3.0 + lab_w + 1.0) / 183                          # 3 mm gap after e, then label, 1 mm pad
    ax_f = fig.add_axes([f_x0, y0_row2, pd.x1 - f_x0, h_row2])        # f ends with d
    global LABEL_PAD_E, LABEL_PAD_F
    LABEL_PAD_E = 1.0 / ((pb.x1 - pa.x0) * 183) * 100                 # 1 mm in data units
    LABEL_PAD_F = 1.0 / ((pd.x1 - f_x0) * 183) * 100
    a, b, c, d = axes
    ha = a_four_class(a, P); hb = b_bar_in_bar(b, P); hc = c_curve(c, P); hd = d_forest(d, P)
    he = e_months(ax_e, P); hf = f_classes(ax_f, P)
    # row 1: letters on one line at the top, legends just above each frame (left edges on the frames)
    kw = dict(loc="lower left", fontsize=6.6, handlelength=1.5, handleheight=0.9, handletextpad=0.4,
              labelspacing=0.3, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0, frameon=False)
    for ax, s in zip(axes, "abcd"):
        p = ax.get_position()
        fig.text(p.x0, (ROW1_TOP + 17.6) / H, f"({s})", fontsize=9, fontweight="bold", ha="left", va="bottom")
    for ax, hh in ((a, ha), (b, hb)):
        p = ax.get_position()
        fig.legend(handles=hh, bbox_to_anchor=(p.x0, p.y1 + 1.2 / H), ncol=1, **kw)
    pd_ = d.get_position()                                  # d's key centred over d
    fig.legend(handles=hd, bbox_to_anchor=((pd_.x0 + pd_.x1) / 2, pd_.y1 + 1.2 / H), ncol=2,
               **{**kw, "loc": "lower center", "columnspacing": 0.7, "handlelength": 1.3})
    for ax, s_, hh, ttl, ref in ((ax_e, "e", he, "Months per year in high or extremely high stress", a),
                                 (ax_f, "f", hf, "Hydrological context", c)):
        pos = ax.get_position()
        lx = pos.x0                                                    # letter over the start of the bars
        fig.text(lx, pos.y1 + 0.8 / H, f"({s_})", fontsize=9, fontweight="bold", ha="left",
                 va="bottom")
        fig.legend(handles=hh, loc="upper center", bbox_to_anchor=((pos.x0 + pos.x1) / 2,
                   pos.y0 - (9.3 if STY["serif"] else 11.0) / H), ncol=len(hh), fontsize=6.6, handlelength=1.1, handleheight=0.9,
                   handletextpad=0.35, columnspacing=0.9, borderaxespad=0.0, borderpad=0.0, title=ttl,
                   title_fontsize=6.6)
    name = "figure_04" if style == 3 else f"figure_04_style{style}_{STY['name']}"
    kw = dict(bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", **kw); fig.savefig(OUT / f"{name}.svg", **kw); fig.savefig(OUT / f"{name}.png", dpi=1200, **kw)
    print(f"Saved {name}.pdf / .svg / .png to {OUT}")
    if show: plt.show()
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="1"); ap.add_argument("--style", type=int, default=3); ap.add_argument("--no-show", action="store_true")
    a_ = ap.parse_args()
    for k in (PAL if a_.variant == "all" else [int(a_.variant)]):
        make(k, show=not a_.no_show, style=a_.style)
