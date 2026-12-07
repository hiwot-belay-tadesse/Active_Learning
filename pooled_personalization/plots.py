"""Figures: one panel per sensor setting.

Palette: categorical slots 1/2/3 of the validated default palette (blue #257de0, orange
#f47230, aqua #00b894), which pass the all-pairs CVD and normal-vision floors in light mode
(worst pair deutan dE 12.6, normal dE 23.0 -- checked with the validator, not by eye). Condition A
is the baseline and is drawn in text ink rather than taking a categorical slot, so the three
pooled conditions keep the three validated hues. Orange and aqua sit below 3:1 contrast on
white, so every series carries a direct label as well as a legend entry -- the relief rule.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402

from .conditions import MAIN_N                                          # noqa: E402
from .data import SETTINGS                                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.environ.get("PP_FIGURES_DIR") or os.path.join(HERE, "figures")

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
ARMS = [("A_individual", 0, "Individual (own labels only)", "Individual", INK),
        ("B_shared", 0, "Fully shared (all others)", "Shared", S1),
        ("C_similar", MAIN_N, f"Similar-only (N={MAIN_N})", "Similar", S2),
        ("D_random", MAIN_N, f"Random neighbours (N={MAIN_N})", "Random", S3)]


def _axes(n, ncol=4, w=3.5, h=2.9):
    """Panel grid sized to the number of settings actually present, never to the full seven."""
    ncol = max(1, min(n, ncol))
    nrow = int(np.ceil(n / ncol))
    # the title block has a fixed width budget, so a one- or two-panel figure widens its panels
    # rather than letting the heading overflow the canvas
    w = max(w, 9.0 / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes[:n]


def _frame(fig, title, subtitle, legend_rows=1):
    """Title block and legend strip in inches, so they never collide with the panels.

    tight_layout's `rect` is in figure fractions, which change with the panel count; converting
    a fixed inch budget into fractions keeps the header the same physical size whether the
    figure has one panel or eight.
    """
    H = fig.get_figheight()
    top_in, bot_in = 0.78, 0.30 + 0.24 * legend_rows
    fig.suptitle(title, fontsize=13, color=INK, x=0.012, ha="left", fontweight="bold",
                 y=1 - 0.30 / H)
    fig.text(0.012, 1 - 0.58 / H, subtitle, fontsize=8.5, color=MUTED, ha="left", va="center")
    return (0, bot_in / H, 1, 1 - top_in / H), bot_in


def _spread(ax, items, fontsize=7.5):
    """Push direct labels apart vertically so they stay readable when series converge.

    Labels are the secondary encoding the contrast rule requires, so letting them overprint
    each other would forfeit the thing that makes the palette legal. The minimum gap is set in
    *rendered points*, not as a fraction of the y-range: a short panel and a tall panel need the
    same physical separation between two lines of 7.5pt text.
    """
    lo, hi = ax.get_ylim()
    px = ax.transData.transform((0, hi))[1] - ax.transData.transform((0, lo))[1]
    if px <= 0 or hi <= lo:
        return
    gap = (fontsize * 1.25 * ax.figure.dpi / 72.0) * (hi - lo) / px
    items = sorted(items, key=lambda t: t[0])
    y0 = np.array([t[0] for t in items], float)
    ys = y0.copy()
    for i in range(1, len(ys)):                      # one upward pass enforces the gap
        ys[i] = max(ys[i], ys[i - 1] + gap)
    ys += y0.mean() - ys.mean()                      # recentre: the block stays on its series
    for (yd, x, text, col), y in zip(items, ys):
        # a leader line whenever the label had to move more than half a line height, so the
        # reader can still tell which curve it names
        arrow = (dict(arrowstyle="-", color=col, lw=0.7, alpha=0.55,
                      shrinkA=0, shrinkB=2) if abs(y - yd) > gap / 2 else None)
        ax.annotate(text, (x, yd), xytext=(7, (y - yd) * px / (hi - lo)),
                    textcoords="offset points", color=col, fontsize=fontsize, va="center",
                    fontweight="bold", annotation_clip=False, arrowprops=arrow)


def _style(ax):
    ax.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)


# --------------------------------------------------------------------------- learning curves
def learning_curves(long, variant="matched", acq="margin", path=None, band="sd"):
    """Mean balanced accuracy across targets vs budget, one panel per sensor setting.

    The band is +/-1 standard deviation *across target participants*, not across seeds: the
    question is how differently sharing lands on different people, so the between-person spread
    is the one worth drawing. Condition A is identical in every variant (it has no sources), so
    it is drawn in both the matched and full figures as the common reference.
    """
    d = long[long.acquisition == acq]
    settings = [s for s in SETTINGS if s in set(d.setting)]
    fig, axes = _axes(len(settings))
    handles, labels, pending = [], [], []
    for ax, setting in zip(axes, settings):
        _style(ax)
        sub = d[d.setting == setting]
        tips = []
        for cond, n, lab, short, col in ARMS:
            v = "none" if cond == "A_individual" else variant
            a = sub[(sub.condition == cond) & (sub.n_neighbors == n)
                    & (sub.source_variant == v)]
            if a.empty:
                continue
            per = a.groupby(["target", "budget"])["bal_acc"].mean().reset_index()
            g = per.groupby("budget")["bal_acc"]
            m, s = g.mean(), g.std().fillna(0.0)
            lw = 2.2 if cond == "A_individual" else 2.0
            if band == "sd":
                ax.fill_between(m.index, m - s, m + s, color=col, alpha=0.12, lw=0, zorder=2)
            ln, = ax.plot(m.index, m.to_numpy(), color=col, lw=lw, marker="o", ms=4.5,
                          mew=1.4, mec="white", zorder=4,
                          ls="-" if cond != "A_individual" else (0, (5, 1.6)))
            tips.append((float(m.iloc[-1]), float(m.index[-1]), short, col))
            if lab not in labels:
                handles.append(ln)
                labels.append(lab)
        ax.axhline(0.5, color=MUTED, lw=0.9, ls=":", zorder=1)
        n_t = sub.target.nunique()
        ax.set_title(f"{setting}  ({n_t} targets)", fontsize=10, color=INK, loc="left",
                     fontweight="bold")
        ax.set_xlabel("target labels queried (k)", fontsize=8, color=MUTED)
        ax.set_ylabel("balanced accuracy", fontsize=8, color=MUTED)
        ax.set_xlim(-8, max(long.budget) * 1.34)
        pending.append((ax, tips))
    rect, bot = _frame(fig, f"Pooling other participants' labels - {variant} source labels, "
                            f"{acq} acquisition",
                       "mean across target participants, band = +/-1 SD across targets; "
                       "dotted line = chance (0.5)")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.06 / fig.get_figheight()))
    fig.tight_layout(rect=rect)
    for ax, tips in pending:            # after layout: the transform is only final once the
        _spread(ax, tips)               # panels have been shrunk to fit the header and legend
    path = path or os.path.join(FIGURES, f"curves_{variant}_{acq}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- per-target gains
def gain_bars(gains, condition="C_similar", n=MAIN_N, variant="matched", acq="margin",
              budgets=(20, 80), path=None):
    """Per-target gain over condition A, sorted, one panel per sensor setting.

    One bar per target participant per budget. Everything below the zero line is a participant
    whom pooling made worse: the count is printed in each panel, because it is the result that
    an average over participants erases.
    """
    g = gains[(gains.condition == condition) & (gains.n_neighbors == n)
              & (gains.source_variant == variant) & (gains.acquisition == acq)
              & (gains.budget.isin(budgets))]
    settings = [s for s in SETTINGS if s in set(g.setting)]
    if not settings:
        return None
    fig, axes = _axes(len(settings), w=3.9, h=3.1)
    cols = {budgets[0]: S1, budgets[1] if len(budgets) > 1 else budgets[0]: S2}
    handles, labels = [], []
    for ax, setting in zip(axes, settings):
        _style(ax)
        sub = g[g.setting == setting]
        piv = sub.pivot_table(index="target", columns="budget", values="gain_mean")
        piv = piv.sort_values(budgets[0])
        x = np.arange(len(piv))
        wid = 0.84 / max(len(budgets), 1)
        for i, b in enumerate(budgets):
            if b not in piv.columns:
                continue
            bar = ax.bar(x + (i - (len(budgets) - 1) / 2) * wid, piv[b].to_numpy(),
                         width=wid * 0.93, color=cols[b], lw=0, zorder=3,
                         label=f"k = {b}")
            if f"k = {b}" not in labels:
                handles.append(bar)
                labels.append(f"k = {b}")
        ax.axhline(0, color=INK, lw=1.2, zorder=4)
        hurt = {b: int((piv[b] < 0).sum()) for b in budgets if b in piv.columns}
        txt = ", ".join(f"k={b}: {v}/{len(piv)}" for b, v in hurt.items())
        ax.set_title(f"{setting}", fontsize=10, color=INK, loc="left", fontweight="bold",
                     pad=18)
        ax.text(0.0, 1.015, f"hurt by pooling - {txt}", transform=ax.transAxes,
                fontsize=7.5, color=MUTED, ha="left", va="bottom")
        ax.set_xticks([])
        ax.set_xlabel(f"{len(piv)} target participants, sorted", fontsize=8, color=MUTED)
        ax.set_ylabel("balanced accuracy gain over A", fontsize=8, color=MUTED)
    nice = {"B_shared": "all other participants", "C_similar": f"the {n} most similar",
            "D_random": f"{n} random participants"}[condition]
    rect, bot = _frame(fig, f"Per-target gain from pooling labels from {nice}  "
                            f"({variant} sources, {acq})",
                       "each bar is one participant: gain = pooled minus own-labels-only, "
                       "averaged over seeds")
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.06 / fig.get_figheight()))
    fig.tight_layout(rect=rect)
    path = path or os.path.join(
        FIGURES, f"gain_{condition}_N{n}_{variant}_{acq}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def run(out, figures=None, acqs=None, variants=("matched", "full")):
    """Write every figure for a finished run directory."""
    long = pd.read_csv(os.path.join(out, "scores_long.csv"))
    gpath = os.path.join(out, "gain_per_target.csv")
    if not os.path.exists(gpath):
        from .analyze import run as analyze_run
        analyze_run(out, long)
    gains = pd.read_csv(gpath)
    figures = figures or os.path.join(out, "figures")
    acqs = acqs or sorted(long.acquisition.unique())
    made = []
    for acq in acqs:
        for v in variants:
            made.append(learning_curves(long, v, acq,
                                        os.path.join(figures, f"curves_{v}_{acq}.png")))
            for cond, n in [("B_shared", 0), ("C_similar", MAIN_N), ("D_random", MAIN_N)]:
                p = gain_bars(gains, cond, n, v, acq,
                              path=os.path.join(figures,
                                                f"gain_{cond}_N{n}_{v}_{acq}.png"))
                if p:
                    made.append(p)
    return made


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--acq", nargs="+", default=None)
    ap.add_argument("--variants", nargs="+", default=["matched", "full"])
    a = ap.parse_args()
    for p in run(a.out, acqs=a.acq, variants=a.variants):
        print(p)
