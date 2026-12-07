"""Figures: one per-participant grid per sensor setting.

Each panel is one target participant; the two pools are the colours and the three acquisition
functions the line styles, with ONE legend drawn into a spare panel of the grid -- the same
construction the repo's own ``plots/al_curves_grid.py`` uses.

Palette: categorical slots 1 and 2 of the validated default palette (blue #257de0 = personal
pool, orange #f47230 = shared pool). The pair clears the all-pairs CVD and normal-vision floors
in light mode (protan dE 26.6, normal dE 35.2 -- checked with the validator, not by eye). Orange
sits below 3:1 contrast on white, so the legend is explicit and each panel carries a direct
numeric label in its title: the relief rule.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402

from .data import SETTINGS                                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.environ.get("PP_FIGURES_DIR") or os.path.join(HERE, "figures")

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
POOL_COL = {"personal": "#257de0", "shared": "#f47230"}
POOL_LABEL = {"personal": "Personal pool (own rows only)",
              "shared": "Shared pool (query anyone)"}
ACQ_STYLE = {"random": (0, (4, 1.5)), "margin": "-", "coreset": (0, (1, 1.2))}
ACQ_ORDER = ("random", "margin", "coreset")


def _axes(n, ncol=6, w=2.7, h=2.3):
    ncol = max(1, min(n, ncol))
    nrow = int(np.ceil(n / ncol))
    w = max(w, 9.0 / ncol)          # keep the title block from overflowing a narrow figure
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes[:n]


def _style(ax):
    ax.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7, length=3)


def _frame(fig, title, subtitle):
    """Title block sized in inches, so it is the same physical height at any panel count."""
    H = fig.get_figheight()
    fig.suptitle(title, fontsize=13, color=INK, x=0.012, ha="left", fontweight="bold",
                 y=1 - 0.30 / H)
    fig.text(0.012, 1 - 0.58 / H, subtitle, fontsize=8.5, color=MUTED, ha="left", va="center")
    return (0, 0.12 / H, 1, 1 - 0.78 / H)


def person_grid(long, setting, path=None, ncol=6, acqs=ACQ_ORDER):
    """One panel per target participant: shared pool against personal pool, for one sensor.

    Panels are sorted by the shared-minus-personal gain at the largest budget, best first, so
    the participants the shared pool HURTS collect at the end; those panels are tinted and their
    title turns red, with the count in the subtitle. The mean-across-targets curve is the figure
    that hides exactly this.

    Band = +/-1 SD across seeds: within one participant, seed spread is what says whether that
    person's gap is real or noise.
    """
    d = long[long.setting == setting]
    if d.empty:
        return None
    kmax = int(d.budget.max())
    acqs = [a for a in acqs if a in set(d.acquisition)]

    at_k = (d[d.budget == kmax].groupby(["target", "pool"])["bal_acc"].mean().unstack("pool"))
    gain = ((at_k["shared"] - at_k["personal"]).dropna().sort_values(ascending=False)
            if {"shared", "personal"} <= set(at_k.columns) else pd.Series(dtype=float))
    targets = list(gain.index) + [t for t in sorted(d.target.unique()) if t not in gain.index]
    if not targets:
        return None

    fig, axes = _axes(len(targets) + 1, ncol=ncol)      # one spare panel carries the legend
    lo, hi = float(np.nanmin(d.bal_acc)) - 0.03, float(np.nanmax(d.bal_acc)) + 0.03
    handles, labels = [], []
    for ax, t in zip(axes, targets):
        _style(ax)
        sub = d[d.target == t]
        for pool in ("personal", "shared"):
            for a in acqs:
                q = sub[(sub.pool == pool) & (sub.acquisition == a)]
                if q.empty:
                    continue
                g = q.groupby("budget")["bal_acc"]
                m, sd = g.mean(), g.std().fillna(0.0)
                if a == "margin":
                    ax.fill_between(m.index, m - sd, m + sd, color=POOL_COL[pool], alpha=0.10,
                                    lw=0, zorder=2)
                ln, = ax.plot(m.index, m.to_numpy(), color=POOL_COL[pool], lw=1.7,
                              ls=ACQ_STYLE[a], zorder=4)
                key = f"{pool}|{a}"
                if key not in labels:
                    handles.append(ln)
                    labels.append(key)
        ax.axhline(0.5, color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.set_ylim(lo, hi)
        g_t = gain.get(t, np.nan)
        hurt = np.isfinite(g_t) and g_t < 0
        if hurt:
            ax.set_facecolor("#fdf0ea")
        ax.set_title(f"{t[:8]}  {'' if not np.isfinite(g_t) else f'{g_t:+.3f}'}",
                     fontsize=8.5, color="#b03d12" if hurt else INK, loc="left",
                     fontweight="bold")
    for i, ax in enumerate(axes[:len(targets)]):
        if i % ncol == 0:
            ax.set_ylabel("bal. acc.", fontsize=7.5, color=MUTED)
        if i >= len(targets) - ncol:
            ax.set_xlabel("labels bought (k)", fontsize=7.5, color=MUTED)

    key_ax = axes[len(targets)]
    key_ax.axis("off")
    order = [labels.index(f"{p}|{a}") for p in ("personal", "shared") for a in acqs
             if f"{p}|{a}" in labels]
    key_ax.legend([handles[i] for i in order],
                  [f"{POOL_LABEL[labels[i].split('|')[0]].split(' (')[0]} - "
                   f"{labels[i].split('|')[1]}" for i in order],
                  loc="center", frameon=False, fontsize=8, handlelength=3.0, borderpad=0.6,
                  labelspacing=0.75)
    key_ax.text(0.5, 0.98, "POOL  x  ACQUISITION", transform=key_ax.transAxes, ha="center",
                va="top", fontsize=8.5, color=MUTED, fontweight="bold")
    key_ax.text(0.5, 0.04, f"band = +/-1 SD across seeds (margin only)\n"
                           f"title = shared minus personal at k={kmax}",
                transform=key_ax.transAxes, ha="center", va="bottom", fontsize=7, color=MUTED)

    n_hurt = int((gain < 0).sum()) if len(gain) else 0
    mean_self = long[(long.setting == setting) & (long.pool == "shared")
                     & (long.budget == kmax)].self_share.mean()
    rect = _frame(fig, f"{setting}: personal pool vs shared pool, per participant",
                  f"both arms buy the same k labels; sorted by shared-minus-personal at "
                  f"k={kmax}; tinted = shared pool was worse ({n_hurt} of {len(gain)}); "
                  f"shared arm spent {mean_self:.0%} of its budget on the target's own rows")
    fig.tight_layout(rect=rect)
    path = path or os.path.join(FIGURES, f"person_{setting}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def run(out, figures=None):
    """One grid per sensor setting present in the results."""
    long = pd.read_csv(os.path.join(out, "scores_long.csv"))
    figures = figures or os.path.join(out, "figures")
    made = []
    for st in [s for s in SETTINGS if s in set(long.setting)]:
        p = person_grid(long, st, path=os.path.join(figures, f"person_{st}.png"))
        if p:
            made.append(p)
    return made


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    a = ap.parse_args()
    for p in run(a.out):
        print(p)
