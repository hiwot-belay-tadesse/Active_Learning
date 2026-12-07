"""Every participant, every matching arm, both pools -- one grid.

    python plots/pool_compare_grid.py                       # AUPRC
    python plots/pool_compare_grid.py --metric auroc auprc --band

One figure per metric, one panel per participant, and inside a panel every matching arm twice:
once drawn from the participant's OWN pool (solid) and once from the cohort pool (dashed).
Colour is the arm, and it is the same colour that arm wears in every other figure in the
project (plots/palette.py); line style is the pool. So a panel where the solid lines sit above
the dashed ones is a participant the personal pool suits, whatever the acquisition.

This is the cross-scope comparison per_person_grid.py deliberately will not make: that script
overlays METHODS inside one scope folder, where this overlays two POOLS of each method, from
results/<t>/personal/ and results/<t>/global_lr/. Both are the same LogisticRegression at the
same budget on the same splits, so a gap between a solid and dashed line of ONE colour is the
pool and nothing else.

The arms are the ones BOTH runs ran under the same name. That drops the EU arms on purpose --
personal_al.py runs `uncertainty` (least-confident) where pooled_lr_al.py runs `laplace`, so
lining them up would compare two acquisition functions as if they were one -- and what was
dropped is printed rather than silently omitted.

Eight curves to a panel leaves no room for eight SE bands, so they are off; --band draws them
for the price of a much busier figure, and the per-arm spread is in the stdout table either
way. Panels are ordered by the arm-averaged personal-minus-cohort gap at the last round.

The grey horizontal lines are the two 100%-label ceilings under the same solid/dashed rule --
solid for personal_full, dashed for pooled_full -- and the dotted line on AUPRC is chance, the
target's own test positive rate. Where a participant's own pool runs DRY the stretch is shaded:
the solid lines there average fewer splits than their own head.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator            # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from one_person_curve import MUTED, PERSONAL, POOLED, load, refs         # noqa: E402
from palette import METHOD_COLORS                                        # noqa: E402

# Line style IS the pool, everywhere in this figure -- curves and ceilings alike.
PERS_LS, POOL_LS = "-", (0, (4, 2))
REF_C = "0.35"


def curve(d, metric):
    """-> (x, mean, SE, n splits) per round for one participant's one arm."""
    per = d.pivot_table(index="split", columns="round", values=metric)
    n = per.notna().sum()
    return (d.groupby("round").acquired.mean().reindex(per.columns),
            per.mean(), per.std(ddof=1) / np.sqrt(n), n)


def refs_mean(folder, model, people, metric):
    """-> the MEAN panel's reference: average over targets within a split, then over splits."""
    import pandas as pd
    f = os.path.join(folder, "analysis", "reference_auroc.csv")
    if not os.path.exists(f):
        parts = sorted(glob.glob(os.path.join(folder, "analysis",
                                              "reference_auroc_split*.csv")))
        if not parts:
            return np.nan, np.nan
        R = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
    else:
        R = pd.read_csv(f)
    d = R[(R.model == model) & (R.target.isin(people))]
    if not len(d):
        return np.nan, np.nan
    ps = d.pivot_table(index="split", values=metric)
    u = d.drop_duplicates(["split", "target"])
    prev = (u.n_pos_test.sum() / u.n_test.sum()
            if {"n_pos_test", "n_test"} <= set(d.columns) else np.nan)
    return float(ps.mean().iloc[0]), prev


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="computer_work")
    # The defaults encode the computer_work/sleeping layout, where both scopes ran at W=15 and
    # the personal folder is <t>_20_splits. A target blocked at another W lands in a differently
    # named folder (walking is <t>_w5_20_splits against <t>_w5_selfseed-<m>_...), and without
    # these the script reports the run as missing rather than as misnamed.
    ap.add_argument("--personal", default=PERSONAL,
                    help="personal run folder; {t} is the target (default: %(default)s)")
    ap.add_argument("--pooled", default=POOLED,
                    help="global_lr run folder; {t} is the target and {m} the arm "
                         "(default: %(default)s)")
    ap.add_argument("--method", nargs="*", default=None,
                    help="arms to draw IN the grid. Default: every arm both runs ran under "
                         "the same name (see the module docstring).")
    ap.add_argument("--metric", nargs="+", default=["auprc"], choices=["auroc", "auprc"],
                    help="one figure each (default: auprc)")
    ap.add_argument("--rows", type=int, default=4, help="panel rows; columns follow")
    ap.add_argument("--order", default="gap", choices=["gap", "id"])
    ap.add_argument("--band", action="store_true",
                    help="draw the +/-1 SE band on every curve. Off by default: eight bands "
                         "to a panel hides the lines they belong to.")
    ap.add_argument("--no_refs", action="store_true", help="drop the 100%%-label ceilings")
    ap.add_argument("--share_y", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--out", default=None, help="stem; each figure is <stem>_<metric>.png")
    a = ap.parse_args()

    pers_dir = a.personal.format(t=a.target)
    P_all = load(pers_dir)
    if P_all is None:
        raise SystemExit(f"no per-round CSVs in {pers_dir}")

    # An arm matches only if BOTH runs have it under the same name AND the pooled run folder
    # for it is on disk -- a half-finished fan-out should not silently shrink the figure
    pooled = {}
    for m in sorted(set(P_all.method)):
        G = load(a.pooled.format(t=a.target, m=m))
        if G is not None and (G.method == m).any():
            pooled[m] = G[G.method == m]
    matching = sorted(pooled, key=lambda m: list(METHOD_COLORS).index(m)
                      if m in METHOD_COLORS else len(METHOD_COLORS))
    methods = a.method if a.method else matching
    unknown = [m for m in methods if m not in pooled]
    if unknown:
        raise SystemExit(f"no matching pooled run for {unknown}; arms both runs share are "
                         f"{matching}")
    if not methods:
        raise SystemExit(f"no arm name is shared between {pers_dir} and the global_lr runs")
    dropped = sorted(set(P_all.method) - set(matching))
    if dropped:
        print(f"not drawn, no pooled run under the same name: {', '.join(dropped)}")
        print("  (the EU arms differ by design: personal runs `uncertainty`, pooled `laplace`)")

    people = sorted(set(P_all.target) & set.intersection(*(set(g.target)
                                                           for g in pooled.values())))
    saved, rows = [], []
    for metric in a.metric:
        # gap per (participant, arm) at the last round; the panel order is the arm average
        gap = {}
        for t in people:
            per = {}
            for m in methods:
                p = P_all[(P_all.method == m) & (P_all.target == t)]
                g = pooled[m][pooled[m].target == t]
                per[m] = (p[p["round"] == p["round"].max()][metric].mean()
                          - g[g["round"] == g["round"].max()][metric].mean())
            gap[t] = per
        mean_gap = {t: float(np.mean(list(v.values()))) for t, v in gap.items()}
        order = (sorted(people, key=lambda t: -mean_gap[t]) if a.order == "gap"
                 else sorted(people, key=lambda z: int(z[1:])))
        order = order + ["MEAN"]

        shy = {"yes": True, "no": False}.get(a.share_y, metric == "auroc")
        nrow = a.rows
        ncol = int(np.ceil(len(order) / nrow))
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.45 * ncol, 2.6 * nrow),
                                 sharex=True, sharey=shy, squeeze=False)
        for ax, tgt in zip(axes.ravel(), order):
            prev, shaded = np.nan, False
            for m in methods:
                colour = METHOD_COLORS.get(m, "grey")
                for D, ls in ((P_all[P_all.method == m], PERS_LS), (pooled[m], POOL_LS)):
                    d = D if tgt == "MEAN" else D[D.target == tgt]
                    if not len(d):
                        continue
                    x, mu, se, n = curve(d, metric)
                    ax.plot(x.values, mu.values, color=colour, lw=1.3, ls=ls, zorder=3)
                    if a.band:
                        ax.fill_between(x.values, (mu - se).values, (mu + se).values,
                                        color=colour, alpha=0.12, lw=0, zorder=2)
                    # only the participant's own pool can run dry; shade it once per panel
                    if ls is PERS_LS and n.min() < n.max() and not shaded:
                        ax.axvspan(x[n < n.max()].min(), x.max(), color="0.88", alpha=0.45,
                                   lw=0, zorder=0)
                        shaded = True
            if not a.no_refs:
                for folder, model, ls in ((pers_dir, "personal_full", PERS_LS),
                                          (a.pooled.format(t=a.target, m=methods[0]),
                                           "pooled_full", POOL_LS)):
                    if tgt == "MEAN":
                        v, pv = refs_mean(folder, model, people, metric)
                    else:
                        v, _se, pv = refs(folder, model, tgt, metric)
                    prev = pv if np.isfinite(pv) else prev
                    if np.isfinite(v):
                        ax.axhline(v, color=REF_C, lw=1.0, ls=ls, zorder=1)
            if metric == "auprc" and np.isfinite(prev):
                ax.axhline(prev, color=MUTED, lw=1.0, ls=":", zorder=1)
            pit = "" if not np.isfinite(prev) or metric != "auprc" else f"  ($\\pi$={prev:.2f})"
            if tgt == "MEAN":
                ax.set_title(f"MEAN (n={len(people)}){pit}", fontsize=8, fontweight="bold")
            else:
                ax.set_title(f"{tgt}{pit}  {mean_gap[tgt]:+.2f}", fontsize=8)
            if metric != "auroc":
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.tick_params(labelsize=7)
        for ax in axes.ravel()[len(order):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("labels acquired", fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel(f"test {metric.upper()}", fontsize=8)

        # Two legends: colour says which arm, style says which pool. Splitting them is the
        # point -- one combined legend of eight entries would make the reader decode pairs.
        arm_h = [plt.Line2D([], [], color=METHOD_COLORS.get(m, "grey"), lw=1.8, label=m)
                 for m in methods]
        style_h = [plt.Line2D([], [], color=REF_C, lw=1.5, ls=PERS_LS,
                              label="personal pool (and its 100% ceiling)"),
                   plt.Line2D([], [], color=REF_C, lw=1.5, ls=POOL_LS,
                              label="cohort pool (and its 100% ceiling)")]
        if metric == "auprc":
            style_h.append(plt.Line2D([], [], color=MUTED, lw=1.0, ls=":",
                                      label=r"chance ($\pi$)"))
        l1 = fig.legend(handles=arm_h, loc="upper center", bbox_to_anchor=(0.30, 1.0),
                        ncol=len(arm_h), fontsize=9, frameon=False, title="acquisition",
                        title_fontsize=9)
        fig.add_artist(l1)
        fig.legend(handles=style_h, loc="upper center", bbox_to_anchor=(0.72, 1.0),
                   ncol=len(style_h), fontsize=9, frameon=False, title="pool",
                   title_fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.4)
        stem = a.out or "figures/pools_all_methods"
        out = f"{os.path.splitext(stem)[0]}_{metric}.png"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append(out)
        for m in methods:
            g = np.array([gap[t][m] for t in people])
            rows.append((metric, m, g.mean(), g.std(ddof=1) / np.sqrt(len(g)),
                         int((g > 0).sum()), len(g)))

    print(f"\n{'metric':7s} {'arm':11s} {'mean gap':>9s} {'SE':>7s}  personal pool better")
    for met, m, mu, se, w, n in rows:
        print(f"{met:7s} {m:11s} {mu:+9.4f} {se:7.4f}  {w:2d}/{n}")
    for f in saved:
        print("saved", f)


if __name__ == "__main__":
    main()
