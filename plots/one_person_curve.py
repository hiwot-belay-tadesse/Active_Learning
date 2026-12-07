"""One participant, one arm: the personal pool and the cohort pool on the same axes.

    python plots/one_person_curve.py                        # M22, typiclust, AUPRC
    python plots/one_person_curve.py --person M8 --method coreset --metric auroc

An exploratory single-panel view of what the grid shows 43 at a time: x is labels acquired,
y is the score, one line per POOL with a +/-1 SE band over splits. Both runs are the same
LogisticRegression at the same budget and the same splits, so the gap between the lines is the
pool and nothing else.

Each pool's own 100%-label ceiling is drawn dashed in its own colour -- personal_full for the
target-only pool, pooled_full for the cohort pool -- so each line is read against the ceiling of
ITS OWN estimator, never the other's. For AUPRC the dotted grey line is chance, this target's
test positive rate, which is where a useless model sits.

A participant's own pool can run DRY before the last round: the later rounds then average fewer
splits than the early ones, and the band narrows for a reason that has nothing to do with the
acquisition. Where that happens the affected stretch is shaded and the split count is printed,
rather than quietly averaged over.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same validated pair as personal_vs_global_lr_budget.py (all checks PASS, worst CVD dE 26.7),
# and the same side each colour stands for, so the two figures can sit together.
PERS_C, POOL_C = "#1f6feb", "#b5503f"
INK, MUTED = "#1a1a1a", "#6b6b6b"

PERSONAL = "results/{t}/personal/{t}_20_splits"
POOLED = "results/{t}/global_lr/{t}_w15_selfseed-{m}_r10x3_s0"


def load(folder):
    f = sorted(glob.glob(os.path.join(folder, "per_round_split*.csv")))
    return pd.concat([pd.read_csv(x) for x in f], ignore_index=True) if f else None


def refs(folder, model, person, metric):
    """-> (mean, SE) of a 100%-label reference for one participant, or (nan, nan)."""
    f = os.path.join(folder, "analysis", "reference_auroc.csv")
    if not os.path.exists(f):
        parts = sorted(glob.glob(os.path.join(folder, "analysis",
                                              "reference_auroc_split*.csv")))
        if not parts:
            return np.nan, np.nan, np.nan
        R = pd.concat([pd.read_csv(x) for x in parts], ignore_index=True)
    else:
        R = pd.read_csv(f)
    d = R[(R.model == model) & (R.target == person)]
    if not len(d):
        return np.nan, np.nan, np.nan
    prev = np.nan
    if {"n_pos_test", "n_test"} <= set(d.columns):
        prev = d.n_pos_test.sum() / d.n_test.sum()
    return d[metric].mean(), d[metric].std(ddof=1) / np.sqrt(len(d)), prev


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="computer_work")
    ap.add_argument("--person", default="M22", help="participant id, e.g. M22")
    ap.add_argument("--method", default="typiclust", help="the arm, by its name in the CSVs")
    ap.add_argument("--metric", default="auprc", choices=["auroc", "auprc"])
    ap.add_argument("--no_refs", action="store_true", help="drop the 100%%-label ceilings")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pers_dir = PERSONAL.format(t=a.target)
    pool_dir = POOLED.format(t=a.target, m=a.method)
    P, G = load(pers_dir), load(pool_dir)
    for D, where in ((P, pers_dir), (G, pool_dir)):
        if D is None:
            raise SystemExit(f"no per-round CSVs in {where}")

    series, notes = [], []
    for name, D, colour, folder, ref_model in (
            ("personal pool", P, PERS_C, pers_dir, "personal_full"),
            ("cohort pool", G, POOL_C, pool_dir, "pooled_full")):
        d = D[(D.target == a.person) & (D.method == a.method)]
        if not len(d):
            raise SystemExit(f"{a.person!r} / {a.method!r} not in {folder}; that run has "
                             f"methods {sorted(set(D.method))}")
        per = d.pivot_table(index="split", columns="round", values=a.metric)
        n = per.notna().sum()                       # splits behind each round
        mu, se = per.mean(), per.std(ddof=1) / np.sqrt(n)
        x = d.groupby("round").acquired.mean().reindex(mu.index)
        series.append((name, colour, x, mu, se, n, folder, ref_model))
        if n.min() < n.max():
            dry = int(n.idxmin())
            notes.append(f"{name}: pool runs dry -- splits fall {n.max()} -> {n.min()} "
                         f"by round {dry}")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    prev = np.nan
    for name, colour, x, mu, se, n, folder, ref_model in series:
        ax.plot(x.values, mu.values, color=colour, lw=2.0, zorder=3, label=name)
        ax.fill_between(x.values, (mu - se).values, (mu + se).values, color=colour,
                        alpha=0.16, lw=0, zorder=2)
        # the stretch averaging fewer splits than the figure's head
        if n.min() < n.max():
            first = x[n < n.max()].min()
            ax.axvspan(first, x.max(), color="0.88", alpha=0.45, lw=0, zorder=0)
            # y in AXES fraction, not data: the limits are not settled yet, and the top of
            # the shaded span is the one place no curve or ceiling can reach
            ax.annotate(f"{name.split()[0]} pool dry:\nfewer splits from here",
                        (first, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(4, -4), textcoords="offset points",
                        fontsize=7.5, color=MUTED, va="top", ha="left")
        if not a.no_refs:
            v, vse, pv = refs(folder, ref_model, a.person, a.metric)
            prev = pv if np.isfinite(pv) else prev
            if np.isfinite(v):
                ax.axhline(v, color=colour, lw=1.3, ls="--", zorder=1)
                ax.annotate(f"{ref_model} {v:.3f}", (x.max(), v), xytext=(-2, 4),
                            textcoords="offset points", ha="right", fontsize=8, color=colour)
    if a.metric == "auprc" and np.isfinite(prev):
        ax.axhline(prev, color=MUTED, lw=1.2, ls=":", zorder=1)
        ax.annotate(f"chance $\\pi$={prev:.3f}", (0, prev), xytext=(2, 4),
                    textcoords="offset points", fontsize=8, color=MUTED)

    ax.set_xlabel("labels acquired", fontsize=9.5, color=INK)
    ax.set_ylabel(f"test {a.metric.upper()}", fontsize=9.5, color=INK)
    ax.set_title(f"{a.person} -- {a.method}, {a.metric.upper()}   "
                 f"(dashed: each pool's own 100%-label ceiling)", fontsize=10, color=INK)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.tick_params(labelsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.92", lw=0.7)
    fig.tight_layout()

    out = a.out or f"figures/{a.person}_{a.method}_{a.metric}_pools.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")

    print(f"{a.person} / {a.method} / {a.metric}")
    for name, colour, x, mu, se, n, folder, ref_model in series:
        print(f"  {name:14s} round 0 {mu.iloc[0]:.3f} -> last {mu.iloc[-1]:.3f} "
              f"(SE {se.iloc[-1]:.3f}) over {int(n.iloc[-1])} split(s), "
              f"{x.iloc[-1]:.1f} labels")
    for t in notes:
        print(f"  NOTE  {t}")
    print("saved", out)


if __name__ == "__main__":
    main()
