"""Best arm per target: personal pool vs self-seeded global pool, at a matched budget.

    python plots/best_arm_compare.py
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from palette import METHOD_COLORS                                        # noqa: E402

PERSONAL = "results/computer_work/personal/computer_work_20_splits"
SELF = "results/computer_work/global/computer_work_w15_{m}_r10x3_s5"
SELF_METHODS = ["laplace", "coreset", "typiclust", "probcover", "random"]
REF_SELF = ("results/computer_work/global/"
            "computer_work_w15_random_r10x3_s5/analysis/reference_auroc.csv")
REF_PERSONAL = PERSONAL + "/analysis/reference_auroc.csv"


def load(folder):
    f = sorted(glob.glob(os.path.join(folder, "per_round_split*.csv")))
    return pd.concat([pd.read_csv(x) for x in f], ignore_index=True) if f else None


def best(D, metric, budget=None):
    """-> per target at the LAST round, the best arm's mean metric and that arm's name.

    By round, not `acquired`: a target whose own pool runs dry buys a partial last batch, and
    filtering on the budget would drop it.
    """
    d = D[D["round"] == D["round"].max()]
    per = d.groupby(["target", "method"])[metric].mean().unstack("method")
    return per.max(axis=1), per.idxmax(axis=1), per


def ref(path, model, metric):
    """-> the 100%-label reference, averaged over targets within a split then over splits."""
    d = pd.read_csv(path)
    d = d[d.model == model]
    return d.groupby("split")[metric].mean().mean()


def curves(P, S, a):
    """Mean over targets within a split, then +/-1 SE across splits."""
    fig, axes = plt.subplots(len(a.metric), 2, figsize=(10.4, 4.3 * len(a.metric)),
                             squeeze=False, sharey="row")
    for r, metric in enumerate(a.metric):
        for c, (name, D) in enumerate((("personal pool", P), ("self-seeded global pool", S))):
            ax = axes[r][c]
            for m in sorted(D.method.unique()):
                d = D[D.method == m]
                # by ROUND, not `acquired`: a target whose own pool runs out buys a partial
                # batch, and that `acquired` value then holds one target, not 43
                g = d.groupby(["split", "round"])[metric].mean().unstack(0)
                mu, se = g.mean(axis=1), g.std(axis=1, ddof=1) / np.sqrt(g.shape[1])
                xs = d.groupby("round").acquired.mean().reindex(mu.index)
                col = METHOD_COLORS.get(m, "grey")
                ax.plot(xs.values, mu.values, color=col, lw=1.8, label=m)
                ax.fill_between(xs.values, mu - se, mu + se, color=col, alpha=0.15, lw=0)
            r_self = ref(REF_SELF, "mixed_full", metric)
            r_pers = ref(REF_PERSONAL, "personal_full", metric)
            # each panel gets its OWN design's 100%-label ceiling
            v, col, lab = ((r_pers, "black", "personal_full") if c == 0 else
                           (r_self, "#b2182b", "mixed_full"))
            ax.axhline(v, color=col, ls="--", lw=1.6,
                       label=f"{lab}, 100% labels ({v:.3f})")
            ax.set_title(f"{name}   {metric.upper()}", fontsize=10)
            ax.set_xlabel("labels acquired")
            ax.grid(alpha=0.3)
            ax.legend(frameon=False, fontsize=8, loc="lower right")
        axes[r][0].set_ylabel(f"mean {metric.upper()} over 43 targets")
    fig.tight_layout()
    out = a.out.replace("best_arm", "mean_curves")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {out}")


def per_target_bars(P, S, a):
    """Per target at the final budget: grouped bars, personal vs self, ordered by the gap."""
    metric = a.metric[-1]
    bp, _, _ = best(P, metric, a.budget)
    bs, _, _ = best(S, metric, a.budget)
    tg = sorted(set(bp.index) & set(bs.index))
    d = (bs[tg] - bp[tg]).sort_values(ascending=False)
    o = list(d.index)
    x = np.arange(len(o))

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    ax = axes[0]
    ax.bar(x - 0.2, bp[o].values, width=0.38, color="black", label="personal pool")
    ax.bar(x + 0.2, bs[o].values, width=0.38, color="#b2182b",
           label="self-seeded global pool")
    pi = P[P.acquired == a.budget].groupby("target").pi.mean() if "pi" in P else None
    ax.set_ylabel(f"best-arm {metric.upper()} at {a.budget} labels")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.bar(x, d.values, width=0.7,
           color=np.where(d.values > 0, "#b2182b", "black"), linewidth=0)
    ax.axhline(0, color="0.3", lw=1)
    ax.set_ylabel(f"self $-$ personal")
    ax.set_xticks(x)
    ax.set_xticklabels(o, rotation=90, fontsize=8, fontweight="bold")
    ax.set_xlabel("participant  (ordered by the gap: self better on the left)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    out = a.out.replace("best_arm", "per_target")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  self wins {int((d > 0).sum())}/{len(d)}, personal wins {int((d < 0).sum())}")
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", nargs="+", default=["auroc", "auprc"])
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--out", default="figures/r_10/best_arm_personal_vs_self.png")
    a = ap.parse_args()

    P = load(PERSONAL)
    S = pd.concat([load(SELF.format(m=m)) for m in SELF_METHODS], ignore_index=True)
    for name, D in (("personal", P), ("self", S)):
        print(f"{name}: {D.split.nunique()} splits, {D.target.nunique()} targets, "
              f"arms {sorted(D.method.unique())}")

    curves(P, S, a)
    per_target_bars(P, S, a)

    fig, axes = plt.subplots(1, len(a.metric), figsize=(5.4 * len(a.metric), 5.2))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, a.metric):
        bp, ap_, _ = best(P, metric, a.budget)
        bs, as_, _ = best(S, metric, a.budget)
        t = sorted(set(bp.index) & set(bs.index), key=lambda s: int(s[1:]))
        x, y = bp[t].values, bs[t].values
        d = y - x
        from scipy.stats import wilcoxon
        print(f"\n{metric.upper()} at {a.budget} labels, best arm per target:")
        print(f"  personal {x.mean():.4f}   self {y.mean():.4f}   "
              f"self-personal {d.mean():+.4f} (SE {d.std(ddof=1) / np.sqrt(len(d)):.4f}), "
              f"self better on {int((d > 0).sum())}/{len(d)}, p={wilcoxon(d).pvalue:.3g}")
        print("  winning arm, personal: " + ", ".join(
            f"{k} {v}" for k, v in ap_[t].value_counts().items()))
        print("  winning arm, self:     " + ", ".join(
            f"{k} {v}" for k, v in as_[t].value_counts().items()))

        lim = [min(x.min(), y.min()) - 0.02, max(x.max(), y.max()) + 0.02]
        ax.plot(lim, lim, ls="--", color="0.5", lw=1)
        ax.scatter(x, y, s=26, color="#2166ac", alpha=0.85, linewidth=0)
        for i, s in enumerate(t):
            ax.annotate(s, (x[i], y[i]), fontsize=6, color="0.35",
                        xytext=(3, 2), textcoords="offset points")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"personal pool: best arm {metric.upper()}")
        ax.set_ylabel(f"self-seeded global pool: best arm {metric.upper()}")
        ax.set_title(f"{metric.upper()} at {a.budget} labels   "
                     f"self$-$personal {d.mean():+.3f}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
