"""Personal LR vs pooled LR at a MATCHED budget: one dot per participant, per arm.

    python plots/personal_vs_global_lr_budget.py
    python plots/personal_vs_global_lr_budget.py --round 10 --metric auroc

Both runs are the same sklearn LogisticRegression with the same block, seed, splits and
budget (3 own seed + rounds x batch). The ONLY thing that differs is the pool the acquisition
draws from -- `target_only` in results/<target>/personal/, `cohort` in results/<target>/global_lr/
-- so a difference at a fixed round is attributable to the pool and nothing else.

Each dot is one participant: the mean over splits of (personal - global_lr) at that round, with
the difference taken INSIDE a split first, so the pairing survives -- both settings ran the same
split function with the same seed, hence the same test rows. The black marker is the mean over
participants with +/-1 SE.

Arms are paired by name. The EU arms are NOT comparable -- personal_al.py runs `uncertainty`
(least-confident) where pooled_lr_al.py runs `laplace` -- so they are dropped rather than lined
up; --arms overrides. `best` is the per-participant maximum over that setting's arms and is
optimistically biased in BOTH settings (the max is taken on the same data it is read off, with
no held-out arm selection), which is why it is drawn apart from the honest per-arm columns.

Colour encodes the sign only, and redundantly: position relative to the zero line already says
it. Blue/red rather than the green/red of personalisation_gain_bar.py because that green sits
under the chroma floor and the pair separates by only dE 7 for a deutan reader.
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

# Validated diverging pair (scripts/validate_palette.js, light surface): every check PASS,
# worst CVD separation dE 26.7 (protan). The red is the one personalisation_gain_bar.py
# already uses for "the other model wins", so the two figures stay readable together.
WIN, LOSE = "#1f6feb", "#b5503f"
INK, MUTED = "#1a1a1a", "#6b6b6b"

PERSONAL = "results/{t}/personal/{t}_20_splits"
POOLED = "results/{t}/global_lr/{t}_w15_selfseed-{m}_r10x3_s0"
POOLED_ARMS = ["laplace", "coreset", "typiclust", "probcover", "random"]
# The column order per_person_grid.py already draws the methods in, so a reader moving between
# the two figures meets the arms in the same sequence. Anything unlisted sorts to the end.
ORDER = ["laplace", "laplace_pool", "laplace_people", "laplace_var", "coreset",
         "typiclust", "probcover", "uncertainty", "eer", "random"]


def load(folder):
    """-> every per-split frame in one run folder, or None when the folder has none."""
    f = sorted(glob.glob(os.path.join(folder, "per_round_split*.csv")))
    return pd.concat([pd.read_csv(x) for x in f], ignore_index=True) if f else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="computer_work")
    ap.add_argument("--personal", default=None, help="override the personal run folder")
    ap.add_argument("--pooled_glob", default=None,
                    help="override the pooled run folders, with {m} for the arm")
    ap.add_argument("--round", type=int, default=None,
                    help="round to read; default = the last round both settings reached")
    ap.add_argument("--metric", nargs="+", default=["auroc", "auprc"],
                    choices=["auroc", "auprc"], help="one panel each (default: both)")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="arms to pair; default = every arm BOTH settings ran under the same "
                         "name, which drops the EU arms on purpose (see the module docstring)")
    ap.add_argument("--no_best", action="store_true", help="drop the `best` column")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    pers = a.personal or PERSONAL.format(t=a.target)
    P = load(pers)
    if P is None:
        raise SystemExit(f"no per-round CSVs in {pers}")
    tmpl = a.pooled_glob or POOLED
    G = [load(tmpl.format(t=a.target, m=m)) for m in POOLED_ARMS]
    G = pd.concat([g for g in G if g is not None], ignore_index=True)
    if not len(G):
        raise SystemExit(f"no per-round CSVs under {tmpl.format(t=a.target, m='<arm>')}")

    # The last round BOTH settings reached, so neither is read past where the other stops
    R = a.round if a.round is not None else int(min(P["round"].max(), G["round"].max()))
    P, G = P[P["round"] == R], G[G["round"] == R]
    arms = a.arms if a.arms is not None else sorted(
        set(P.method) & set(G.method),
        key=lambda m: ORDER.index(m) if m in ORDER else len(ORDER))
    if not arms:
        raise SystemExit(f"no arm name is shared: personal has {sorted(set(P.method))}, "
                         f"pooled has {sorted(set(G.method))}")
    dropped = sorted((set(P.method) | set(G.method)) - set(arms))

    cols, labels = [], []
    for m in arms:
        p = P[P.method == m].set_index(["split", "target"])
        g = G[G.method == m].set_index(["split", "target"])
        cols.append((m, p, g))
        labels.append(m)
    if not a.no_best:
        labels.append("best")

    n_m = len(a.metric)
    fig, axes = plt.subplots(1, n_m, figsize=(1.55 * len(labels) * n_m + 1.6, 4.3),
                             squeeze=False, sharey=True)
    rng = np.random.default_rng(0)
    summary = {}
    # Every panel's points FIRST, so the shared y range is the union over metrics. Setting it
    # per panel would not work: the axes share y, so the last set_ylim wins and the earlier
    # panel's win-count row can end up outside the visible range.
    pts = {}
    for metric in a.metric:
        per_arm = []
        for m, p, g in cols:
            d = (p[metric] - g[metric]).dropna()
            per_arm.append(d.groupby(level="target").mean())
        if not a.no_best:
            bp = P.groupby(["target", "method"])[metric].mean().unstack().max(axis=1)
            bg = G.groupby(["target", "method"])[metric].mean().unstack().max(axis=1)
            per_arm.append((bp - bg).dropna())
        pts[metric] = per_arm
    lo = min(dd.min() for v in pts.values() for dd in v)
    top = max(dd.max() for v in pts.values() for dd in v)
    pad = 0.11 * (top - lo)

    for c, metric in enumerate(a.metric):
        ax, per_arm = axes[0][c], pts[metric]
        for i, d in enumerate(per_arm):
            # deterministic jitter: the same participant lands in the same place in both panels
            x = i + (rng.random(len(d)) - 0.5) * 0.42
            ax.scatter(x, d.values, s=17, lw=0.5, edgecolor="white", zorder=2, alpha=0.85,
                       c=[WIN if v > 0 else LOSE for v in d.values])
            mu, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            ax.errorbar(i, mu, yerr=se, fmt="o", ms=7, mfc="white", mec=INK, mew=1.5,
                        ecolor=INK, elinewidth=1.6, capsize=3.5, capthick=1.4, zorder=3)
            # selective direct labels: the mean and the win count, not a number per dot
            ax.annotate(f"{mu:+.3f}", (i, mu), textcoords="offset points", xytext=(11, 1),
                        fontsize=8, color=INK, fontweight="bold", va="center", zorder=4,
                        bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85))
            summary.setdefault(metric, []).append(
                (labels[i], mu, se, int((d > 0).sum()), len(d)))

        # Headroom for the win-count row, so it never lands on a dot or on the title
        ax.set_ylim(lo - pad, top + 3.1 * pad)
        for i, d in enumerate(per_arm):
            ax.annotate(f"{int((d > 0).sum())}/{len(d)}", (i, top + 1.5 * pad),
                        ha="center", fontsize=7.5, color=MUTED)
        ax.axhline(0, color=INK, lw=1.0, zorder=1)
        if not a.no_best:                       # `best` is a different kind of quantity
            ax.axvline(len(labels) - 1.5, color="0.85", lw=1.0, ls=(0, (3, 3)), zorder=0)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(f"{metric.upper()}", fontsize=10, color=INK, loc="left", pad=6)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.92", lw=0.7)
    axes[0][0].set_ylabel(f"personal $-$ global_lr   (round {R})", fontsize=9, color=INK)

    h = [plt.Line2D([], [], marker="o", ls="", mec="white", mew=0.5, mfc=WIN,
                    label="personal pool better"),
         plt.Line2D([], [], marker="o", ls="", mec="white", mew=0.5, mfc=LOSE,
                    label="cohort pool better"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.5,
                    label="mean $\\pm$1 SE over participants")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               fontsize=8.5, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])

    out = a.out or f"figures/personal_vs_global_lr_round{R}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")

    print(f"round {R}, {P.target.nunique()} participants, {P.split.nunique()} splits")
    if dropped:
        print(f"  arms not paired (name appears in one setting only): {', '.join(dropped)}")
    for metric, rows in summary.items():
        print(f"  {metric}:")
        for name, mu, se, w, n in rows:
            print(f"    {name:11s} {mu:+.4f} (SE {se:.4f})  personal better on {w}/{n}")
    print("saved", out)


if __name__ == "__main__":
    main()
