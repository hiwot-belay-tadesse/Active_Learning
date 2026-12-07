"""What each participant's own model actually reads, drawn two ways.

    python plots/person_weight_grid.py --target sleeping
    python plots/person_weight_grid.py --target sleeping --splits 20 --top 24

The weights are the `personal_full` model's: the same LogisticRegression that
personal_al.py fits on 100% of a participant's OWN training blocks to draw the ceiling in
every grid figure, refitted here on each of the --splits day-splits so the coefficient can
be averaged rather than read off one noisy fit. Nothing about the acquisition enters this
figure -- it is the ceiling model, so it says what is learnable from that person at all, not
what active learning managed to find.

Features arrive standardised by the split's own prep (fitted on pooled TRAINING rows), so a
coefficient is the change in log-odds of the positive class per 1 SD of that feature and
magnitudes are comparable WITHIN a person. They are not comparable across people in the
strict sense -- each person's SD is their own -- which is why the heatmap is read column by
column and the bar panels never share a story across panels, only an axis.

Two figures:

* ``_bars``: one panel per participant, the five features pulling hardest toward the label
  and the five pulling hardest away. Colour is the SENSOR FAMILY, not the feature, because
  124 names cannot be a legend and the family is the thing worth comparing across 49 panels;
  the exact names are in analysis/person_top_weights.csv. The x-axis is shared, so a panel of
  short bars is a participant whose model has no strong opinion about anything, and that is
  a finding rather than a drawing accident. Only the single largest bar in a panel is named.

* ``_heatmap``: the --top most-used features against every participant, diverging about
  zero. One ROW with both strong blue and strong red cells is a feature that means opposite
  things for different people -- the thing that makes a cohort-pooled coefficient useless for
  it, since the pooled fit can only average the two away.

Panels and columns are ordered by that participant's ceiling AUPRC when the run folder has
its reference CSVs, so the best-modelled people come first; --order id keeps M1..Mn instead.
"""
import argparse
import glob
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm      # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Four sensor families, four hues. Checked with plots/palette.py's own CIELAB transform under
# a Vienot dichromat simulation: smallest pairwise dE is 32.8 normal, 27.4 protan, 36.3 deutan
# -- the closest pair is the blue and the purple, and it clears the dE 8 floor four times over.
FAMILY_COLORS = {"audio_naive": "#6a3d9a", "raw_acc": "#1f6feb",
                 "watch_acceleration": "#0f7b6c", "proc_gyro": "#d4820a"}
FAMILY_LABEL = {"audio_naive": "audio", "raw_acc": "phone accelerometer",
                "watch_acceleration": "watch accelerometer", "proc_gyro": "gyroscope"}
# Diverging pair, the same two hues personal_vs_global_lr_budget.py already uses for a signed
# quantity, through a NEUTRAL grey midpoint -- never a hue at zero, or a weak weight reads as
# a third category.
NEG, POS = "#b5503f", "#1f6feb"
DIVERGING = LinearSegmentedColormap.from_list("w", [NEG, "#f2f2f2", POS])
INK, MUTED, RULE = "#1a1a1a", "#6b6b6b", "#3a3a3a"
SHORT = {"audio_naive": "au", "raw_acc": "ph", "watch_acceleration": "wa", "proc_gyro": "gy"}


def family(f):
    return f.split(":")[0]


def abbrev(f):
    """-> a feature name short enough to sit beside a bar, with the family still legible."""
    p = f.split(":")
    head = SHORT.get(p[0], p[0][:2])
    tail = ":".join(p[1:])
    for a, b in (("magnitude_", "mag_"), ("acceleration", "acc"), ("relative_directions", "rd"),
                 ("autocorrelation", "acorr"), ("_stats", ""), ("spectrum", "spec"),
                 ("percentile", "pct"), ("log_energy_band", "band"), ("avr_cosine_", "cos_"),
                 ("similarity_lag_range", "lag"), ("normalized_ac", "nac"),
                 ("spectral_entropy", "spec_ent"), ("value_entropy", "val_ent"),
                 ("time_entropy", "t_ent")):
        tail = tail.replace(a, b)
    return f"{head}:{tail}"


def fit_weights(target, n_splits, block, C, max_iter):
    """-> tidy (person, split, feature, w) for the personal_full model on every split."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    from load_data import get_target, load
    from preprocess_data import canonical_ids, prepare_one

    t = get_target(target)
    data, cols = load(t, verbose=True)
    ids = canonical_ids(data)
    rows = []
    for k in range(n_splits):
        sp, ids, _ = prepare_one(data, cols, seed=k, W=block, ids=ids)
        for u in sp.users:
            own = sp.rows_of(u)
            y = sp.y[own]
            if len(np.unique(y)) < 2:         # a split with one class cannot be fitted
                continue
            clf = LogisticRegression(C=C, max_iter=max_iter, class_weight=None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf.fit(sp.Z[own], y)
            rows.extend((sp.ids[u], k, f, w) for f, w in zip(sp.cols, clf.coef_[0]))
        print(f"  split {k} fitted", flush=True)
    return pd.DataFrame(rows, columns=["person", "split", "feature", "w"])


def ceilings(run):
    """-> {person: mean ceiling AUPRC}, or {} when the run has no reference CSVs."""
    f = sorted(glob.glob(os.path.join(run, "analysis", "reference_auroc_personal_split*.csv"))
               + glob.glob(os.path.join(run, "analysis", "reference_auroc_split*.csv")))
    if not f:
        return {}
    R = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    R = R[R.model == "personal_full"]
    return {} if not len(R) else R.groupby("target").auprc.mean().to_dict()


def bars_figure(S, order, ceil, cols, out, metric_name):
    nrow = int(np.ceil(len(order) / cols))
    # headroom for the one name per panel, which is drawn OUTSIDE the bar tip: a label laid
    # over its own bar is the thing that made the first draft of this figure unreadable
    lim = S.groupby("person")["mean"].apply(lambda s: s.abs().nlargest(5).max()).max() * 1.55
    fig, axes = plt.subplots(nrow, cols, figsize=(2.75 * cols, 2.35 * nrow),
                             sharex=True, squeeze=False)
    for ax, p in zip(axes.ravel(), order):
        d = S[S.person == p].sort_values("mean")
        top = pd.concat([d.tail(5), d.head(5)]).sort_values("mean")
        y = np.arange(len(top))
        ax.barh(y, top["mean"].values, height=0.68,
                color=[FAMILY_COLORS.get(family(f), "grey") for f in top.feature],
                edgecolor="white", linewidth=0.5, zorder=3)
        ax.errorbar(top["mean"].values, y, xerr=top.se.values, fmt="none",
                    ecolor=RULE, elinewidth=0.7, capsize=1.5, zorder=4)
        ax.axvline(0, color=RULE, lw=0.9, zorder=2)
        # name only the single bar that carries the panel -- a label on all ten is unreadable
        j = int(np.argmax(np.abs(top["mean"].values)))
        w = top["mean"].values[j]
        ax.annotate(abbrev(top.feature.values[j]), (w, y[j]),
                    xytext=(-5 if w < 0 else 5, 0), textcoords="offset points",
                    ha="right" if w < 0 else "left", va="center",
                    fontsize=5.8, color=INK, zorder=5)
        ax.set_yticks([])
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.7, len(top) - 0.3)
        c = ceil.get(p)
        ax.set_title(f"{p}" + (f"   {metric_name} {c:.2f}" if c is not None else ""),
                     fontsize=8, color=INK)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("0.8")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="0.93", lw=0.6)
    for ax in axes.ravel()[len(order):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("weight (log-odds per 1 SD)", fontsize=7.5, color=MUTED)

    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=FAMILY_LABEL[k])
         for k, c in FAMILY_COLORS.items()]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 1.0), title="sensor family", title_fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.965], h_pad=1.9)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def heatmap_figure(S, order, ceil, top_n, out, metric_name):
    used = []
    for _, d in S.groupby("person"):
        d = d.sort_values("mean")
        used += list(d.tail(5).feature) + list(d.head(5).feature)
    keep = pd.Series(used).value_counts().head(top_n).index.tolist()
    # rows grouped by family, so a reader can see a whole family behaving one way
    keep.sort(key=lambda f: (list(FAMILY_COLORS).index(family(f)), f))
    M = S.pivot(index="feature", columns="person", values="mean").reindex(keep)[order]

    lim = float(np.nanpercentile(np.abs(M.values), 98))
    fig, ax = plt.subplots(figsize=(0.30 * len(order) + 4.6, 0.30 * len(keep) + 2.4))
    im = ax.imshow(M.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim),
                   aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=6.5, rotation=90, color=MUTED)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([abbrev(f) for f in keep], fontsize=7)
    for lab, f in zip(ax.get_yticklabels(), keep):
        lab.set_color(FAMILY_COLORS.get(family(f), INK))
    # a hairline between family blocks, so the grouping is visible without a second legend
    for i in range(1, len(keep)):
        if family(keep[i]) != family(keep[i - 1]):
            ax.axhline(i - 0.5, color="white", lw=2.0)
    ax.set_xlabel(f"participant, ordered by ceiling {metric_name}" if ceil else "participant",
                  fontsize=9, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.012)
    cb.set_label("weight (log-odds per 1 SD)", fontsize=8.5, color=INK)
    cb.ax.tick_params(labelsize=7.5, colors=MUTED)
    cb.outline.set_visible(False)
    ax.set_title("A row with both colours is a feature that means opposite things "
                 "for different people", fontsize=9.5, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out, keep, M


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="sleeping")
    ap.add_argument("--run", default=None,
                    help="personal run folder, for the ceiling used to order the panels "
                         "(default: results/<target>/personal/<target>_20_splits)")
    ap.add_argument("--splits", type=int, default=20, help="day-splits to refit over")
    ap.add_argument("--block", type=int, default=15)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--weights", default=None,
                    help="skip the refit and read a tidy (person, split, feature, w) CSV")
    ap.add_argument("--top", type=int, default=24, help="features in the heatmap")
    ap.add_argument("--cols", type=int, default=7, help="panels per row in the bar figure")
    ap.add_argument("--order", default="ceiling", choices=["ceiling", "id"])
    ap.add_argument("--out", default=None, help="stem; <stem>_bars.png and <stem>_heatmap.png")
    a = ap.parse_args()

    run = a.run or f"results/{a.target}/personal/{a.target}_20_splits"
    if a.weights:
        W = pd.read_csv(a.weights)
    else:
        W = fit_weights(a.target, a.splits, a.block, a.C, a.max_iter)
    g = W.groupby(["person", "feature"]).w
    S = g.agg(mean="mean", sd="std", n="count").reset_index()
    S["se"] = S.sd / np.sqrt(S.n)

    ceil = ceilings(run)
    people = sorted(set(S.person), key=lambda p: int(p[1:]))
    order = (sorted(people, key=lambda p: -ceil.get(p, -np.inf))
             if a.order == "ceiling" and ceil else people)

    stem = a.out or f"results/{a.target}/figures/person_weights"
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    f1 = bars_figure(S, order, ceil, a.cols, f"{stem}_bars.png", "AUPRC")
    f2, keep, M = heatmap_figure(S, order, ceil, a.top, f"{stem}_heatmap.png", "AUPRC")

    print(f"\n{len(people)} participants, {S.feature.nunique()} features, "
          f"{W.split.nunique()} splits, personal_full LR (C={a.C}, W={a.block})")
    flip = ((M > 0).sum(axis=1).clip(upper=len(order)) / len(order))
    tab = pd.DataFrame({"toward": (M > 0).sum(axis=1), "away": (M < 0).sum(axis=1),
                        "mean_w": M.mean(axis=1).round(3),
                        "agree": np.maximum(flip, 1 - flip).round(2)})
    print(f"\nheatmap rows, by how far the cohort agrees on the sign (of {len(order)} people):")
    print(tab.sort_values("agree").to_string())
    print(f"\nsaved {f1}\nsaved {f2}")


if __name__ == "__main__":
    main()
