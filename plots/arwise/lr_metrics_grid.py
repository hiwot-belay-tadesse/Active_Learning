"""Personal-LR performance on ArWISE Work, one panel per metric, participants on a shared x.

The unit is a BURST -- one wake-up of the watch, five raw readings over ~4 s, collapsed from the
five nested rows the feature generator emits for it. See arwise/personal_lr.py for why. The x
labels therefore count bursts, and two participants of the nine are absent: p001 (15 positive
bursts) and p005 (3) fall under the 20-positive floor once the same event is no longer counted
five times.

Four stacked panels over one participant axis, so a person who is hard on one metric can be
followed down the column and checked against the others.

One evaluation is drawn: the chronological 70/30 split by day -- train on the first 70% of a
participant's labelled days, test on the remainder. `--both` adds the day-grouped 5-fold CV
arm beside it, which is worth a look because the two disagree sharply on the small
participants: p004's 3-day test window puts it at chance here and at 0.744 under CV.

Every panel carries its own null, and they are not the same number:
  bal_acc, AUROC   0.5, a flat line -- the metrics are already prevalence-corrected
  AUPRC            the participant's OWN positive rate, so the null is a STEP, not a line
  F1               no clean null; the positive-rate step is drawn as a weak reference only

    python plots/arwise/lr_metrics_grid.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

MAIN_C, ALT_C = "#1f6feb", "#b5503f"          # validated pair: CVD dE 26.7
INK, MUTED, GRID = "#24292f", "#6b6b6b", "#d8dee4"
METRICS = [("bal_acc", "balanced accuracy"), ("auroc", "AUROC"),
           ("auprc", "AUPRC"), ("f1", "F1")]


def figure(A, B, path, title):
    """`A` is the arm the nulls and means are computed from; `B` is optional company."""
    pids = list(A.index)
    x = np.arange(len(pids))
    w = 0.36 if B is not None else 0.6
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(1.28 * len(pids) + 3.0, 10.2),
                             sharex=True, gridspec_kw=dict(hspace=0.18))

    for ax, (col, name) in zip(axes, METRICS):
        # labels live in a right-hand margin of their own; over the last column they ran
        # into that participant's value labels
        rx = len(pids) - 0.34
        off = w / 2 if B is not None else 0.0
        ax.bar(x - off, A[col].values, width=w, color=MAIN_C, label=A.attrs["name"])
        for xi, v in zip(x - off, A[col].values):
            ax.text(xi, v + 0.022, f"{v:.2f}", ha="center", fontsize=7.5, color=MAIN_C)
        if B is not None:
            ax.bar(x + off, B[col].reindex(pids).values, width=w, color=ALT_C,
                   label=B.attrs["name"])
            for xi, v in zip(x + off, B[col].reindex(pids).values):
                if np.isfinite(v):
                    ax.text(xi, v + 0.022, f"{v:.2f}", ha="center", fontsize=7, color=ALT_C)

        # the null, per panel
        if col in ("bal_acc", "auroc"):
            ax.axhline(0.5, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
            ax.text(rx, 0.5, " chance\n 0.50", fontsize=7, color=MUTED, va="center")
        else:
            base = A["pos_rate"].values
            ax.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[base, base[-1]], where="post",
                    color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=0)
            ax.text(rx, base[-1], " positive\n rate", fontsize=7, color=MUTED, va="center")
        # the cohort mean of the primary evaluation, as a thin rule
        ax.axhline(A[col].mean(), color=MAIN_C, lw=0.9, alpha=0.45, zorder=0)
        # also in the right margin: at the left it was clipped by the y-axis labels
        ax.text(rx, A[col].mean(), f" mean\n {A[col].mean():.2f}", fontsize=7,
                color=MAIN_C, va="center")

        ax.set_ylim(0, 1.12)
        ax.set_xlim(-0.72, len(pids) + 0.42)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel(name, fontsize=9.5, color=INK)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)

    if B is not None:      # one series needs no legend box -- the title names it
        axes[0].legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left",
                       bbox_to_anchor=(0.0, 1.30))
    axes[-1].set_xticks(x)
    # TEST-set sizes, not the participant's totals. Pairing test positives with the full
    # labelled count read as a far lower positive rate than the panel's own null step shows.
    if "train_days" in A:
        tick = [f"{p}\ntest {int(A.n_pos[p])} pos / {int(A.n[p])}\n"
                f"{int(A.train_days[p])}d train -> {int(A.test_days[p])}d test" for p in pids]
        axes[-1].set_xlabel("participant  (counts are BURSTS, not CSV rows)", fontsize=9,
                            color=MUTED, labelpad=8)
    else:
        tick = [f"{p}\n{int(A.n_pos[p])} pos / {int(A.n_labelled[p])}\n"
                f"{int(A.n_days[p])} days" for p in pids]
    axes[-1].set_xticklabels(tick, fontsize=7.5, color=INK)
    fig.suptitle(title, fontsize=12, fontweight="bold", color=INK, x=0.012, ha="left",
                 y=1 - 0.26 / fig.get_size_inches()[1])
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unit", default="burst", choices=["burst", "row"])
    ap.add_argument("--cv", default=None)
    ap.add_argument("--temporal", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--positive", default="Work")
    ap.add_argument("--both", action="store_true", help="draw the day-grouped CV arm too")
    a = ap.parse_args()
    cv = a.cv or f"figures/arwise_c08_personal_lr_{a.unit}_day_cv.csv"
    tp = a.temporal or f"figures/arwise_c08_personal_lr_{a.unit}_temporal.csv"
    out = a.out or f"figures/arwise_c08_personal_lr_{a.unit}_grid.png"
    A = pd.read_csv(tp).set_index("pid")
    A.attrs["name"] = "temporal 70/30 by day"
    B = None
    if a.both:
        B = pd.read_csv(cv).set_index("pid")
        B.attrs["name"] = "day-grouped 5-fold CV"
    unit = "bursts" if a.unit == "burst" else "rows"
    figure(A, B, out,
           f"ArWISE c08 -- personal logistic regression, {a.positive} vs all other labelled "
           f"activities, one {a.unit} per observation\ntrain on each participant's first 70% "
           f"of labelled days, test on the last 30%  ({len(A)} participants, "
           f"{int(A.n_features.iloc[0])} features, {int(A.n_labelled.sum()):,} labelled "
           f"{unit})")
