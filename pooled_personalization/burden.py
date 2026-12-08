"""Labeling-burden distribution for the global pool.

The personal arm is trivial: all k labels land on the one target, so burden = k on one person.
The global arm is the interesting case -- k labels are bought from whoever the acquisition
function picks, so the cohort shares the annotation work. These plots answer "how evenly?".

Two views, both from results/<label>/queries_long.csv (global arm only; the personal arm is not
logged because its answer is known):

  rank curve   donors ranked heaviest-first, y = mean labels that rank supplies out of the
               budget. Concrete units. Grey "--" = a perfectly even split, k / n_donors.
  Lorenz       cumulative share of labels vs cumulative share of donors, with the Gini of the
               per-run burden vector. Grey "--" = the equality diagonal.

Colours, ordering and the grey-dashed reference convention are plots.py's, which are
plots/palette.py's.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
import numpy as np                                                     # noqa: E402
import pandas as pd                                                    # noqa: E402

from .data import query_log                                             # noqa: E402
from .plots import COL, ORDER, LABEL, CEIL_COL, CEIL_LS, GREY, FIGURES   # noqa: E402

KEYS = ["setting", "acquisition", "seed", "target"]


def load(path):
    """-> the global-arm query log, one row per bought label."""
    return pd.read_csv(path, usecols=["setting", "target", "acquisition", "seed", "owner"])


def burden_matrix(q, setting, acq):
    """-> (runs x donors) array of labels bought from each donor, one row per (seed, target).

    The donor universe is every owner seen anywhere in this setting: the global pool is the same
    membership for every target, so a donor who sold nothing in a run is a real zero, not a
    missing cell. Rows are NOT aligned to donors -- each row is sorted heaviest-first, because
    the question is the shape of the burden, not which person carried it.
    """
    universe = q.loc[q.setting == setting, "owner"].unique()
    sub = q[(q.setting == setting) & (q.acquisition == acq)]
    m = (sub.groupby(["seed", "target", "owner"], observed=True).size()
            .unstack("owner").reindex(columns=universe).fillna(0.0).to_numpy())
    m = -np.sort(-m, axis=1)                        # heaviest donor first, within each run
    return m


def gini(m):
    """-> one Gini per run (row). 0 = every donor sells the same count, 1 = one donor sells all."""
    v = np.sort(m, axis=1)
    n = v.shape[1]
    c = np.cumsum(v, axis=1)
    return (n + 1 - 2 * c.sum(axis=1) / c[:, -1]) / n


def tables(q, settings=None, acqs=ORDER):
    """-> (rank_long, summary). rank_long is the mean burden per donor rank; summary is per cell."""
    settings = settings or [s for s in q.setting.unique()]
    rank, summ = [], []
    for s in settings:
        for a in acqs:
            if not ((q.setting == s) & (q.acquisition == a)).any():
                continue
            m = burden_matrix(q, s, a)
            g = gini(m)
            budget = m.sum(axis=1).mean()
            mean = m.mean(axis=0)
            for i, v in enumerate(mean, start=1):
                rank.append(dict(setting=s, acquisition=a, rank=i, labels=v,
                                 share=v / budget))
            summ.append(dict(setting=s, acquisition=a, n_donors=m.shape[1], budget=budget,
                             even=budget / m.shape[1], top1=mean[0], top1_share=mean[0] / budget,
                             top5_share=mean[:5].sum() / budget,
                             zero_donors=float((m == 0).sum(axis=1).mean()),
                             gini=g.mean(), gini_sd=g.std(ddof=1)))
    return pd.DataFrame(rank), pd.DataFrame(summ)


def _figure(n, ncol=4, w=3.3, h=2.9):
    """A plain grid with room reserved at the top for a two-line title and a one-row legend."""
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow + 1.3), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes


def _header(fig, acqs, title, sub, nrow):
    """Title on top, legend in its own row beneath it, axes below that."""
    h = [plt.Line2D([], [], color=COL[a], lw=2, label=LABEL.get(a, a)) for a in acqs]
    h.append(plt.Line2D([], [], color=CEIL_COL, ls=CEIL_LS, lw=1.6, label="even split"))
    top = 1 - 0.95 / (2.9 * nrow + 1.3)             # keep the header a fixed height in inches
    fig.text(0.5, 0.995, title, ha="center", va="top", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.995 - 0.62 / (2.9 * nrow + 1.3), sub, ha="center", va="top",
             fontsize=9.5, color=GREY)
    fig.legend(handles=h, loc="upper center",
               bbox_to_anchor=(0.5, 0.995 - 1.05 / (2.9 * nrow + 1.3)),
               ncol=len(h), frameon=False, fontsize=9.5, handlelength=2.0,
               columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, top - 0.55 / (2.9 * nrow + 1.3)))


def rank_grid(rank, summ, label, path=None, acqs=ORDER, ncol=4):
    """One panel per setting: mean labels bought from the donor at each rank."""
    settings = list(summ.setting.unique())
    nrow = int(np.ceil(len(settings) / ncol))
    fig, axes = _figure(len(settings), ncol=ncol)
    for ax, s in zip(axes, settings):
        row = summ[summ.setting == s].iloc[0]
        for a in acqs:
            g = rank[(rank.setting == s) & (rank.acquisition == a)]
            if g.empty:
                continue
            ax.plot(g["rank"], g.labels, color=COL[a], lw=1.8)
        ax.axhline(row.even, color=CEIL_COL, ls=CEIL_LS, lw=1.6)
        ax.set_title(s, fontsize=11, fontweight="bold")
        ax.text(0.97, 0.95, f"{int(row.n_donors)} donors\nbudget {int(row.budget)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=GREY)
        ax.set_xlabel("donor rank (heaviest first)", fontsize=9)
        ax.set_ylabel("labels bought", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlim(1, row.n_donors)
        ax.set_ylim(0, None)
    _header(fig, acqs, f"Labeling burden across the cohort - {label}, global pool",
            "grey = a perfectly even split; the personal arm instead puts the whole "
            "budget on one person", nrow)
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return fig


def lorenz_grid(rank, summ, label, path=None, acqs=ORDER, ncol=4):
    """One panel per setting: cumulative share of labels vs cumulative share of donors."""
    settings = list(summ.setting.unique())
    nrow = int(np.ceil(len(settings) / ncol))
    fig, axes = _figure(len(settings), ncol=ncol)
    for ax, s in zip(axes, settings):
        row = summ[summ.setting == s].iloc[0]
        txt = []
        for a in acqs:
            g = rank[(rank.setting == s) & (rank.acquisition == a)].sort_values("rank")
            if g.empty:
                continue
            n = len(g)
            x = np.arange(1, n + 1) / n
            y = np.cumsum(g.share.to_numpy())
            ax.plot(np.r_[0, x], np.r_[0, y / y[-1]], color=COL[a], lw=1.8)
            gi = summ[(summ.setting == s) & (summ.acquisition == a)].gini.iloc[0]
            txt.append((a, gi))
        ax.plot([0, 1], [0, 1], color=CEIL_COL, ls=CEIL_LS, lw=1.6)
        ax.set_title(s, fontsize=11, fontweight="bold")
        for i, (a, gi) in enumerate(sorted(txt, key=lambda z: -z[1])):
            ax.text(0.97, 0.44 - 0.058 * i, f"G={gi:.2f} {LABEL.get(a, a).split()[0]}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=COL[a])
        ax.set_xlabel("share of donors (heaviest first)", fontsize=9)
        ax.set_ylabel("share of labels", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    _header(fig, acqs, f"Burden concentration (Lorenz) - {label}, global pool",
            "the diagonal is an even split; a curve bowed to the top-left means a few "
            "participants do most of the labeling", nrow)
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return fig


def run(out, figures=None, label=None, acqs=ORDER):
    """out = results/<label>/ . Writes both figures plus burden_by_rank.csv / burden_summary.csv."""
    figures = figures or FIGURES
    os.makedirs(figures, exist_ok=True)
    label = label or os.path.basename(os.path.normpath(out))
    q = load(query_log(out))
    rank, summ = tables(q, acqs=acqs)
    rank.to_csv(os.path.join(out, "burden_by_rank.csv"), index=False)
    summ.to_csv(os.path.join(out, "burden_summary.csv"), index=False)
    paths = [os.path.join(figures, f"burden_rank_{label}.png"),
             os.path.join(figures, f"burden_lorenz_{label}.png")]
    rank_grid(rank, summ, label, paths[0], acqs=acqs)
    lorenz_grid(rank, summ, label, paths[1], acqs=acqs)
    for p in paths:
        print("wrote", p)
    return rank, summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="results/<label>/ directory")
    ap.add_argument("--figures", default=None)
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    _, summ = run(a.out, a.figures, a.label)
    print(summ.round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------
# Is contribution proportional to how much data a person has in the pool?
#
# Null model: a donor holding s% of the global pool's rows should supply s% of the bought labels.
# `random` satisfies it by construction, so it is drawn as a reference series -- if the grey
# diagonal is right, random must sit on it, and any departure by the acquisition under test is
# the acquisition's doing rather than a bookkeeping error.
# --------------------------------------------------------------------------------------------

def contribution_table(out, setting, acqs):
    """-> one row per donor per acquisition: pool share, observed share of bought labels, ratio."""
    q = pd.read_csv(query_log(out),
                    usecols=["setting", "acquisition", "seed", "target", "owner"])
    q = q[q.setting == setting]
    p = pd.read_csv(os.path.join(out, "participants.csv"),
                    usecols=["uuid", "setting", "n_pool", "pool_pos", "pool_neg",
                             "usable_as_source"])
    p = p[(p.setting == setting) & p.usable_as_source].set_index("uuid")
    ids = pd.read_csv(os.path.join(out, "participant_ids.csv")).set_index("uuid").participant

    runs = q.groupby(["acquisition", "seed", "target"]).ngroups / max(q.acquisition.nunique(), 1)
    frames = []
    for a in acqs:
        n = q.loc[q.acquisition == a, "owner"].value_counts().rename("n_labels")
        d = p.join(n).fillna({"n_labels": 0}).reset_index(names="uuid")
        d["acquisition"] = a
        d["pid"] = ids.reindex(d.uuid).to_numpy()
        d["pool_share"] = d.n_pool / d.n_pool.sum()
        d["obs_share"] = d.n_labels / d.n_labels.sum()
        d["ratio"] = d.obs_share / d.pool_share
        d["per_run"] = d.n_labels / runs                 # mean labels bought per (seed, target)
        d["pos_frac"] = d.pool_pos / d.n_pool
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def contribution_plot(tab, setting, acq, label, path=None, reference="random", n_annot=6):
    """Two panels: share-vs-share against the proportional diagonal, and the over/under ratio."""
    main = tab[tab.acquisition == acq].sort_values("pool_share")
    ref = tab[tab.acquisition == reference].sort_values("pool_share") if reference else None
    c, rc = COL.get(acq, "seagreen"), COL.get(reference, GREY)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 5.6))

    # ---- panel A: observed share vs pool share -------------------------------------------
    lo = min(main.pool_share.min(), main[main.obs_share > 0].obs_share.min()) * 100 * 0.75
    hi = max(main.pool_share.max(), main.obs_share.max()) * 100 * 1.4
    ax.plot([lo, hi], [lo, hi], color=CEIL_COL, ls=CEIL_LS, lw=1.6, zorder=1)
    if ref is not None:
        ax.scatter(ref.pool_share * 100, ref.obs_share * 100, s=42, facecolors="none",
                   edgecolors=rc, lw=1.4, zorder=2, label=f"{reference} (reference)")
    ax.scatter(main.pool_share * 100, main.obs_share * 100, s=70, color=c,
               edgecolors="white", lw=1.2, zorder=3, label=acq)
    for _, r in pd.concat([main.nlargest(n_annot, "ratio"),
                           main.nsmallest(3, "ratio")]).iterrows():
        ax.annotate(r.pid, (r.pool_share * 100, r.obs_share * 100), textcoords="offset points",
                    xytext=(7, 2), fontsize=8.5, color=c if r.ratio > 1 else GREY)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("share of the global pool's rows (%)", fontsize=10)
    ax.set_ylabel("share of all labels bought (%)", fontsize=10)
    ax.set_title("A. contribution vs availability", fontsize=11, fontweight="bold", loc="left")
    ax.text(0.03, 0.035, "on the grey line = contributes exactly in proportion to its data",
            transform=ax.transAxes, fontsize=8.5, color=GREY, va="bottom")
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # ---- panel B: over / under contribution ----------------------------------------------
    bx.axhline(1.0, color=CEIL_COL, ls=CEIL_LS, lw=1.6, zorder=1)
    if ref is not None:
        bx.scatter(ref.pool_share * 100, ref.ratio, s=42, facecolors="none", edgecolors=rc,
                   lw=1.4, zorder=2)
    bx.scatter(main.pool_share * 100, main.ratio, s=70, color=c, edgecolors="white", lw=1.2,
               zorder=3)
    for _, r in pd.concat([main.nlargest(n_annot, "ratio"),
                           main.nsmallest(3, "ratio")]).iterrows():
        bx.annotate(r.pid, (r.pool_share * 100, r.ratio), textcoords="offset points",
                    xytext=(7, 2), fontsize=8.5, color=c if r.ratio > 1 else GREY)
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xlabel("share of the global pool's rows (%)", fontsize=10)
    bx.set_ylabel("labels bought / labels expected", fontsize=10)
    bx.set_title("B. over- and under-contribution", fontsize=11, fontweight="bold", loc="left")
    bx.text(0.97, 0.035, "above 1 = asked for more than its data share; below 1 = less",
            transform=bx.transAxes, fontsize=8.5, color=GREY, va="bottom", ha="right")

    for a_ in (ax, bx):
        a_.tick_params(labelsize=9)

    r_main = np.corrcoef(main.pool_share, main.obs_share)[0, 1]
    fig.suptitle(f"Does a bigger pool mean a bigger share of the labeling? - "
                 f"{label}, {setting}, {acq}, global pool", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.925, f"{len(main)} donors, {int(main.n_labels.sum()):,} labels bought across "
                         f"all targets and seeds   |   r(pool share, label share) = {r_main:.2f}"
                         + (f"   vs {np.corrcoef(ref.pool_share, ref.obs_share)[0, 1]:.2f} for "
                            f"{reference}" if ref is not None else ""),
             ha="center", fontsize=9.5, color=GREY)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    return fig
