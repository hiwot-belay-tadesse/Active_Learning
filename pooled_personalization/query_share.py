"""One figure per acquisition: the learning curve above, who it queried below, same x-axis.

Adapted from plots/al_and_query_share.py for this package's global-pool runs. Same two stacked
panels sharing the x-axis, so a bend in the curve can be read against what the method was buying
at that moment:

  1. mean test balanced accuracy over targets, +-1 SE across targets, with random drawn behind it
     for reference and the global-pool 100 %-label ceiling as the usual grey "--".
  2. source x round heatmap of `query share - pool share`, aggregated over targets and seeds.
     Red = that participant supplied more of the round's labels than their size in the pool
     warrants, blue = less. Rows are sorted by that method's own marginal deviation, so the
     participants it OVER-queries sit at the top and the ones it UNDER-queries at the bottom,
     and the order differs from method to method by design.

The colour scale is per-figure and TWO-SLOPED: `query share - pool share` cannot fall below
`-pool_share`, because you cannot buy negative labels, so the negative and positive ranges are
not the same size and a symmetric scale would hide one of them. Each side gets its own half of
the map; colour distance is therefore not comparable across zero, nor across methods.

Differences from the original, all forced by this experiment's design:

  * only the GLOBAL arm has a provenance log. In the personal arm every label is the target's own
    by construction, so `query share - pool share` is not a question.
  * pool share is read straight from participants.csv (`n_pool` over the usable sources of that
    setting) rather than recomputed from the raw files -- the global pool is built from exactly
    those rows, so this is the same number without the load.
  * the x-axis is labels bought, not round, because the curve is scored at the budget ladder
    (0, 10, 20, 40, 80, 160) while the log has every round. One axis, two sampling rates.

    python -m pooled_personalization.query_share --out pooled_personalization/results/lying_down_batch10
    python -m pooled_personalization.query_share --out ... --setting EF --acq coreset random
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib.colors import TwoSlopeNorm                              # noqa: E402

from .data import query_log                                             # noqa: E402
from .plots import COL, ORDER, LABEL, CEIL_COL, CEIL_LS, GREY, FIGURES  # noqa: E402


def pool_shares(out, setting):
    """-> Series indexed by participant id: each usable source's share of the global pool's rows.

    This is the null model the heatmap is read against. A donor holding s of the pool should
    supply s of every round's labels; the heatmap shows the departure from that.
    """
    p = pd.read_csv(os.path.join(out, "participants.csv"),
                    usecols=["uuid", "setting", "n_pool", "usable_as_source"])
    p = p[(p.setting == setting) & p.usable_as_source]
    ids = pd.read_csv(os.path.join(out, "participant_ids.csv")).set_index("uuid").participant
    s = pd.Series(p.n_pool.to_numpy(), index=ids.reindex(p.uuid).to_numpy(), dtype=float)
    return s / s.sum()


def curve(D, setting, acq):
    """-> (budgets, mean, se). Averaged within target over seeds first, then across targets.

    Seeds are repeats of the same person, so pooling them with the targets would shrink the band
    by sqrt(n_seeds) and claim a precision the 55-participant sample does not have.
    """
    g = D[(D.setting == setting) & (D.pool == "global") & (D.acquisition == acq)
          & (D.budget > 0)]          # k=0 is the empty model; the grids start at the seed set
    per = g.groupby(["target", "budget"]).bal_acc.mean().unstack("budget")
    mu = per.mean()
    se = per.std(ddof=1) / np.sqrt(per.notna().sum())
    return mu.index.to_numpy(), mu.to_numpy(), se.to_numpy()


def enrichment(Qm, P, rows, ks):
    """-> (len(rows) x len(ks)) matrix of `query share - pool share`, one column per round."""
    M = np.zeros((len(rows), len(ks)))
    for j, k in enumerate(ks):
        g = Qm[Qm.k_after == k]
        s = g.pid.value_counts(normalize=True) if len(g) else pd.Series(dtype=float)
        M[:, j] = [s.get(p, 0.0) - P[p] for p in rows]
    return M


def figure(D, Q, C, P, setting, acq, label, path=None, sort="overquery"):
    Qm = Q[Q.acquisition == acq]
    ks = sorted(Qm.k_after.unique())
    step = ks[1] - ks[0] if len(ks) > 1 else 10
    pids = list(P.sort_values(ascending=False).index)                   # biggest pool first

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 9.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.0, 3.4]))

    # --- 1. learning curve, with random behind it ----------------------------------------
    if acq != "random":
        b, mu, _ = curve(D, setting, "random")
        axes[0].plot(b, mu, color=COL["random"], lw=1.2, alpha=0.8, zorder=1, label="random")
    b, mu, se = curve(D, setting, acq)
    axes[0].plot(b, mu, color=COL.get(acq, "grey"), lw=2.0, zorder=3,
                 label=LABEL.get(acq, acq))
    axes[0].fill_between(b, mu - se, mu + se, color=COL.get(acq, "grey"), alpha=0.18, lw=0,
                         zorder=2)
    ceil = C[(C.setting == setting) & (C.pool == "global")].bal_acc.mean()
    axes[0].axhline(ceil, color=CEIL_COL, ls=CEIL_LS, lw=1.6, zorder=1,
                    label="100 % of the global pool")
    axes[0].set_ylabel("mean test balanced accuracy", fontsize=9)
    axes[0].legend(fontsize=8, loc="lower right", frameon=False)
    axes[0].grid(alpha=0.25, lw=0.6)
    n_t = D[(D.setting == setting) & (D.pool == "global")].target.nunique()
    n_s = D.seed.nunique()
    axes[0].set_title(f"{LABEL.get(acq, acq)} -- learning curve and query provenance "
                      f"({label}, {setting}, global pool, {n_t} targets, {n_s} seeds)",
                      fontsize=11, fontweight="bold")

    # --- 2. source x round enrichment -----------------------------------------------------
    if sort == "id":
        rows = sorted(pids, key=lambda z: int(str(z)[1:]))
    elif sort == "pool":
        rows = pids
    else:                                       # most over-queried first, least last
        tot = Qm.pid.value_counts().reindex(pids).fillna(0.0)
        rows = list((tot / tot.sum() - P).sort_values(ascending=False).index)
    M = enrichment(Qm, P, rows, ks)

    lo, hi = float(M.min()), float(M.max())
    if lo < 0 < hi:
        kw = dict(norm=TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi))
    else:
        lim = max(abs(lo), abs(hi)) or 1e-9
        kw = dict(vmin=-lim, vmax=lim)
    im = axes[1].imshow(M, cmap="RdBu_r", aspect="auto",
                        extent=(ks[0] - step / 2, ks[-1] + step / 2, len(rows) - 0.5, -0.5), **kw)
    axes[1].set_yticks(range(len(rows)))
    axes[1].set_yticklabels(rows, fontsize=6)
    axes[1].set_ylabel(f"source (queries came from), sorted by {sort}: "
                       f"over-queried at the top", fontsize=9)
    axes[1].set_xlabel("labels bought", fontsize=10)
    axes[1].set_xticks(ks)
    axes[1].tick_params(axis="x", labelsize=8)
    cb = fig.colorbar(im, ax=axes[1], fraction=0.035, pad=0.02)
    cb.set_label("query share $-$ pool share", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)

    ss = Qm.groupby("k_after").is_self.mean().reindex(ks)
    return dict(acq=acq, self_first=100 * ss.iloc[0], self_last=100 * ss.iloc[-1],
                unbiased=100 * float(P.mean()), top=rows[0], bottom=rows[-1],
                top_dev=100 * (Qm.pid.value_counts(normalize=True).get(rows[0], 0.0) - P[rows[0]]))


def run(out, setting="EF", acqs=None, figures=None, label=None, sort="overquery",
        combine=False, per_acq=True):
    figures = figures or FIGURES
    os.makedirs(figures, exist_ok=True)
    label = label or os.path.basename(os.path.normpath(out))

    D = pd.read_csv(os.path.join(out, "scores_long.csv"),
                    usecols=["setting", "target", "pool", "acquisition", "seed", "budget",
                             "bal_acc"])
    C = pd.read_csv(os.path.join(out, "ceilings.csv"))
    Q = pd.read_csv(query_log(out),
                    usecols=["setting", "acquisition", "seed", "target", "k_after", "owner",
                             "is_self"])
    Q = Q[Q.setting == setting]
    ids = pd.read_csv(os.path.join(out, "participant_ids.csv")).set_index("uuid").participant
    Q["pid"] = ids.reindex(Q.owner).to_numpy()
    P = pool_shares(out, setting)

    acqs = acqs or [a for a in ORDER if a in set(Q.acquisition)]
    print(f"{len(Q):,} queries, {len(P)} sources, {setting}, acquisitions {acqs}")

    if combine:
        p = os.path.join(figures, f"al_and_query_share_{label}_{setting}_ALL.png")
        combined(D, Q, C, P, setting, acqs, label, p, sort=("pool" if sort == "overquery"
                                                            else sort))
        print(f"  combined -> {os.path.basename(p)}")
        if not per_acq:
            return
    for a in acqs:
        p = os.path.join(figures, f"al_and_query_share_{label}_{setting}_{a}.png")
        s = figure(D, Q, C, P, setting, a, label, p, sort=sort)
        print(f"  {a:10s} self-share k={min(Q.k_after)} {s['self_first']:5.1f}% -> "
              f"k={max(Q.k_after)} {s['self_last']:5.1f}%  (unbiased {s['unbiased']:.1f}%)   "
              f"most over-queried {s['top']} ({s['top_dev']:+.1f} pp)   -> {os.path.basename(p)}")


def combined(D, Q, C, P, setting, acqs, label, path=None, sort="pool"):
    """All acquisitions in one figure: curves on the top row, provenance heatmaps below.

    Two deliberate differences from the per-method figures, both because the point of combining
    them is comparison:

      * ONE row order shared by every panel (pool size, biggest first, by default) instead of each
        method's own over-query ranking. A per-method order makes the panels individually
        readable and jointly meaningless -- row 3 would be a different person in each.
      * ONE colour scale, two-sloped over the pooled range, and one colorbar. Per-panel scales
        would make `random`'s +-0.004 noise look exactly like `coreset`'s +-0.15 concentration.
        The cost is that the near-proportional methods render almost blank -- which is the
        finding, not a defect. Each panel's own max deviation is printed above it.
    """
    ks = sorted(Q.k_after.unique())
    step = ks[1] - ks[0] if len(ks) > 1 else 10
    pids = list(P.sort_values(ascending=False).index)
    if sort == "id":
        rows = sorted(pids, key=lambda z: int(str(z)[1:]))
    elif sort == "overquery":                  # rank by the WORST offender, applied to all panels
        ref = max(acqs, key=lambda a: float(np.abs(enrichment(
            Q[Q.acquisition == a], P, pids, ks)).max()))
        tot = Q[Q.acquisition == ref].pid.value_counts().reindex(pids).fillna(0.0)
        rows = list((tot / tot.sum() - P).sort_values(ascending=False).index)
    else:
        rows = pids

    mats = {a: enrichment(Q[Q.acquisition == a], P, rows, ks) for a in acqs}
    lo = min(float(m.min()) for m in mats.values())
    hi = max(float(m.max()) for m in mats.values())
    norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi) if lo < 0 < hi else None
    kw = dict(norm=norm) if norm else dict(vmin=-max(abs(lo), abs(hi)), vmax=max(abs(lo), abs(hi)))

    n = len(acqs)
    fig, axes = plt.subplots(2, n, figsize=(2.95 * n + 1.1, 9.4), squeeze=False,
                             gridspec_kw=dict(height_ratios=[2.0, 3.6], hspace=0.13, wspace=0.07))
    ceil = C[(C.setting == setting) & (C.pool == "global")].bal_acc.mean()
    _, rnd_mu, _ = curve(D, setting, "random")
    b_rnd, _, _ = curve(D, setting, "random")

    ylo, yhi = [], []
    for j, a in enumerate(acqs):
        ax = axes[0][j]
        if a != "random":
            ax.plot(b_rnd, rnd_mu, color=COL["random"], lw=1.2, alpha=0.8, zorder=1,
                    label="random")
        b, mu, se = curve(D, setting, a)
        ax.plot(b, mu, color=COL.get(a, "grey"), lw=2.0, zorder=3, label=LABEL.get(a, a))
        ax.fill_between(b, mu - se, mu + se, color=COL.get(a, "grey"), alpha=0.18, lw=0, zorder=2)
        ax.axhline(ceil, color=CEIL_COL, ls=CEIL_LS, lw=1.6, zorder=1)
        ax.set_title(LABEL.get(a, a), fontsize=11, fontweight="bold", color=COL.get(a, "grey"))
        ax.grid(alpha=0.25, lw=0.6)
        ax.tick_params(labelsize=8)
        ax.set_xlim(ks[0] - step / 2, ks[-1] + step / 2)
        ylo.append((mu - se).min()); yhi.append(ceil)
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("mean test balanced accuracy", fontsize=9)

        bx = axes[1][j]
        M = mats[a]
        im = bx.imshow(M, cmap="RdBu_r", aspect="auto",
                       extent=(ks[0] - step / 2, ks[-1] + step / 2, len(rows) - 0.5, -0.5), **kw)
        bx.set_xlabel("labels bought", fontsize=9)
        bx.set_xticks(ks[1::3])
        bx.tick_params(axis="x", labelsize=8)
        bx.text(0.5, 1.012, f"max {100 * np.abs(M).max():.1f} pp off proportional",
                transform=bx.transAxes, ha="center", va="bottom", fontsize=8, color=GREY)
        if j:
            bx.set_yticks([])
        else:
            bx.set_yticks(range(len(rows)))
            bx.set_yticklabels(rows, fontsize=5)
            bx.set_ylabel(f"source (queries came from), sorted by {sort}", fontsize=9)

    pad = 0.02
    for j in range(n):
        axes[0][j].set_ylim(min(ylo) - pad, max(yhi) + pad)
    axes[0][0].legend(fontsize=7.5, loc="lower right", frameon=False)

    cb = fig.colorbar(im, ax=axes[1].tolist(), fraction=0.016, pad=0.012)
    cb.set_label("query share $-$ pool share   (one scale for all panels)", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    n_t = D[(D.setting == setting) & (D.pool == "global")].target.nunique()
    fig.suptitle(f"Learning curve and query provenance, all acquisitions - "
                 f"{label}, {setting}, global pool ({n_t} targets, {D.seed.nunique()} seeds)",
                 fontsize=13, fontweight="bold", y=0.965)
    fig.text(0.5, 0.932, "grey dashed = 100 % of the global pool   |   red = that source supplied "
                         "more of the round's labels than its size in the pool warrants, blue = "
                         "less", ha="center", fontsize=9, color=GREY)
    if path:
        fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results/<label>/ directory")
    ap.add_argument("--setting", default="EF")
    ap.add_argument("--acq", nargs="*", default=None, help="default: all found, house order")
    ap.add_argument("--figures", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--combined", action="store_true",
                    help="also draw every acquisition in one figure, on ONE shared colour scale "
                         "and ONE shared row order (per-method sorting is meaningless side by "
                         "side -- row 3 would be a different person in each panel)")
    ap.add_argument("--only_combined", action="store_true",
                    help="draw only that figure, not the six per-method ones")
    ap.add_argument("--sort", default="overquery", choices=["overquery", "pool", "id"],
                    help="row order: by the method's marginal deviation (default), pool size, "
                         "or participant number")
    a = ap.parse_args()
    run(a.out, a.setting, a.acq, a.figures, a.label, a.sort,
        combine=a.combined or a.only_combined, per_acq=not a.only_combined)
