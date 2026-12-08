"""Per-participant AL curve grids, in this repo's house style.

One figure per (sensor setting, pool): the personal pool and the global pool are drawn
SEPARATELY rather than overlaid, because each has its own 100 %-label ceiling and overlaying
them put eight lines in a panel the size of a stamp.

Conventions copied from plots/per_person_grid.py so these sit beside the existing figures:

  colours      plots/palette.py METHOD_COLORS -- random=darkorange, coreset=seagreen,
               uncertainty=steelblue. `margin` here IS skactiveml's UncertaintySampling, so it
               takes the `uncertainty` colour rather than a new one.
  ceiling      a grey "--" line per panel, the repo's `personal_full` style: the model fitted on
               100 % of that pool's labels, i.e. what the budget is chasing.
  legend       one row across the top, no frame.
  panels       box spines, participant id as the title with a grey sub-line, a MEAN panel last.

The values are duplicated rather than imported so this package stays self-contained; palette.py
is the source of truth if they ever diverge.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402

from .data import SETTINGS, canonical_ids                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.environ.get("PP_FIGURES_DIR") or os.path.join(HERE, "figures")

# plots/palette.py METHOD_COLORS, verbatim. `margin` IS skactiveml's UncertaintySampling, so it
# takes the repo's `uncertainty` slot rather than inventing a hue.
COL = {"random": "darkorange", "coreset": "seagreen", "margin": "steelblue",
       "typiclust": "purple", "probcover": "dodgerblue", "eer": "magenta"}
ORDER = ("coreset", "typiclust", "probcover", "eer", "margin", "random")  # random last, as the repo draws it
LABEL = {"margin": "margin (uncertainty)"}
CEIL_COL, CEIL_LS = "grey", "--"
POOL_TITLE = {"personal": "personal pool - the target's own rows only",
              "global": "global pool - any participant's rows may be bought"}
GREY = "#6b6b6b"


def _grid(n, ncol=8, w=2.45, h=2.0):
    nrow = int(np.ceil(n / ncol))
    # the header costs a fixed ~1.1 inches, so a one-row figure (Loc has 5 panels) must be
    # given extra height or tight_layout cannot fit the axes at all
    H = max(h * nrow, h + 1.6)
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, H), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes


def _spread(g, how):
    """-> (mean, half-width of the band) for one grouped series.

    "sd" is the plain standard deviation of the replicates; "se" divides by sqrt(n), i.e. the
    uncertainty of the MEAN rather than the spread of the values. They answer different
    questions and the repo ships both (grid_auroc_sd.png / grid_auroc_se.png), so which one is
    drawn is named in the filename and in the subtitle rather than left to the reader.
    """
    m, sd, n = g.mean(), g.std(), g.size()
    sd = sd.fillna(0.0)
    return m, (sd / np.sqrt(n.clip(lower=1)) if how == "se" else sd)


def _panel(ax, sub, ceiling, title, sub_txt, bold=False, acqs=ORDER, band=True, how="sd",
           by=None, xmin=None):
    """One participant's panel: three acquisition curves, a spread band, grey dashed ceiling.

    `by` names what the band is computed over, purely so the caller cannot silently pass
    pre-averaged data and get a zero-width band -- which is exactly what the MEAN panel did
    before: averaging over targets first left one value per budget, so std() returned NaN.
    """
    if ceiling is not None and np.isfinite(ceiling):
        ax.axhline(ceiling, color=CEIL_COL, ls=CEIL_LS, lw=1.1, zorder=0,
                   label="100% labels" if bold else None)
    for a in acqs:
        q = sub[sub.acquisition == a]
        if q.empty:
            continue
        m, half = _spread(q.groupby("budget")["bal_acc"], how)
        ax.plot(m.index, m.to_numpy(), color=COL[a], lw=1.8 if bold else 1.2,
                marker="o" if bold else None, ms=3, label=LABEL.get(a, a) if bold else None,
                zorder=4)
        if band:
            ax.fill_between(m.index, m - half, m + half, color=COL[a], alpha=0.18, lw=0,
                            zorder=2)
    ax.axhline(0.5, color="mediumblue", lw=1.0, ls=":", zorder=1,
               label="chance (0.5)" if bold else None)
    ax.set_xlim(left=xmin)
    ax.set_title(title, fontsize=9, fontweight="bold" if bold else "normal", pad=12)
    if sub_txt:
        # the 100%-label value, above the title rather than on top of it
        ax.text(0.5, 1.015, sub_txt, transform=ax.transAxes, ha="center", va="bottom",
                color=GREY, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.4)


def person_grid(long, setting, pool, ceil=None, path=None, ncol=8, acqs=ORDER, how="sd",
                ids=None, sort="id", min_budget=None):
    """One panel per target participant, for ONE pool of one sensor setting.

    `sort="id"` lays the panels out in participant order, so the same cell holds the same person
    in every figure and P12 is findable without reading titles. `sort="score"` ranks them by the
    best acquisition's final score instead, which groups the people the method works for -- handy
    for reading one figure, useless for comparing two.

    The MEAN panel is drawn first and in bold, as the repo's grids do, and is the only panel
    carrying legend handles.
    """
    d = long[(long.setting == setting) & (long.pool == pool)]
    if d.empty:
        return None
    # k=0 is not a measurement: with no labels there is no model, and the protocol records
    # chance. Plotting it pins every curve to an identical artificial 0.5 and compresses the
    # range the real points live in. The first real budget is the seed set.
    kmin = min_budget if min_budget is not None else int(d.budget[d.budget > 0].min())
    d = d[d.budget >= kmin]
    if d.empty:
        return None
    # numbered over the whole cohort, so P7 is the same person in every figure
    ids = ids if ids is not None else canonical_ids(long.target.unique())
    kmax = int(d.budget.max())
    acqs = [a for a in acqs if a in set(d.acquisition)]
    cl = (ceil[(ceil.setting == setting) & (ceil.pool == pool)].set_index("target")["bal_acc"]
          if ceil is not None and len(ceil) else pd.Series(dtype=float))

    at_k = d[d.budget == kmax].groupby("target")["bal_acc"].max()
    if sort == "score":
        targets = list(at_k.sort_values(ascending=False).index)
    else:
        # participant order: by the NUMBER in the canonical id, not its string form, so P9
        # precedes P10 instead of following it
        order = {u: i for i, u in enumerate(ids)}
        targets = sorted(at_k.index, key=lambda u: order.get(u, 10 ** 6))
    fig, axes = _grid(len(targets) + 1, ncol=ncol)

    # average WITHIN a target first, then across targets: the band on the MEAN panel is the
    # between-participant spread, not the seed spread, and the two are not the same quantity.
    # (Passing the already-averaged frame straight in is what gave this panel a zero band.)
    per_target = (d.groupby(["acquisition", "budget", "target"])["bal_acc"].mean()
                   .reset_index())
    _panel(axes[0], per_target, float(cl.mean()) if len(cl) else np.nan,
           f"MEAN (n={len(targets)})",
           f"{cl.mean():.2f}" if len(cl) else None, bold=True, acqs=acqs, how=how,
           by="targets", xmin=kmin)
    handles, labels = axes[0].get_legend_handles_labels()

    for ax, t in zip(axes[1:], targets):
        c = cl.get(t, np.nan)
        _panel(ax, d[d.target == t], c, ids.get(t, t[:8]),
               f"{c:.2f}" if np.isfinite(c) else None, acqs=acqs, how=how, by="seeds",
               xmin=kmin)
    for i, ax in enumerate(axes[:len(targets) + 1]):
        if i % ncol == 0:
            ax.set_ylabel("test balanced accuracy", fontsize=8)
        if i >= len(targets) + 1 - ncol:
            ax.set_xlabel("labels bought", fontsize=8)

    extra = ""
    if pool == "global":
        ss = long[(long.setting == setting) & (long.pool == "global")
                  & (long.budget == kmax)].self_share.mean()
        if np.isfinite(ss):
            extra = f" — {ss:.0%} of the budget was spent on the target's own rows"
    word = "SD" if how == "sd" else "SE"
    # The header is laid out in INCHES, not figure fractions: the grid is 1 row deep for Loc
    # and 5 for Acc, so a fractional offset that clears the legend on one overlaps it on the
    # other. Title, subtitle and legend each get a fixed band.
    H = fig.get_figheight()
    fig.text(0.012, 1 - 0.28 / H, f"{setting} — {POOL_TITLE[pool]}{extra}",
             fontsize=12, fontweight="bold", ha="left", va="center")
    fig.text(0.012, 1 - 0.55 / H,
             f"panels in participant order; x starts at the seed set (k={kmin}); "
             f"grey dashed = 100% of that pool's labels; "
             f"band = ±1 {word} across seeds (MEAN panel: across participants)"
             if sort == "id" else
             f"panels sorted by best score at k={kmax}; grey dashed = 100% of that pool's "
             f"labels; band = ±1 {word} across seeds (MEAN panel: across participants)",
             fontsize=9, color=GREY, ha="left", va="center")
    fig.legend(handles, labels, fontsize=10, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 1 - 0.80 / H))
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.10 / H))
    path = path or os.path.join(FIGURES, f"person_{setting}_{pool}_{how}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def run(out, figures=None, pools=("personal", "global"), how="sd", sort="id",
        min_budget=None):
    """One grid per (sensor setting, pool) present in the results."""
    long = pd.read_csv(os.path.join(out, "scores_long.csv"))
    # Numbered from the WHOLE DATASET, not from this label's cohort. Numbering per label made
    # P36 a different person in lying_down (58 participants), computer_work (45) and sleeping
    # (53) -- consistent inside one figure, but silently wrong for any cross-label statement.
    # Falls back to the label's own uuids only if the raw files are unreachable, and says so.
    try:
        from .data import participant_files, uuid_of                     # noqa: PLC0415
        pool_ids = [uuid_of(f) for f in participant_files()]
    except Exception as exc:                                  # noqa: BLE001
        el_path = os.path.join(out, "participants.csv")
        pool_ids = (pd.read_csv(el_path).uuid.unique() if os.path.exists(el_path)
                    else long.target.unique())
        print(f"  WARNING: numbering from this label's cohort only ({exc}); "
              f"P-numbers will not match other labels")
    ids = canonical_ids(pool_ids)
    pd.DataFrame({"participant": list(ids.values()), "uuid": list(ids)}).to_csv(
        os.path.join(out, "participant_ids.csv"), index=False)
    cpath = os.path.join(out, "ceilings.csv")
    ceil = pd.read_csv(cpath) if os.path.exists(cpath) else None
    made = []
    for st in [s for s in SETTINGS if s in set(long.setting)]:
        for pool in pools:
            # each model's figures live in its own subfolder, beside its scores and ceiling
            fdir = figures or os.path.join(out, pool, "figures")
            p = person_grid(long, st, pool, ceil, how=how, ids=ids, sort=sort,
                            min_budget=min_budget,
                            path=os.path.join(fdir, f"person_{st}_{how}.png"))
            if p:
                made.append(p)
    return made


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--pools", nargs="+", default=["personal", "global"])
    ap.add_argument("--band", default="sd", choices=["sd", "se"],
                    help="sd = spread of the replicates (default); se = uncertainty of the mean")
    ap.add_argument("--min_budget", type=int, default=None,
                    help="first budget to plot; default is the seed set (k>0), since k=0 is "
                         "chance by definition rather than a measurement")
    ap.add_argument("--sort", default="id", choices=["id", "score"],
                    help="panel order: participant id (default) or best final score")
    a = ap.parse_args()
    for p in run(a.out, pools=a.pools, how=a.band, sort=a.sort, min_budget=a.min_budget):
        print(p)
