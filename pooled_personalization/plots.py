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
from scipy.stats import spearmanr                                       # noqa: E402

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
    # which corpus this tree came from. Shards carry it; a tree written before the column
    # existed is ExtraSensory, which was then the only one. It decides BOTH the setting order
    # (ArWISE has Att and Clock, which are not in ExtraSensory's SETTINGS and would otherwise
    # be silently dropped from the loop) and whose participant ids the P-numbers come from.
    from .data import dataset                                            # noqa: PLC0415
    ds = dataset(long.dataset.dropna().iloc[0]
                 if "dataset" in long and long.dataset.notna().any() else "extrasensory")
    # Numbered from the WHOLE DATASET, not from this label's cohort. Numbering per label made
    # P36 a different person in lying_down (58 participants), computer_work (45) and sleeping
    # (53) -- consistent inside one figure, but silently wrong for any cross-label statement.
    # Falls back to the label's own uuids only if the raw files are unreachable, and says so.
    try:
        pool_ids = ds.list_ids()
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
    for st in [s for s in ds.settings if s in set(long.setting)]:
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


# --------------------------------------------------------------------------------------------
# The 100 %-label ceilings, per participant: what each pool is worth with NO budget limit.
# This is the AL curves' asymptote, so it answers "is pooling ever better for this person?"
# separately from "can 160 labels find it?".
# --------------------------------------------------------------------------------------------
PERSONAL_C, POOLED_C = "#1f6feb", "#b5503f"      # plots/personal_vs_global_lr_bars.py's pair
INK, MUTED = "#24292f", "#6b6b6b"


def ceiling_bars(ceil, label, path=None, ids=None, settings=None, sort="id", chance=0.5):
    """Paired bars per participant, one row per sensor setting. -> path.

    Bars are the ceiling itself rather than the gap, so the LEVEL is readable too: a participant
    whose two bars are both at 0.55 is a different story from one at 0.95 vs 0.90, and a gap plot
    hides that. The two dashed lines are the cohort means of each pool, so a bar can be read
    against its own pool's average as well as against its twin.
    """
    settings = settings or [s for s in SETTINGS if s in set(ceil.setting)]
    # a one-row figure must not spend the same inches on the header as a seven-row one does,
    # or the single panel is squeezed into a strip
    ph = 4.2 if len(settings) == 1 else 2.35
    H = ph * len(settings) + (1.1 if len(settings) == 1 else 0.0)
    fig, axes = plt.subplots(len(settings), 1, figsize=(15.5, H), squeeze=False)
    axes = axes.ravel()
    for ax, st in zip(axes, settings):
        g = ceil[ceil.setting == st].pivot_table(index="target", columns="pool", values="bal_acc")
        g = g.dropna(subset=["personal", "global"])
        g["pid"] = [ids.get(u, u) for u in g.index] if ids is not None else g.index
        if sort == "gap":
            g = g.sort_values(g["global"] - g.personal, ascending=False)
        elif sort == "personal":
            g = g.sort_values("personal", ascending=False)
        else:
            g = g.sort_values(key=lambda s: [int(str(v)[1:]) for v in s], by="pid")

        x = np.arange(len(g))
        w = 0.40
        ax.bar(x - w / 2, g.personal, w, color=PERSONAL_C, lw=0, zorder=2, label="personal")
        ax.bar(x + w / 2, g["global"], w, color=POOLED_C, lw=0, zorder=2, label="global")
        for v, c in ((g.personal.mean(), PERSONAL_C), (g["global"].mean(), POOLED_C)):
            ax.axhline(v, color=c, lw=1.0, ls=(0, (4, 3)), zorder=1, alpha=0.9)
            ax.annotate(f"{v:.3f}", xy=(1.002, v), xycoords=("axes fraction", "data"),
                        fontsize=7.5, color=c, va="center", annotation_clip=False)
        ax.axhline(chance, color=MUTED, lw=1.0, ls=":", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(g.pid, fontsize=6.5, rotation=90)
        ax.set_xlim(-0.8, len(g) - 0.2)
        ax.set_ylim(min(0.45, float(min(g.personal.min(), g["global"].min())) - 0.03), 1.0)
        ax.grid(axis="y", color="0.92", lw=0.7)
        ax.set_axisbelow(True)
        d = g["global"] - g.personal
        ax.set_title(f"{st}   n={len(g)}   global - personal {d.mean():+.3f}, "
                     f"global better for {int((d > 0).sum())}/{len(g)}",
                     fontsize=9.5, fontweight="bold", loc="left", color=INK)
        ax.tick_params(axis="y", labelsize=8)
    top = 1 - 0.18 / H           # the header is sized in INCHES, not figure fraction
    fig.suptitle(f"100 %-label ceilings per participant - {label}", fontsize=13,
                 fontweight="bold", y=top)
    fig.text(0.5, top - 0.30 / H, "every label in that pool is bought; no acquisition, no "
                                  "budget.   dotted = chance;   dashed = each pool's cohort mean",
             ha="center", va="top", fontsize=9, color=MUTED)
    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=t)
         for c, t in ((PERSONAL_C, "personal pool"), (POOLED_C, "global pool"))]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, top - 0.52 / H),
               ncol=2, frameon=False, fontsize=9.5)
    fig.supylabel("test balanced accuracy", fontsize=10, color=INK, x=0.006)
    fig.tight_layout(rect=(0.012, 0, 0.985, top - 0.80 / H))
    if path:
        fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    return path


def ceiling_diff(ceil, label, path=None, ids=None, settings=None, sort="gap"):
    """The same ceilings as a signed difference: one bar per participant, global - personal.

    Diverging by sign rather than by series: a bar above zero is painted the global pool's hue
    and one below it the personal pool's, so the two figures stay readable together. Sorted by
    the gap, which turns the cohort into a profile -- how many are helped, how many hurt, and by
    how much -- at the cost of the level, which `ceiling_bars` keeps.
    """
    settings = settings or [s for s in SETTINGS if s in set(ceil.setting)]
    ph = 4.2 if len(settings) == 1 else 2.35
    H = ph * len(settings) + (1.1 if len(settings) == 1 else 0.0)
    fig, axes = plt.subplots(len(settings), 1, figsize=(15.5, H), squeeze=False)
    axes = axes.ravel()
    for ax, st in zip(axes, settings):
        g = ceil[ceil.setting == st].pivot_table(index="target", columns="pool", values="bal_acc")
        g = g.dropna(subset=["personal", "global"])
        g["pid"] = [ids.get(u, u) for u in g.index] if ids is not None else g.index
        g["d"] = g["global"] - g.personal
        g = (g.sort_values("d", ascending=False) if sort == "gap"
             else g.sort_values(key=lambda s: [int(str(v)[1:]) for v in s], by="pid"))

        x = np.arange(len(g))
        ax.bar(x, g.d, 0.72, lw=0, zorder=2,
               color=[POOLED_C if v > 0 else PERSONAL_C for v in g.d])
        ax.axhline(0, color=INK, lw=1.0, zorder=3)
        ax.axhline(g.d.mean(), color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate(f"mean {g.d.mean():+.3f}", xy=(1.002, g.d.mean()),
                    xycoords=("axes fraction", "data"), fontsize=7.5, color=MUTED,
                    va="center", annotation_clip=False)
        ax.set_xticks(x)
        ax.set_xticklabels(g.pid, fontsize=6.5, rotation=90)
        ax.set_xlim(-0.8, len(g) - 0.2)
        lim = float(np.abs(g.d).max()) * 1.12
        ax.set_ylim(-lim, lim)
        ax.grid(axis="y", color="0.92", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_title(f"{st}   n={len(g)}   mean {g.d.mean():+.3f}   "
                     f"pooling helps {int((g.d > 0).sum())}, hurts {int((g.d < 0).sum())}",
                     fontsize=9.5, fontweight="bold", loc="left", color=INK)
        ax.tick_params(axis="y", labelsize=8)
    top = 1 - 0.18 / H
    fig.suptitle(f"What the global pool is worth per participant, at 100 % labels - {label}",
                 fontsize=13, fontweight="bold", y=top)
    fig.text(0.5, top - 0.30 / H,
             "global ceiling minus personal ceiling.   above zero = that person is better served "
             "by the cohort's labels than by their own",
             ha="center", va="top", fontsize=9, color=MUTED)
    h = [plt.Rectangle((0, 0), 1, 1, color=POOLED_C, label="global pool better"),
         plt.Rectangle((0, 0), 1, 1, color=PERSONAL_C, label="personal pool better")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, top - 0.52 / H),
               ncol=2, frameon=False, fontsize=9.5)
    fig.supylabel("global - personal (balanced accuracy)", fontsize=10, color=INK, x=0.006)
    fig.tight_layout(rect=(0.012, 0, 0.985, top - 0.80 / H))
    if path:
        fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    return path


def hurt_profile(ceil, label, setting="EF", path=None, ids=None, annotate=0.10):
    """Were the participants pooling hurts already doing well on their own?

    Panel A puts the gap against the personal ceiling, so "hurt" and "already good" can be read
    as one relationship rather than two lists. Panel B is a dumbbell for the hurt participants
    only -- personal dot, global dot, the line between them is the loss -- which keeps the LEVEL
    visible: a 0.09 loss from 0.97 is a different claim from a 0.09 loss from 0.55.
    """
    g = ceil[ceil.setting == setting].pivot_table(index="target", columns="pool",
                                                  values="bal_acc").dropna()
    g["pid"] = [ids.get(u, u) for u in g.index] if ids is not None else g.index
    g["d"] = g["global"] - g.personal
    hurt, helped = g[g.d < 0], g[g.d > 0]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.8, 5.8),
                                 gridspec_kw=dict(width_ratios=[1.25, 1.0]))

    # --- A. gap vs personal ceiling -------------------------------------------------------
    ax.axhline(0, color=INK, lw=1.0, zorder=3)
    ax.scatter(helped.personal, helped.d, s=70, color=POOLED_C, edgecolors="white", lw=1.2,
               zorder=2, label=f"pooling helps ({len(helped)})")
    ax.scatter(hurt.personal, hurt.d, s=70, color=PERSONAL_C, edgecolors="white", lw=1.2,
               zorder=2, label=f"pooling hurts ({len(hurt)})")
    b, a = np.polyfit(g.personal, g.d, 1)
    xs = np.linspace(g.personal.min(), g.personal.max(), 50)
    ax.plot(xs, a + b * xs, color=MUTED, lw=1.4, ls=(0, (4, 3)), zorder=1)
    # Only the movers are named here. The cluster around zero is ~20 points inside 0.05 of
    # balanced accuracy and labelling it produces unreadable overstrike; panel B names every
    # hurt participant anyway, so nothing is lost.
    named = pd.concat([g[g.d > annotate], hurt.nsmallest(3, "d")])
    placed = []                                   # (x, y) in axes fraction, for collision checks
    xr = (g.personal.max() - g.personal.min()) or 1.0
    yr = (g.d.max() - g.d.min()) or 1.0
    for _, r in named.iterrows():
        fx, fy = (r.personal - g.personal.min()) / xr, (r.d - g.d.min()) / yr
        dx, dy = (7, 3)
        for ox, oy in ((7, 3), (7, -9), (-26, 3), (-26, -9), (7, 11)):
            cand = (fx + ox / 420.0, fy + oy / 300.0)
            if all(abs(cand[0] - q[0]) > 0.055 or abs(cand[1] - q[1]) > 0.040 for q in placed):
                dx, dy = ox, oy
                placed.append(cand)
                break
        else:
            placed.append((fx + 7 / 420.0, fy + 3 / 300.0))
        ax.annotate(r.pid, (r.personal, r.d), textcoords="offset points", xytext=(dx, dy),
                    fontsize=7.5, color=POOLED_C if r.d > 0 else PERSONAL_C)
    ax.text(0.02, 0.10, f"labelled: gains over {annotate:+.2f} and the 3 biggest losses;\n"
                        f"every participant pooling hurts is named in B",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    rho = spearmanr(g.personal, g.d)
    ax.set_xlabel("personal ceiling (100 % of the target's own labels)", fontsize=10)
    ax.set_ylabel("global ceiling $-$ personal ceiling", fontsize=10)
    ax.set_title("A. who pooling helps, against how well they already did",
                 fontsize=11, fontweight="bold", loc="left", color=INK)
    ax.text(0.02, 0.03, f"Spearman $\\rho$ = {rho.statistic:.2f}  (p = {rho.pvalue:.1e})",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(color="0.92", lw=0.7)
    ax.set_axisbelow(True)

    # --- B. the hurt, as a dumbbell -------------------------------------------------------
    h = hurt.sort_values("personal")
    y = np.arange(len(h))
    bx.hlines(y, h.personal, h["global"], color="0.75", lw=2.2, zorder=1)
    bx.scatter(h.personal, y, s=58, color=PERSONAL_C, zorder=2, label="personal")
    bx.scatter(h["global"], y, s=58, color=POOLED_C, zorder=2, label="global")
    bx.set_yticks(y)
    bx.set_yticklabels(h.pid, fontsize=8)
    bx.set_ylim(-1.6, len(h) - 0.3)
    bx.axvline(g.personal.mean(), color=PERSONAL_C, lw=1.0, ls=(0, (4, 3)), zorder=0, alpha=0.8)
    bx.axvline(0.5, color=MUTED, lw=1.0, ls=":", zorder=0)
    for yy, v in zip(y, h.d):
        bx.annotate(f"{v:+.3f}", xy=(1.004, yy), xycoords=("axes fraction", "data"),
                    fontsize=7.5, color=MUTED, va="center", annotation_clip=False)
    bx.set_xlabel("ceiling (balanced accuracy)", fontsize=10)
    bx.set_title(f"B. the {len(h)} pooling hurts - where they started",
                 fontsize=11, fontweight="bold", loc="left", color=INK)
    bx.text(0.02, 0.965, f"dashed = cohort mean personal ceiling ({g.personal.mean():.3f});"
                         f"   dotted = chance\nnumbers at right = the loss",
            transform=bx.transAxes, fontsize=8, color=MUTED, va="top")
    bx.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.02, 0.02))
    bx.grid(axis="x", color="0.92", lw=0.7)
    bx.set_axisbelow(True)

    fig.suptitle(f"Does pooling only hurt the participants who were already fine? - "
                 f"{label}, {setting}, 100 % labels", fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 0.985, 0.955))
    if path:
        fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    return path


def hurt_dumbbell(ceil, label, setting="EF", path=None, ids=None):
    """The participants pooling hurts, on their own: personal dot, global dot, line = the loss.

    `hurt_profile`'s panel B as a figure of its own. The x-axis runs the full 0.5-1.0 range
    rather than zooming on the data, because the point is WHERE these people already were --
    a zoomed axis would make a 0.01 loss look like a cliff.
    """
    g = ceil[ceil.setting == setting].pivot_table(index="target", columns="pool",
                                                  values="bal_acc").dropna()
    g["pid"] = [ids.get(u, u) for u in g.index] if ids is not None else g.index
    g["d"] = g["global"] - g.personal
    h = g[g.d < 0].sort_values("personal")

    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(h) + 2.2))
    y = np.arange(len(h))
    ax.hlines(y, h.personal, h["global"], color="0.78", lw=2.6, zorder=1)
    ax.scatter(h.personal, y, s=84, color=PERSONAL_C, zorder=2, label="personal pool")
    ax.scatter(h["global"], y, s=84, color=POOLED_C, zorder=2, label="global pool")
    ax.axvline(g.personal.mean(), color=PERSONAL_C, lw=1.1, ls=(0, (4, 3)), zorder=0, alpha=0.8)
    ax.axvline(0.5, color=MUTED, lw=1.1, ls=":", zorder=0)
    for yy, v in zip(y, h.d):
        ax.annotate(f"{v:+.3f}", xy=(1.006, yy), xycoords=("axes fraction", "data"),
                    fontsize=8.5, color=MUTED, va="center", annotation_clip=False)
    ax.set_yticks(y)
    ax.set_yticklabels(h.pid, fontsize=9)
    ax.set_ylim(-0.8, len(h) - 0.2)
    ax.set_xlim(0.48, 1.02)
    ax.set_xlabel("ceiling: test balanced accuracy at 100 % of that pool's labels", fontsize=10)
    ax.grid(axis="x", color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0.01, 0.01))
    ax.set_title(f"The {len(h)} participants pooling hurts - and where they already were\n"
                 f"{label}, {setting}   |   all but one were above {h.personal.nsmallest(2).iloc[1]:.2f} "
                 f"on their own data; cohort mean personal ceiling {g.personal.mean():.3f} (dashed), "
                 f"chance dotted",
                 fontsize=11, fontweight="bold", loc="left", color=INK)
    fig.tight_layout(rect=(0, 0, 0.955, 1))
    if path:
        fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    return path
