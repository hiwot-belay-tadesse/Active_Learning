"""One box per participant; inside each box, every matched acquisition, both pools.

    python plots/personal_vs_global_lr_person_grid.py
    python plots/personal_vs_global_lr_person_grid.py --metric auroc --cols 7
    python plots/personal_vs_global_lr_person_grid.py --round 10 --sort id

The same numbers personal_vs_global_lr_bars.py draws, transposed: that figure gives each
acquisition a panel and lines the 43 participants up inside it, which answers "which pool wins
on this arm". This one gives each PARTICIPANT a panel and lines the acquisitions up inside it,
which answers "for this person, does the choice of acquisition matter at all next to the choice
of pool" -- a question the by-arm layout cannot be read for, because one participant's four
arms are spread across four panels there.

Inside a box: one bar PAIR per acquisition, solid = personal pool, hatched = cohort pool
(global_lr), colour = the acquisition. Pool is texture and acquisition is hue, so the two
encodings never compete, and the pair that is being compared is adjacent.

Arms are paired BY NAME, and only names both settings ran: `coreset`, `typiclust`, `probcover`,
`random`. That drops the EU arms without a special case, because the two settings do not run
the same one -- personal_al.py runs `uncertainty` (least-confident) where pooled_lr_al.py runs
`laplace` (A-optimality under the Laplace approximation). ``--arms`` overrides.

Every bar is a mean over splits, and the two bars of a pair are means over the SAME splits:
`paired` inner-joins on (split, target) before aggregating. A participant whose panel rests on
fewer splits than the rest carries the count in its title. Whiskers are +/-1 SE over those
splits -- a scale, not a test: the splits share most of their training rows, so the replicates
are not independent, and nothing corrects for reading 43 panels at once.

The dotted line is pi, that participant's positive rate in the test rows -- the level an AUPRC
bar has to clear to have said anything, since a coin that guesses positive with probability pi
scores pi. It is ONE line per box rather than one per model because the two settings score the
same rows: `n_test` and `n_pos_test` agree on every paired (split, target) cell, which is the
same fact that makes the pools comparable at all. pi runs 0.01 to 0.82 across this cohort, so
without it a 0.25 bar and a 0.55 bar cannot be ranked by eye -- the first may be the better
model. It is read from ``analysis/reference_auroc_split*.csv``; a run without those files
simply gets no line, and ``--no_pi`` turns it off. On AUROC the line is omitted: 0.5 is chance
there whatever the prevalence, and the axis already starts above it.

The two grey lines are each pool's 100%-label ceiling for that participant -- the same model
class given every label instead of 3 + rounds x batch, so the distance from a bar to its own
line is a pure budget effect. Solid is `personal_full` (an LR on all of the target's own
blocks, written by personal_reference.py); dashed is `pooled_full` (an LR on the whole cohort's
labels, written by pooled_lr_al.py). They are unlabelled on purpose -- the legend names them
and a number per line in 43 boxes is what would make this crowded -- while pi keeps its number,
because prevalence swings 0.03 to 0.42 and the value is the only way to read a bar's floor.
``--no_ceiling`` drops them.

The y axis is shared by every panel, so box heights are comparable across the grid; panels are
ordered by the participant's mean personal score, the same order personal_vs_global_lr_bars.py
puts on its x axis, so the two figures can be read side by side.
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
from personal_vs_global_lr_bars import (POOLED, POOLED_ARMS, PERSONAL,   # noqa: E402
                                        ORDER, load, paired)

# METHOD_COLORS as-is fails two of the six categorical checks against a light surface
# (scripts/validate_palette.js): `purple` sits at L 0.421, just under the 0.43 band, and
# `darkorange` contrasts 2.27:1, under 3:1 -- both read poorly as a small filled bar. These two
# are snapped to the nearest passing step of the SAME hue, so the figure still says
# "typiclust is the purple one"; every other arm keeps the shared value exactly. With the
# override the palette passes all six, worst CVD separation dE 14.6 (deutan), 27.0 normal.
SNAP = {"typiclust": "#9c2f9c", "random": "#d97400"}
COLORS = dict(METHOD_COLORS, **SNAP)
INK, MUTED, CAP = "#1a1a1a", "#6b6b6b", "#8f8f8f"
# The two ceilings wear the colours per_person_grid.py gives the same two models, so one
# colour means one thing across every figure in the set: RED is the model trained on the
# TARGET'S OWN data, BLACK the one trained on EVERYONE'S. The dash patterns stay as a second
# encoding, since three rules in a box this small need more than hue to separate them.
CAP_P, CAP_G = "red", "black"
# pi gets a hue of its own rather than a shade of the ink: a brick red that no
# acquisition uses (METHOD_COLORS has no red) and no reference uses (grey).
# Validated with the four arm colours (scripts/validate_palette.js, light
# surface, --pairs all): lightness band, chroma floor, normal-vision floor and
# contrast all PASS, its worst normal-vision pair 18.0 against typiclust's
# purple. The set's one WARN -- seagreen vs orange, dE 6.1 protan -- is between
# two ARM colours and is there with or without pi. Against seagreen pi sits in
# the 6-8 CVD band, legal only with secondary encoding, and it carries two: it
# is a dotted line where arms are filled bars, and the only mark in the box
# with its own number beside it.
# Moved off its old dark red when the personal ceiling took RED: two reds a few points apart
# in one small box are not two marks. mediumblue is what the learning-curve grids already use
# for chance, so this matches them too. It stays distinguishable from the probcover BAR --
# different mark, different lightness -- and it still carries its own number beside it.
PI = "mediumblue"

# Two letters under each pair: the arm is named inside every box, not only in the legend, so a
# single cropped panel is still readable.
ABBREV = {"coreset": "co", "typiclust": "ty", "probcover": "pb", "random": "rd",
          "laplace": "eu", "uncertainty": "un", "eer": "er"}


def paired_cells(P, G, arms, metric):
    """-> the (split, target) cells the bars are built from, over every arm."""
    idx = None
    for m in arms:
        p = P[P.method == m].set_index(["split", "target"])[metric].dropna().index
        g = G[G.method == m].set_index(["split", "target"])[metric].dropna().index
        both = p.intersection(g)
        idx = both if idx is None else idx.union(both)
    return idx


def prevalence(folders, keep):
    """-> pi per target: positive rate in the test rows, over the cells the bars use.

    Both settings write `n_test`/`n_pos_test` into analysis/reference_auroc_split*.csv and they
    agree cell for cell -- the split function, seed and block are the same, so the test rows
    are the same rows -- hence one pi per participant, not one per model. Reading from every
    folder and de-duplicating just means no single run's missing reference file costs a line.
    """
    f = [x for d in folders for x in glob.glob(os.path.join(d, "analysis",
                                                            "reference_auroc_split*.csv"))]
    if not f:
        return None
    R = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    if not {"n_test", "n_pos_test"} <= set(R.columns):
        return None
    R = R.drop_duplicates(["split", "target"]).set_index(["split", "target"])
    pi = (R.n_pos_test / R.n_test).reindex(keep).dropna()
    return pi.groupby(level="target").mean() if len(pi) else None


def reference_level(folders, keep, pattern, model, metric):
    """-> that reference model's score per target, over the cells the bars use.

    The ceiling has to be averaged over the SAME (split, target) cells as the bars, or a
    participant short a split gets a line and bars resting on different samples.
    """
    f = [x for d in folders for x in glob.glob(os.path.join(d, "analysis", pattern))]
    if not f:
        return None
    R = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    R = R[R.model == model] if "model" in R.columns else R
    if not len(R) or metric not in R.columns:
        return None
    # Every pooled arm's folder carries the same `pooled_full` rows -- it does not depend on
    # the acquisition -- so de-duplicate before averaging or the mean is weighted by arm count.
    s = R.drop_duplicates(["split", "target"]).set_index(["split", "target"])[metric]
    s = s.reindex(keep).dropna()
    return s.groupby(level="target").mean() if len(s) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="computer_work")
    ap.add_argument("--personal", default=None, help="override the personal run folder")
    ap.add_argument("--pooled_glob", default=None,
                    help="override the pooled run folders, with {m} for the arm")
    ap.add_argument("--round", type=int, default=None,
                    help="round to read; default = the last round both settings reached")
    ap.add_argument("--metric", default="auprc", choices=["auprc", "auroc"])
    ap.add_argument("--arms", nargs="*", default=None,
                    help="arms to pair; default = every arm BOTH settings ran under the same "
                         "name, which drops the EU arms (see the module docstring)")
    ap.add_argument("--sort", default="personal", choices=["personal", "pooled", "gap", "id"],
                    help="panel order (default: the participant's mean personal score)")
    ap.add_argument("--cols", type=int, default=6, help="panels per row")
    ap.add_argument("--no_whiskers", action="store_true", help="drop the +/-1 SE whiskers")
    ap.add_argument("--no_pi", action="store_true",
                    help="drop the pi (test positive rate) chance line; AUPRC only anyway")
    ap.add_argument("--no_ceiling", action="store_true",
                    help="drop the two 100%%-label ceiling lines")
    ap.add_argument("--xlabel", default=None,
                    help="text under the whole grid (default: none -- the per-panel ticks "
                         "already name the arms). Pass `--xlabel acquisition` for the old "
                         "label.")
    ap.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"),
                    help="figure size in INCHES, overriding the per-panel default. Matches "
                         "per_person_grid.py: --cols 5 --figsize 7 9.5 --font_size 7 --ext pdf "
                         "puts this figure on the same page as the learning-curve grids.")
    ap.add_argument("--font_size", type=float, default=8.0,
                    help="base point size; every other size in the figure is an offset from "
                         "it, so one number rescales the type with the canvas (default 8).")
    ap.add_argument("--ext", default="png", choices=["png", "pdf", "svg"],
                    help="output format (default png)")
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

    # pi and the ceilings over exactly the cells the bars average, so every mark in a box and
    # the bars themselves rest on one sample
    cells = paired_cells(P, G, arms, a.metric)
    pooled_dirs = [tmpl.format(t=a.target, m=m) for m in POOLED_ARMS]
    pi = None
    if not a.no_pi and a.metric == "auprc":
        pi = prevalence([pers] + pooled_dirs, cells)
        if pi is None:
            print("  no reference_auroc_split*.csv with n_test: drawing no pi line")
    cap_p = cap_g = None
    if not a.no_ceiling:
        cap_p = reference_level([pers], cells, "reference_auroc_personal_split*.csv",
                                "personal_full", a.metric)
        cap_g = reference_level(pooled_dirs, cells, "reference_auroc_split*.csv",
                                "pooled_full", a.metric)
        if cap_p is None:
            print("  no personal_full reference: run `python personal_reference.py "
                  f"--run {pers}` for the personal ceiling")
        if cap_g is None:
            print("  no pooled_full reference in the global_lr folders: no cohort ceiling")

    per_arm = {m: paired(P, G, m, a.metric) for m in arms}
    wide_p = pd.concat({m: p["mean"] for m, (p, _) in per_arm.items()}, axis=1)
    wide_g = pd.concat({m: g["mean"] for m, (_, g) in per_arm.items()}, axis=1)
    wide_se_p = pd.concat({m: p["se"] for m, (p, _) in per_arm.items()}, axis=1)
    wide_se_g = pd.concat({m: g["se"] for m, (_, g) in per_arm.items()}, axis=1)
    n_splits = pd.concat({m: p["n"] for m, (p, _) in per_arm.items()}, axis=1).min(axis=1)

    key = {"personal": wide_p.mean(axis=1),
           "pooled": wide_g.mean(axis=1),
           "gap": (wide_p - wide_g).mean(axis=1)}.get(a.sort)
    ids = (sorted(wide_p.index, key=lambda t: (len(t), t)) if a.sort == "id"
           else list(key.sort_values(ascending=False).index))

    full = int(n_splits.max())
    x = np.arange(len(arms))
    w = 0.40
    pad = 0 if a.no_whiskers else 1
    top = float(max((wide_p + pad * wide_se_p.fillna(0)).max().max(),
                    (wide_g + pad * wide_se_g.fillna(0)).max().max(),
                    # a ceiling above the axis would be a ceiling the reader cannot see
                    *[float(c.max()) for c in (cap_p, cap_g) if c is not None]))

    cols = max(1, a.cols)
    rows = int(np.ceil(len(ids) / cols))
    # One knob for the type, one for the canvas: shrinking the canvas while the point sizes
    # stay put is what makes a page-sized figure collide with itself.
    FS = a.font_size
    fsz = tuple(a.figsize) if a.figsize else (1.62 * cols + 0.7, 1.52 * rows + 1.0)
    fig, axes = plt.subplots(rows, cols, figsize=fsz, squeeze=False, sharey=True)
    for k, ax in enumerate(axes.ravel()):
        if k >= len(ids):
            ax.set_axis_off()
            continue
        t = ids[k]
        for i, m in enumerate(arms):
            c = COLORS.get(m, "0.5")
            err = dict(ecolor=INK, elinewidth=0.8, capsize=0, alpha=0.5)
            ax.bar(i - w / 2, wide_p.at[t, m], w, color=c, lw=0, zorder=2,
                   yerr=None if a.no_whiskers else wide_se_p.at[t, m], error_kw=err)
            # Same hue, texture instead of a second colour: pool is never carried by colour
            ax.bar(i + w / 2, wide_g.at[t, m], w, color=c, lw=0.7, zorder=2,
                   alpha=0.99, facecolor="white", edgecolor=c, hatch="////",
                   yerr=None if a.no_whiskers else wide_se_g.at[t, m], error_kw=err)
        # Three horizontal rules in one small box only stay readable if they differ by more
        # than hue: solid = personal (red), dashed = cohort (black), dotted = pi (blue), each
        # named in the legend rather than in 43 boxes.
        for c, style, colr in ((cap_p, "-", CAP_P), (cap_g, (0, (4, 2.4)), CAP_G)):
            if c is not None and t in c.index:
                ax.axhline(float(c[t]), color=colr, lw=0.9, ls=style, zorder=3)
        # Above the bars, not behind them: a baseline a bar can hide is not a baseline.
        # Dotted and in a hue no bar can use, so it reads as a threshold, not a fifth series.
        if pi is not None and t in pi.index:
            v = float(pi[t])
            ax.axhline(v, color=PI, lw=0.9, ls=(0, (1.6, 1.6)), zorder=3)
            ax.annotate(f"$\\pi$={v:.2f}".replace("0.", "."), (0.985, v),
                        xycoords=("axes fraction", "data"), textcoords="offset points",
                        xytext=(0, 1.6), fontsize=FS - 2.2, color=PI, ha="right",
                        va="bottom", zorder=4,
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
        ax.set_ylim(0, top * 1.14)
        ax.set_xlim(-0.72, len(arms) - 0.28)
        ax.set_xticks(x)
        ax.set_xticklabels([ABBREV.get(m, m[:2]) for m in arms], fontsize=FS - 1.5, color=MUTED)
        # labelbottom on EVERY panel, not only the bottom row: a reader scanning one box
        # should not have to count columns up from the foot of the grid to name a bar.
        ax.tick_params(axis="both", labelsize=FS - 1.5, length=2, pad=1.5, labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.96", lw=0.6)
        short = "" if int(n_splits[t]) == full else f"  ({int(n_splits[t])} splits)"
        ax.set_title(f"{t}{short}", fontsize=FS, color=INK, fontweight="bold",
                     loc="left", pad=2.5)

    h = [plt.Rectangle((0, 0), 1, 1, fc=COLORS.get(m, "0.5"), ec="none", label=m)
         for m in arms]
    h += [plt.Rectangle((0, 0), 1, 1, fc="0.35", ec="none", label="personal pool"),
          plt.Rectangle((0, 0), 1, 1, fc="white", ec="0.35", lw=0.7, hatch="////",
                        label="cohort pool (global_lr)")]
    if cap_p is not None:
        h.append(plt.Line2D([], [], color=CAP_P, lw=0.9, ls="-",
                            label="personal, 100% of labels"))
    if cap_g is not None:
        h.append(plt.Line2D([], [], color=CAP_G, lw=0.9, ls=(0, (4, 2.4)),
                            label="global_lr, 100% of labels"))
    if pi is not None:
        h.append(plt.Line2D([], [], color=PI, lw=0.9, ls=(0, (1.6, 1.6)),
                            label="$\\pi$, test positive rate (AUPRC chance)"))
    # Wrapped, not one long row: a legend wider than the grid makes `bbox_inches="tight"`
    # widen the whole canvas, which is the one way an added line can cost the figure space.
    ncol = min(len(h), max(4, cols))
    leg_rows = int(np.ceil(len(h) / ncol))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=ncol, fontsize=FS, frameon=False, handlelength=1.5,
               columnspacing=1.3, handletextpad=0.5, labelspacing=0.4)
    fig.supylabel(f"{a.metric.upper()} at round {R}", fontsize=FS + 1.5, color=INK, x=0.004)
    # No x super-label: the two-letter tick under every bar pair already names the arm, and
    # the legend spells the names out, so "acquisition" only spends a line of the page.
    # --xlabel puts it back.
    if a.xlabel:
        fig.supxlabel(a.xlabel, fontsize=FS + 1, color=MUTED, y=0.002)
    fig.tight_layout(rect=[0.012, 0.012, 1,
                           1 - (0.18 + 0.03 * FS * leg_rows) / fsz[1]])

    out = a.out or (f"figures/personal_vs_global_lr_person_grid_"
                    f"{a.metric}_round{R}.{a.ext}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")

    d = wide_p - wide_g
    print(f"round {R}, {len(ids)} participants, {a.metric.upper()}, "
          f"arms {', '.join(arms)}")
    if dropped:
        print(f"  arms not paired (name appears in one setting only): {', '.join(dropped)}")
    print(f"  {'arm':11s} {'personal':>9s} {'global_lr':>10s} {'diff':>8s}  personal better")
    for m in arms:
        print(f"  {m:11s} {wide_p[m].mean():9.4f} {wide_g[m].mean():10.4f} "
              f"{d[m].mean():+8.4f}  {int((d[m] > 0).sum())}/{d[m].notna().sum()}")
    sweep = int((d > 0).all(axis=1).sum())
    none_ = int((d < 0).all(axis=1).sum())
    print(f"  personal wins on every arm for {sweep}/{len(ids)} participants, "
          f"on none for {none_}")
    if pi is not None:
        q = pi.reindex(ids).dropna()
        bp = wide_p.reindex(q.index).max(axis=1)
        bg = wide_g.reindex(q.index).max(axis=1)
        print(f"  pi: mean {q.mean():.3f}, range {q.min():.3f}-{q.max():.3f} over "
              f"{len(q)} participants")
        print(f"      best arm below pi (no better than guessing) for "
              f"{int((bp < q).sum())} personal, {int((bg < q).sum())} global_lr")
    for name, cap, wide in (("personal", cap_p, wide_p), ("global_lr", cap_g, wide_g)):
        if cap is None:
            continue
        c = cap.reindex(ids).dropna()
        best = wide.reindex(c.index).max(axis=1)
        print(f"  {name} ceiling (100% of labels): mean {c.mean():.4f}; best arm reaches "
              f"{(best / c).mean():.0%} of it, clears it for {int((best >= c).sum())}"
              f"/{len(c)} participants")
    print("saved", out)


if __name__ == "__main__":
    main()
