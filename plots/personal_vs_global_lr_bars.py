"""Personal LR vs pooled LR, one bar PAIR per participant, one panel per acquisition.

    python plots/personal_vs_global_lr_bars.py
    python plots/personal_vs_global_lr_bars.py --metric auroc
    python plots/personal_vs_global_lr_bars.py --round 10 --sort gap

Both settings are the same sklearn LogisticRegression with the same block, seed, splits and
budget (3 own seed + rounds x batch). The ONLY difference is the pool the acquisition draws
from -- `target_only` in results/<target>/personal/, `cohort` in results/<target>/global_lr/ --
so a height difference at a fixed round is attributable to the pool and nothing else.

Where personal_vs_global_lr_budget.py plots the DIFFERENCE as one dot per participant, this
plots the two LEVELS, so the gap is read against how well either pool does at all: a +0.02
gap on a participant sitting at 0.08 is not the same finding as the same gap at 0.55.

Arms are paired BY NAME, and only names both settings ran: `coreset`, `typiclust`, `probcover`,
`random`. That drops the EU arms without a special case, because the two settings do not run
the same one -- personal_al.py runs `uncertainty` (least-confident) where pooled_lr_al.py runs
`laplace` (A-optimality under the Laplace approximation) -- so lining them up would compare two
different acquisitions and call the difference a pool effect. ``--arms`` overrides.

Each bar is the mean over splits for that participant, and the two bars of a pair are means
over the SAME splits: the per-arm frames are inner-joined on (split, target) first, so a
participant missing a split in one setting does not get a bar built from more data than its
partner. On COMPUTER_WORK that matters for M22 (20 splits pooled, 15 personal) and M6 (18).

Whiskers are +/-1 SE over those splits. Read them as a scale, not a test: the splits share most
of their training rows so the replicates are not independent, and no correction is made for
reading 43 participants at once.

Participants are sorted ONCE -- by their mean personal-pool score over the paired arms -- and
that order is reused in every panel, so a participant keeps its x position throughout and the
left-to-right gradient means the same thing in all four. ``--sort`` changes the key.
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

# Two identities, not a polarity: the pool a bar belongs to. Validated as a categorical pair
# (light surface #fcfcfb): every check PASS, worst CVD separation dE 26.7 (protan), 30.9 normal.
# Same hues personal_vs_global_lr_budget.py gives the two pools, so blue still means "personal"
# and red "cohort" for a reader moving between the two figures.
PERSONAL_C, POOLED_C = "#1f6feb", "#b5503f"
INK, MUTED = "#1a1a1a", "#6b6b6b"

PERSONAL = "results/{t}/personal/{t}_20_splits"
POOLED = "results/{t}/global_lr/{t}_w15_selfseed-{m}_r10x3_s0"
POOLED_ARMS = ["laplace", "coreset", "typiclust", "probcover", "random"]
# The column order per_person_grid.py draws the methods in, so a reader meets the arms in the
# same sequence across figures. Anything unlisted sorts to the end.
ORDER = ["laplace", "laplace_pool", "laplace_people", "laplace_var", "coreset",
         "typiclust", "probcover", "uncertainty", "eer", "random"]


def load(folder):
    """-> every per-split frame in one run folder, or None when the folder has none."""
    f = sorted(glob.glob(os.path.join(folder, "per_round_split*.csv")))
    return pd.concat([pd.read_csv(x) for x in f], ignore_index=True) if f else None


def paired(P, G, arm, metric):
    """-> (personal, pooled) frames indexed by target: mean, SE and n over the SHARED splits.

    Inner-joined on (split, target) BEFORE aggregating, so the pair of bars for a participant
    is two means over the same splits rather than two means over whatever each setting has.
    """
    p = P[P.method == arm].set_index(["split", "target"])[metric].dropna()
    g = G[G.method == arm].set_index(["split", "target"])[metric].dropna()
    keep = p.index.intersection(g.index)
    p, g = p.loc[keep], g.loc[keep]
    out = []
    for s in (p, g):
        by = s.groupby(level="target")
        out.append(pd.DataFrame(dict(mean=by.mean(), n=by.size(),
                                     se=by.std(ddof=1) / np.sqrt(by.size()))))
    return out[0], out[1]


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
                    help="participant order, fixed across panels (default: personal score)")
    ap.add_argument("--no_whiskers", action="store_true", help="drop the +/-1 SE whiskers")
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

    panels = [(m, *paired(P, G, m, a.metric)) for m in arms]

    # One order for every panel, so a participant keeps its x position across the four
    wide_p = pd.concat({m: p["mean"] for m, p, _ in panels}, axis=1)
    wide_g = pd.concat({m: g["mean"] for m, _, g in panels}, axis=1)
    key = {"personal": wide_p.mean(axis=1),
           "pooled": wide_g.mean(axis=1),
           "gap": (wide_p - wide_g).mean(axis=1)}.get(a.sort)
    ids = (sorted(wide_p.index, key=lambda t: (len(t), t)) if a.sort == "id"
           else list(key.sort_values(ascending=False).index))
    n = len(ids)

    top = max(float((d["mean"] + (0 if a.no_whiskers else d["se"].fillna(0))).max())
              for _, p, g in panels for d in (p, g))
    w = 0.38                                      # two bars, a hair of surface between them
    x = np.arange(n)

    fig, axes = plt.subplots(len(panels), 1, figsize=(max(9.0, 0.30 * n + 1.8),
                                                      2.05 * len(panels) + 0.9),
                             squeeze=False, sharex=True, sharey=True)
    summary = []
    for r, (arm, p, g) in enumerate(panels):
        ax = axes[r][0]
        pv, gv = p.reindex(ids), g.reindex(ids)
        err = dict(ecolor=INK, elinewidth=0.9, capsize=0, alpha=0.55)
        ax.bar(x - w / 2, pv["mean"], w, color=PERSONAL_C, lw=0, zorder=2,
               yerr=None if a.no_whiskers else pv["se"], error_kw=err)
        ax.bar(x + w / 2, gv["mean"], w, color=POOLED_C, lw=0, zorder=2,
               yerr=None if a.no_whiskers else gv["se"], error_kw=err)

        # Cohort means, direct-labelled at the right margin: identity is named, not colour-only
        mp, mg = float(pv["mean"].mean()), float(gv["mean"].mean())
        for v, c, lab in ((mp, PERSONAL_C, "personal"), (mg, POOLED_C, "global_lr")):
            ax.axhline(v, color=c, lw=1.0, ls=(0, (4, 3)), zorder=1, alpha=0.9)
            ax.annotate(lab, (1.0, v), xycoords=("axes fraction", "data"),
                        textcoords="offset points", xytext=(4, 0), fontsize=7,
                        color=c, va="center", annotation_clip=False)

        d = (pv["mean"] - gv["mean"]).dropna()
        wins = int((d > 0).sum())
        ax.set_ylim(0, top * 1.22)
        ax.annotate(f"{arm}", (0.0, 1.0), xycoords="axes fraction",
                    textcoords="offset points", xytext=(0, -2), fontsize=9.5,
                    color=INK, fontweight="bold", va="top", ha="left")
        ax.annotate(f"mean {mp:.3f} vs {mg:.3f}   ({mp - mg:+.3f}, personal better on "
                    f"{wins}/{len(d)})", (0.0, 1.0), xycoords="axes fraction",
                    textcoords="offset points", xytext=(62, -4), fontsize=7.5,
                    color=MUTED, va="top", ha="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.92", lw=0.7)
        ax.tick_params(axis="y", labelsize=8)
        summary.append((arm, mp, mg, wins, len(d), int(p["n"].min())))

    ax = axes[-1][0]
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=6.5, rotation=90)
    ax.set_xlabel(f"participant  (sorted by {a.sort}"
                  f"{'' if a.sort == 'id' else ', descending'})", fontsize=8.5, color=MUTED)
    fig.supylabel(f"{a.metric.upper()} at round {R}", fontsize=9.5, color=INK, x=0.012)

    h = [plt.Rectangle((0, 0), 1, 1, fc=PERSONAL_C, ec="none",
                       label="personal pool (target's own rows)"),
         plt.Rectangle((0, 0), 1, 1, fc=POOLED_C, ec="none",
                       label="cohort pool (global_lr)"),
         plt.Line2D([], [], color=MUTED, lw=0.9, alpha=0.55,
                    label="$\\pm$1 SE over splits")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               fontsize=8.5, frameon=False)
    fig.tight_layout(rect=[0.015, 0, 0.955, 0.955])

    out = a.out or f"figures/personal_vs_global_lr_bars_{a.metric}_round{R}.png"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")

    print(f"round {R}, {n} participants, {a.metric.upper()}, arms {', '.join(arms)}")
    if dropped:
        print(f"  arms not paired (name appears in one setting only): {', '.join(dropped)}")
    print(f"  {'arm':11s} {'personal':>9s} {'global_lr':>10s} {'diff':>8s}  personal better")
    for arm, mp, mg, wins, nn, nmin in summary:
        print(f"  {arm:11s} {mp:9.4f} {mg:10.4f} {mp - mg:+8.4f}  {wins}/{nn} "
              f"(>= {nmin} paired splits per participant)")
    print("saved", out)


if __name__ == "__main__":
    main()
