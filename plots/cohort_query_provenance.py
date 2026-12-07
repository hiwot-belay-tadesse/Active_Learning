"""Where did a COHORT run's purchases come from, round by round?

cohort_al.py buys one stream of labels for the whole fleet, so there is no target and the
per-target provenance figures do not apply. The question that replaces "did it buy from the
target?" is "whose labels did the fleet's budget go to, and did that change as the model
learned?"

ONE PANEL PER METHOD, one stacked bar per round: the labels bought in that round, split by the
participant who OWNED each row, normalised to 100% so a panel is composition, not volume.
Colour = owner, the same colour in every panel and the same colour query_hist_by_round.py
gives that person. A colour running the width of a panel is somebody bought from throughout;
a colour that fills the left and vanishes is somebody the criterion exhausted its interest in.

The seed (``n_seed_per_person`` blocks from EVERY participant) is not drawn: it is round 0, it
is identical across methods, and it is not a choice.

``--style shares`` draws the other view instead -- purchases per participant over the whole
run, against the grey step of their pool share, with the top-5 share and Gini of each.

    python plots/cohort_query_provenance.py --run results/computer_work/full_global/<run>
    python plots/cohort_query_provenance.py --run <run> --style shares
"""
import argparse
import glob
import json
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from palette import (MAX_BRIGHT, METHOD_COLORS, bright_colors, distinct_colors,
                     fixed_colors)         # noqa: E402
from paths import figure_path                                            # noqa: E402

LABEL = {"laplace_pool": "EU (cohort, per row)", "laplace_people": "EU (cohort, per person)"}
COLOR = dict(METHOD_COLORS)
ORDER = ["laplace_pool", "laplace_people", "coreset", "typiclust", "probcover", "random"]


def gini(x):
    """-> Gini of a share vector; 0 = everyone equal, -> 1 = one person takes everything."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def pool_shares(run, cfg, splits):
    """-> each participant's mean share of the TRAIN rows over `splits` (the `shares` style)."""
    from load_data import get_target, load
    from preprocess_data import canonical_ids, prepare_one
    data, cols = load(get_target(cfg["target"]), verbose=False)
    ids, out = canonical_ids(data), {}
    for k in splits:
        sp, ids, _ = prepare_one(data, cols, seed=int(k), W=cfg["block"], ids=ids)
        n = pd.Series(sp.owner).map(sp.ids).value_counts()
        out[k] = n / n.sum()
    return pd.DataFrame(out).mean(axis=1)


ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", required=True)
ap.add_argument("--methods", nargs="+", default=None)
ap.add_argument("--style", default="rounds",
                choices=["rounds", "shares", "delta"])
ap.add_argument("--top_per_bar", type=int, default=3,
                help="rounds: draw only the N most-bought-from participants OF EACH BAR, named "
                     "on the bar. 0 = draw everyone and rely on --top instead")
ap.add_argument("--top", type=int, default=12,
                help="rounds: draw only the N most-queried participants, in mutually "
                     "distinguishable colours and correspondingly wider bars. 0 = everyone, "
                     "which forces a 43-colour palette that is unavoidably shades")
ap.add_argument("--accum", default="cumulative", choices=["cumulative", "per_round"],
                help="rounds: bar height is the labels bought from that person SO FAR, or only "
                     "in that round")
ap.add_argument("--panel_w", type=float, default=8.2,
                help="inches per panel; the bars split whatever width this leaves")
ap.add_argument("--gap", type=float, default=0.12,
                help="rounds/grouped: blank fraction of a round's slot, so the groups separate")
ap.add_argument("--layout", default="grouped", choices=["grouped", "stacked"],
                help="rounds: one bar per person side by side within the round, or one stack")
ap.add_argument("--y", default="count", choices=["count", "share"],
                help="rounds: bar height is the labels bought, or their share of the bar")
ap.add_argument("--split", type=int, default=None,
                help="rounds: which split to draw (default: the first). Pooling splits stacks "
                     "several draws of the same round into one bar, which is a different "
                     "quantity -- use --all_splits to ask for it on purpose")
ap.add_argument("--all_splits", action="store_true", help="rounds: pool every split")
ap.add_argument("--max_rounds", type=int, default=10, help="rounds: first N rounds (0 = all)")
ap.add_argument("--rounds_per_bar", type=int, default=2,
                help="rounds: consecutive rounds pooled into one bar. 1 = a bar per round; "
                     "more widens every bar, which is what makes 43 participants resolvable")
ap.add_argument("--ncol", type=int, default=3)
ap.add_argument("--out", default=None)
ap.add_argument("--panel_colors", action="store_true",
                help="one palette and legend per panel, however few leaders")
ap.add_argument("--no_siblings", action="store_true",
                help="do not merge the per-method folders beside --run")
a = ap.parse_args()

def _queries(d):
    return sorted(glob.glob(os.path.join(d, "queries_split*.csv")))


files = _queries(a.run)
if not files:
    raise SystemExit(f"no queries_split*.csv under {a.run}")
if not a.no_siblings:
    # one sbatch per method writes one folder per method; merge those back together
    base = json.load(open(os.path.join(a.run, "config.json")))
    key = ("rounds", "batch", "block", "n_seed_per_person", "seed")
    for d in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.run)), "*"))):
        c = os.path.join(d, "config.json")
        if os.path.abspath(d) == os.path.abspath(a.run) or not os.path.exists(c):
            continue
        o = json.load(open(c))
        if all(o.get(k) == base.get(k) for k in key) and _queries(d):
            files += _queries(d)
            print(f"  + {os.path.basename(d)}")
Q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
have = sorted(Q.method.unique())
methods = a.methods or [m for m in ORDER if m in have] + [m for m in have if m not in ORDER]
unknown = set(methods) - set(have)
if unknown:
    raise SystemExit(f"not in this run: {sorted(unknown)}; have {have}")
cfg = json.load(open(os.path.join(a.run, "config.json")))
splits = sorted(Q.split.unique())
people = sorted(set(Q.owner), key=lambda s: int(s[1:]))

nrow = int(np.ceil(len(methods) / a.ncol))
fig, axes = plt.subplots(nrow, a.ncol, figsize=(a.panel_w * a.ncol, 3.3 * nrow),
                         sharex=True, sharey=True, squeeze=False)

if a.style == "rounds":
    if not a.all_splits:
        k = splits[0] if a.split is None else a.split
        if k not in splits:
            raise SystemExit(f"split {k} not in this run (have {splits})")
        Q, splits = Q[Q.split == k], [k]
    rounds = sorted(Q["round"].unique())
    if a.max_rounds:
        rounds = rounds[:a.max_rounds]
        Q = Q[Q["round"].isin(rounds)]
    # pool consecutive rounds: one round of purchases is largely sampling noise
    per_bin = max(1, a.rounds_per_bar)
    bin_of = {r: i // per_bin for i, r in enumerate(rounds)}
    nbin = max(bin_of.values()) + 1
    Q = Q.assign(bin=Q["round"].map(bin_of))
    ticks = []
    for b in range(nbin):
        lo, hi = rounds[per_bin * b], rounds[min(per_bin * (b + 1), len(rounds)) - 1]
        ticks.append(str(lo) if lo == hi else f"{lo}-{hi}")

    # before any filtering: the title describes the run, not the figure
    stats = {}
    for m in methods:
        c = Q[Q.method == m].owner.value_counts()
        stats[m] = (len(c), gini((c / c.sum()).values))

    # heights first: the colours depend on who leads anywhere
    HS, leaders = {}, {}
    for m in methods:
        C = (Q[Q.method == m].groupby(["bin", "owner"]).size()
             .unstack("owner").reindex(index=range(nbin), columns=people).fillna(0.0))
        if a.accum == "cumulative":
            C = C.cumsum(axis=0)
        HS[m] = C if a.y == "count" else C.div(C.sum(axis=1), axis=0)
    if a.top_per_bar:
        # drop to fewer bars per round until the leaders fit a palette with no two shades alike
        while True:
            leaders = {(m, b): list(HS[m].iloc[b][HS[m].iloc[b] > 0]
                                    .sort_values(ascending=False).head(a.top_per_bar).index)
                       for m in methods for b in range(nbin)}
            worst = max(len({q for (mm, _), v in leaders.items() if mm == m for q in v})
                        for m in methods)
            if worst <= MAX_BRIGHT or a.top_per_bar == 1:
                break
            a.top_per_bar -= 1
            print(f"  too many leaders for a distinct palette -> top {a.top_per_bar} per bar")

    if a.top_per_bar:
        # only leaders need a colour; everyone else is grey
        lead_all = sorted({q for v in leaders.values() for q in v}, key=lambda s: int(s[1:]))
        panel_lead = {m: sorted({q for (mm, _), v in leaders.items() if mm == m for q in v},
                                key=lambda s: int(s[1:])) for m in methods}
        shared = len(lead_all) <= MAX_BRIGHT and not a.panel_colors
        if shared:
            c = dict(zip(lead_all, bright_colors(len(lead_all))))
            cmap = {(m, q): c[q] for m in methods for q in lead_all}
        else:
            # no panel needs more than 7 colours, so each gets its own palette and legend
            print(f"  {len(lead_all)} leaders in all -> one palette and legend per panel")
            cmap = {}
            for m in methods:
                cmap.update(zip([(m, q) for q in panel_lead[m]],
                                bright_colors(len(panel_lead[m]), verbose=False)))
        covered = len(Q[Q.owner.isin(lead_all)]) / len(Q)
    elif a.top:
        keep = [p for p in people if p in set(Q.owner.value_counts().head(a.top).index)]
        cmap = {(m, q): c for m in methods
                for q, c in zip(keep, fixed_colors(len(keep)))}
        covered = len(Q[Q.owner.isin(keep)]) / len(Q)
        people, shared = keep, True
    else:
        cmap = {(m, q): c for m in methods
                for q, c in zip(people, distinct_colors(len(people)))}
        covered, shared = 1.0, True

    drawn = set()
    for ax, m in zip(axes.ravel(), methods):
        H = HS[m]
        # slots only for the people this method ever bought from
        seen = [q for q in people if H[q].max() > 0]
        drawn |= set(seen)
        if a.layout == "stacked":
            bot = np.zeros(nbin)
            for p_ in seen:
                v = H[p_].values
                # white hairline so one person's block is countable
                ax.bar(np.arange(nbin), v, bottom=bot, width=0.86, color=cmap.get((m, p_), "0.84"),
                       edgecolor="white", linewidth=0.5)
                bot += v
        else:
            # bars touch inside a round; --gap separates the rounds
            slot = max(0.1, 1.0 - a.gap)
            # cumulative keeps each person's x position fixed so their bar grows in place
            fixed = a.accum == "cumulative"
            for b in range(nbin):
                v = H.iloc[b]
                hit = seen if fixed else [q for q in seen if v[q] > 0]
                if not len(hit):
                    continue
                # recomputed per bar, so a late riser lights up
                lead = set(leaders[(m, b)]) if a.top_per_bar else set(hit)
                w = slot / len(hit)
                xs = b - slot / 2 + w * (np.arange(len(hit)) + 0.5)
                ax.bar(xs, [v[q] for q in hit], width=w,
                       color=[cmap[(m, q)] if q in lead else "0.84" for q in hit], linewidth=0)
        npeople, g = stats[m]
        ax.set_title(f"{LABEL.get(m, m)}   {npeople} people, Gini {g:.2f}", fontsize=11)
        ax.set_xlim(-0.6, nbin - 0.4)
        ax.set_xticks(np.arange(nbin))
        ax.set_xticklabels(ticks, fontsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="0.85", lw=0.6)
        if a.top_per_bar and not shared:
            ax.legend([plt.Rectangle((0, 0), 1, 1, color=cmap[(m, q)]) for q in panel_lead[m]],
                      panel_lead[m], loc="upper left", fontsize=7, frameon=False,
                      ncol=2, handlelength=1.0, columnspacing=0.8, handletextpad=0.35)
    ylab = "labels bought" if a.y == "count" else "share of the bar's purchases"
    if a.y == "share":
        axes[0, 0].set_ylim(0, 1)
    elif a.layout == "grouped":
        _c = Q.groupby(["method", "bin", "owner"]).size()
        if a.accum == "cumulative":
            _c = _c.unstack("bin").fillna(0.0).cumsum(axis=1).stack()
        top = int(max(1, _c.max()))
        axes[0, 0].set_ylim(0, top + 0.4)
        step = max(1, int(np.ceil(top / 12)))
        axes[0, 0].set_yticks(np.arange(0, top + 1, step))
    batch = int(cfg["batch"]) * len(splits)
    who = f"split {splits[0]}" if len(splits) == 1 else f"{len(splits)} splits pooled"
    sub = (f"{cfg['target']}: who the cohort model bought from, round by round -- "
           f"{batch * per_bin} labels per bar"
           f"{', cumulative' if a.accum == 'cumulative' else ''}, {who}, "
           f"{cfg['n_seed_per_person']}/participant seed (round 0) not shown"
           + (f" -- the top {a.top_per_bar} of each bar in colour ({covered:.0%} of the "
              f"budget), everyone else grey" if a.top_per_bar else
              f" -- the {len(people)} most-queried participants, {covered:.0%} of the budget"
              if a.top else ""))
    if shared:
        people_leg = (lead_all if a.top_per_bar else [p for p in people if p in drawn])
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[(methods[0], p)])
                   for p in people_leg]
        fig.legend(handles, people_leg, loc="lower center",
                   ncol=min(22, max(1, len(people_leg))), fontsize=7, frameon=False,
                   handlelength=1.0, columnspacing=0.8, handletextpad=0.35,
                   bbox_to_anchor=(0.5, 0.0))
    rect = (0, 0.055 if shared else 0.01, 1, 0.945)
elif a.style == "delta":
    P = pool_shares(a.run, cfg, splits).sort_values(ascending=False)
    people = list(P.index)
    x = np.arange(len(people))
    for ax, m in zip(axes.ravel(), methods):
        cnt = (Q[Q.method == m].groupby(["split", "owner"]).size()
               .unstack("split").reindex(people).fillna(0.0))
        share = (cnt / cnt.sum(axis=0)).mean(axis=1)
        d = share - P
        ax.bar(x, d.values, width=0.82,
               color=np.where(d.values >= 0, "#3cb44b", "#e6194b"), linewidth=0)
        ax.axhline(0, color="0.3", lw=0.9)
        # total variation: the share of the budget that would have to move
        ax.set_title(f"{LABEL.get(m, m)}   TV {np.abs(d.values).sum() / 2:.1%}, "
                     f"max {d.abs().max():+.1%} ({d.abs().idxmax()})", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(people, rotation=90, fontsize=5.5)
        ax.margins(x=0.01)
    ylab = "query share - pool share"
    n_buy = int(Q[Q.method == methods[0]].groupby("split").size().mean())
    sub = (f"{cfg['target']}: over- and under-buying against each participant's share of the "
           f"pool -- {n_buy} purchases per split over {len(splits)} split(s), participants "
           f"ordered by pool share (largest first); green = bought from more than the pool "
           f"would give, red = less")
    rect = (0, 0, 1, 0.95)
else:
    P = pool_shares(a.run, cfg, splits).sort_values(ascending=False)
    people = list(P.index)
    x = np.arange(len(people))
    for ax, m in zip(axes.ravel(), methods):
        cnt = (Q[Q.method == m].groupby(["split", "owner"]).size()
               .unstack("split").reindex(people).fillna(0.0))
        share = (cnt / cnt.sum(axis=0)).mean(axis=1)
        ax.bar(x, share.values, width=0.82, color=COLOR.get(m, "grey"), label="query share")
        ax.step(np.r_[x - 0.5, x[-1] + 0.5], np.r_[P.values, P.values[-1]], where="post",
                color="0.35", lw=1.3, label="pool share")
        ax.set_title(f"{LABEL.get(m, m)}   top-5 "
                     f"{share.sort_values(ascending=False).head(5).sum():.0%}, "
                     f"Gini {gini(share.values):.2f}", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(people, rotation=90, fontsize=5.5)
        ax.margins(x=0.01)
    ylab = "share of purchases"
    axes[0, 0].legend(fontsize=9, loc="upper right", frameon=False)
    n_buy = int(Q[Q.method == methods[0]].groupby("split").size().mean())
    sub = (f"{cfg['target']}: who the cohort model bought labels from -- {n_buy} purchases "
           f"per split over {len(splits)} split(s), {cfg['n_seed_per_person']}/participant "
           f"seed excluded (pool-share Gini {gini(P.values):.2f})")
    rect = (0, 0, 1, 0.95)

for ax in axes.ravel()[len(methods):]:
    ax.axis("off")
# a panel above a blank cell keeps its own x axis
for j in range(a.ncol):
    col = [i for i in range(nrow) if i * a.ncol + j < len(methods)]
    if col:
        last = axes[col[-1], j]
        last.tick_params(labelbottom=True)
        last.set_xlabel("AL round" if a.style == "rounds" else "")
for ax in axes[:, 0]:
    ax.set_ylabel(ylab)

fig.suptitle(textwrap.fill(sub, width=max(70, 46 * a.ncol)), fontsize=12)
fig.tight_layout(rect=rect)
out = figure_path(a.run, a.out or f"cohort_query_provenance_{a.style}.png")
fig.savefig(out, dpi=170)
print(f"saved {out}")
