"""How much data each participant has: train vs test blocks, and train vs test prevalence.

    python plots/data_per_participant.py --block 15 --splits 20
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from load_data import get_target, load                                   # noqa: E402
from preprocess_data import canonical_ids, prepare_one                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="computer_work")
    ap.add_argument("--block", type=int, default=15)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--budget", type=int, default=33)
    ap.add_argument("--out", default="figures/r_10/data_per_participant.png")
    a = ap.parse_args()

    data, cols = load(get_target(a.target), verbose=False)
    ids, rec = canonical_ids(data), []
    for k in range(a.splits):
        sp, ids, _ = prepare_one(data, cols, seed=k, W=a.block, ids=ids)
        for u in sp.users:
            r, yte = sp.rows_of(u), sp.yte[u]
            rec.append(dict(split=k, target=sp.ids[u], n_train=len(r), n_test=len(yte),
                            pi_train=float(np.mean(sp.y[r])) if len(r) else np.nan,
                            pi_test=float(np.mean(yte)) if len(yte) else np.nan))
    D = pd.DataFrame(rec)
    m = D.groupby("target").mean(numeric_only=True)
    lo = D.groupby("target").min(numeric_only=True)
    hi = D.groupby("target").max(numeric_only=True)
    order = list(m.sort_values("n_train").index)
    m, lo, hi = m.loc[order], lo.loc[order], hi.loc[order]
    x = np.arange(len(order))

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    ax = axes[0]
    for col, off, c, lab in (("n_train", -0.2, "#4363d8", "own training blocks"),
                             ("n_test", 0.2, "#9a6324", "held-out test blocks")):
        ax.bar(x + off, m[col], width=0.38, color=c, label=lab)
        ax.vlines(x + off, lo[col], hi[col], color="0.25", lw=0.9)
    ax.axhline(a.budget, ls="--", color="black", lw=1.2,
               label=f"seed + budget = {a.budget} labels")
    ax.set_ylabel(f"blocks (W={a.block})")
    ax.legend(frameon=False, fontsize=9, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax = axes[1]
    for col, off, c, lab in (("pi_train", -0.2, "#4363d8", "train positive rate"),
                             ("pi_test", 0.2, "#9a6324", "test positive rate")):
        ax.bar(x + off, m[col], width=0.38, color=c, label=lab)
        ax.vlines(x + off, lo[col], hi[col], color="0.25", lw=0.9)
    ax.set_ylabel(r"$\pi$")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=90, fontsize=8, fontweight="bold")
    ax.set_xlabel("participant  (ordered by own training blocks)")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor="white")
    csv = a.out.replace(".png", ".csv")
    m.join(lo[["n_train", "n_test"]], rsuffix="_min").join(
        hi[["n_train", "n_test"]], rsuffix="_max").to_csv(csv)
    print(f"saved {a.out}\nsaved {csv}")
    print(m[["n_train", "n_test", "pi_train", "pi_test"]].round(3).to_string())


if __name__ == "__main__":
    main()
