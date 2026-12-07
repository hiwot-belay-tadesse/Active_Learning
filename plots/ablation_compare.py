"""One forest plot of every method's source ablation: TOP/BOTTOM against RANDOM, per k.

    python plots/ablation_compare.py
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

ROOT = "results/computer_work/ablation"
METHODS = ["laplace", "coreset", "typiclust", "probcover"]
LABEL = {"laplace": "EU (laplace)", "coreset": "coreset", "typiclust": "typiclust",
         "probcover": "probcover"}
C = {"TOP-RANDOM": "#b2182b", "BOTTOM-RANDOM": "#2166ac"}
NAME = {"TOP-RANDOM": "over-queried $-$ random", "BOTTOM-RANDOM": "under-queried $-$ random"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--out", default=os.path.join(ROOT, "ablation_compare.png"))
    a = ap.parse_args()

    S = []
    for m in a.methods:
        f = os.path.join(ROOT, m, "analysis", "ablation_summary.csv")
        if not os.path.exists(f):
            print(f"  skipped {m}: no summary")
            continue
        d = pd.read_csv(f)
        d["method"] = m
        S.append(d)
    S = pd.concat(S, ignore_index=True)
    tests = ["TOP-RANDOM", "BOTTOM-RANDOM"]
    ks = sorted(S.k.unique())

    rows = [(m, k) for m in a.methods for k in ks]
    fig, ax = plt.subplots(figsize=(8.2, 0.52 * len(rows) + 2.2))
    for i, (m, k) in enumerate(rows):
        y = len(rows) - 1 - i
        for t, off in zip(tests, (0.16, -0.16)):
            d = S[(S.method == m) & (S.k == k) & (S.test == t)]
            if not len(d):
                continue
            d = d.iloc[0]
            sig = d.p_holm < 0.05
            ax.plot([d.ci_lo, d.ci_hi], [y + off] * 2, color=C[t], lw=1.6,
                    solid_capstyle="butt", zorder=2)
            ax.plot([d["mean"]], [y + off], "o", ms=6.5, color=C[t], zorder=3,
                    mfc=C[t] if sig else "white", mew=1.6)
        if k == ks[0]:
            ax.axhline(y + 0.5 + (len(ks) - 1), color="0.9", lw=0.8, zorder=0)
    ax.axvline(0, ls="--", color="0.45", lw=1, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{LABEL[m]}   k={k}" for m, k in rows][::-1], fontsize=9)
    for i in range(len(a.methods) - 1):
        ax.axhline(len(rows) - (i + 1) * len(ks) - 0.5, color="0.75", lw=0.8)
    ax.set_xlabel("difference in target test AUPRC  (95% bootstrap CI over 43 targets)")
    ax.set_ylim(-1.9, len(rows) - 0.3)
    ax.grid(axis="x", color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    h = [plt.Line2D([], [], color=C[t], marker="o", ms=6.5, lw=1.6, label=NAME[t])
         for t in tests]
    h.append(plt.Line2D([], [], color="0.3", marker="o", ms=6.5, mfc="white", mew=1.6, lw=0,
                        label="hollow: not significant (Holm)"))
    ax.legend(handles=h, frameon=False, fontsize=8.5, loc="lower left",
              bbox_to_anchor=(0.0, 0.005))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
