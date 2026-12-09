"""How many features does each ArWISE participant actually have?

The answer is a flat 38 for everyone -- every file in a cohort carries an identical header --
so a bare count-per-person bar chart is a straight line and says nothing. What differs is
COVERAGE: how often each column is populated. Two panels, because those are two questions:

  A  per person, the 38 columns split by how completely they are observed. The split is not
     per person at all, it is per FEATURE TYPE: the 21 `_mean`/`_mode`/time columns are
     complete, the 17 `_std` columns sit at ~80%, because a within-window standard deviation
     needs two or more samples in the window and a fifth of the windows hold one.
  B  the person x feature coverage matrix, which is how you see that the ~80% band is the same
     columns for every participant rather than a per-person sensor dropout.

    python plots/arwise/feature_coverage.py --data <dir>/ArWISE/c08
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                       # noqa: E402

META = ("stamp_start", "stamp_end", "activity_label")
FULL, PART = "#1f6feb", "#b5503f"      # validated pair: CVD dE 26.7, see dataviz validator
INK, MUTED, GRID = "#24292f", "#6b6b6b", "#d8dee4"
RAMP = LinearSegmentedColormap.from_list("cov", ["#f0f4fa", "#9dbdf5", "#1f6feb", "#0b3b8c"])
COMPLETE = 0.999                       # at/above this a column counts as fully observed


def load(data_dir):
    """-> (coverage frame person x feature, rows per person). One CSV per participant."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"no CSVs under {data_dir}")
    cov, rows = {}, {}
    for f in files:
        base = os.path.basename(f)
        pid = base.split(".")[1] if base.count(".") >= 2 else os.path.splitext(base)[0]
        d = pd.read_csv(f, low_memory=False)
        feats = [c for c in d.columns if c not in META]
        cov[pid], rows[pid] = d[feats].notna().mean(), len(d)
        print(f"  {pid}: {len(d):>6,} rows, {len(feats)} features, "
              f"mean coverage {cov[pid].mean():.3f}")
    return pd.DataFrame(cov).T, pd.Series(rows)


def figure(C, rows, cohort, path):
    n_people, n_feat = C.shape
    full = (C >= COMPLETE).sum(axis=1)
    part = n_feat - full
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(15.0, 0.42 * n_people + 4.6),
        gridspec_kw=dict(width_ratios=[1.0, 2.5], wspace=0.22))
    y = np.arange(n_people)

    # --- A. the count, split by how completely the column is observed ------------------
    # drawn as two segments of one 38-wide bar, with a surface-coloured gap between them so
    # the boundary reads as a boundary and not as a third value
    axA.barh(y, full, color=FULL, height=0.58, label=f"complete ({int(full.iloc[0])} cols)")
    axA.barh(y, part, left=full + 0.18, color=PART, height=0.58,
             label=f"partial, ~{100 * C.loc[:, (C < COMPLETE).any()].mean(axis=1).mean():.0f}%"
                   f" ({int(part.iloc[0])} cols)")
    for i, p in enumerate(C.index):
        axA.text(n_feat + 0.6, i, f"{int(full.iloc[i] + part.iloc[i])}", va="center",
                 fontsize=9, color=INK, fontweight="bold")
    axA.set_xlim(0, n_feat + 3.4)
    axA.set_ylim(n_people - 0.5, -0.5)        # match imshow: p001 at the TOP in both panels
    axA.set_xlabel("feature columns present", fontsize=9, color=INK)
    axA.set_title("A  columns per participant", fontsize=10, fontweight="bold",
                  color=INK, loc="left")
    axA.legend(fontsize=8, frameon=False, ncol=2, loc="upper left",
               bbox_to_anchor=(0.0, -0.11))  # under the axis, never over the last bar

    # --- B. the matrix ------------------------------------------------------------------
    im = axB.imshow(C.values, cmap=RAMP, aspect="auto", vmin=0.75, vmax=1.0,
                    extent=(-0.5, n_feat - 0.5, n_people - 0.5, -0.5))
    axB.set_xticks(range(n_feat))
    axB.set_xticklabels(C.columns, fontsize=6, rotation=90, color=MUTED)
    axB.set_title("B  coverage of every column, per participant", fontsize=10,
                  fontweight="bold", color=INK, loc="left")
    cb = fig.colorbar(im, ax=axB, fraction=0.028, pad=0.015)
    cb.set_label("fraction of rows populated", fontsize=8, color=INK)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)

    # participant names live on panel A only. Repeating them on B put a column of text in the
    # gutter between the panels, where it ran into A's total annotations.
    axA.set_yticks(y)
    axA.set_yticklabels([f"{p}  ({rows[p]:,} rows)" for p in C.index], fontsize=8, color=INK)
    axB.set_yticks([])
    for ax in (axA, axB):
        ax.tick_params(length=0, colors=MUTED)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axA.set_axisbelow(True)
    axA.xaxis.grid(True, color=GRID, lw=0.6)

    fig.suptitle(f"ArWISE {cohort}: every participant carries the same {n_feat} features; "
                 f"only coverage differs", fontsize=12, fontweight="bold", color=INK,
                 x=0.012, ha="left", y=1 - 0.30 / fig.get_size_inches()[1])
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"-> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/Users/hiwotbelaytadesse/Harvard University Dropbox/"
                                     "Hiwot Belay Tadesse/Banaware_AL-2/DATA/ArWISE/c08")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    cohort = os.path.basename(a.data.rstrip("/"))
    C, rows = load(a.data)
    C.to_csv(os.path.join(a.out, f"arwise_{cohort}_coverage.csv"))
    figure(C, rows, cohort, os.path.join(a.out, f"arwise_{cohort}_feature_coverage.png"))
