"""Where the ArWISE labels are: how many per participant, and which activities they cover.

Three things have to be read together, so they share one figure and one row order:

  A  per participant, how many rows carry ANY activity label. This is the budget an AL
     experiment actually has, and it is nothing like the row count -- ~9% of rows are labelled.
  B  per activity, the cohort-wide labelled-row count, on a log axis because the range spans
     four orders of magnitude (Work 2,994 rows, Packing 4).
  C  the activity x participant matrix. This is the panel that decides whether an activity can
     be a target at all: a label with 500 rows concentrated in one person supports no
     leave-one-person-out question, and the matrix shows that directly where the bar cannot.

Counts are LOG-scaled; an empty cell is drawn in a neutral grey that is not a step of the ramp,
so "nobody has it" never reads as "a small amount of it".

Labels are left exactly as the files spell them. The vocabulary is NOT harmonised -- Dress and
Dressing, Shop and Shopping, Tv and Watch_Tv are distinct strings here -- and merging them is a
judgement about the study, not about plotting, so it is flagged in the subtitle rather than
done silently.

    python plots/arwise/label_distribution.py --data <dir>/ArWISE/c08
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm              # noqa: E402

BAR, ACCENT = "#1f6feb", "#b5503f"
INK, MUTED, GRID, EMPTY = "#24292f", "#6b6b6b", "#d8dee4", "#f0f1f3"
RAMP = LinearSegmentedColormap.from_list("n", ["#dce8fb", "#9dbdf5", "#1f6feb", "#0b3b8c"])


def load(data_dir):
    """-> (counts activity x participant, rows per participant)."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise SystemExit(f"no CSVs under {data_dir}")
    cnt, rows = {}, {}
    for f in files:
        base = os.path.basename(f)
        pid = base.split(".")[1] if base.count(".") >= 2 else os.path.splitext(base)[0]
        d = pd.read_csv(f, usecols=["activity_label"], low_memory=False)
        cnt[pid] = d.activity_label.value_counts()
        rows[pid] = len(d)
        print(f"  {pid}: {len(d):>6,} rows, {int(cnt[pid].sum()):>5,} labelled "
              f"({100 * cnt[pid].sum() / len(d):4.1f}%), {cnt[pid].size} activities")
    return pd.DataFrame(cnt).fillna(0).astype(int), pd.Series(rows)


def figure(M, rows, cohort, path):
    M = M.loc[M.sum(axis=1).sort_values(ascending=False).index]      # commonest activity first
    n_act, people = len(M), list(M.columns)
    tot, n_pp = M.sum(axis=1), (M > 0).sum(axis=1)
    lab_rows, H = M.sum(axis=0), 0.185 * n_act + 3.2

    fig = plt.figure(figsize=(13.5, H))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.9, 0.185 * n_act],
                          width_ratios=[2.3, 1.0], hspace=0.12, wspace=0.03)
    axA, axB, axC = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # --- A. labelled rows per participant ------------------------------------------------
    x = np.arange(len(people))
    # the LABELLED count is the bar. Stacking it inside the total was unreadable: at 0.4-15%
    # of rows, p005's 68 labels are a third of a pixel. The percentage carries that instead.
    pct = [100 * lab_rows[p] / rows[p] for p in people]
    axA.bar(x, [lab_rows[p] for p in people], color=BAR, width=0.6)
    for i, p in enumerate(people):
        axA.text(i, lab_rows[p] + max(lab_rows) * 0.035,
                 f"{lab_rows[p]:,}\n{pct[i]:.1f}% of rows", ha="center", va="bottom",
                 fontsize=7.5, color=ACCENT if pct[i] < 1 else INK)
    axA.set_xticks(x)
    axA.set_xticklabels([f"{p}\n{rows[p]:,} rows" for p in people], fontsize=8, color=INK)
    axA.set_ylim(0, max(lab_rows) * 1.42)
    axA.set_ylabel("labelled rows", fontsize=9, color=INK)
    axA.set_title("A  labelled rows per participant   (bar = labelled only; the total it came "
                  "from is under each name)", fontsize=10, fontweight="bold", color=INK,
                  loc="left")
    axA.yaxis.grid(True, color=GRID, lw=0.6); axA.set_axisbelow(True)

    # --- B. cohort total per activity, log --------------------------------------------
    yy = np.arange(n_act)
    axB.barh(yy, tot.values, color=BAR, height=0.66)
    for i, (v, k) in enumerate(zip(tot.values, n_pp.values)):
        axB.text(v * 1.13, i, f"{v:,}", va="center", fontsize=7, color=INK)
    axB.set_xscale("log"); axB.set_xlim(1, tot.max() * 4.5)
    axB.set_ylim(n_act - 0.5, -0.5)
    axB.set_yticks(yy); axB.set_yticklabels(M.index, fontsize=7.5, color=INK)
    axB.set_xlabel("labelled rows, cohort total (log)", fontsize=9, color=INK)
    axB.set_title("B  activity totals", fontsize=10, fontweight="bold", color=INK, loc="left")
    axB.xaxis.grid(True, color=GRID, lw=0.6); axB.set_axisbelow(True)

    # --- C. activity x participant --------------------------------------------------------
    V = M.values.astype(float)
    axC.set_facecolor(EMPTY)                          # zero cells: neutral, not a ramp step
    im = axC.imshow(np.where(V > 0, V, np.nan), cmap=RAMP, aspect="auto",
                    norm=LogNorm(vmin=1, vmax=V.max()),
                    extent=(-0.5, len(people) - 0.5, n_act - 0.5, -0.5))
    axC.set_xticks(x); axC.set_xticklabels(people, fontsize=7.5, rotation=90, color=MUTED)
    axC.set_yticks([])
    for i in range(n_act):                            # how many people, at the right margin
        axC.text(len(people) - 0.3, i, f"{n_pp.iloc[i]}", va="center", fontsize=7,
                 color=ACCENT if n_pp.iloc[i] == 1 else MUTED,
                 fontweight="bold" if n_pp.iloc[i] >= 7 else "normal")
    axC.set_xlim(-0.5, len(people) + 0.4)
    axC.set_title("C  rows per activity x participant"
                  f"{' ' * 36}n people", fontsize=10, fontweight="bold", color=INK, loc="left")
    cb = fig.colorbar(im, ax=axC, fraction=0.05, pad=0.16)
    cb.set_label("labelled rows", fontsize=8, color=INK)
    cb.ax.tick_params(labelsize=7, colors=MUTED); cb.outline.set_visible(False)

    for ax in (axA, axB, axC):
        ax.tick_params(length=0, colors=MUTED)
        for sp in ax.spines.values():
            sp.set_visible(False)

    shared = int((n_pp == len(people)).sum())
    fig.suptitle(
        f"ArWISE {cohort}: {int(tot.sum()):,} labelled rows over {n_act} activity strings "
        f"-- only {shared} appear in all {len(people)} participants\n"
        f"labels as spelled in the files; the vocabulary is not harmonised "
        f"(Dress/Dressing, Shop/Shopping, Tv/Watch_Tv are separate strings)",
        fontsize=11.5, fontweight="bold", color=INK, x=0.012, ha="left", y=1 - 0.22 / H)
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
    M, rows = load(a.data)
    M.to_csv(os.path.join(a.out, f"arwise_{cohort}_label_counts.csv"))
    figure(M, rows, cohort, os.path.join(a.out, f"arwise_{cohort}_label_distribution.png"))
