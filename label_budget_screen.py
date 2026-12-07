"""How many labels does it take before the screen can pick the top performers?

    python label_budget_screen.py --target sleeping

The screen is the day-grouped CV AUPRC that predicts the personal_full ceiling at rho +0.84 on
the full training set. Here it is recomputed from a BUDGET of randomly drawn training blocks --
10, 20, 30, ... -- spread across the person's training days, with leave-one-day-out CV over
whatever days the draw touched. 30 is the number to watch: the AL runs spend 3 seed + 10 x 3.

Random draws, not acquisition: this asks what a budget buys for the SCREEN, which has to be
decidable before the acquisition has run. --reps averages over draws so the answer is not one
lucky sample.
"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from load_data import load, get_target
from preprocess_data import block_rows, canonical_ids, one_split, prepare_one
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--target", default="sleeping")
ap.add_argument("--run", default=None)
ap.add_argument("--metric", default="auprc", choices=["auprc", "auroc"])
ap.add_argument("--splits", type=int, default=5)
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--block", type=int, default=15)
ap.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 30, 50, 100, 200, 0])
ap.add_argument("--k", type=int, default=10)
a = ap.parse_args()

data, cols = load(get_target(a.target), verbose=True)
ids = canonical_ids(data)
rows = []
for s in range(a.splits):
    sp, ids, _ = prepare_one(data, cols, seed=s, W=a.block, ids=ids)
    raw, _keep, tr_day, _ = one_split(data, sorted(data), s)
    for u in sp.users:
        Xb, yb, db = block_rows(raw[u][0], raw[u][2], tr_day[u], a.block)
        Z, y = sp.prep.transform(Xb), np.asarray(yb, float)
        if len(np.unique(y)) < 2:
            continue
        for B in a.budgets:
            for r in range(1 if B == 0 else a.reps):
                rng = np.random.default_rng(1000 * s + 10 * r + B)
                if B == 0 or B >= len(y):
                    idx = np.arange(len(y))
                else:
                    idx = rng.choice(len(y), B, replace=False)
                    for _ in range(20):            # a draw with one class is unusable
                        if len(np.unique(y[idx])) > 1:
                            break
                        idx = rng.choice(len(y), B, replace=False)
                zz, yy, dd = Z[idx], y[idx], db[idx]
                if len(np.unique(yy)) < 2 or len(np.unique(dd)) < 2:
                    continue
                pr, ok = np.full(len(yy), np.nan), 0
                for tr, te in LeaveOneGroupOut().split(zz, yy, dd):
                    if len(np.unique(yy[tr])) < 2:
                        continue
                    pr[te] = LogisticRegression(C=1.0, max_iter=1000).fit(
                        zz[tr], yy[tr]).decision_function(zz[te])
                    ok += 1
                m = ~np.isnan(pr)
                if ok < 2 or len(np.unique(yy[m])) < 2:
                    continue
                rows.append(dict(person=sp.ids[u], split=s, budget=B, rep=r,
                                 score=average_precision_score(yy[m], pr[m])))
    print(f"  split {s} done", flush=True)

T = pd.DataFrame(rows)
run = a.run or f"results/{a.target}/personal/{a.target}_20_splits"
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(
    os.path.join(run, "analysis", "reference_auroc_personal_split*.csv")))], ignore_index=True)
C = R[R.model == "personal_full"].groupby("target")[a.metric].mean().rename("ceiling")

print(f"\nscreen = day-grouped CV AUPRC on a random budget of training blocks\n"
      f"target {a.target}, {a.splits} splits x {a.reps} draws, vs the 20-split ceiling "
      f"{a.metric.upper()}\n")
print(f"{'budget':>7s} {'people':>7s} {'rho':>7s} {'p':>8s} {'top-'+str(a.k):>7s} "
      f"{'bot-'+str(a.k):>7s}")
for B in a.budgets:
    d = T[T.budget == B].groupby("person").score.mean().to_frame().join(C, how="inner").dropna()
    if len(d) < 2 * a.k:
        print(f"{B if B else 'all':>7} {len(d):>7d}   too few participants to score")
        continue
    r = spearmanr(d.score, d.ceiling)
    hit = len(set(d.score.nlargest(a.k).index) & set(d.ceiling.nlargest(a.k).index))
    low = len(set(d.score.nsmallest(a.k).index) & set(d.ceiling.nsmallest(a.k).index))
    print(f"{B if B else 'all':>7} {len(d):>7d} {r.statistic:+7.3f} {r.pvalue:8.4f} "
          f"{hit:>5d}/{a.k} {low:>5d}/{a.k}")
