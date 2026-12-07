"""Per-person sleeping LR weights: the `personal_full` model's coefficients.

Exactly the model personal_al.py's full_reference() scores -- LogisticRegression(C=1,
max_iter=1000, class_weight=None) on 100% of that participant's OWN training blocks, W=15,
on the same 20 day-splits. The decision_function is thrown away there; here the coef_ is kept.

Features are standardised by the split's own prep (fitted on pooled training rows), so a
coefficient is "change in log-odds of SLEEPING per 1 SD of this feature" and magnitudes are
comparable within a person. Averaged over the 20 splits, with the SE and the sign-agreement
count, because one split's coefficient on ~90 blocks and 124 correlated features is noisy.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/Users/hiwotbelaytadesse/Harvard University Dropbox/Hiwot Belay Tadesse/Active_Learning")
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
from load_data import load, get_target
from preprocess_data import canonical_ids, prepare_one

NSPLIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20
t = get_target("sleeping")
data, cols = load(t, verbose=True)
ids = canonical_ids(data)
rows = []
for k in range(NSPLIT):
    sp, ids, _ = prepare_one(data, cols, seed=k, W=15, ids=ids)
    for u in sp.users:
        own = sp.rows_of(u)
        y = sp.y[own]
        if len(np.unique(y)) < 2:
            continue
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(sp.Z[own], y)
        for f, w in zip(sp.cols, clf.coef_[0]):
            rows.append((sp.ids[u], k, f, w))
    print(f"split {k} done", flush=True)

W = pd.DataFrame(rows, columns=["person", "split", "feature", "w"])
W.to_csv("/private/tmp/claude-502/-Users-hiwotbelaytadesse-Harvard-University-Dropbox-Hiwot-Belay-Tadesse-Active-Learning/93d0512c-77b1-4201-afad-3ce03e0a38ab/scratchpad/sleeping_person_weights_raw.csv", index=False)
g = W.groupby(["person", "feature"]).w
S = g.agg(mean="mean", sd="std", n="count").reset_index()
S["se"] = S.sd / np.sqrt(S.n)
S["pos_frac"] = W.assign(p=W.w > 0).groupby(["person", "feature"]).p.mean().values
S.to_csv("/private/tmp/claude-502/-Users-hiwotbelaytadesse-Harvard-University-Dropbox-Hiwot-Belay-Tadesse-Active-Learning/93d0512c-77b1-4201-afad-3ce03e0a38ab/scratchpad/sleeping_person_weights_summary.csv", index=False)
print("people", S.person.nunique(), "features", S.feature.nunique(), "splits", NSPLIT)
