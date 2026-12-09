"""Personal logistic regression on ArWISE: Work (1) vs every other LABELLED activity (0).

One model per participant, trained and tested on that participant alone. Nothing is pooled.

    python arwise/personal_lr.py                      # bursts, day-grouped CV
    python arwise/personal_lr.py --split temporal     # bursts, first 70% of days -> last 30%
    python arwise/personal_lr.py --unit row           # the old row-level behaviour, for contrast
    python arwise/personal_lr.py --drop_dup_accel_y --gps_sentinel_nan   # upstream-bug fixes

THE UNIT IS A BURST, NOT A ROW
The watch wakes about every 5 minutes and takes 5 raw readings one second apart. The published
generator (WSU-CASAS/ArWISE, `--windowsize 60 --stepsize 1`) then slides a 60-second window one
second at a time and writes a row per position, so ONE burst becomes FIVE rows:

    row 1  stamp 13:57:28.028 -> 13:57:32.032   readings s1 s2 s3 s4 s5
    row 2  stamp 13:57:29.029 -> 13:57:32.032   readings    s2 s3 s4 s5
    row 3  stamp 13:57:30.030 -> 13:57:32.032   readings       s3 s4 s5
    row 4  stamp 13:57:31.031 -> 13:57:32.032   readings          s4 s5
    row 5  stamp 13:57:32.032 -> 13:57:32.032   reading              s5

`stamp_start`/`stamp_end` are the first and last reading actually inside the window, not the
window bounds, which is why the spans read 0-4 s and never 60. The five rows are nested
summaries of one event: row 1 sees every reading, row 5 sees one. Where the burst contains
motion it sits in the early readings, so row 1 reports it and rows 2-5 progressively lose it --
in c08.p003's second burst `acceleration_magnitude_mean` runs 0.246, 0.015, 0.013, 0.013, 0.013
and `roll_std` falls by a factor of 1167. Training on all five is one observation counted five
times, four of them degraded.

So a burst is collapsed to the row with the WIDEST window, which is already the mean/sd over
every reading -- selection, not re-aggregation. Averaging the five rows would be wrong: reading
s_k appears in rows 1..k, so the stillest final reading gets five times the weight of the first.

This also removes the missing data. The 17 `_std` columns were NaN in exactly the single-reading
rows (sd of one number is undefined), which is the whole of the ~20% missingness.

WHAT COUNTS AS A NEGATIVE
Bursts with no `activity_label` are DROPPED, not treated as 0: an unlabelled burst is an
unobserved activity, not an observed non-Work one. `--unlabelled_negative` overrides.
No burst in c08 carries more than one activity, so no tie-breaking is needed.

THE SPLIT IS BY DAY
Bursts cluster within days and a participant's routine repeats, so the day is the honest group.
`--split temporal` is stricter and never trains on a day after the test day.

KNOWN UPSTREAM DEFECTS (opt-in fixes, off by default so the baseline stays comparable)
  --drop_dup_accel_y   `user_acceleration_y_{mean,std}` are written from x in the published
                       generator, so they duplicate the x columns in every row of every file.
  --gps_sentinel_nan   `speed`/`course` use -1 for "no GPS fix" and the generator averages that
                       sentinel in rather than masking it, so -1 values are not measurements.
"""
import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

META = ("stamp_start", "stamp_end", "activity_label")
CLOCK = ("time_of_day_radians", "time_of_day_sin", "time_of_day_cos", "day_of_week")
DUP_Y = ("user_acceleration_y_mean", "user_acceleration_y_std")
GPS_SENTINEL = ("speed_mean", "course_mode")        # -1 means "no fix"; their _std go with them
DATA = ("/Users/hiwotbelaytadesse/Harvard University Dropbox/Hiwot Belay Tadesse/"
        "Banaware_AL-2/DATA/ArWISE/c08")


def make_model(C=1.0, seed=0):
    """Scale on observed values, zero-fill, then a balanced logistic regression.

    Collapsing to bursts removes the systematic missingness, so the imputer is usually a no-op.
    It stays because a lone single-reading burst can still appear (c08.p003 has exactly one),
    and because --gps_sentinel_nan deliberately reintroduces NaN. `keep_empty_features` holds
    the design matrix width fixed when a fold sees an all-NaN column.
    """
    return Pipeline([
        ("scale", StandardScaler()),
        ("zero", SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                  random_state=seed)),
    ])


def to_bursts(d):
    """Collapse the 1-second-stepped rows of each burst to the one built from every reading.

    `stamp_end` is the burst key: the rows of a burst share the final reading's timestamp, and
    different bursts never do. The widest window is the row that saw all of them.
    """
    w = (pd.to_datetime(d.stamp_end) - pd.to_datetime(d.stamp_start)).dt.total_seconds()
    return (d.assign(_w=w).sort_values("_w")
             .groupby("stamp_end", as_index=False).last()
             .drop(columns="_w")
             .sort_values("stamp_start").reset_index(drop=True))


def load_person(path, positive="Work", unit="burst", unlabelled_negative=False,
                no_clock=False, drop_dup_accel_y=False, gps_sentinel_nan=False):
    """-> (X, y, day, feature names, n_rows, n_bursts) for one participant's CSV."""
    d = pd.read_csv(path, low_memory=False)
    n_rows = len(d)
    if unit == "burst":
        d = to_bursts(d)
    n_unit = len(d)
    if not unlabelled_negative:
        d = d[d.activity_label.notna()]
    d = d.reset_index(drop=True)

    feats = [c for c in d.columns if c not in META]
    if no_clock:
        feats = [c for c in feats if c not in CLOCK]
    if drop_dup_accel_y:
        feats = [c for c in feats if c not in DUP_Y]
    X = d[feats].to_numpy(float)
    if gps_sentinel_nan:
        for col in GPS_SENTINEL:                 # -1 is "no fix", not a speed or a bearing
            if col in feats:
                j = feats.index(col)
                X[X[:, j] == -1.0, j] = np.nan
    y = (d.activity_label == positive).astype(int).to_numpy()
    day = pd.to_datetime(d.stamp_start).dt.date.to_numpy()
    return X, y, day, feats, n_rows, n_unit


def score(y, p, yhat):
    """-> the metric bundle. AUROC/AUPRC are NaN when the fold is single-class."""
    one = len(np.unique(y)) < 2
    return dict(
        bal_acc=balanced_accuracy_score(y, yhat),
        auroc=np.nan if one else roc_auc_score(y, p),
        auprc=np.nan if one else average_precision_score(y, p),
        f1=f1_score(y, yhat, zero_division=0),
        n=len(y), n_pos=int(y.sum()), pos_rate=float(y.mean()),
    )


def day_cv(X, y, day, folds, C, seed):
    """Grouped K-fold over calendar days. -> per-fold metric dicts."""
    k = min(folds, len(pd.unique(day)))
    if k < 2:
        return []
    out = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups=day):
        if len(np.unique(y[tr])) < 2:            # a fold with one class trains no model
            continue
        m = make_model(C, seed).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        out.append(score(y[te], p, (p >= 0.5).astype(int)))
    return out


def temporal(X, y, day, C, seed, frac=0.7):
    """First `frac` of the labelled DAYS train, the rest test. -> one metric dict or None."""
    days = sorted(pd.unique(day))
    cut = max(1, int(round(frac * len(days))))
    tr, te = np.isin(day, days[:cut]), np.isin(day, days[cut:])
    if te.sum() == 0 or len(np.unique(y[tr])) < 2:
        return None
    m = make_model(C, seed).fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    r = score(y[te], p, (p >= 0.5).astype(int))
    r.update(n_train=int(tr.sum()), n_train_pos=int(y[tr].sum()),
             train_days=cut, test_days=len(days) - cut)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--positive", default="Work")
    ap.add_argument("--unit", default="burst", choices=["burst", "row"],
                    help="burst (default) collapses the 5 nested rows of one wake-up to the "
                         "row built from every reading; row keeps all of them")
    ap.add_argument("--split", default="day_cv", choices=["day_cv", "temporal"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_pos", type=int, default=20,
                    help="skip a participant with fewer positives than this")
    ap.add_argument("--no_clock", action="store_true", help="drop the 4 time/calendar columns")
    ap.add_argument("--drop_dup_accel_y", action="store_true",
                    help="drop user_acceleration_y_{mean,std}: the generator writes them from x")
    ap.add_argument("--gps_sentinel_nan", action="store_true",
                    help="treat speed/course == -1 ('no GPS fix') as missing, not as a value")
    ap.add_argument("--unlabelled_negative", action="store_true",
                    help="treat unlabelled units as negatives instead of dropping them")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"figures/arwise_c08_personal_lr_{a.unit}_{a.split}.csv"

    files = sorted(glob.glob(os.path.join(a.data, "*.csv")))
    if not files:
        raise SystemExit(f"no CSVs under {a.data}")
    flags = "".join(f" | {s}" for s, on in
                    [("no clock", a.no_clock), ("no dup accel_y", a.drop_dup_accel_y),
                     ("gps -1 -> NaN", a.gps_sentinel_nan),
                     ("unlabelled=negative", a.unlabelled_negative)] if on)
    print(f"{len(files)} participants | positive={a.positive!r} | unit={a.unit} | "
          f"split={a.split} | C={a.C}{flags}\n")

    rows = []
    for f in files:
        base = os.path.basename(f)
        pid = base.split(".")[1] if base.count(".") >= 2 else os.path.splitext(base)[0]
        X, y, day, feats, n_rows, n_unit = load_person(
            f, a.positive, a.unit, a.unlabelled_negative, a.no_clock,
            a.drop_dup_accel_y, a.gps_sentinel_nan)
        if y.sum() < a.min_pos:
            print(f"{pid}: {int(y.sum())} positive {a.unit}s < {a.min_pos}, skipped")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # all-NaN column inside a fold
            if a.split == "day_cv":
                fs = day_cv(X, y, day, a.folds, a.C, a.seed)
                if not fs:
                    print(f"{pid}: no usable fold, skipped")
                    continue
                r = {k: float(np.nanmean([q[k] for q in fs])) for k in
                     ("bal_acc", "auroc", "auprc", "f1", "pos_rate")}
                r.update(n=int(sum(q["n"] for q in fs)), n_pos=int(y.sum()), folds=len(fs))
            else:
                r = temporal(X, y, day, a.C, a.seed)
                if r is None:
                    print(f"{pid}: test split unusable, skipped")
                    continue
        r.update(pid=pid, n_rows_file=n_rows, n_units=n_unit, n_labelled=len(y),
                 n_days=len(pd.unique(day)), n_features=len(feats))
        rows.append(r)
        print(f"{pid}: bal_acc {r['bal_acc']:.3f}  auroc {r['auroc']:.3f}  "
              f"auprc {r['auprc']:.3f}  ({int(y.sum())} pos / {len(y)} labelled {a.unit}s, "
              f"{r['n_days']} days)")

    if not rows:
        raise SystemExit(f"no participant had {a.min_pos}+ positive {a.unit}s")
    T = pd.DataFrame(rows).set_index("pid")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    T.to_csv(out)
    print(f"\nmean over {len(T)} participants: bal_acc {T.bal_acc.mean():.3f}  "
          f"auroc {T.auroc.mean():.3f}  auprc {T.auprc.mean():.3f}")
    print(f"AUPRC baseline (predict the positive rate): {T.pos_rate.mean():.3f}")
    print(f"{int(T.n_features.iloc[0])} features | -> {out}")


if __name__ == "__main__":
    main()
