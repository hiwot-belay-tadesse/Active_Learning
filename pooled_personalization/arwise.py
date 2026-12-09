"""ArWISE as a pooled-personalisation cohort: the same Person contract, a different reader.

One participant per CSV, one BURST per Person row. Everything downstream -- the AL loop,
the acquisitions, the ceilings, the global pool -- is untouched; only the loading differs.

WHY A BURST AND NOT A CSV ROW
The watch wakes roughly every 5 minutes and takes 5 raw readings a second apart. The published
generator (WSU-CASAS/ArWISE, `--windowsize 60 --stepsize 1`) slides a 60-second window one
second at a time and emits a row per position, so ONE wake-up becomes FIVE rows:

    row 1  13:57:28.028 -> 13:57:32.032   readings s1 s2 s3 s4 s5
    row 2  13:57:29.029 -> 13:57:32.032   readings    s2 s3 s4 s5
    ...
    row 5  13:57:32.032 -> 13:57:32.032   reading              s5

`stamp_start`/`stamp_end` are the first and last reading INSIDE the window, not the window
bounds, which is why the spans read 0-4 s and never 60. The five rows are nested summaries of
one event, and the motion sits in the earliest readings, so row 1 reports it and rows 2-5
progressively lose it: in c08.p003's second burst `acceleration_magnitude_mean` runs 0.246,
0.015, 0.013, 0.013, 0.013 and `roll_std` falls by 1167x. Row 2 is row 1 with the signal
removed.

For ACTIVE LEARNING this is not a nuisance, it is the definition of the query unit. One burst
is one prompt the participant answered -- labels arrive in runs of exactly 5 rows (251 of
p003's 286 runs) because `--backfill 300` copies one answer back over the 300 s that hold one
burst. So a budget of k here means k real annotation requests. Querying rows instead would let
a strategy "buy" the same answer five times.

Collapsing keeps the widest window, which is already the mean/sd over every reading --
selection, not re-aggregation. Averaging the five rows would be wrong: reading s_k appears in
rows 1..k, so the stillest final reading would get five times the weight of the first. It also
removes the missing data: the 17 `_std` columns are NaN in exactly the single-reading rows.

SETTINGS
ArWISE has no multi-device sensor split, so the groups are by signal, chosen to mirror the
ExtraSensory ones where an analogue exists. `EF` is all of them, so `model.py`'s EF branch
(standardise on observed values, then zero-fill) applies unchanged.

THE SPLIT IS BY DAY, NOT BY ROW POSITION
ExtraSensory cuts at 70% of rows and drops the next 60 minutes. Here a 70%-of-bursts cut can
fall inside a day, and a participant's routine repeats within a day, so the cut is moved to the
next day boundary: the first 70% of LABELLED DAYS are the pool, the rest the test set. The gap
is then the rest of the pool's last day, which is hours rather than the ExtraSensory hour.

KNOWN UPSTREAM DEFECTS, both verified in the published generator source
  user_acceleration_y_{mean,std} are written from x (`features_dict['user_acceleration_y_mean']
    = df['user_acceleration_x'].mean()`), so they duplicate the x columns in every file.
  speed/course use -1 for "no GPS fix" and the generator averages the sentinel in rather than
    masking it, so a -1 is not a measurement.
Both are opt-in repairs (`drop` prefixes and `gps_sentinel_nan`) rather than silent fixes, so a
run can be compared against the data as published.
"""
import glob
import os
import zlib

import joblib
import numpy as np
import pandas as pd

from .data import CACHE_DIR, EF, Person

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("ARWISE_DATA_DIR") or os.path.join(
    HERE, "..", "..", "Banaware_AL-2", "DATA", "ArWISE", "c08")

META = ("stamp_start", "stamp_end", "activity_label")
LABEL_COL = "activity_label"

# by signal, not by device: one watch produced all of it
SENSORS = {
    "Acc":  ("user_acceleration_", "acceleration_magnitude_"),
    "Gyro": ("rotation_rate_", "rotation_magnitude_"),
    "Att":  ("yaw_", "pitch_", "roll_"),                       # attitude / orientation
    "Loc":  ("speed_", "course_", "distance_from_home", "bearing_from_home"),
    "Clock": ("time_of_day_", "day_of_week"),
}
SINGLE = ("Acc", "Gyro", "Att", "Loc", "Clock")
SETTINGS = (*SINGLE, EF)

# the ExtraSensory analogue of PS_CONTEXT_PREFIXES: --no_clock strips these from Clock and EF
CLOCK_PREFIXES = ("time_of_day_", "day_of_week")
DUP_PREFIXES = ("user_acceleration_y_",)        # written from x by the generator
GPS_SENTINEL = ("speed_mean", "course_mode")    # -1 == no fix

POOL_FRAC = 0.70
# ExtraSensory asks for 30/30/30. A burst-level ArWISE participant carries ~250 labelled
# bursts, so 30 test positives would need a 40% positive rate; 10 is the same spirit at this
# scale and is reported in every eligibility table.
MIN_TEST_POS = MIN_TEST_NEG = MIN_POOL_POS = 10

LABELS = ["label:Work"]        # the raw string as the files spell it; see label_vocabulary()


def participant_files(data_dir=DATA_DIR):
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no *.csv under {data_dir!r}; set ARWISE_DATA_DIR")
    return files


def pid_of(path):
    """c08.p003.csv -> 'c08.p003'. Keeps the cohort, so two cohorts never collide."""
    base = os.path.basename(path)
    parts = base.split(".")
    return ".".join(parts[:2]) if len(parts) >= 3 else os.path.splitext(base)[0]


def sensor_columns(columns, setting, drop=()):
    """Feature column names for one setting, in file order. EF concatenates SINGLE in order."""
    if setting == EF:
        out = []
        for s in SINGLE:
            out.extend(sensor_columns(columns, s, drop))
        return out
    pre = SENSORS[setting]
    return [c for c in columns
            if c not in META and c.startswith(pre)
            and not any(c.startswith(d) for d in drop)]


def to_bursts(d):
    """Collapse the 1-second-stepped rows of each wake-up to the one built from every reading.

    `stamp_end` is the burst key: the rows of a burst share their final reading's timestamp and
    different bursts never do, so no tolerance or time-window logic is needed. The widest
    window is the row that saw all of the readings.
    """
    w = (pd.to_datetime(d.stamp_end) - pd.to_datetime(d.stamp_start)).dt.total_seconds()
    return (d.assign(_w=w).sort_values("_w")
             .groupby("stamp_end", as_index=False).last()
             .drop(columns="_w")
             .sort_values("stamp_start").reset_index(drop=True))


def split_by_day(day, pool_frac=POOL_FRAC):
    """(pool, gap, test) masks. First `pool_frac` of the LABELLED DAYS pool, the rest test.

    No separate gap band: the day boundary already separates the two sides by the overnight
    break, which is longer than the hour ExtraSensory drops. `gap` is returned all-False so the
    Person contract and the eligibility table keep their shape.
    """
    days = sorted(pd.unique(day))
    cut = max(1, int(round(pool_frac * len(days))))
    pool = np.isin(day, days[:cut])
    return pool, np.zeros(len(day), bool), ~pool


def label_vocabulary(data_dir=DATA_DIR):
    """{raw label string: cohort-wide burst count}, commonest first. -> Series

    The Dryad page says `activity_label` is "one of 12 possible string values". It is not: the
    released files hold the RAW self-reported strings and the 12-category mapping lives in the
    repo's optional data/activity_mapping.csv, which the generator never applies. c08 carries
    60 distinct strings.
    """
    c = {}
    for f in participant_files(data_dir):
        d = to_bursts(pd.read_csv(f, low_memory=False))
        for k, v in d[LABEL_COL].value_counts().items():
            c[k] = c.get(k, 0) + int(v)
    return pd.Series(c).sort_values(ascending=False)


def load_person(path, label, columns=None, drop=(), gps_sentinel_nan=False):
    """Read one participant's CSV -> Person over BURSTS, or None if it never carries `label`."""
    d = pd.read_csv(path, low_memory=False)
    n_file = len(d)
    d = to_bursts(d)
    n_burst = len(d)
    keep = d[LABEL_COL].notna().to_numpy()     # unlabelled is unobserved, never a negative
    if keep.sum() == 0 or not (d.loc[keep, LABEL_COL] == label).any():
        return None
    d = d[keep].reset_index(drop=True)
    cols = list(columns) if columns is not None else list(d.columns)
    t = pd.to_datetime(d.stamp_start)
    p = Person(uuid=pid_of(path), label=label,
               ts=(t.astype("int64") / 1e9).to_numpy(float),
               y=(d[LABEL_COL] == label).astype(int).to_numpy(),
               n_unlabeled=int(n_burst - keep.sum()), n_rows_file=n_file)
    for setting in SETTINGS:
        sc = sensor_columns(cols, setting, drop)
        X = d[sc].to_numpy(np.float32)
        if gps_sentinel_nan:
            for j, c in enumerate(sc):
                if c in GPS_SENTINEL:
                    X[X[:, j] == -1.0, j] = np.nan
        p.feats[setting] = X
    p.pool, p.gap, p.test = split_by_day(t.dt.date.to_numpy())
    return p


def load_cohort(label=LABELS[0], data_dir=DATA_DIR, limit=0, cache=True, verbose=True,
                drop=(), gps_sentinel_nan=False):
    """{pid: Person} over bursts for every participant carrying `label`, memoised to disk."""
    label = label.split(":")[-1]              # accept "label:Work" or "Work"
    key = (os.path.abspath(data_dir) + "|" + "|".join(sorted(drop))
           + ("|gpsnan" if gps_sentinel_nan else "") + "|burst")
    tag = f"arwise_{label}__{zlib.crc32(key.encode()):08x}"
    cpath = os.path.join(CACHE_DIR, f"cohort_{tag}.joblib")
    if cache and not limit and os.path.exists(cpath):
        if verbose:
            print(f"cohort from cache {cpath}")
        return joblib.load(cpath)
    files = participant_files(data_dir)
    if limit:
        files = files[:limit]
    cols = list(pd.read_csv(files[0], nrows=0).columns)
    people = {}
    for i, f in enumerate(files, 1):
        p = load_person(f, label, cols, drop, gps_sentinel_nan)
        if p is not None:
            people[p.uuid] = p
        if verbose:
            n = "no rows with this label" if p is None else (
                f"{len(p.y):5d} labelled bursts ({int(p.y.sum()):4d} pos) "
                f"from {p.n_rows_file:6d} rows")
            print(f"  [{i:2d}/{len(files)}] {pid_of(f):10s} {n}")
    if not people:
        vocab = label_vocabulary(data_dir)
        raise SystemExit(
            f"no participant carries {label!r} in {os.path.abspath(data_dir)}\n"
            f"the labels present are (commonest first):\n{vocab.head(20).to_string()}")
    if cache and not limit:
        os.makedirs(CACHE_DIR, exist_ok=True)
        joblib.dump(people, cpath, compress=3)
        if verbose:
            print(f"cached -> {cpath}")
    return people


if __name__ == "__main__":                     # python -m pooled_personalization.arwise
    import argparse
    ap = argparse.ArgumentParser(description="screen the ArWISE label vocabulary")
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--min_people", type=int, default=5)
    a = ap.parse_args()
    files = participant_files(a.data_dir)
    per = {}
    for f in files:
        d = to_bursts(pd.read_csv(f, low_memory=False))
        per[pid_of(f)] = d[LABEL_COL].value_counts()
    M = pd.DataFrame(per).fillna(0).astype(int)
    T = pd.DataFrame({"bursts": M.sum(axis=1), "people": (M > 0).sum(axis=1),
                      "min_per_person": M[M > 0].min(axis=1)})
    T = T.sort_values("bursts", ascending=False)
    print(f"{len(files)} participants, {len(T)} distinct label strings, "
          f"{int(T.bursts.sum()):,} labelled bursts\n")
    print(T[T.people >= a.min_people].to_string())
    ok = list(T[(T.people >= a.min_people)].index)
    print(f"\nin >= {a.min_people} participants: {len(ok)} labels")
    print("  " + " ".join(f"label:{k}" for k in ok))
