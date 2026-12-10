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

# The published 12-category mapping, copied verbatim from the generator repo
# (WSU-CASAS/ArWISE, data/activity_mapping.csv, 167 rows). The released CSVs hold the RAW
# self-reported strings -- the Dryad page's claim that activity_label is "one of 12 possible
# string values" describes the mapped form, and nothing in the generator applies it. The file
# exists because participants typed free text across cohorts and languages: it carries
# Comida->Eat, Trabajo->Work, Mandados->Errands, annotation artefacts like Shower_start and
# Shower_end -> Hygiene, and casing variants.
#
# Seven c08 strings are ABSENT from it -- Sit, Stand, Phone_Call, Talk, Phone, Radio, Waiting,
# 171 bursts, 7% of the labels, Sit and Stand being p006's alone. The repo's own
# map_and_filter_data uses df.replace(mapping), which passes an unmatched string through
# unchanged; `unmapped` makes that choice explicit instead of inheriting it.
MAPPING_FILE = os.path.join(HERE, "data", "activity_mapping.csv")
UNMAPPED = ("keep", "drop", "other")


def cohort_dirs(data_dir=DATA_DIR):
    """-> the list of cohort directories `data_dir` names.

    One directory is the usual case. Several, separated by a comma or os.pathsep, run them as
    ONE pooled cohort -- which is how c09 and c10 are combined. `pid_of` keeps the cohort in
    the participant id, so two cohorts that both number from p001 never collide.
    """
    parts = [q.strip() for r in str(data_dir).split(",") for q in r.split(os.pathsep)]
    return [q for q in parts if q]


def participant_files(data_dir=DATA_DIR):
    files = []
    for d in cohort_dirs(data_dir):
        hit = sorted(glob.glob(os.path.join(d, "*.csv")))
        if not hit:
            raise FileNotFoundError(f"no *.csv under {d!r}; set ARWISE_DATA_DIR")
        files.extend(hit)
    if not files:
        raise FileNotFoundError(f"no *.csv under {data_dir!r}; set ARWISE_DATA_DIR")
    return sorted(files)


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


# ArWISE was not collected the same way twice, and the two regimes need OPPOSITE treatment.
# The file says which it is, so nothing here is configured by hand.
#
#   burst (c08, 2017)       the watch wakes, takes 5 readings a second apart, and the
#                           generator's 60 s/1 s sliding window emits 5 NESTED rows sharing
#                           their last reading's timestamp. Spans run 0-4 s. The five rows are
#                           one event, so they COLLAPSE to the widest.
#   continuous (c09 2019,   every row is a full ~60 s window stepped 1 s, so stamp_end is
#              c10 2021)    unique and row t+1 shares 59/60 of its signal with row t. Nothing
#                           to collapse; the rows must be THINNED to non-overlapping windows,
#                           or a budget of k buys the same minute k times.
CONT_MIN_SPAN = 30.0        # seconds. c08 spans are 0-4, c09 is 60.000, c10 is 59.81-59.92
CONT_UNIQUE_FRAC = 0.95     # share of rows whose stamp_end is its own


def regime(d):
    """-> "burst" or "continuous", from the timestamps alone."""
    if not len(d):
        return "burst"
    span = (pd.to_datetime(d.stamp_end) - pd.to_datetime(d.stamp_start)).dt.total_seconds()
    uniq = d.stamp_end.nunique() / len(d)
    return ("continuous" if float(span.median()) >= CONT_MIN_SPAN and uniq >= CONT_UNIQUE_FRAC
            else "burst")


def _non_overlapping(start, end):
    """Greedy thinning: keep a row only once the previous KEPT row's window has closed.

    -> boolean mask over rows already sorted by `start`.

    Greedy from the first row, not "every 60th": the recording has gaps (a watch that was off,
    a day boundary), and a fixed stride would drift across them and start overlapping again.
    This rule is exact under jitter too, which c10 has -- its windows are 59.81-59.92 s, so an
    exact 60 s modulus would creep. O(n) with a Python loop over ~1.4M rows is a few seconds
    per participant, paid once because the cohort is cached.
    """
    keep = np.zeros(len(start), bool)
    limit = -np.inf
    for i in range(len(start)):
        if start[i] >= limit:
            keep[i] = True
            limit = end[i]
    return keep


def to_bursts(d):
    """One row per QUERY UNIT, whichever regime the file is in.

    The query unit is "one thing a budget can buy". In the burst regime that is one wake-up the
    participant answered; in the continuous regime it is one independent minute. Making them
    the same KIND of object is what lets two cohorts be pooled at all -- see `regime`.
    """
    t0 = pd.to_datetime(d.stamp_start)
    if regime(d) == "continuous":
        d = d.assign(_s=t0).sort_values("_s")
        s = d._s.astype("int64").to_numpy() / 1e9
        e = pd.to_datetime(d.stamp_end).astype("int64").to_numpy() / 1e9
        return (d[_non_overlapping(s, e)].drop(columns="_s")
                 .sort_values("stamp_start").reset_index(drop=True))
    w = (pd.to_datetime(d.stamp_end) - t0).dt.total_seconds()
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


def label_vocabulary(data_dir=DATA_DIR, mapping=None, unmapped="keep"):
    """{label string: cohort-wide burst count}, commonest first. -> Series

    The Dryad page says `activity_label` is "one of 12 possible string values". It is not: the
    released files hold the RAW self-reported strings and the 12-category mapping lives in the
    repo's optional data/activity_mapping.csv, which the generator never applies. c08 carries
    60 distinct strings.
    """
    mp, c = load_mapping(mapping), {}
    for f in participant_files(data_dir):
        d = to_bursts(pd.read_csv(f, low_memory=False))
        col = d[LABEL_COL] if mp is None else apply_mapping(d[LABEL_COL], mp, unmapped)[0]
        for k, v in col.value_counts().items():
            c[k] = c.get(k, 0) + int(v)
    return pd.Series(c).sort_values(ascending=False)


def load_mapping(path=None):
    """{raw string: one of the 12 categories}. -> dict, or None when `path` is falsy."""
    if not path:
        return None
    m = pd.read_csv(path)
    miss = {"original", "mapped"} - set(m.columns)
    if miss:
        raise SystemExit(f"{path}: missing column(s) {sorted(miss)}; expected original,mapped")
    return m.set_index("original")["mapped"].to_dict()


def apply_mapping(labels, mapping, unmapped="keep"):
    """Fold raw strings into the 12 categories. -> Series aligned with `labels`.

    `unmapped` decides the seven c08 strings the published file does not cover:
      keep   pass the raw string through, which is what the repo's own replace() does; they
             then compete as extra pseudo-categories
      drop   NaN them, so they leave the labelled set entirely and become unobserved rather
             than negatives of some other class
      other  fold them into "Other", which is one of the 12 but is NOT what the file does
    """
    out = labels.map(lambda v: mapping.get(v, None) if pd.notna(v) else None)
    missing = labels.notna() & out.isna()
    if unmapped == "keep":
        out = out.where(~missing, labels)
    elif unmapped == "other":
        out = out.where(~missing, "Other")
    elif unmapped != "drop":                   # "drop" leaves them as NaN == unlabelled
        raise SystemExit(f"--unmapped must be one of {UNMAPPED}, not {unmapped!r}")
    return out, int(missing.sum())


def load_person(path, label, columns=None, drop=(), gps_sentinel_nan=False,
                mapping=None, unmapped="keep"):
    """Read one participant's CSV -> Person over BURSTS, or None if it never carries `label`."""
    d = pd.read_csv(path, low_memory=False)
    n_file = len(d)
    reg = regime(d)
    d = to_bursts(d)
    n_burst = len(d)
    if mapping is not None:
        d[LABEL_COL], _ = apply_mapping(d[LABEL_COL], mapping, unmapped)
    keep = d[LABEL_COL].notna().to_numpy()     # unlabelled is unobserved, never a negative
    if keep.sum() == 0 or not (d.loc[keep, LABEL_COL] == label).any():
        return None
    d = d[keep].reset_index(drop=True)
    cols = list(columns) if columns is not None else list(d.columns)
    t = pd.to_datetime(d.stamp_start)
    p = Person(uuid=pid_of(path), label=label,
               ts=(t.astype("int64") / 1e9).to_numpy(float),
               y=(d[LABEL_COL] == label).astype(int).to_numpy(),
               n_unlabeled=int(n_burst - keep.sum()), n_rows_file=n_file, regime=reg)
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
                drop=(), gps_sentinel_nan=False, mapping=None, unmapped="keep"):
    """{pid: Person} over bursts for every participant carrying `label`, memoised to disk.

    `mapping` is a path to an original,mapped CSV (MAPPING_FILE is the published one) or None
    for the raw strings as released.
    """
    label = label.split(":")[-1]              # accept "label:Work" or "Work"
    mp = load_mapping(mapping)
    # every cohort directory goes in the key, so c09 alone and c09+c10 are different caches.
    # "unit2" is the query-unit version: v1 only collapsed nested bursts, v2 also thins the
    # continuous regime to non-overlapping windows, and the two give different Persons.
    key = ("|".join(os.path.abspath(q) for q in cohort_dirs(data_dir))
           + "|" + "|".join(sorted(drop))
           + ("|gpsnan" if gps_sentinel_nan else "") + "|unit2"
           + (f"|map={os.path.basename(mapping)}:{unmapped}" if mp else ""))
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
    # Pooling cohorts assumes one schema. c08, c09 and c10 agree exactly (41 columns, same
    # order), but say so loudly rather than failing later inside `d[sc]` with a bare KeyError.
    for f in files[1:]:
        other = list(pd.read_csv(f, nrows=0).columns)
        if other != cols:
            miss, extra = set(cols) - set(other), set(other) - set(cols)
            raise SystemExit(
                f"{os.path.basename(f)} does not share {os.path.basename(files[0])}'s columns"
                + (f"; missing {sorted(miss)}" if miss else "")
                + (f"; extra {sorted(extra)}" if extra else "")
                + ("; same names, different order" if not miss and not extra else ""))
    people = {}
    for i, f in enumerate(files, 1):
        p = load_person(f, label, cols, drop, gps_sentinel_nan, mp, unmapped)
        if p is not None:
            people[p.uuid] = p
        if verbose:
            n = "no rows with this label" if p is None else (
                f"{len(p.y):6d} labelled units ({int(p.y.sum()):5d} pos) "
                f"from {p.n_rows_file:8d} rows  [{p.regime}]")
            print(f"  [{i:2d}/{len(files)}] {pid_of(f):10s} {n}")
    if not people:
        vocab = label_vocabulary(data_dir, mapping, unmapped)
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
    ap.add_argument("--label_mapping", nargs="?", const=MAPPING_FILE, default=None,
                    help="fold the raw strings into the 12 published categories; bare flag "
                         "uses the bundled data/activity_mapping.csv")
    ap.add_argument("--unmapped", default="keep", choices=list(UNMAPPED))
    a = ap.parse_args()
    files = participant_files(a.data_dir)
    mp, per = load_mapping(a.label_mapping), {}
    for f in files:
        d = to_bursts(pd.read_csv(f, low_memory=False))
        col = d[LABEL_COL] if mp is None else apply_mapping(d[LABEL_COL], mp, a.unmapped)[0]
        per[pid_of(f)] = col.value_counts()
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
