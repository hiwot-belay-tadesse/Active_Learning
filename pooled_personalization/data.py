"""Loading, sensor grouping and the timestamp split for the pooled-personalisation experiment.

One participant per file, one row per minute. Everything here is label-free except the target
label column itself, and nothing here ever looks at a test row: the split is computed from
timestamps alone, once per participant, so the time boundary is identical across all seven
sensor settings.

Confirmed against the actual files (not assumed): columns are "<group>:<feature>", the groups
present are raw_acc, proc_gyro, raw_magnet, watch_acceleration, watch_heading, location,
location_quick_features, audio_naive, audio_properties, discrete, lf_measurements; there are 51
"label:" columns plus a `label_source` column which is NOT a label and is not a feature either.
"""
import glob
import os
import zlib
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("ES_DATA_DIR") or os.path.join(
    HERE, "..", "..", "Banaware_AL-2", "DATA", "ExtraSensory")
CACHE_DIR = os.environ.get("PP_CACHE_DIR") or os.path.join(HERE, "cache")

# --------------------------------------------------------------------------- sensor settings
# The seven feature sets of Adaimi & Thomaz (2019), in the order the protocol fixes.
#
# Two judgement calls, made in advance and recorded here rather than tuned:
#   Loc  = location + location_quick_features. Both are derived from the GPS sensor; keeping
#          only one half would discard features of the same sensor.
#   Aud  = audio_naive only (13 MFCC means + 13 MFCC stds). audio_properties is the recording
#          gain and normalisation multiplier -- hardware metadata about the microphone, not
#          sound content.
# raw_magnet, watch_heading and lf_measurements belong to none of the seven settings and are
# therefore never used, including in EF.
SENSORS = {
    "Acc":  ("raw_acc",),
    "Gyro": ("proc_gyro",),
    "WAcc": ("watch_acceleration",),
    "Loc":  ("location", "location_quick_features"),
    "Aud":  ("audio_naive",),
    "PS":   ("discrete",),
}
SINGLE = ("Acc", "Gyro", "WAcc", "Loc", "Aud", "PS")
EF = "EF"
SETTINGS = (*SINGLE, EF)

# PS carries a clock. discrete:time_of_day:* is 8 binary hour buckets, and for COMPUTER_WORK it
# alone scores 0.671 mean balanced accuracy -- more than the other 22 phone-state columns
# combined (0.610) -- because the positive class sits in the 12-18 bucket 48% of the time against
# 25% of other minutes. That predicts the activity through the person's daily schedule rather
# than through evidence that it is happening, so a PS model can look good on a participant whose
# sensors say nothing, and conditions B/C/D can gain merely from donors sharing a rhythm.
#
# Measured, not assumed: discrete:app_state:* was checked for the same problem and does NOT have
# it (0.507 mean, 0.500 median, 0.572 max -- chance). The app is is_background or missing 98% of
# the time, so there is nothing in it to exploit. This repo's DROP_CONTEXT drops app_state for
# other targets; that prior does not hold for this label.
#
# Both are kept because the protocol defines PS as the phone-state sensor set and fixes it in
# advance; the caveat is reported alongside the PS results instead of being silently patched out.
PS_CONTEXT_PREFIXES = ("discrete:time_of_day",)
PS_LEAKY_PREFIXES = PS_CONTEXT_PREFIXES          # back-compat alias

POOL_FRAC = 0.70
GAP_SECONDS = 60 * 60          # "drop the next 60 minutes" read as 60 minutes of wall clock
MIN_TEST_POS = MIN_TEST_NEG = MIN_POOL_POS = 30

LABELS = ["label:COMPUTER_WORK"]        # add more here; everything downstream loops over this


# --------------------------------------------------------------------------- files
def participant_files(data_dir=DATA_DIR):
    """Sorted list of participant files. Accepts both .csv and .csv.gz."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.features_labels.csv"))
                   + glob.glob(os.path.join(data_dir, "*.features_labels.csv.gz")))
    if not files:
        raise FileNotFoundError(
            f"no *.features_labels.csv[.gz] under {data_dir!r}; set ES_DATA_DIR")
    return files


def uuid_of(path):
    return os.path.basename(path).split(".")[0]


def sensor_columns(columns, setting, drop=()):
    """Feature column names for one setting, in file order.

    EF is the six single-sensor sets concatenated in the fixed SINGLE order, so the EF column
    block is reproducible and its slices line up with the single-sensor settings.

    `drop` removes any column starting with one of those prefixes. It is how the no-clock
    variant is built: `drop=PS_CONTEXT_PREFIXES` strips discrete:time_of_day from PS and from
    EF, leaving every other setting untouched (no other setting contains it).
    """
    if setting == EF:
        out = []
        for s in SINGLE:
            out.extend(sensor_columns(columns, s, drop))
        return out
    groups = set(SENSORS[setting])
    return [c for c in columns
            if ":" in c and c.split(":")[0] in groups and not c.startswith("label")
            and not any(c.startswith(d) for d in drop)]


# --------------------------------------------------------------------------- the split
def split_by_time(ts, pool_frac=POOL_FRAC, gap_seconds=GAP_SECONDS):
    """(pool, gap, test) boolean masks over time-sorted `ts`.

    The first `pool_frac` of the participant's label-carrying rows is the query pool; every row
    within `gap_seconds` after the last pool row is discarded; the rest is the test set. This is
    computed once per participant and reused unchanged for all seven sensor settings, so a row
    that is a test row for Acc is a test row for every setting.
    """
    n = len(ts)
    cut = int(np.floor(n * pool_frac))
    pool = np.zeros(n, bool)
    pool[:cut] = True
    if cut == 0 or cut >= n:
        return pool, np.zeros(n, bool), ~pool
    gap = (~pool) & (ts <= ts[cut - 1] + gap_seconds)
    return pool, gap, (~pool) & (~gap)


# --------------------------------------------------------------------------- per-participant
@dataclass
class Person:
    """One participant's label-carrying rows, in time order, for every sensor setting."""
    uuid: str
    label: str
    ts: np.ndarray                      # (n,) seconds, non-decreasing
    y: np.ndarray                       # (n,) int 0/1
    feats: dict = field(default_factory=dict)       # setting -> (n, d) float32, NaN preserved
    pool: np.ndarray = None
    gap: np.ndarray = None
    test: np.ndarray = None
    n_unlabeled: int = 0                # rows dropped because the label was NaN
    n_rows_file: int = 0
    regime: str = ""                    # arwise only: "burst" or "continuous" (see arwise.py)

    def valid(self, setting):
        """Rows usable for `setting`: no NaN in that sensor's features.

        Single-sensor settings drop incomplete rows and never impute (the protocol). EF keeps
        every row and leaves the NaNs for the training-mean fill inside the pipeline.
        """
        X = self.feats[setting]
        return np.ones(len(X), bool) if setting == EF else np.isfinite(X).all(axis=1)

    def idx(self, setting, part):
        """Row indices of `part` ("pool"/"test") that are usable for `setting`."""
        return np.flatnonzero(getattr(self, part) & self.valid(setting))

    def counts(self, setting, part):
        y = self.y[self.idx(setting, part)]
        return int((y == 1).sum()), int((y == 0).sum())


def load_person(path, label, columns=None, drop=()):
    """Read one file -> Person, or None if it does not carry `label` at all."""
    df = pd.read_csv(path)
    if label not in df.columns:
        return None
    n_file = len(df)
    df = df.sort_values("timestamp", kind="stable")
    s = df[label]
    keep = s.notna().to_numpy()                 # NaN label == unlabelled, never a negative
    n_unlab = int((~keep).sum())
    if keep.sum() == 0:
        return None
    cols = columns if columns is not None else df.columns
    p = Person(uuid=uuid_of(path), label=label,
               ts=df.loc[keep, "timestamp"].to_numpy(float),
               y=s.to_numpy()[keep].astype(int),
               n_unlabeled=n_unlab, n_rows_file=n_file)
    for setting in SETTINGS:
        p.feats[setting] = df.loc[keep, sensor_columns(cols, setting, drop)].to_numpy(np.float32)
    p.pool, p.gap, p.test = split_by_time(p.ts)
    return p


def load_cohort(label=LABELS[0], data_dir=DATA_DIR, limit=0, cache=True, verbose=True,
                drop=()):
    """{uuid: Person} for every participant carrying `label`, memoised to disk.

    Parsing 60 CSVs costs far more than the model fits do, so the parsed cohort is cached; the
    cache key includes the label and the directory but not `limit` (a limited load is always
    a prefix of the full one, so it is never written).
    """
    # the drop list is part of the cache key: a no-clock cohort has narrower matrices than a
    # full one, so reusing one for the other would silently change the feature count
    key = os.path.abspath(data_dir) + "|" + "|".join(sorted(drop))
    tag = f"{label.replace(':', '_')}__{zlib.crc32(key.encode()):08x}"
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
        p = load_person(f, label, cols, drop)
        if p is not None:
            people[p.uuid] = p
        if verbose:
            print(f"  [{i:2d}/{len(files)}] {uuid_of(f)[:8]} "
                  f"{'skipped (no label column)' if p is None else f'{len(p.y):6d} labelled rows'}")
    if not people:
        # never cache this: an empty cohort used to be written to disk and then reloaded on
        # every later run, so one bad ES_DATA_DIR poisoned the label until the file was found
        # and deleted by hand
        raise SystemExit(
            f"no participant carries {label!r} in {os.path.abspath(data_dir)} "
            f"({len(files)} files read)\ncheck the label spelling and that ES_DATA_DIR points "
            f"at the ExtraSensory CSVs, not a copy without the label columns")
    if cache and not limit:
        os.makedirs(CACHE_DIR, exist_ok=True)
        joblib.dump(people, cpath, compress=3)
        if verbose:
            print(f"cached -> {cpath}")
    return people


# --------------------------------------------------------------------------- eligibility
def eligibility(people, setting, thr=None):
    """One row per participant: label counts and whether they can be a target for `setting`.

    Target eligibility (fixed in advance): >= 30 positives and >= 30 negatives in the test set
    and >= 30 positives in the pool, all counted after the sensor's NaN rows are dropped.
    A participant with no usable rows at all for the sensor is unusable as a source too.

    `thr` overrides those three counts for a dataset at a different scale -- an ArWISE
    participant carries ~250 labelled BURSTS where an ExtraSensory one carries ~5,000 minutes,
    so 30 test positives would there demand a 40% positive rate. The numbers in force are
    written into every row of the returned table, so a results tree records its own rule.
    """
    tp, tn, pp = thr or (MIN_TEST_POS, MIN_TEST_NEG, MIN_POOL_POS)
    rows = []
    for u, p in people.items():
        ppos, pneg = p.counts(setting, "pool")
        tpos, tneg = p.counts(setting, "test")
        n_valid = int(p.valid(setting).sum())
        why = []
        if n_valid == 0:
            why.append("no rows with this sensor")
        else:
            if tpos < tp:
                why.append(f"test positives {tpos} < {tp}")
            if tneg < tn:
                why.append(f"test negatives {tneg} < {tn}")
            if ppos < pp:
                why.append(f"pool positives {ppos} < {pp}")
        rows.append(dict(
            uuid=u, setting=setting, n_rows_file=p.n_rows_file, n_labelled=len(p.y),
            n_unlabeled=p.n_unlabeled, n_pos=int((p.y == 1).sum()), n_neg=int((p.y == 0).sum()),
            n_sensor_valid=n_valid, n_pool=len(p.idx(setting, "pool")),
            n_test=len(p.idx(setting, "test")), n_gap=int(p.gap.sum()),
            pool_pos=ppos, pool_neg=pneg, test_pos=tpos, test_neg=tneg,
            usable_as_source=n_valid > 0 and ppos > 0,
            min_test_pos=tp, min_test_neg=tn, min_pool_pos=pp,
            eligible_target=not why, reason="; ".join(why) or "eligible"))
    if not rows:
        raise SystemExit(f"eligibility({setting!r}): the cohort is empty -- load_cohort returned "
                         f"no participants, so there is nothing to score")
    return pd.DataFrame(rows).sort_values("uuid").reset_index(drop=True)


def targets_and_sources(people, setting, thr=None):
    el = eligibility(people, setting, thr)
    return (list(el.loc[el.eligible_target, "uuid"]),
            list(el.loc[el.usable_as_source, "uuid"]), el)


def canonical_ids(uuids, prefix="P"):
    """{uuid: "P1", "P2", ...} in sorted-uuid order. -> dict

    Numbered from the WHOLE cohort, not from whichever setting or run is in hand: Loc keeps only
    5 eligible targets and Acc keeps 34, so numbering per figure would make "P3" a different
    person in different panels. Sorting the uuids makes it reproducible without a stored map.
    """
    return {u: f"{prefix}{i + 1}" for i, u in enumerate(sorted(set(uuids)))}


def derived_seed(*parts):
    """Deterministic seed from strings/ints. Python salts str hashing per process, so hash()
    here would make --resume stitch replicates from different distributions."""
    return zlib.crc32("|".join(str(x) for x in parts).encode()) & 0x7FFFFFFF


def query_log(out):
    """-> the per-purchase log of `out`, gzipped or not.

    merge() writes queries_long.csv.gz; runs from before that wrote queries_long.csv. Readers
    call this instead of hard-coding either, so an old results tree still opens.
    """
    gz = os.path.join(out, "queries_long.csv.gz")
    return gz if os.path.exists(gz) else os.path.join(out, "queries_long.csv")


# --------------------------------------------------------------------------- datasets
@dataclass
class Dataset:
    """What experiment.py needs to know to run on a corpus: how to read it, what the sensor
    settings are, which labels are plausible targets and how small a target may be.

    The AL loop, the acquisitions, the model and the ceilings are dataset-independent; only
    these five things differ. `ef` is "EF" for every dataset so model.py's EF branch -- scale
    on observed values, then zero-fill -- needs no dispatch.
    """
    name: str
    settings: tuple
    labels: tuple
    data_dir: str
    load: callable
    thresholds: tuple                   # (min_test_pos, min_test_neg, min_pool_pos)
    clock_prefixes: tuple               # what --no_clock strips
    list_ids: callable = None           # data_dir -> every participant id in the corpus


def dataset(name="extrasensory"):
    """-> the Dataset record for `name`. Imported lazily: arwise imports FROM this module."""
    name = name.lower()
    if name in ("extrasensory", "es"):
        return Dataset("extrasensory", SETTINGS, tuple(LABELS), DATA_DIR, load_cohort,
                       (MIN_TEST_POS, MIN_TEST_NEG, MIN_POOL_POS), PS_CONTEXT_PREFIXES,
                       lambda d=None: [uuid_of(f) for f in participant_files(d or DATA_DIR)])
    if name == "arwise":
        from . import arwise                                              # noqa: PLC0415
        return Dataset("arwise", arwise.SETTINGS, tuple(arwise.LABELS), arwise.DATA_DIR,
                       arwise.load_cohort,
                       (arwise.MIN_TEST_POS, arwise.MIN_TEST_NEG, arwise.MIN_POOL_POS),
                       arwise.CLOCK_PREFIXES,
                       lambda d=None: [arwise.pid_of(f)
                                       for f in arwise.participant_files(d or arwise.DATA_DIR)])
    raise SystemExit(f"unknown dataset {name!r} (extrasensory | arwise)")
