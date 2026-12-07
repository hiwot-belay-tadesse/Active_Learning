"""Label-free participant-to-participant distance, computed inside this subfolder.

Conditions C (similar-only) and D (random neighbours) need a way to rank donors. This builds it
from handcrafted features alone -- **no label column is read anywhere in this file**, and only
each participant's POOL rows are used, so the distance cannot smuggle in anything from a test
window.

The pool mask comes straight from `data.Person`, so the 70 %/gap/test boundary here is the same
object the AL experiment splits on. That is stricter than deriving a separate 70 % cut: the two
cannot drift apart.

Recipe, fixed in advance:
  groups     motion (raw_acc + proc_gyro + watch_acceleration), audio (audio_naive),
             location (location + location_quick_features)
  rows       pool rows with no NaN in that group; a participant needs >= MIN_MINUTES to count
  scaling    z-scored globally across all participants (device offsets left in: removing them
             makes participants nearly indistinguishable, which is not a useful ranking)
  reduction  PCA on the pooled data, 90 % variance, capped at 50 components
  balance    equal sample size per participant, stratified by hour of day, 5 random seeds
  distance   MMD^2 with an RBF kernel, bandwidth from the median heuristic on pooled data
  combine    min-max scale each group's matrix, then average over the groups BOTH participants
             have -- so a pair is never compared on a group only one of them carries
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .data import (DATA_DIR, EF, LABELS, SENSORS, SETTINGS, load_cohort, participant_files,
                   sensor_columns)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "similarity")

SEED, N_SEEDS = 0, 5
MIN_MINUTES = 500
MAX_N = 1200                     # minutes kept per participant per group, per seed
PCA_VAR, PCA_CAP = 0.90, 50

GROUPS = {"motion": ("raw_acc", "proc_gyro", "watch_acceleration"),
          "audio": ("audio_naive",),
          "location": ("location", "location_quick_features")}


def group_columns(columns, groups=None):
    """{group: [column names]} -- feature columns only, never a label column."""
    out = {}
    for g, prefixes in (groups or GROUPS).items():
        cols = [c for c in columns
                if ":" in c and c.split(":")[0] in set(prefixes) and not c.startswith("label")]
        out[g] = cols
    return out


def setting_groups(setting):
    """The similarity feature groups to use when the AL model will train on `setting`.

    Two modes exist because they answer different questions:

    "shared"      the three coarse groups (motion / audio / location), averaged into one matrix
                  used for all seven settings. Donor choice is then a property of the person, so
                  a difference between the Acc and Gyro results is attributable to the sensor
                  alone -- the donors did not change underneath it.
    "per_setting" similarity measured in the same feature space the classifier trains on. C then
                  genuinely means "nearest in the space this model uses", at the cost of C's
                  donor list co-varying with the setting, which confounds "which sensor" with
                  "which donors" when settings are compared with each other.

    Neither is a fix for the other; they are measurements of different things, so both are kept.
    """
    if setting == EF:
        return {s: SENSORS[s] for s in SENSORS}
    return {setting: SENSORS[setting]}


def assert_label_free(cols):
    bad = [c for c in cols if c.startswith("label")]
    assert not bad, f"label columns reached the similarity features: {bad}"


def pool_block(p, cols_idx, feats):
    """-> (X, hours) for one participant: pool rows with no NaN in this group.

    `feats` is the participant's EF matrix and `cols_idx` indexes the group's columns inside it,
    so every group is a slice of one array rather than a separate read.
    """
    X = feats[:, cols_idx]
    ok = p.pool & np.isfinite(X).all(axis=1)
    hrs = pd.to_datetime(p.ts[ok], unit="s").hour.to_numpy()
    return X[ok].astype(np.float64), hrs


def standardise(blocks):
    """Global z-score: one mean/sd over all participants' rows pooled together."""
    allX = np.vstack([b[0] for b in blocks.values()])
    mu, sd = allX.mean(0), allX.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return {u: ((X - mu) / sd, h) for u, (X, h) in blocks.items()}


def reduce_pca(blocks, seed=SEED):
    allX = np.vstack([b[0] for b in blocks.values()])
    k = min(PCA_CAP, allX.shape[1])
    pca = PCA(n_components=k, random_state=seed).fit(allX)
    keep = max(1, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), PCA_VAR) + 1))
    keep = min(keep, k)
    return {u: (pca.transform(X)[:, :keep], h) for u, (X, h) in blocks.items()}, keep


def subsample(X, hours, n, rng):
    """n rows, stratified by hour of day, so a participant is not represented by one evening."""
    n = min(n, len(X))
    idx = []
    buckets = [np.flatnonzero(hours == h) for h in range(24)]
    buckets = [b for b in buckets if len(b)]
    per = max(1, n // max(len(buckets), 1))
    for b in buckets:
        idx.extend(rng.choice(b, size=min(per, len(b)), replace=False))
    idx = np.asarray(idx, int)
    if len(idx) > n:
        idx = rng.choice(idx, size=n, replace=False)
    elif len(idx) < n:                               # top up from whatever is left
        rest = np.setdiff1d(np.arange(len(X)), idx)
        if len(rest):
            idx = np.concatenate([idx, rng.choice(rest, size=min(n - len(idx), len(rest)),
                                                  replace=False)])
    return X[idx]


def median_bandwidth(X, rng, cap=2000):
    """RBF bandwidth from the median pairwise distance of a pooled subsample."""
    if len(X) > cap:
        X = X[rng.choice(len(X), size=cap, replace=False)]
    d = np.sqrt(np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0))
    m = np.median(d[np.triu_indices(len(X), 1)])
    return float(m) if m > 1e-12 else 1.0


def _k(A, B, gamma):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))


def mmd2(A, B, gamma):
    """Unbiased MMD^2. Can be slightly negative when the two samples are indistinguishable;
    that is a property of the unbiased estimator, not an error, and the raw signed value is
    what gets written to disk."""
    n, m = len(A), len(B)
    if n < 2 or m < 2:
        return np.nan
    kaa = _k(A, A, gamma)
    kbb = _k(B, B, gamma)
    kab = _k(A, B, gamma)
    return float((kaa.sum() - np.trace(kaa)) / (n * (n - 1))
                 + (kbb.sum() - np.trace(kbb)) / (m * (m - 1))
                 - 2.0 * kab.mean())


def group_matrix(blocks, users, seeds, max_n, verbose=True):
    """-> (mean MMD^2 matrix, sd across seeds) for one feature group."""
    acc = []
    for s in seeds:
        rng = np.random.default_rng(s)
        S = {u: subsample(blocks[u][0], blocks[u][1], max_n, rng) for u in users}
        gamma = 1.0 / (2.0 * median_bandwidth(np.vstack(list(S.values())), rng) ** 2)
        M = np.full((len(users), len(users)), np.nan)
        for i in range(len(users)):
            M[i, i] = 0.0
            for j in range(i + 1, len(users)):
                M[i, j] = M[j, i] = mmd2(S[users[i]], S[users[j]], gamma)
        acc.append(M)
        if verbose:
            print(f"      seed {s}: gamma {gamma:.4g}")
    A = np.stack(acc)
    return np.nanmean(A, 0), np.nanstd(A, 0)


def combine(mats, users):
    """Min-max scale each group, then average over the groups both participants have.

    Scaling first is what makes the average meaningful: motion MMD and audio MMD live on
    different numeric ranges, and an unscaled mean would simply report whichever is larger.
    """
    scaled, counts = [], []
    for M in mats.values():
        off = ~np.eye(len(users), dtype=bool)
        v = M[off & np.isfinite(M)]
        if not len(v):
            continue
        lo, hi = float(np.min(v)), float(np.max(v))
        scaled.append((M - lo) / (hi - lo) if hi > lo else np.zeros_like(M))
        counts.append(np.isfinite(M).astype(float))
    if not scaled:
        raise RuntimeError("no group produced a usable matrix")
    S = np.stack(scaled)
    n = np.stack(counts).sum(0)
    out = np.where(n > 0, np.nansum(np.nan_to_num(S), axis=0) / np.maximum(n, 1), np.nan)
    np.fill_diagonal(out, 0.0)
    return out, n


def run(label=LABELS[0], data_dir=DATA_DIR, out=DEFAULT_OUT, seeds=N_SEEDS, max_n=MAX_N,
        groups=None, name="mmd_global", verbose=True, people=None, cols=None):
    os.makedirs(out, exist_ok=True)
    people = load_cohort(label, data_dir, verbose=False) if people is None else people
    cols = list(pd.read_csv(participant_files(data_dir)[0], nrows=0).columns) if cols is None \
        else cols
    ef = sensor_columns(cols, EF)
    gcols = group_columns(cols, groups)
    for g, cs in gcols.items():
        assert_label_free(cs)
    seeds = list(range(SEED, SEED + seeds))

    mats, sds, avail = {}, {}, {}
    for g, cs in gcols.items():
        idx = [ef.index(c) for c in cs if c in ef]
        blocks = {}
        for u, p in people.items():
            X, h = pool_block(p, idx, p.feats[EF])
            if len(X) >= MIN_MINUTES:
                blocks[u] = (X, h)
        avail[g] = sorted(blocks)
        if verbose:
            print(f"  [{g}] {len(cs)} cols | {len(blocks)}/{len(people)} participants with "
                  f">= {MIN_MINUTES} pool minutes")
        if len(blocks) < 2:
            continue
        blocks = standardise(blocks)
        blocks, keep = reduce_pca(blocks)
        if verbose:
            print(f"      PCA -> {keep} components")
        users = sorted(blocks)
        M, S = group_matrix(blocks, users, seeds, max_n, verbose)
        mats[g] = pd.DataFrame(M, index=users, columns=users)
        sds[g] = pd.DataFrame(S, index=users, columns=users)

    users = sorted(people)
    full = {g: m.reindex(index=users, columns=users) .to_numpy() for g, m in mats.items()}
    C, n = combine(full, users)
    comb = pd.DataFrame(C, index=users, columns=users)
    cpath = os.path.join(out, f"{name}_combined.csv")
    comb.to_csv(cpath)
    pd.DataFrame(n, index=users, columns=users).to_csv(os.path.join(out, f"{name}_n_groups.csv"))
    for g in mats:
        mats[g].to_csv(os.path.join(out, f"{name}_{g}.csv"))
        sds[g].to_csv(os.path.join(out, f"{name}_{g}_sd.csv"))
    pd.DataFrame([dict(group=g, n_participants=len(v), participants=";".join(v))
                  for g, v in avail.items()]).to_csv(
        os.path.join(out, f"{name}_availability.csv"), index=False)
    if verbose:
        off = ~np.eye(len(users), dtype=bool)
        print(f"\ncombined matrix {comb.shape} -> {cpath}")
        print(f"  finite off-diagonal pairs: {int(np.isfinite(C[off]).sum())} of {off.sum()}")
    return comb


def run_per_setting(label=LABELS[0], data_dir=DATA_DIR, out=DEFAULT_OUT, seeds=N_SEEDS,
                    max_n=MAX_N, settings=SETTINGS, verbose=True):
    """One distance matrix per AL sensor setting, each measured in that setting's own features.

    Written to <out>/per_setting/mmd_<Setting>_combined.csv. The cohort is loaded once and the
    column list read once; only the feature grouping changes between settings.
    """
    sub = os.path.join(out, "per_setting")
    os.makedirs(sub, exist_ok=True)
    people = load_cohort(label, data_dir, verbose=False)
    cols = list(pd.read_csv(participant_files(data_dir)[0], nrows=0).columns)
    made = {}
    for setting in settings:
        if verbose:
            print(f"\n=== {setting} ===")
        made[setting] = run(label, data_dir, sub, seeds, max_n,
                            groups=setting_groups(setting), name=f"mmd_{setting}",
                            verbose=verbose, people=people, cols=cols)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default=LABELS[0],
                    help="only selects which participants are loaded; no label value is read")
    ap.add_argument("--data_dir", default=DATA_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--max_n", type=int, default=MAX_N)
    ap.add_argument("--per_setting", action="store_true",
                    help="also build one matrix per AL sensor setting, in that sensor's own "
                         "feature space (written to <out>/per_setting/)")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    a = ap.parse_args(argv)
    if a.per_setting:
        run_per_setting(a.label, a.data_dir, a.out, a.seeds, a.max_n, a.settings)
    else:
        run(a.label, a.data_dir, a.out, a.seeds, a.max_n)


if __name__ == "__main__":
    main()
