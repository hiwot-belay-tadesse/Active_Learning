"""Pool-based active learning on ExtraSensory: does pooling other participants' labels help
or hurt each target participant, compared with using only the target's own labels?

Leave-one-participant-out. Every participant is the target once; the others are sources. The
answer is kept per target, never only averaged, because the averaged answer is exactly the one
that hides a participant whom sharing makes worse.

What is fixed in advance and never changed on the basis of a result: the 70/gap/test split, the
30-positive eligibility floors, the budgets, the batch size, the neighbour counts (3, 5, 10, all
reported side by side), the model, and the metric.
"""
import argparse
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .acquisition import ACQ, ACQUISITIONS, MODEL_FREE, standardise_pool
from .conditions import configs, donors, load_distance
from .data import (EF, LABELS, SETTINGS, derived_seed, load_cohort, targets_and_sources)
from .model import CHANCE, fit_model, fit_score

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("PP_RESULTS_DIR") or os.path.join(HERE, "results")
# Built by this subfolder's own similarity.py, from pool rows only and without reading a single
# label. Self-contained on purpose: an earlier version pointed at a sibling experiment's output,
# which made this run depend on a folder that could be deleted out from under it.
DEFAULT_DISTANCE = os.path.join(HERE, "similarity", "mmd_global_combined.csv")

BUDGETS = (0, 10, 20, 40, 80, 160)
N_INIT = 10                     # randomly chosen target labels to start, counted in the budget
BATCH = 10
MAX_BUDGET = max(BUDGETS)


# --------------------------------------------------------------------------- query sequences
def query_sequence(p, setting, acq, seed, max_k=MAX_BUDGET):
    """The pool row indices a participant's *own* AL run would label, in order.

    Two jobs in one function, deliberately: it is condition A's query order for a target, and it
    is what each source contributes under the "budget-matched" variant (that source's first k
    labels, chosen by the same acquisition function from its own pool). Both are the same object,
    so they cannot drift apart.
    """
    pool = p.idx(setting, "pool")
    if len(pool) == 0:
        return np.empty(0, int)
    X = p.feats[setting]
    rng = np.random.default_rng(derived_seed("init", setting, p.uuid, seed))
    lab = list(rng.choice(pool, size=min(N_INIT, len(pool)), replace=False))
    qrng = np.random.default_rng(derived_seed("query", setting, p.uuid, acq, seed))
    Zs = standardise_pool(X, pool) if acq == "coreset" else None
    while len(lab) < min(max_k, len(pool)):
        cand = np.setdiff1d(pool, np.asarray(lab, int), assume_unique=False)
        if len(cand) == 0:
            break
        model = None
        if acq == "margin":
            model, _ = fit_model(setting, X[lab], p.y[lab], seed)
        take = min(BATCH, min(max_k, len(pool)) - len(lab))
        sel = ACQ[acq](take, cand, qrng, model=model, Z=X, labeled=lab, Zs=Zs)
        lab.extend(cand[np.asarray(sel, int)])
    return np.asarray(lab, int)


def all_query_sequences(people, setting, sources, seeds, acqs, n_jobs=1, verbose=False):
    """{(uuid, acq, seed): ordered pool indices} for every usable source.

    Computed once per sensor setting and reused for every target, since a source's own AL order
    does not depend on who the target is.
    """
    jobs = [(u, a, s) for u in sources for a in acqs for s in seeds]
    if verbose:
        print(f"  [{setting}] query sequences for {len(sources)} sources "
              f"x {len(acqs)} acq x {len(seeds)} seeds = {len(jobs)}")
    out = Parallel(n_jobs=n_jobs, prefer="processes" if n_jobs != 1 else "threads")(
        delayed(query_sequence)(people[u], setting, a, s) for u, a, s in jobs)
    return {j: o for j, o in zip(jobs, out)}


# --------------------------------------------------------------------------- source blocks
def source_block(people, donor_ids, setting, orders, k, variant, acq, seed):
    """-> (X, y) the source half of the training set.

    "matched": each source contributes its own first k labels, chosen by the same acquisition
               function from its own pool -- so the pooled model sees k target labels and k
               labels from each donor.
    "full":    each source contributes its entire pool portion. Upper bound on sharing.
    Only pool rows are ever taken, so no source's test portion can reach training.
    """
    Xs, ys = [], []
    for u in donor_ids:
        p = people[u]
        if variant == "full":
            idx = p.idx(setting, "pool")
        else:
            seq = orders[(u, acq, seed)]
            idx = seq[:k]
        if len(idx) == 0:
            continue
        Xs.append(p.feats[setting][idx])
        ys.append(p.y[idx])
    if not Xs:
        return np.empty((0, 0), np.float32), np.empty(0, int)
    return np.vstack(Xs), np.concatenate(ys)


# --------------------------------------------------------------------------- the AL loop
def run_al(people, target, setting, acq, seed, condition, n, variant, donor_ids, orders,
           budgets=BUDGETS):
    """One active-learning run: one target, one condition, one acquisition function, one seed.

    Returns one record per scored budget. The initial 10 target labels depend only on
    (setting, target, seed), so every condition starts from the same seed set and the per-target
    gain B-A is a paired difference rather than a comparison of two different starting points.
    """
    p = people[target]
    X, y = p.feats[setting], p.y
    pool = p.idx(setting, "pool")
    test = p.idx(setting, "test")
    Xte, yte = X[test], y[test]
    n_cap = min(MAX_BUDGET, len(pool))

    # the target's own query order under this condition
    if condition == "A_individual" or acq in MODEL_FREE:
        # model-free acquisitions (and A, whose model is the personal one) have a query order
        # that does not depend on the source labels, so it is the cached personal sequence
        seq = orders.get((target, acq, seed))
        if seq is None:
            seq = query_sequence(p, setting, acq, seed)
    else:
        seq = None                               # margin under pooling: derived inside the loop

    base = dict(setting=setting, target=target, condition=condition, n_neighbors=n,
                source_variant=variant, acquisition=acq, budget=None, seed=seed,
                n_donors=len(donor_ids), n_pool=len(pool), n_test=len(test),
                n_test_pos=int((yte == 1).sum()), n_test_neg=int((yte == 0).sum()))
    rows = []

    # ---- k = 0: no target labels at all
    if 0 in budgets:
        Xs, ys = ((np.empty((0, X.shape[1]), np.float32), np.empty(0, int))
                  if condition == "A_individual" or variant == "matched"
                  else source_block(people, donor_ids, setting, orders, 0, variant, acq, seed))
        acc, _, one = fit_score(setting, Xs, ys, Xte, yte, seed)
        rows.append({**base, "budget": 0, "bal_acc": acc, "n_target_labels": 0,
                     "n_source_rows": len(ys), "n_train": len(ys), "one_class": one,
                     "truncated": False})

    rng = np.random.default_rng(derived_seed("init", setting, target, seed))
    lab = list(rng.choice(pool, size=min(N_INIT, len(pool)), replace=False))
    qrng = np.random.default_rng(derived_seed("query", setting, target, acq, seed,
                                              condition, n, variant))
    Zs = standardise_pool(X, pool) if acq == "coreset" else None

    while True:
        k = len(lab)
        Xs, ys = source_block(people, donor_ids, setting, orders, k, variant, acq, seed)
        if len(ys):
            Xtr = np.vstack([Xs, X[lab]])
            ytr = np.concatenate([ys, y[lab]])
        else:
            Xtr, ytr = X[lab], y[lab]
        need_model = (k in budgets) or (acq == "margin" and k < n_cap)
        acc, model, one = (fit_score(setting, Xtr, ytr, Xte, yte, seed)
                           if need_model else (np.nan, None, False))
        if k in budgets:
            rows.append({**base, "budget": k, "bal_acc": acc, "n_target_labels": k,
                         "n_source_rows": len(ys), "n_train": len(ytr), "one_class": one,
                         "truncated": k > len(pool)})
        if k >= n_cap:
            break
        cand = np.setdiff1d(pool, np.asarray(lab, int))
        if len(cand) == 0:
            break
        take = min(BATCH, n_cap - k)
        if seq is not None:
            lab = list(seq[:k + take])
        else:
            sel = ACQ[acq](take, cand, qrng, model=model, Z=X, labeled=lab, Zs=Zs)
            lab.extend(cand[np.asarray(sel, int)])

    # budgets beyond the pool size: record the best the pool can do, flagged as truncated
    done = {r["budget"] for r in rows}
    for b in budgets:
        if b in done:
            continue
        rows.append({**base, "budget": b, "bal_acc": rows[-1]["bal_acc"],
                     "n_target_labels": len(lab), "n_source_rows": rows[-1]["n_source_rows"],
                     "n_train": rows[-1]["n_train"], "one_class": rows[-1]["one_class"],
                     "truncated": True})
    return rows


# --------------------------------------------------------------------------- per-target driver
def run_target(people, target, setting, sources, D, seeds, acqs, orders, budgets=BUDGETS):
    """Every (condition, n, variant, acquisition, seed) for one target participant."""
    out = []
    for condition, n, variant in configs():
        for seed in seeds:
            rng = np.random.default_rng(derived_seed("donors", setting, target, condition, n,
                                                     seed))
            ids = donors(condition, target, sources, D, n or 1, rng)
            for acq in acqs:
                out.extend(run_al(people, target, setting, acq, seed, condition, n, variant,
                                  ids, orders, budgets))
    return out


def run_setting(people, setting, D, seeds, acqs, max_targets=0, n_jobs=1, budgets=BUDGETS,
                verbose=True):
    """-> (long dataframe, eligibility table) for one sensor setting."""
    targets, sources, el = targets_and_sources(people, setting)
    if max_targets:
        targets = targets[:max_targets]
    if verbose:
        print(f"[{setting}] {len(targets)} eligible targets, {len(sources)} usable sources")
    if not targets:
        return pd.DataFrame(), el
    orders = all_query_sequences(people, setting, sources, seeds, acqs, n_jobs, verbose)
    t0 = time.time()
    chunks = Parallel(n_jobs=n_jobs, prefer="processes" if n_jobs != 1 else "threads")(
        delayed(run_target)(people, t, setting, sources, D, seeds, acqs, orders, budgets)
        for t in targets)
    rows = [r for c in chunks for r in c]
    if verbose:
        print(f"[{setting}] {len(rows)} rows in {time.time() - t0:.1f}s")
    return pd.DataFrame(rows), el


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default=LABELS[0], help="target label column")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--acq", nargs="+", default=list(ACQUISITIONS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first_seed", type=int, default=0)
    ap.add_argument("--max_targets", type=int, default=0, help="0 = every eligible target")
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    ap.add_argument("--distance", default=DEFAULT_DISTANCE,
                    help="one CSV used for every sensor setting (the protocol's choice), OR a "
                         "directory of per-setting matrices named mmd_<Setting>_combined.csv")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--limit_people", type=int, default=0, help="load only the first N files")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="skip a sensor setting whose shard is already on disk")
    ap.add_argument("--merge_only", action="store_true",
                    help="concatenate the shards into scores_long.csv and stop")
    ap.add_argument("--smoke", action="store_true",
                    help="Acc only, 5 targets, 1 seed -- the protocol's pre-flight check")
    a = ap.parse_args(argv)

    if a.smoke:
        a.settings, a.seeds, a.max_targets = ["Acc"], 1, 5
        a.out = a.out or os.path.join(RESULTS, "smoke")

    from .data import DATA_DIR
    out = a.out or os.path.join(RESULTS, a.label.split(":")[-1].lower())
    shards = os.path.join(out, "shards")
    os.makedirs(shards, exist_ok=True)

    if a.merge_only:
        return merge(out)

    per_setting = os.path.isdir(a.distance)
    if not os.path.exists(a.distance):
        raise SystemExit(
            f"no distance matrix at {a.distance}\n"
            f"conditions C and D rank donors with it; build it first (about 3 minutes):\n"
            f"    python -m pooled_personalization.similarity")
    people = load_cohort(a.label, a.data_dir or DATA_DIR, limit=a.limit_people, verbose=True)
    D = None if per_setting else load_distance(a.distance)
    if per_setting:
        print(f"per-setting distance matrices from {a.distance}")
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))

    print(f"\ncohort {len(people)} participants | label {a.label} | seeds {seeds} "
          f"| acq {a.acq}\nsettings {a.settings} | budgets {a.budgets} | out {out}\n")

    # One shard per sensor setting. Each setting is an independent experiment, so a SLURM array
    # can own one apiece without two tasks ever writing the same file, and --resume is just
    # "is the shard already there". The merge is a separate, cheap step.
    for setting in a.settings:
        spath = os.path.join(shards, f"scores_{setting}.csv")
        if a.resume and os.path.exists(spath):
            print(f"[{setting}] shard exists, skipping ({spath})")
            continue
        Ds = load_distance(os.path.join(a.distance, f"mmd_{setting}_combined.csv")) \
            if per_setting else D
        df, el = run_setting(people, setting, Ds, seeds, a.acq, a.max_targets, a.jobs, a.budgets)
        if not len(df):
            print(f"[{setting}] no eligible targets, nothing written")
            continue
        df["label"] = a.label
        tmp = spath + ".tmp"                     # atomic: a killed job never leaves half a shard
        df.to_csv(tmp, index=False)
        os.replace(tmp, spath)
        el.to_csv(os.path.join(shards, f"participants_{setting}.csv"), index=False)
        pd.Series(dict(label=a.label, setting=setting, acq=",".join(a.acq),
                       seeds=",".join(map(str, seeds)), budgets=",".join(map(str, a.budgets)),
                       n_init=N_INIT, batch=BATCH, max_targets=a.max_targets,
                       distance=os.path.abspath(a.distance),
                       data_dir=os.path.abspath(a.data_dir or DATA_DIR),
                       n_people=len(people), rows=len(df))).to_csv(
            os.path.join(shards, f"config_{setting}.csv"), header=False)
        print(f"[{setting}] wrote {len(df)} rows -> {spath}")
    return merge(out)


def merge(out):
    """Concatenate the per-setting shards into scores_long.csv / participants.csv.

    Safe to run while settings are still missing: it merges whatever is on disk and says which
    of the seven are absent, so a partially finished array can still be inspected.
    """
    import glob
    shards = os.path.join(out, "shards")
    sfiles = sorted(glob.glob(os.path.join(shards, "scores_*.csv")))
    pfiles = sorted(glob.glob(os.path.join(shards, "participants_*.csv")))
    if not sfiles:
        print(f"no shards under {shards}")
        return None, None
    long = pd.concat([pd.read_csv(f) for f in sfiles], ignore_index=True)
    el = pd.concat([pd.read_csv(f) for f in pfiles], ignore_index=True)
    long.to_csv(os.path.join(out, "scores_long.csv"), index=False)
    el.to_csv(os.path.join(out, "participants.csv"), index=False)
    have = set(long.setting.unique())
    missing = [s for s in SETTINGS if s not in have]
    print(f"merged {len(sfiles)} shards -> {len(long)} rows in "
          f"{os.path.join(out, 'scores_long.csv')}")
    print(f"settings present: {sorted(have, key=SETTINGS.index)}"
          + (f" | MISSING: {missing}" if missing else " | all seven"))
    return long, el


if __name__ == "__main__":
    main()
