"""Balanced accuracy for runs that finished before the metric existed -- no acquisition rerun.

    python bal_acc_backfill.py --run results/computer_work/global/computer_work_w15_random_r10x3_s5
    python bal_acc_backfill.py --run results/computer_work/global_lr/<a selfseed-<arm> run>
    python bal_acc_backfill.py --run <folder> --stride 10        # a 101-round run, every 10th
    python bal_acc_backfill.py --run <folder> --merge            # fold the column into per_round

Three estimators, picked from the run's own config.json: main.py's mixed effects, and the plain
LogisticRegression of pooled_lr_al.py (cohort pool) and personal_al.py (the target's own pool).
Each branch calls that script's own fit function rather than a copy of it. cohort_al.py and
frozen_mixed_al.py runs are refused -- those write their references inline, and frozen_mixed_al.py
is cheap enough to rerun.

The metric cannot be recovered from a finished run's NUMBERS: ``per_round_split<k>.csv`` keeps
AUROC, AUPRC and the test-set sizes, and balanced accuracy at the 0.5 threshold is not a function
of those -- it needs the predictions, which were never written out. AUROC pins the ranking and
says nothing about where the decision boundary fell.

What CAN be recovered is the run itself. ``queries_split<k>.csv`` records every bought row by
index, round and method, and the seed set is a deterministic draw from
``default_rng([seed, split, target, 11])`` (:func:`main.initial_labels`), so the labelled set at
every round is reconstructible exactly. This script rebuilds it and refits the model -- it reruns
the FITS, not the acquisition, which is the expensive half for the laplace and eer arms and is
skipped entirely here.

The gate on every row is that the replayed AUROC matches the stored one. A mismatch means the
labelled set came out different -- a changed preprocessing path, a different `n_slopes`, the
wrong config -- and the bal_acc beside it would be a number from some other run. `--tol` sets how
close is close enough; anything over it is counted, printed, and left in the output with
`d_auroc` so it can be found. In practice the fits reproduce bit-exactly.

NOTHING is written inside the run folder. A finished run is a record of what was run, and a
metric invented afterwards is not part of that record -- so the output goes to a parallel tree
that mirrors the run's path under ``results/``, one file per split so parallel jobs never race
(the per_person_grid.py convention):

    results/bal_acc_backfill/<target>/<scope>/<run>/bal_acc_split<k>.csv
        split, target, method, round, bal_acc, auroc_stored, auroc_replay, d_auroc,
        n_test, n_pos_test, n_labeled

The root follows ``AL_RESULTS_DIR`` when that is set, so a cluster job whose results live on
scratch writes the backfill beside them. ``--out_dir`` puts it somewhere else, and ``--in_run``
opts into the repo's usual
``<run>/analysis/`` location for someone who wants it there. Neither default touches a single
byte of an existing run: no per-round CSV, no config.json, no results/index.csv entry -- the
backfill tree holds no config.json, so ``paths.py --reindex`` walks past it.

`--merge` then adds a `bal_acc` column to the per-round frame, joining on
(split, target, method, round), so every existing plot script can read it as a metric. By
default it writes the merged copy into the backfill tree and leaves the run untouched;
``--inplace`` rewrites the run's own per-round CSVs, which is the one operation here that
modifies an old run and so has to be asked for by name. Either way it keeps every original
column and refuses to run if any split failed its gate.
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd

from load_data import get_target, load
from main import initial_labels
from paths import RESULTS_ROOT, analysis_path
from preprocess_data import canonical_ids, prepare_one
from utility import (MixedEffectsClassifier, attach_person, balanced_accuracy, scores,
                     select_slopes)


# Under the results root, not a literal "results": AL_RESULTS_DIR moves that tree onto scratch
# on the cluster, and the backfill has to follow the runs it mirrors rather than being written
# next to whatever directory the job happened to start in.
BACKFILL_ROOT = os.path.join(RESULTS_ROOT, "bal_acc_backfill")


def dest_dir(run, a, create=True):
    """Where this run's backfill files live. Mirrors the run's path, OUTSIDE the run folder."""
    if getattr(a, "in_run", False):
        return os.path.join(run, "analysis")
    if getattr(a, "out_dir", None):
        d = a.out_dir
    else:
        full = os.path.abspath(os.path.normpath(run))
        # the run's own path under the results root keeps two runs of one basename apart
        root = os.path.abspath(RESULTS_ROOT)
        rel = (os.path.relpath(full, root) if full.startswith(root + os.sep)
               else os.path.basename(full))
        d = os.path.join(BACKFILL_ROOT, rel)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def out_path(run, split_id, a, create=True):
    """-> the bal_acc file for one split."""
    if getattr(a, "in_run", False) and create:
        return analysis_path(run, f"bal_acc_split{split_id}.csv")
    return os.path.join(dest_dir(run, a, create), f"bal_acc_split{split_id}.csv")


# Which estimators this script can rebuild. main.py writes no `model` key at all, so None is
# its signature; the two LR scripts name themselves. Anything else -- cohort_al.py's single
# cohort model, frozen_mixed_al.py's frozen population -- is refused rather than approximated.
SUPPORTED = {None: "mixed_effects", "mixed_effects": "mixed_effects",
             "sklearn_logistic": "sklearn_logistic"}


def run_config(run):
    """-> (the run's config as a Namespace, which estimator it used)."""
    with open(os.path.join(run, "config.json")) as fh:
        cfg = json.load(fh)
    kind = SUPPORTED.get(cfg.get("model"))
    if kind is None:
        raise SystemExit(f"{run}: model={cfg.get('model')!r} is not one this script can refit. "
                         f"It knows main.py's mixed effects and the sklearn LR of "
                         f"pooled_lr_al.py and personal_al.py; replaying anything else here "
                         f"would score the wrong model")
    a = argparse.Namespace(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    # personal_al.py and pooled_lr_al.py seed from the target's own rows by the same recipe
    # main.initial_labels calls "self", but need not have written the key
    a.seed_source = getattr(a, "seed_source", None) or "self"
    return a, kind


def splits_on_disk(run):
    """-> the split ids that have BOTH a per-round and a queries CSV."""
    def ids(kind):
        return {int(re.search(r"split(\d+)\.csv$", f).group(1))
                for f in glob.glob(os.path.join(run, f"{kind}_split*.csv"))}
    return sorted(ids("per_round") & ids("queries"))


def decider(kind, sp, cols, a):
    """-> f(y_al, labelled, Zte, Xte) -> decision values, for whichever estimator ran.

    Each branch calls the ORIGINAL script's own fit, not a local copy of it, so the replay
    cannot drift from the run it is reproducing -- and the AUROC gate would catch it if it did.
    """
    if kind == "mixed_effects":
        slope_idx = select_slopes(sp.Z, sp.y, sp.pid, a.n_slopes, cols, verbose=False)
        Xclf = attach_person(sp.Z, sp.owner, sp.users)

        def mixed(y_al, labelled, Zte, Xte):
            clf = MixedEffectsClassifier(persons=sp.users, slope_idx=slope_idx, fe_p=a.fe_p,
                                         vcp_p=a.vcp_p, classes=[0.0, 1.0],
                                         missing_label=np.nan)
            clf.fit(Xclf, y_al)
            return clf.decision_function(Xte)
        return mixed
    if getattr(a, "pool", "cohort") == "target_only":
        from personal_al import fit_lr                                   # noqa: PLC0415

        def personal(y_al, labelled, Zte, Xte):
            dec, _failed = fit_lr(sp.Z[labelled], sp.y[labelled], a)
            return dec(Zte)
        return personal
    from pooled_lr_al import decide, fit_lr                              # noqa: PLC0415

    def pooled(y_al, labelled, Zte, Xte):
        clf, _failed = fit_lr(sp.Z[labelled], sp.y[labelled], a)
        return decide(clf, Zte)
    return pooled


def replay_split(run, split_id, a, kind, data, cols, ids, stride=1, tol=1e-9, verbose=True):
    """Rebuild one split's labelled sets and score them. -> (frame, n_gate_failures)."""
    sp, ids, (tr_day, _) = prepare_one(data, cols, seed=split_id, W=a.block, ids=ids)
    decision = decider(kind, sp, cols, a)
    R = pd.read_csv(os.path.join(run, f"per_round_split{split_id}.csv"))
    Q = pd.read_csv(os.path.join(run, f"queries_split{split_id}.csv"))
    by_pid = {sp.ids[u]: u for u in sp.users}
    # Round 0 is always kept: it is the seed-only model every arm shares, and a curve with no
    # start is not readable. --stride thins what comes after.
    rounds = sorted(R["round"].unique())
    keep = [r for r in rounds if r == 0 or r % stride == 0 or r == rounds[-1]]

    out, bad, t0 = [], 0, time.time()
    pids = list(dict.fromkeys(R.target))
    for n, pid in enumerate(pids, 1):
        uuid = by_pid.get(pid)
        if uuid is None:                     # a target in the CSV that this split does not hold
            continue
        own = sp.rows_of(uuid)
        rng = np.random.default_rng([a.seed, split_id, int(pid[1:]), 11])
        seed_rows, _flagged = initial_labels(sp, uuid, own, tr_day, rng, a)
        Zte, yte = sp.test_of(uuid)
        Xte = attach_person(Zte, [uuid] * len(yte), sp.users)
        n_test, n_pos = int(len(yte)), int(np.sum(yte == 1))
        for method in dict.fromkeys(R.method):
            q = Q[(Q.target == pid) & (Q.method == method)]
            stored = R[(R.target == pid) & (R.method == method)].set_index("round")
            # Both shapes of the same state: the mixed model takes the NaN-padded vector over
            # the whole pool, the LR scripts take the row list they appended to. The list is
            # built in the queries CSV's own order, which is the order they appended in.
            y_al = np.full(len(sp.y), np.nan)
            y_al[seed_rows] = sp.y[seed_rows]
            labelled = list(seed_rows)
            for rnd in rounds:
                if rnd > 0:                  # every round's labels, even a round not scored:
                    idx = q[q["round"] == rnd].row.values      # the set is cumulative
                    y_al[idx] = sp.y[idx]
                    labelled += [int(i) for i in idx]
                if rnd not in keep or rnd not in stored.index:
                    continue
                logit = decision(y_al, labelled, Zte, Xte)
                auroc, _auprc = scores(yte, logit)
                old = stored.loc[rnd]
                d = float(abs(old.auroc - auroc)) if np.isfinite(old.auroc) else np.nan
                bad += int(np.isfinite(d) and d > tol)
                out.append(dict(split=split_id, target=pid, method=method, round=int(rnd),
                                bal_acc=balanced_accuracy(yte, logit),
                                auroc_stored=float(old.auroc), auroc_replay=float(auroc),
                                d_auroc=d, n_test=n_test, n_pos_test=n_pos,
                                n_labeled=int(np.sum(~np.isnan(y_al)))))
        if verbose and (n % 10 == 0 or n == len(pids)):
            print(f"    {n}/{len(pids)} targets, {len(out)} rows, {time.time() - t0:.0f}s",
                  flush=True)
    return pd.DataFrame(out), bad


def merge(run, splits, a):
    """Join bal_acc onto the per-round frame. Refuses on a gate failure.

    The merged copy goes to the backfill tree unless ``--inplace``, which is the only path in
    this script that writes into the run folder.
    """
    wrote = 0
    for k in splits:
        src = out_path(run, k, a, create=False)
        if not os.path.exists(src):
            print(f"  split {k}: no bal_acc file at {src}, skipping")
            continue
        B = pd.read_csv(src)
        if (B.d_auroc > 1e-6).any():
            raise SystemExit(f"split {k}: {int((B.d_auroc > 1e-6).sum())} rows failed the AUROC "
                             f"gate; not merging a column whose provenance is in doubt")
        f = os.path.join(run, f"per_round_split{k}.csv")
        R = pd.read_csv(f)
        R = R.drop(columns=["bal_acc"], errors="ignore").merge(
            B[["split", "target", "method", "round", "bal_acc"]],
            on=["split", "target", "method", "round"], how="left")
        dst = f if a.inplace else os.path.join(dest_dir(run, a),
                                               f"per_round_split{k}.csv")
        R.to_csv(dst, index=False)
        wrote += 1
        print(f"  split {k}: bal_acc merged -> {dst} "
              f"({int(R.bal_acc.notna().sum())}/{len(R)} rows filled)")
    print(f"merged {wrote} split(s)"
          + ("" if a.inplace else "; the run's own per-round CSVs were not touched"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True,
                    help="a run folder from main.py, pooled_lr_al.py or personal_al.py; the "
                         "estimator is read from its config.json")
    ap.add_argument("--splits", type=int, nargs="*", default=None,
                    help="split ids; default = every split with both CSVs on disk")
    ap.add_argument("--stride", type=int, default=1,
                    help="score every Nth round instead of all of them -- for a 101-round run, "
                         "where the curve is readable at a tenth of the fits. Round 0 and the "
                         "last round are always kept, and the LABELS are applied every round "
                         "either way, so a strided row is the same model, just fewer points.")
    ap.add_argument("--tol", type=float, default=1e-9,
                    help="how far the replayed AUROC may sit from the stored one")
    ap.add_argument("--merge", action="store_true",
                    help="skip the refits and join existing bal_acc files onto the per-round "
                         "frame; writes the copy to the backfill tree unless --inplace")
    ap.add_argument("--inplace", action="store_true",
                    help="--merge only: rewrite the RUN's own per_round_split<k>.csv. The one "
                         "operation here that modifies a finished run, so it is never implied")
    ap.add_argument("--out_dir", default=None,
                    help=f"where the bal_acc files go; default {BACKFILL_ROOT}/<the run's path "
                         f"under results/>, never inside the run folder")
    ap.add_argument("--in_run", action="store_true",
                    help="write to <run>/analysis/ instead, the repo's usual place for derived "
                         "output -- off by default so a finished run stays byte-identical")
    ap.add_argument("--resume", action="store_true", help="skip splits already written")
    a = ap.parse_args()

    splits = a.splits if a.splits is not None else splits_on_disk(a.run)
    if not splits:
        raise SystemExit(f"no split with both per_round_ and queries_ CSVs in {a.run}")
    if a.merge:
        merge(a.run, splits, a)
        return
    if a.inplace:
        raise SystemExit("--inplace only means anything with --merge")

    cfg, kind = run_config(a.run)
    t = get_target(cfg.target)
    print(f"{a.run}\n  {cfg.target}, W={cfg.block}, {kind}"
          f"{'/' + cfg.pool if getattr(cfg, 'pool', None) else ''}"
          f", splits {splits}, stride {a.stride}\n"
          f"  -> {dest_dir(a.run, a)}"
          + ("  (inside the run folder)" if a.in_run else "  (the run folder is not written to)"),
          flush=True)
    data, cols = load(t, verbose=False)
    ids = canonical_ids(data)
    total_bad, t0 = 0, time.time()
    for k in splits:
        dst = out_path(a.run, k, a)
        if a.resume and os.path.exists(dst):
            print(f"  split {k}: already written, skipping", flush=True)
            continue
        B, bad = replay_split(a.run, k, cfg, kind, data, cols, ids, a.stride, a.tol)
        B.to_csv(dst, index=False)
        total_bad += bad
        print(f"  split {k}: bal_acc {B.bal_acc.mean():.4f} over {len(B)} rows, "
              f"max |d auroc| {B.d_auroc.max():.2e}, {bad} over tol -> {dst}", flush=True)
    print(f"done in {time.time() - t0:.0f}s, {total_bad} row(s) failed the AUROC gate")
    if total_bad:
        print("  a failure means the labelled set did not reconstruct: do NOT --merge")


if __name__ == "__main__":
    main()
