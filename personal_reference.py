"""The missing ceiling: personal_al.py's own model on 100% of the target's own labels.

Every other scope already has its matched 100%-label reference, and personal/ does not:

    global_lr    pooled_lr_al.py writes `pooled_full` -- one LR on the whole cohort's labels
    global       reference_models.py writes `mixed_full`, `global_prior`, `global_sklearn`
    personal     nothing -- its analysis/reference_auroc_split<k>.csv carries the three
                 COHORT-level references reference_models.py wrote, none of which is the
                 thing a personal AL curve is climbing towards

So a personal curve has had no ceiling to be read against. This script supplies it:
`personal_full`, an sklearn LogisticRegression on ALL of the target's own labelled training
blocks -- no budget, no acquisition -- scored on that target's held-out days, the same test
rows the curves use. It is the exact estimator personal_al.py fits each round (`fit_lr`, same
C, max_iter and class_weight, read from the run's own config.json), given every label instead
of 3 + rounds x batch, so the gap between a curve and this line is a pure budget effect.

Unlike `pooled_full`, this is one fit PER TARGET: a personal model has nothing in common
across participants, so there is no single number to spread over them.

    python personal_reference.py
    python personal_reference.py --run results/computer_work/personal/computer_work_20_splits
    python personal_reference.py --splits 5 --resume

Writes ``analysis/reference_auroc_personal_split<k>.csv`` -- one file per split, never a shared
one, so concurrent jobs cannot race -- in the run's own schema (split, target, model, auroc,
auprc, n_test, n_pos_test, n_train, C, fit_failed). The name is deliberately NOT
``reference_auroc_split<k>.csv``: those files already exist in this run and belong to
reference_models.py, and plots glob them.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import get_target, load                                   # noqa: E402
from paths import analysis_path, done_splits, read_config                # noqa: E402
from pooled_lr_al import decide, fit_lr                                  # noqa: E402
from preprocess_data import canonical_ids, prepare_one                   # noqa: E402
from utility import scores                                               # noqa: E402

PERSONAL = "results/{t}/personal/{t}_20_splits"


def reference_for_split(data, cols, split_id, cfg, args, ids=None):
    """-> one row per target: LR on 100% of that target's own training blocks."""
    sp, ids, _ = prepare_one(data, cols, seed=split_id, W=cfg["block"], ids=ids)
    rows = []
    for u in sp.users:
        yte_pos = int(np.sum(sp.yte[u] == 1))
        if yte_pos < cfg.get("min_test_pos", 1):
            continue
        own = sp.rows_of(u)
        clf, failed = fit_lr(sp.Z[own], sp.y[own], args)
        Zte, yte = sp.test_of(u)
        auroc, auprc = scores(yte, decide(clf, Zte))
        rows.append(dict(split=split_id, target=sp.ids[u], model="personal_full",
                         auroc=auroc, auprc=auprc, n_test=len(yte), n_pos_test=yte_pos,
                         n_train=len(own), C=args.C, fit_failed=bool(failed)))
    return pd.DataFrame(rows), ids


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="computer_work")
    ap.add_argument("--run", default=None, help="the personal run folder to write into")
    ap.add_argument("--splits", type=int, default=None,
                    help="how many splits; default = every split the run has curves for")
    ap.add_argument("--first_split", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="skip splits already written")
    a = ap.parse_args()

    t = get_target(a.target)
    run = a.run or PERSONAL.format(t=t.name)
    if not os.path.exists(os.path.join(run, "config.json")):
        raise SystemExit(f"no config.json in {run}; point --run at a finished personal run")
    cfg = read_config(run)
    if cfg.get("pool") not in (None, "target_only"):
        raise SystemExit(f"{run} has pool={cfg.get('pool')!r}; this ceiling is only the "
                         f"matched one for a target_only run")

    # The estimator comes from the RUN, not from this script's defaults: a ceiling fitted with
    # a different C would not be the same model class as the curve it caps.
    args = argparse.Namespace(C=cfg.get("C", 1.0), max_iter=cfg.get("max_iter", 1000),
                              class_weight=cfg.get("class_weight"))
    have = done_splits(run)
    ks = ([a.first_split + i for i in range(a.splits)] if a.splits
          else [k for k in have if k >= a.first_split])
    if not ks:
        raise SystemExit(f"{run} has no per_round_split*.csv to take a split list from")

    print(f"{t.name}: personal_full over {len(ks)} split(s) of {run}")
    print(f"  LR(C={args.C}, max_iter={args.max_iter}, class_weight={args.class_weight}) "
          f"on 100% of each target's own blocks, W={cfg['block']}", flush=True)
    data, cols = load(t, verbose=True)
    ids = canonical_ids(data)
    for k in ks:
        dst = analysis_path(run, f"reference_auroc_personal_split{k}.csv")
        if a.resume and os.path.exists(dst):
            print(f"  split {k}: already written", flush=True)
            continue
        t0 = time.time()
        F, ids = reference_for_split(data, cols, k, cfg, args, ids)
        F.to_csv(dst, index=False)
        print(f"  split {k}: AUROC {F.auroc.mean():.4f}, AUPRC {F.auprc.mean():.4f} over "
              f"{len(F)} targets, {int(F.n_train.mean())} own rows each, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
