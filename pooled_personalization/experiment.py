"""Personal pool vs global pool: where should a fixed annotation budget be spent?

For one sensor setting and one target participant, buy k labels and train a model, then score it
on that target's held-out days. Two arms, differing ONLY in where the k labels may come from:

    personal   the query pool is the target's own rows. k labels, all theirs.
    global     the query pool is every usable participant's rows, the target included. k labels,
               bought wherever the acquisition function wants them.

Both arms spend exactly the same number of labels, so the comparison is label-for-label fair and
the question it answers is the annotation-budget one: is a person's own data worth more per
label than the freedom to query anyone? `self_share` records how often the global arm came back
to the target on its own.

Every result is kept per target participant, never only averaged: an average over people is
exactly the summary that hides the people for whom sharing is worse.

Acquisitions come from scikit-activeml (``skactiveml.pool``), as in main.py -- RandomSampling,
CoreSet and UncertaintySampling(margin_sampling).
"""
import argparse
import gzip
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import (LABELS, PS_CONTEXT_PREFIXES, SETTINGS, dataset, derived_seed, load_cohort,
                   targets_and_sources)
from .model import METRICS, chance_scores, fit_score, make_model

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("PP_RESULTS_DIR") or os.path.join(HERE, "results")

POOLS = ("personal", "global")
# main.py's pool strategies, minus the four `laplace*` arms: those score candidates under the
# mixed-effects model's Laplace posterior (laplace_variance.LaplaceVarianceReduction) and have
# no meaning for a plain sklearn LogisticRegression, which is the model this protocol fixes.
ACQUISITIONS = ("random", "margin", "coreset", "typiclust", "probcover", "eer")
NEEDS_CLF = {"margin", "eer"}
# Per-strategy candidate budget. random/margin/coreset are linear in the candidate count;
# typiclust clusters the matrix it is given and probcover builds a neighbourhood graph over it,
# so both are superlinear and get a tighter cap. eer refits the model twice per candidate, so
# SubSamplingWrapper cuts it again to EER_CANDIDATES inside the strategy.
CAND_CAP = {"random": 20000, "margin": 20000, "coreset": 20000,
            "typiclust": 4000, "probcover": 4000, "eer": 4000}
EER_CANDIDATES = 50
TYPICLUST_K = 20                # main.py's value; skactiveml's own default is 5
BUDGETS = (0, 10, 20, 40, 80, 160)
N_INIT = 10                     # labels to start with, counted in the budget
BATCH = 10                      # labels bought per round
# Both are overridable (--n_init / --batch). The "incremental" protocol is --n_init 2 --batch 1
# --max_budget 150: start from one positive and one negative, add a single label per round.
# Note the seed rule needs no change for it -- drawing 2 and redrawing until both classes are
# present IS exactly "1 positive and 1 negative", so conditioning gives the requested seed
# rather than having to construct it.
MAX_BUDGET = max(BUDGETS)



# --------------------------------------------------------------------------- acquisitions
def build_strategy(name, seed):
    """-> a scikit-activeml pool strategy, matching main.py's `build_strategy`.

    Geometry-only: random, coreset, typiclust, probcover -- they never see the classifier.
    Model-based: margin (UncertaintySampling) and eer, which fit the classifier themselves on
    the matrix passed to ``query``.
    """
    from skactiveml.pool import (CoreSet, MonteCarloEER, ProbCover,          # noqa: PLC0415
                                 RandomSampling, SubSamplingWrapper, TypiClust,
                                 UncertaintySampling)
    if name == "random":
        return RandomSampling(random_state=seed)
    if name == "coreset":
        # k-centre greedy of Sener & Savarese (2018)
        return CoreSet(random_state=seed)
    if name == "margin":
        return UncertaintySampling(method="margin_sampling", random_state=seed)
    if name == "typiclust":
        # skactiveml 1.0.1's TypiClust.query raises UnboundLocalError once every cluster holds a
        # labelled sample. The repo already carries the fix (upstream's own fallback branch with
        # cluster_id guarded); this is the one place this package reaches outside itself, and it
        # degrades to an unpatched TypiClust rather than failing if the module is absent.
        try:
            import skactiveml_patch                                          # noqa: PLC0415
            skactiveml_patch.apply()
        except ImportError:
            pass
        return TypiClust(random_state=seed, k=TYPICLUST_K)
    if name == "probcover":
        # delta (the covering radius) is estimated from clustering purity; on a 16 %-positive
        # target it can come out large enough to cover nearly everything, at which point the
        # picks are close to random -- worth checking before reading much into a null result
        return ProbCover(n_classes=2, random_state=seed)
    if name == "eer":
        # expected error reduction refits the model twice per candidate, so the raw criterion
        # is ~2 x |pool| refits per round; SubSamplingWrapper draws EER_CANDIDATES first, which
        # is the only thing that makes it runnable, and approximates it on that subsample
        return SubSamplingWrapper(
            query_strategy=MonteCarloEER(method="misclassification_loss", random_state=seed),
            max_candidates=EER_CANDIDATES, random_state=seed)
    raise ValueError(f"unknown acquisition {name!r}")


def query_matrix(X, rows):
    """The matrix handed to the acquisition: standardised on `rows`, NaN filled, float64.

    scikit-activeml rejects NaN in X, and every setting's EF matrix has it, so the strategies
    cannot be given the raw features. Standardising on the POOL rows is label-free and
    test-free, which is the property that matters: it is training-side data either way. It is
    deliberately NOT the model's scaler -- the scoring model keeps the protocol's
    fit-on-training-rows-only pipeline, and this matrix exists only to rank candidates.
    """
    P = X[rows].astype(np.float64)
    mu, sd = np.nanmean(P, axis=0), np.nanstd(P, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
    return np.nan_to_num((X.astype(np.float64) - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)


def ask(name, Z, y_full, lab, cand, take, seed, setting):
    """One batch of queries. -> row indices into Z.

    The strategy is REBUILT here, once per round, rather than created once and reused.
    skactiveml's ProbCover caches state on its first query -- sized to that round's unlabelled
    count -- and then applies a len(X) mask to it on the next call:
        IndexError: boolean index did not match ... size 4010 ... boolean axis is 4020
    (4010 unlabelled at round 1, 4020 rows in X at round 2). Every task runs every acquisition,
    so that one stateful strategy killed the whole array. Constructing per round costs nothing
    and removes the entire class of cross-round state; the seed varies with the round, so the
    stateless strategies do not replay the same draw.

    The strategy is handed a BOUNDED view -- the labelled rows plus a seeded subsample of the
    candidates -- rather than the whole pool. Passing `candidates` alone is not enough: coreset
    and uncertainty are linear in the candidate count, but TypiClust clusters the X it is given
    and ProbCover builds a neighbourhood graph over it, so a 166k-row global pool would be
    quadratic. Restricting X bounds every strategy the same way, and on a personal pool (<=6.8k
    rows) the cap never binds, so nothing there is approximated.
    """
    from skactiveml.classifier import SklearnClassifier                      # noqa: PLC0415
    qs = build_strategy(name, seed % (2 ** 31))
    rng = np.random.default_rng(seed)
    cap = CAND_CAP.get(name, 20000)
    if len(cand) > cap:
        cand = cand[rng.choice(len(cand), size=cap, replace=False)]
    lab = np.asarray(lab, int)
    view = np.concatenate([lab, cand])          # labelled first, then candidates
    y_view = np.full(len(view), np.nan)
    y_view[:len(lab)] = y_full[lab].astype(float)

    # `candidates` is deliberately NOT passed. Given it as indices, skactiveml hands the
    # strategy X[candidates] (len = cand) while some of its internal masks stay len(X) --
    #   IndexError: boolean index did not match indexed array ... size 4010 vs 4020
    # (4020 pool rows, 4010 after the 10 seed labels). The view already contains exactly the
    # labelled rows plus the candidates, and NaN in y is how skactiveml marks "unlabelled", so
    # the default -- query every unlabelled row of X -- selects the same set without the
    # index-mapping path. Returned indices are then positions in `view`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name in NEEDS_CLF:
            # Z is already standardised and finite, so the ranking model is the bare estimator;
            # the imputer/scaler of make_model would be a no-op on it.
            clf = SklearnClassifier(make_model(setting, seed).named_steps["lr"],
                                    classes=[0.0, 1.0], missing_label=np.nan)
            picked = qs.query(X=Z[view], y=y_view, clf=clf, fit_clf=True, batch_size=take)
        else:
            picked = qs.query(X=Z[view], y=y_view, batch_size=take)
    picked = np.asarray(picked, int)
    assert picked.min() >= len(lab), "a strategy returned an already-labelled row"
    return view[picked]


def seed_set(pool, y, rng, n_init=N_INIT, max_tries=10000):
    """The initial labelled set: 10 drawn uniformly, redrawn if they are all one class.

    -> (row indices, number of redraws).

    A plain uniform draw of 10 from a 15 %-positive pool is all-negative about 20 % of the time
    (51 % for the worst participant here, 38 % on average for Loc). A single-class labelled set
    has no model at all, so those runs score a flat 0.5 until the next batch and `margin` loses
    its first batch to the random fallback -- depressing the k=10 point of every curve for a
    reason that has nothing to do with the method.

    Redrawing makes this the uniform distribution CONDITIONED on the event the experiment needs,
    which is why it is preferred to constructing a seed with a guaranteed positive: conditioning
    changes only which draws are kept, construction changes which rows can appear. The seed comes
    out ~18.7 % positive against a 15 % pool, against ~21.6 % for the constructed version, and
    costs 0.24 redraws on average (1.05 for the worst participant, 10 at most).

    Its price is operational, not statistical: a redraw means discarding a draw an annotator was
    already paid for.
    """
    n_init = min(n_init, len(pool))
    yp = y[pool]
    if n_init < 2 or not ((yp == 1).any() and (yp == 0).any()):
        # a pool that holds one class cannot be conditioned -- that is not bad luck, so there is
        # nothing to retry and the caller gets a plain draw with one_class set
        return np.asarray(rng.choice(pool, size=n_init, replace=False)), 0
    for t in range(max_tries):
        pick = np.asarray(rng.choice(pool, size=n_init, replace=False))
        if len(np.unique(y[pick])) >= 2:
            return pick, t
    # Safety net, not an alternative: on a pool where the event is effectively impossible this
    # builds a mixed seed rather than returning a single-class one the caller believes was
    # conditioned. Unreached on this cohort -- the worst participant needs 10 tries.
    pos, neg = pool[yp == 1], pool[yp == 0]
    take = [rng.choice(pos), rng.choice(neg)]
    rest = np.setdiff1d(pool, np.asarray(take))
    take += list(rng.choice(rest, size=min(n_init - 2, len(rest)), replace=False))
    return np.asarray(take), max_tries


# --------------------------------------------------------------------------- the global pool
def build_global_pool(people, members, setting):
    """Every usable participant's POOL rows, stacked, for one sensor setting.

    This is the global arm's query pool: the acquisition may buy from anyone in it, the target
    included, and the budget counts every purchase. No participant's test portion is ever a
    candidate -- the target's least of all.
    """
    Xs, ys, own = [], [], []
    for u in members:
        p = people[u]
        idx = p.idx(setting, "pool")
        if len(idx) == 0:
            continue
        Xs.append(p.feats[setting][idx])
        ys.append(p.y[idx])
        own.append(np.full(len(idx), u, dtype=object))
    if not Xs:
        return None
    X = np.vstack(Xs)
    return dict(X=X, y=np.concatenate(ys), owner=np.concatenate(own),
                Z=query_matrix(X, np.arange(len(X))))


# --------------------------------------------------------------------------- the AL loop
def run_al(people, target, setting, acq, seed, pool_mode, gpool=None, budgets=BUDGETS,
           log_queries=True, n_init=N_INIT, batch=BATCH):
    """One run: one target, one pool, one acquisition, one seed.

    -> (score records, query records). The second is the provenance log: one row per label
    bought, carrying WHO it came from and in which round, so "whose data did this target end up
    paying for" is answerable afterwards. Only the global arm is logged -- in the personal arm
    every purchase is the target's own by construction, so logging it would quadruple the file
    to record a constant.

    The initial N_INIT labels are drawn from whichever pool the arm uses -- the target's own for
    `personal`, the whole cohort for `global`. The two arms therefore do NOT share a starting
    model, which is deliberate: the global arm is meant to be a genuine cold start, not a
    personal model with extras bolted on.
    """
    p = people[target]
    X, y = p.feats[setting], p.y
    test = p.idx(setting, "test")
    Xte, yte = X[test], y[test]

    if pool_mode == "global":
        if gpool is None:
            return [], []
        Xp, yp = gpool["X"], gpool["y"]
        Z = gpool["Z"]
        pool = np.arange(len(yp))
        is_self = gpool["owner"] == target
    else:
        Xp, yp = X, y
        pool = p.idx(setting, "pool")
        Z = query_matrix(X, pool)
        is_self = np.ones(len(yp), bool)
    if len(pool) == 0:
        return [], []
    n_cap = min(max(budgets), len(pool))
    owner = gpool["owner"] if pool_mode == "global" else None
    qlog = []

    # the seed set is drawn first: `base` records how many redraws it cost, and the k=0 row
    # below is written from `base`, so the draw cannot come after it
    rng = np.random.default_rng(derived_seed("init", setting, target, seed, pool_mode))
    init, n_redraw = seed_set(pool, yp, rng, n_init)
    lab = list(init)

    base = dict(setting=setting, target=target, pool=pool_mode, acquisition=acq, seed=seed,
                budget=None, n_pool=len(pool), n_test=len(test), seed_redraws=n_redraw,
                n_init=n_init, batch=batch,
                n_test_pos=int((yte == 1).sum()), n_test_neg=int((yte == 0).sum()))
    rows = []
    if 0 in budgets:            # no labels at all: no model, so chance by the protocol's rule
        rows.append({**base, "budget": 0, **chance_scores(yte),
                     "n_train": 0, "one_class": True,
                     "truncated": False, "self_share": np.nan, "n_from_target": 0})

    keep_log = log_queries and pool_mode == "global"
    if keep_log:                        # round 0 is the seed draw, not an acquisition decision
        for i in lab:
            qlog.append(dict(setting=setting, target=target, acquisition=acq, seed=seed,
                             round=0, k_after=len(lab), owner=owner[i],
                             is_self=bool(owner[i] == target), y=int(yp[i]), source="seed"))
    while True:
        k = len(lab)
        sc, _, one = fit_score(setting, Xp[lab], yp[lab], Xte, yte, seed)
        if k in budgets:
            n_self = int(is_self[np.asarray(lab, int)].sum())
            rows.append({**base, "budget": k, **sc,
                         "n_train": k, "one_class": one,
                         "n_train_pos": int((yp[np.asarray(lab, int)] == 1).sum()),
                         "truncated": k > len(pool),
                         "self_share": n_self / k if k else np.nan, "n_from_target": n_self})
        if k >= n_cap:
            break
        cand = np.setdiff1d(pool, np.asarray(lab, int))
        if len(cand) == 0:
            break
        picked = ask(acq, Z, yp, lab, cand, min(batch, n_cap - k),
                     derived_seed("q", setting, target, acq, seed, pool_mode, k) % (2 ** 31),
                     setting)
        if len(picked) == 0:
            break
        if keep_log:
            rnd = (k - n_init) // max(batch, 1) + 1
            for i in picked:
                qlog.append(dict(setting=setting, target=target, acquisition=acq, seed=seed,
                                 round=rnd, k_after=k + len(picked), owner=owner[i],
                                 is_self=bool(owner[i] == target), y=int(yp[i]),
                                 source="query"))
        lab.extend(int(i) for i in picked)

    done = {r["budget"] for r in rows}      # budgets past the pool size: flagged, not invented
    for b in budgets:
        if b not in done:
            rows.append({**base, **{kk: rows[-1][kk] for kk in
                                    (*METRICS, "n_train", "one_class", "self_share",
                                     "n_from_target")},
                         "budget": b, "truncated": True})
    return rows, qlog


def ceilings(people, targets, setting, gpool=None):
    """The 100 %-label reference for each arm: fit on the WHOLE pool, score the target's test.

    This is the dashed line the repo's per-person grids carry (`personal_full`) -- the score the
    budget is chasing. There is one per pool, and they answer different questions:

      personal   everything the target themselves could ever label. The personal ceiling.
      global     every pool row in the cohort. What unlimited access to everyone would buy.

    It is a ceiling only in the sense of "no label budget", not "best possible model": more
    training rows can hurt when they come from people unlike the target, and whether the global
    ceiling sits above or below the personal one is itself a result.
    """
    rows = []
    for t in targets:
        p = people[t]
        X, y = p.feats[setting], p.y
        test = p.idx(setting, "test")
        if len(test) == 0:
            continue
        Xte, yte = X[test], y[test]
        own = p.idx(setting, "pool")
        if len(own):
            sc, _, one = fit_score(setting, X[own], y[own], Xte, yte, 0)
            rows.append(dict(setting=setting, target=t, pool="personal", **sc,
                             n_train=len(own), one_class=one))
        if gpool is not None:
            sc, _, one = fit_score(setting, gpool["X"], gpool["y"], Xte, yte, 0)
            rows.append(dict(setting=setting, target=t, pool="global", **sc,
                             n_train=len(gpool["y"]), one_class=one))
    return pd.DataFrame(rows)


def run_target(people, target, setting, seeds, acqs, gpool=None, budgets=BUDGETS,
               log_queries=True, n_init=N_INIT, batch=BATCH):
    """Both pools x every acquisition x every seed, for one target. -> (scores, queries)."""
    out, qs = [], []
    for pool_mode in POOLS:
        if pool_mode == "global" and gpool is None:
            continue
        for seed in seeds:
            for acq in acqs:
                r, q = run_al(people, target, setting, acq, seed, pool_mode, gpool, budgets,
                              log_queries, n_init, batch)
                out.extend(r)
                qs.extend(q)
    return out, qs


def run_setting(people, setting, seeds, acqs, max_targets=0, n_jobs=1, budgets=BUDGETS,
                verbose=True, global_pool=True, log_queries=True, n_init=N_INIT,
                batch=BATCH, thr=None):
    """-> (scores, query log, ceilings, eligibility table) for one sensor setting.

    `thr` is the (test_pos, test_neg, pool_pos) eligibility floor; None keeps ExtraSensory's
    30/30/30. It is the only dataset-dependent argument the loop takes.
    """
    targets, sources, el = targets_and_sources(people, setting, thr)
    if max_targets:
        targets = targets[:max_targets]
    if verbose:
        print(f"[{setting}] {len(targets)} eligible targets, {len(sources)} usable sources")
    if not targets:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), el
    gpool = build_global_pool(people, sources, setting) if global_pool else None
    if verbose and gpool is not None:
        print(f"  [{setting}] global query pool: {len(gpool['y'])} rows from "
              f"{len(set(gpool['owner']))} participants")
    t0 = time.time()
    chunks = Parallel(n_jobs=n_jobs, prefer="processes" if n_jobs != 1 else "threads")(
        delayed(run_target)(people, t, setting, seeds, acqs, gpool, budgets, log_queries,
                            n_init, batch) for t in targets)
    rows = [r for c, _ in chunks for r in c]
    qs = [q for _, c in chunks for q in c]
    cl = ceilings(people, targets, setting, gpool)
    if verbose:
        print(f"[{setting}] {len(rows)} score rows, {len(qs)} queries, {len(cl)} ceilings "
              f"in {time.time() - t0:.1f}s")
    return pd.DataFrame(rows), pd.DataFrame(qs), cl, el


# --------------------------------------------------------------------------- CLI
def _read_queries(path):
    """Read a query shard, tolerating one that is plain CSV under a .csv.gz name.

    Shards written between the gzip change and this fix are uncompressed, because the
    atomic write went to `<name>.csv.gz.tmp` and pandas infers compression from the
    extension. They are perfectly good CSVs, just mislabelled, so read them as such and
    rewrite them compressed in place rather than making the user re-run the setting.
    """
    try:
        return pd.read_csv(path)
    except (gzip.BadGzipFile, OSError) as e:
        if not path.endswith(".gz"):
            raise
        df = pd.read_csv(path, compression=None)
        print(f"  {os.path.basename(path)}: plain CSV under a .gz name ({e}); recompressing")
        df.to_csv(path + ".tmp", index=False, compression="gzip")
        os.replace(path + ".tmp", path)
        return df


def merge(out):
    """Concatenate the per-setting shards. Safe to run with settings still missing."""
    import glob                                                              # noqa: PLC0415
    shards = os.path.join(out, "shards")
    sfiles = sorted(glob.glob(os.path.join(shards, "scores_*.csv")))
    pfiles = sorted(glob.glob(os.path.join(shards, "participants_*.csv")))
    qfiles = sorted(glob.glob(os.path.join(shards, "queries_*.csv"))
                    + glob.glob(os.path.join(shards, "queries_*.csv.gz")))
    cfiles = sorted(glob.glob(os.path.join(shards, "ceilings_*.csv")))
    if not sfiles:
        print(f"no shards under {shards}")
        return None, None
    long = pd.concat([pd.read_csv(f) for f in sfiles], ignore_index=True)
    el = pd.concat([pd.read_csv(f) for f in pfiles], ignore_index=True)
    long.to_csv(os.path.join(out, "scores_long.csv"), index=False)
    el.to_csv(os.path.join(out, "participants.csv"), index=False)
    # One subfolder per model. The top level keeps the COMBINED table and everything that
    # compares the two arms; each subfolder is self-contained for reading one model alone.
    for pool in POOLS:
        sub = long[long.pool == pool]
        if not len(sub):
            continue
        d = os.path.join(out, pool)
        os.makedirs(d, exist_ok=True)
        sub.to_csv(os.path.join(d, "scores_long.csv"), index=False)
        print(f"  {pool}/: {len(sub)} rows")
    if qfiles:
        q = pd.concat([_read_queries(f) for f in qfiles], ignore_index=True)
        # ONE copy, gzipped. The log is the largest artefact by an order of magnitude (650 MB
        # plain for a 7-setting label) and it is mostly repeated uuids, so gzip takes ~10x off.
        # It used to be written again under global/ as well; nothing ever read that copy --
        # every reader in this package resolves the top-level path through `query_log` -- so it
        # was a straight doubling of the biggest file on disk.
        qpath = os.path.join(out, "queries_long.csv.gz")
        q.to_csv(qpath, index=False)
        for stale in (os.path.join(out, "queries_long.csv"),
                      os.path.join(out, "global", "queries_long.csv")):
            if os.path.exists(stale):
                os.remove(stale)              # left by a run from before this changed
                print(f"  removed superseded {os.path.relpath(stale, out)}")
        print(f"  query log: {len(q)} purchases -> queries_long.csv.gz "
              f"({os.path.getsize(qpath) / 1e6:.0f} MB)")
    if cfiles:
        c = pd.concat([pd.read_csv(f) for f in cfiles], ignore_index=True)
        c.to_csv(os.path.join(out, "ceilings.csv"), index=False)
        for pool in POOLS:
            sub = c[c.pool == pool]
            if len(sub):
                d = os.path.join(out, pool)
                os.makedirs(d, exist_ok=True)
                sub.to_csv(os.path.join(d, "ceilings.csv"), index=False)
        miss = [(st, pl) for st in sorted(c.setting.unique()) for pl in POOLS
                if not len(c[(c.setting == st) & (c.pool == pl)])]
        print(f"  ceilings: {len(c)} rows -> ceilings.csv"
              + (f"  MISSING for {miss}" if miss else "  (both models, every setting)"))
    have = set(long.setting.unique())
    # which settings SHOULD be here depends on the corpus, and merge() is handed only a
    # directory. Each shard carries a `dataset` column for exactly this; a tree written before
    # that column existed is ExtraSensory by construction, since it was the only corpus.
    name = (long.dataset.dropna().iloc[0] if "dataset" in long and long.dataset.notna().any()
            else "extrasensory")
    order = dataset(name).settings
    missing = [s for s in order if s not in have]
    print(f"merged {len(sfiles)} shards -> {len(long)} rows  [{name}]")
    print(f"settings present: {sorted(have, key=lambda z: order.index(z) if z in order else 99)}"
          + (f" | MISSING: {missing}" if missing else f" | all {len(order)}"))
    return long, el


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="extrasensory", choices=["extrasensory", "arwise"],
                    help="which corpus. arwise reads one burst per row (the 5 CSV rows the "
                         "feature generator emits per watch wake-up collapse to the one built "
                         "from every reading), so a label budget is a real annotation request")
    ap.add_argument("--label", default=None)
    ap.add_argument("--settings", nargs="+", default=None)
    ap.add_argument("--acq", nargs="+", default=list(ACQUISITIONS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first_seed", type=int, default=0)
    ap.add_argument("--max_targets", type=int, default=0, help="0 = every eligible target")
    ap.add_argument("--budgets", type=int, nargs="+", default=None,
                    help="budgets to SCORE at; default (0,10,20,40,80,160), or derived from "
                         "--n_init/--budget_every/--max_budget when those are given")
    ap.add_argument("--n_init", type=int, default=N_INIT,
                    help="initial labels; 2 gives one positive and one negative")
    ap.add_argument("--batch", type=int, default=BATCH, help="labels bought per round")
    ap.add_argument("--max_budget", type=int, default=None)
    ap.add_argument("--budget_every", type=int, default=None,
                    help="score every N labels (the loop still steps --batch at a time); "
                         "scoring every single round makes the table ~25x larger for no "
                         "visible gain in the curve")
    ap.add_argument("--no_clock", action="store_true",
                    help="drop discrete:time_of_day (8 columns) from PS and EF. It alone scores "
                         "0.795 on lying_down -- nearly the full 175-column result -- so the "
                         "fitter leans on it, and it inverts for participants whose schedule "
                         "shifts between the two halves. Removing it costs ~0.001 mean and "
                         "takes sub-chance participants from 4 to 1.")
    ap.add_argument("--drop_prefix", nargs="+", default=None,
                    help="drop feature columns with these prefixes (--no_clock is a shorthand)")
    ap.add_argument("--tag", default=None,
                    help="suffix the results folder, so a protocol variant cannot overwrite "
                         "an existing run")
    ap.add_argument("--label_mapping", nargs="?", const="DEFAULT", default=None,
                    help="arwise only: fold the raw self-reported strings into the 12 "
                         "published categories. Bare flag uses the bundled copy of the "
                         "generator repo's data/activity_mapping.csv; a path uses that file")
    ap.add_argument("--unmapped", default="keep", choices=["keep", "drop", "other"],
                    help="arwise only: what to do with a string the mapping does not cover "
                         "(Sit, Stand, Phone_Call, Talk, Phone, Radio, Waiting -- 7%% of c08's "
                         "labels). keep passes it through as its own category, which is what "
                         "the generator repo's replace() does; drop makes it unlabelled")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--limit_people", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_global_pool", action="store_true",
                    help="personal arm only")
    ap.add_argument("--no_query_log", action="store_true",
                    help="skip queries_<Setting>.csv (who supplied each label, per round)")
    ap.add_argument("--resume", action="store_true",
                    help="skip a sensor setting whose shard is already on disk")
    ap.add_argument("--merge_only", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="Acc only, 5 targets, 1 seed -- the pre-flight check")
    a = ap.parse_args(argv)
    ds = dataset(a.dataset)
    a.label = a.label or ds.labels[0]
    a.settings = a.settings or list(ds.settings)
    bad = [s for s in a.settings if s not in ds.settings]
    if bad:
        raise SystemExit(f"{bad} are not settings of {ds.name}: {list(ds.settings)}")

    if a.budgets is None:
        if a.budget_every or a.max_budget or a.n_init != N_INIT or a.batch != BATCH:
            top = a.max_budget or max(BUDGETS)
            step = a.budget_every or max(a.batch, top // 15)
            a.budgets = sorted({0, a.n_init,
                                *range(step * ((a.n_init // step) + 1), top + 1, step), top})
        else:
            a.budgets = list(BUDGETS)
    if a.smoke:
        a.settings, a.seeds, a.max_targets = ["Acc"], 1, 5
        a.out = a.out or os.path.join(RESULTS, "smoke")

    out = a.out or os.path.join(
        RESULTS, ("" if ds.name == "extrasensory" else f"{ds.name}_")
        + a.label.split(":")[-1].lower() + (f"_{a.tag}" if a.tag else ""))
    shards = os.path.join(out, "shards")
    os.makedirs(shards, exist_ok=True)
    if a.merge_only:
        return merge(out)

    drop = tuple(a.drop_prefix or ()) + (ds.clock_prefixes if a.no_clock else ())
    extra = {}
    if a.label_mapping:
        if ds.name != "arwise":
            raise SystemExit(f"--label_mapping is an arwise option; {ds.name} has none")
        from . import arwise as _aw                                      # noqa: PLC0415
        extra = dict(mapping=(_aw.MAPPING_FILE if a.label_mapping == "DEFAULT"
                              else a.label_mapping), unmapped=a.unmapped)
        print(f"label mapping {os.path.basename(extra['mapping'])} | unmapped={a.unmapped}")
    people = ds.load(a.label, a.data_dir or ds.data_dir, limit=a.limit_people, verbose=True,
                     drop=drop, **extra)
    if drop:
        w = {s: people[next(iter(people))].feats[s].shape[1] for s in a.settings}
        print(f"dropped {drop} -> feature widths {w}")
    seeds = list(range(a.first_seed, a.first_seed + a.seeds))
    print(f"\ndataset {ds.name} | eligibility floor {ds.thresholds} (test+/test-/pool+)")
    print(f"cohort {len(people)} participants | label {a.label} | seeds {seeds} "
          f"| acq {a.acq}\nsettings {a.settings} | seed {a.n_init} + {a.batch}/round "
          f"| budgets {a.budgets}\nout {out}\n")

    for setting in a.settings:
        spath = os.path.join(shards, f"scores_{setting}.csv")
        if a.resume and os.path.exists(spath):
            print(f"[{setting}] shard exists, skipping")
            continue
        df, q, cl, el = run_setting(people, setting, seeds, a.acq, a.max_targets, a.jobs,
                                    a.budgets, global_pool=not a.no_global_pool,
                                    log_queries=not a.no_query_log, thr=ds.thresholds,
                                    )
        if not len(df):
            print(f"[{setting}] no eligible targets, nothing written")
            continue
        df["label"] = a.label
        df["dataset"] = ds.name           # merge() needs it to know which settings to expect
        tmp = spath + ".tmp"                  # atomic: a killed job never leaves half a shard
        df.to_csv(tmp, index=False)
        os.replace(tmp, spath)
        el.to_csv(os.path.join(shards, f"participants_{setting}.csv"), index=False)
        if len(q):
            qp = os.path.join(shards, f"queries_{setting}.csv.gz")
            # compression is passed EXPLICITLY. pandas infers it from the extension, and the
            # extension of the atomic temp path is `.tmp`, so inference writes plain CSV and
            # the rename leaves it under a .gz name -- which `pd.read_csv` then refuses with
            # `BadGzipFile: Not a gzipped file`. `_read_queries` below repairs those.
            q.to_csv(qp + ".tmp", index=False, compression="gzip")
            os.replace(qp + ".tmp", qp)
        if len(cl):
            cp = os.path.join(shards, f"ceilings_{setting}.csv")
            cl.to_csv(cp + ".tmp", index=False)
            os.replace(cp + ".tmp", cp)
        print(f"[{setting}] wrote {len(df)} rows -> {spath}")
    return merge(out)


if __name__ == "__main__":
    main()
