"""The three acquisition functions, one function each.

All three take the same arguments and return positions *into* `cand` (the still-unlabelled pool
positions), so the AL loop never needs to know which one it is holding. None of them may see a
test row: they are handed pool rows only.
"""
import numpy as np

ACQUISITIONS = ("random", "margin", "coreset")


def acq_random(k, cand, rng, **_):
    """k uniformly chosen candidates. Model-free, so its query order is fixed per seed."""
    k = min(k, len(cand))
    return rng.choice(len(cand), size=k, replace=False)


def acq_margin(k, cand, rng, model=None, Z=None, **_):
    """The k candidates with the smallest decision margin |p(1) - p(0)| = |2p - 1|.

    Falls back to random when there is no model yet (empty or single-class labelled set), which
    is the only honest option: an undefined model cannot rank anything.
    """
    k = min(k, len(cand))
    if model is None:
        return acq_random(k, cand, rng)
    p = model.predict_proba(Z[cand])[:, 1]
    margin = np.abs(2.0 * p - 1.0)
    # random tie-break, so a constant-probability model does not always pick the lowest index
    return np.lexsort((rng.random(len(cand)), margin))[:k]


def acq_coreset(k, cand, rng, labeled=None, Zs=None, **_):
    """k-center greedy (coreset) in the standardised feature space of the current setting.

    Each pick is the candidate furthest from everything already labelled; that candidate joins
    the labelled set and the distances are updated. With nothing labelled yet the first pick is
    random, which is the standard initialisation.

    `Zs` is standardised with the target's *pool* statistics only -- label-free and test-free,
    and fixed across rounds, so the geometry the greedy walk explores does not drift with the
    training set.
    """
    k = min(k, len(cand))
    if k == 0:
        return np.empty(0, int)
    C = Zs[cand]
    if labeled is None or len(labeled) == 0:
        first = int(rng.integers(len(cand)))
        dmin = np.linalg.norm(C - C[first], axis=1)
        picks = [first]
    else:
        L = Zs[np.asarray(labeled, int)]
        dmin = np.full(len(cand), np.inf)
        for i in range(0, len(L), 512):              # chunked: pools reach tens of thousands
            d = np.linalg.norm(C[:, None, :] - L[None, i:i + 512, :], axis=2)
            dmin = np.minimum(dmin, d.min(axis=1))
        picks = []
    while len(picks) < k:
        nxt = int(np.argmax(dmin))
        if dmin[nxt] <= 0 and len(picks):            # degenerate: all remaining are duplicates
            left = [j for j in range(len(cand)) if j not in set(picks)]
            picks += list(rng.permutation(left)[:k - len(picks)])
            break
        picks.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(C - C[nxt], axis=1))
        dmin[nxt] = -np.inf
    return np.asarray(picks[:k], int)


ACQ = {"random": acq_random, "margin": acq_margin, "coreset": acq_coreset}
MODEL_FREE = ("random", "coreset")      # query order does not depend on the trained model


def standardise_pool(X, pool_idx):
    """Standardise X with the mean/sd of the pool rows only, NaN-safe. -> (n, d) float64.

    Used for the coreset distance space, never for a model. Columns with zero or missing spread
    collapse to 0 rather than exploding.
    """
    P = X[pool_idx].astype(np.float64)
    mu = np.nanmean(P, axis=0)
    sd = np.nanstd(P, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
    Z = (X.astype(np.float64) - mu) / sd
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
