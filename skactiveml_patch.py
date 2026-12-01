"""Backport of a skactiveml bug fix: TypiClust crashes once every cluster is covered.

    import skactiveml_patch; skactiveml_patch.apply()

THE BUG (skactiveml 1.0.1, skactiveml/pool/_typi_clust.py)

    TypiClust asks KMeans for ``n_clusters = len(labelled) + batch_size`` clusters, then
    repeatedly takes the largest cluster that holds no labelled sample and crosses it off. Its
    loop handles the case where every cluster IS covered -- it falls back to uniform typicality
    over all of X -- but that branch never assigns ``cluster_id``, and the last line of the loop
    body runs unconditionally:

        if cluster_sizes.max() == 0:
            typicality = np.ones(len(X))     # cluster_id not set here
        else:
            cluster_id = rand_argmax(...)
        ...
        cluster_sizes[cluster_id] = 0        # UnboundLocalError on the first pass

    so the first query that reaches the fallback raises

        UnboundLocalError: cannot access local variable 'cluster_id' where it is not
        associated with a value

WHEN IT FIRES, AND WHY IT IS NOT HYPOTHETICAL

    Only when every non-empty cluster already contains a labelled sample, which needs the pool
    to hold about as few distinct points as there are labels. A personal run is exactly that:
    the pool is one participant's own blocks. It hit walking at the FINAL round (30 labelled +
    batch 3 = 33 clusters requested) on 3 of 20 splits, killing the whole split each time.

    The ingredient is duplicate rows, and they come from the FEATURE SET rather than the block
    size. walking keeps 46 watch-accelerometer columns, so a block whose watch data is missing
    has every column median-imputed and lands on exactly the same point as every other such
    block. Measured on split 0, the median participant has 491 distinct rows out of 521 at W=5
    and 166 of 176 at W=15, with two participants below 33 distinct points outright; the
    124-feature targets (sleeping, computer_work) have NO duplicate blocks at all, because the
    phone sensors are effectively always present. So this is latent for any watch-only target
    and dormant, not absent, for the others.

THE FIX

    Three lines: clear ``cluster_id`` each iteration and skip the cross-off when the fallback
    branch ran. Everything else is upstream's code verbatim, so the arm stays TypiClust rather
    than quietly degrading to random -- which is the reason this is a patch and not a
    try/except around the call site.

    The body is a COPY, so it can go stale. ``apply()`` therefore refuses to patch a skactiveml
    whose version it was not written against unless ``force=True``: a silently stale copy of a
    query strategy is worse than the crash it fixes.
"""
from copy import deepcopy
from inspect import signature

import numpy as np

PATCHED_VERSION = "1.0.1"
_applied = False


def _query(self, X, y, candidates=None, batch_size=1, return_utilities=False):
    """upstream TypiClust.query, with `cluster_id` guarded. See this module's docstring."""
    from skactiveml.pool._typi_clust import _typicality
    from skactiveml.utils import check_scalar, labeled_indices, rand_argmax

    X, y, candidates, batch_size, return_utilities = self._validate_data(
        X, y, candidates, batch_size, return_utilities, reset=True
    )
    _, mapping = self._transform_candidates(candidates, X, y, enforce_mapping=True)

    check_scalar(self.k, "k", target_type=int, min_val=1)
    if not (isinstance(self.cluster_algo_dict, dict) or self.cluster_algo_dict is None):
        raise TypeError(
            "Please pass a dictionary with corresponding parameter name "
            "and value in the `init` function."
        )
    cluster_algo_dict = (
        {} if self.cluster_algo_dict is None else self.cluster_algo_dict.copy()
    )
    if not isinstance(self.n_cluster_param_name, str):
        raise TypeError("`n_cluster_param_name` supports only string.")

    labeled_sample_indices = labeled_indices(y, missing_label=self.missing_label)
    n_clusters = len(labeled_sample_indices) + batch_size
    cluster_algo_dict[self.n_cluster_param_name] = n_clusters

    cluster_algo_sig = signature(self.cluster_algo.__init__).parameters
    algo_has_seed = "random_state" in cluster_algo_sig
    dict_lacks_seed = "random_state" not in cluster_algo_dict
    if self.random_state is not None and algo_has_seed and dict_lacks_seed:
        cluster_algo_dict["random_state"] = deepcopy(self.random_state)

    cluster_obj = self.cluster_algo(**cluster_algo_dict)
    cluster_labels = cluster_obj.fit_predict(X)

    cluster_sizes = np.zeros(n_clusters)
    cluster_ids, cluster_ids_sizes = np.unique(cluster_labels, return_counts=True)
    cluster_sizes[cluster_ids] = cluster_ids_sizes
    covered_cluster = np.unique([cluster_labels[i] for i in labeled_sample_indices])
    if len(covered_cluster) > 0:
        cluster_sizes[covered_cluster] = 0

    utilities = np.full(shape=(batch_size, X.shape[0]), fill_value=np.nan)
    query_indices = []
    for i in range(batch_size):
        cluster_id = None                                    # <-- fix
        if cluster_sizes.max() == 0:
            typicality = np.ones(len(X))
        else:
            cluster_id = rand_argmax(cluster_sizes, random_state=self.random_state_)
            is_cluster = cluster_labels == cluster_id
            uncovered_samples_mapping = np.where(is_cluster)[0]
            typicality = _typicality(X, uncovered_samples_mapping, self.k)
        utilities[i, mapping] = typicality[mapping]
        utilities[i, query_indices] = np.nan
        idx = rand_argmax(typicality[mapping], random_state=self.random_state_)
        idx = mapping[idx[0]]
        query_indices = np.append(query_indices, [idx]).astype(int)
        if cluster_id is not None:                           # <-- fix
            cluster_sizes[cluster_id] = 0

    return (query_indices, utilities) if return_utilities else query_indices


def apply(force=False, verbose=False):
    """Install the fix on skactiveml.pool.TypiClust. -> True if it was applied.

    Idempotent, so every entry point may call it without coordinating. Returns False, and
    leaves the library alone, on a version this copy was not taken from.
    """
    global _applied
    if _applied:
        return True
    import skactiveml
    from skactiveml.pool import TypiClust

    if skactiveml.__version__ != PATCHED_VERSION and not force:
        print(f"skactiveml_patch: installed skactiveml is {skactiveml.__version__}, this "
              f"patch was written against {PATCHED_VERSION} -- NOT patching. Check whether "
              f"the upstream bug is fixed; pass force=True to patch anyway.")
        return False
    TypiClust.query = _query
    _applied = True
    if verbose:
        print(f"skactiveml_patch: TypiClust.query patched (skactiveml "
              f"{skactiveml.__version__})")
    return True


if __name__ == "__main__":
    # Reproduce the crash and show the fix, without needing the dataset: a pool whose points
    # are duplicated so KMeans cannot make more clusters than there are distinct values, with
    # every cluster already carrying a label.
    from sklearn.cluster import KMeans                                  # noqa: F401
    from skactiveml.pool import TypiClust

    rng = np.random.default_rng(0)
    base = rng.normal(size=(6, 4))
    X = np.repeat(base, 5, axis=0)                 # 30 rows, 6 distinct points
    y = np.full(len(X), np.nan)
    y[::5] = 0.0                                   # one label inside every distinct point
    y[0] = 1.0

    for label, patched in (("unpatched", False), ("patched", True)):
        if patched:
            apply(verbose=True)
        qs = TypiClust(random_state=0, k=5)
        try:
            idx = qs.query(X=X, y=y, batch_size=3)
            print(f"  {label}: query returned {np.asarray(idx)}")
        except UnboundLocalError as e:
            print(f"  {label}: UnboundLocalError: {e}")
