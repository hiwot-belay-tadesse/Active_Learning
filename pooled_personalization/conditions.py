"""The four training-set conditions, one function each, plus the two source-label variants.

A condition answers one question only: *which other participants' labels join the target's own?*
It returns a list of source uuids. How many labels each of those sources then contributes is the
separate "variant" axis.

Every one of these is decided before any score is seen: the neighbour counts (3, 5, 10) are all
reported side by side and none is selected afterwards.
"""
import numpy as np
import pandas as pd

CONDITIONS = ("A_individual", "B_shared", "C_similar", "D_random")
N_VALUES = (3, 5, 10)
MAIN_N = 5
VARIANTS = ("matched", "full")


def load_distance(path):
    """Participant-by-participant distance matrix, symmetrised, diagonal set to NaN.

    Computed from unlabelled features elsewhere (stream/similarity.py); nothing here recomputes
    or rescales it, and the same matrix is used for every sensor setting, as the protocol fixes.
    """
    D = pd.read_csv(path, index_col=0)
    D.index = D.index.astype(str)
    D.columns = D.columns.astype(str)
    A = D.to_numpy(float)
    A = np.where(np.isfinite(A), A, np.nan)
    A = np.nanmean(np.stack([A, A.T]), axis=0)       # symmetrise; NaN only if both sides missing
    np.fill_diagonal(A, np.nan)
    return pd.DataFrame(A, index=D.index, columns=D.columns)


def cond_A_individual(target, sources, **_):
    """Nothing but the target's own queried labels."""
    return []


def cond_B_shared(target, sources, **_):
    """Every other participant who has usable data for this sensor setting."""
    return [u for u in sources if u != target]


def cond_C_similar(target, sources, D=None, n=MAIN_N, **_):
    """The n participants nearest the target in the distance matrix.

    Candidates are restricted to participants usable for the current sensor setting, and a pair
    whose distance is missing is not rankable, so it is dropped rather than treated as far away.
    """
    cand = [u for u in sources if u != target and u in D.columns]
    if target not in D.index:
        return []
    d = D.loc[target, cand].astype(float)
    d = d[np.isfinite(d.to_numpy())]
    return list(d.sort_values(kind="stable").index[:n])


def cond_D_random(target, sources, n=MAIN_N, rng=None, **_):
    """n other participants chosen uniformly at random -- redrawn per seed.

    The control for C: same number of donors, same number of labels, chosen without similarity.
    """
    cand = [u for u in sources if u != target]
    if not cand:
        return []
    k = min(n, len(cand))
    return list(np.asarray(cand)[rng.choice(len(cand), size=k, replace=False)])


COND_FN = {"A_individual": cond_A_individual, "B_shared": cond_B_shared,
           "C_similar": cond_C_similar, "D_random": cond_D_random}


def configs():
    """The 15 (condition, n, variant) combinations the protocol asks for, in a fixed order.

    A has no donors so neither axis applies; B has donors but no neighbour count; C and D get
    all three neighbour counts crossed with both variants.
    """
    out = [("A_individual", 0, "none")]
    for v in VARIANTS:
        out.append(("B_shared", 0, v))
    for c in ("C_similar", "D_random"):
        for n in N_VALUES:
            for v in VARIANTS:
                out.append((c, n, v))
    return out


def donors(condition, target, sources, D, n, rng):
    return COND_FN[condition](target, sources, D=D, n=n, rng=rng)
