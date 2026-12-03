"""Frozen fixed effects + one per-target deviation, as a new AL model option.

    python frozen_fe_al.py --self_test                       # synthetic; writes nothing
    python frozen_fe_al.py --methods random --splits 1 --max_targets 2
    python frozen_fe_al.py --label_rule pooled --pool cohort --methods coreset typiclust random \
        --splits 20 --resume
    python frozen_fe_al.py --label_rule own --pool personal --methods random --splits 20
    python frozen_fe_al.py --n_slopes 0                      # every feature a random slope

The model
---------
    logit P(y_ij = 1) = o_ij + w~_ij' b,      o_ij = [1, x_ij]' beta_hat

with ``x`` the fixed-effect features and ``w`` the random-effect features, ``w~ = (1, w)``,
built through the same :func:`utility.vc_formulas` the existing mixed model uses so the two
cannot drift apart in how the model is specified.

``w`` is the ``--n_slopes`` features whose effect varies most between participants, five by
default, chosen by :func:`utility.select_slopes` -- the repo's own convention, so ``w~`` is six
columns wide and ``b`` is a 6-vector. Two things follow from that choice. ``select_slopes`` is
fitted on the split's FULL training labels, the target's included, which stage 1 itself is not,
so the random-effect STRUCTURE (never its values) is picked with information an AL run would
not have; it is fixed before round 1, so it cannot favour one acquisition over another, and it
is the same caveat ``main.py`` and ``frozen_mixed_al.py`` already carry. And it is a departure
from the specification, which gives every feature a slope: ``--n_slopes 0`` does that literally
and avoids the leak entirely, at the price of a 124-variance-component stage 1 fitted once per
target per split (~860 times in a 20-split run; the 5-slope fit alone measures 16-22 s).

The initial labelled set is the COHORT's (``--seed_source cohort``, the default):
``--n_seed_per_person`` blocks from every participant, the target among them, drawn from
distinct days where they have them -- 2 x 43 = 86 labels on a 43-participant split, of which 2
are the target's own. ``main.initial_labels`` draws it, unchanged, so it is the same recipe
``main.py --seed_source cohort`` uses. No class balance is imposed: at a cohort-wide positive
rate both classes arrive on their own, and forcing a positive per participant would inflate the
seed's base rate above the real one.

STAGE 1, before the AL loop and never again: fit ``BinomialBayesMixedGLM`` -- same exog /
exog_vc / ident construction as :func:`utility.fit_mixed`, via the same
:func:`utility.vc_formulas` -- on training rows only, and keep

    beta_hat = res.fe_mean                 the frozen fixed effects, intercept first
    sd_hat   = exp(res.vcp_mean)           one prior SD per column of w~, intercept first

``--stage1_cohort`` chooses whose rows those are, and it is the one setting that changes what
the frozen population MEANS:

    loo   every participant EXCEPT the target -- the specification. One fit per target, so a
          split pays for 43 of them. ``o`` is a genuinely out-of-person offset: nothing the
          target ever did is in it.
    all   the whole cohort, the TARGET INCLUDED. ``beta_hat`` and ``sd_hat`` are then literally
          the same function for every target, and the fit happens ONCE per split instead of 43
          times. The target's own TRAINING labels are in the population, though -- no test row
          is, so this is not test leakage, but round 0 already knows something about the target
          that the AL budget never bought, and the curve reads as "given a population fitted on
          everyone, what does buying labels add" rather than "...on everyone else".

Worth knowing before choosing: on computer_work split 0 the leave-one-out withholds a median of
249 rows out of 10913 -- 2.3% of the pool -- so the 43 ``loo`` populations differ only slightly
from each other and from the ``all`` one. The ``all`` variant buys a 43x cheaper stage 1 and an
offset that is exactly comparable across targets; it pays for that with a population that is no
longer label-clean with respect to the target.

Both are read out BY NAME (``fep_names`` / ``vcp_names``), never by position -- statsmodels
orders its parameters by the formula it parsed and not by the dict it was handed, and on this
data ``vcp_names`` really does come back as ``['person', 'slope_f103', 'slope_f102',
'slope_f99', 'slope_f111', 'slope_f101']`` for a ``slope_idx`` in a different order. Reading
``vcp_mean`` positionally would silently put one feature's prior SD on another's coefficient.

STAGE 2, every round: refit ``b`` FROM ZERO on the round's labelled set by minimising

    sum_{(i,j) in L} [ logaddexp(0, eta_ij) - y_ij eta_ij ]  +  0.5 sum_k (b_k / sd_hat_k)^2

with ``eta = o + w~ b``, by ``scipy.optimize.minimize(method="BFGS")`` with the analytic
gradient ``w~'(p - y) + b / sd_hat^2``. An empty labelled set returns ``b = 0`` exactly.

What ``--label_rule`` changes, and why the file exists
-----------------------------------------------------
``b`` is ONE vector -- the target's deviation from the frozen population -- not one per
participant. So the sum above has to be told whose labels count:

    pooled   every row in L_r, whoever owns it. Another participant's label moves the TARGET's
             deviation directly, as if it were the target's own. This is the new variant.
    own      the target's rows only. The standard rule: a label bought from someone else is
             paid for and then ignored by the fit.

Queries come from the configured pool in both cases (``--pool``), so the pair isolates the
label rule and nothing else: same seed set, same acquisition stream, same frozen population,
same test rows. ``own`` is the control that says how much of ``pooled``'s curve is the pooling
and how much is just the budget.

With the cohort seed the two rules differ from round 0 -- ``pooled`` fits on all 86 seed labels
where ``own`` fits on the target's 2 -- for every pool. Under ``--seed_source self`` and
``--pool personal`` together they would instead be the same experiment, every label being the
target's own, and the banner says so rather than letting a duplicate run look like a result.

This is a new file rather than a flag in ``main.py`` because the frozen population has to
survive the whole run: ``main.py`` builds a fresh :class:`utility.MixedEffectsClassifier` every
round and refits everything on the labels so far, which is right for that model and wrong for
this one. Acquisition and scoring are imported, not reimplemented -- strategies from
``main.build_strategy``, seeds from ``main.initial_labels``, metrics from ``utility`` -- so no
existing model, result or data split is touched.

``--pool personal`` confines every strategy to the target's own rows exactly as
``personal_al.py`` does, by handing it the sub-matrix rather than a candidate list: CoreSet's
covering set, TypiClust's clusters and ProbCover's radius are then computed INSIDE the
participant, which is what makes the two pools comparable designs rather than one design with
a filter on the end.

The one deviation from the specification, measured and deliberate
-----------------------------------------------------------------
**Stage 1 fits with ``fit_vb``, not ``fit_map``.** The specification names the model but not the
fit, and ``utility.fit_mixed`` -- the existing model's call -- uses ``fit_map``. On this data
``fit_map`` cannot supply the ``sd_hat`` stage 2 needs: it returns EVERY random effect at
exactly 0.0 and every variance component at the same ~2e-5, at every labelled-set size tried.
Measured on computer_work split 0, 5 slopes, fe_p=1.0 vcp_p=0.5, random rows:

    n=33 rows    sd_hat = 5.2e-3 (all six terms identical),  max |u| = 0.0
    n=200        sd_hat = 4.5e-5 (all six identical),        max |u| = 0.0
    n=1000       sd_hat = 2.1e-5 (all six identical),        max |u| = 0.0
    n=10682      sd_hat = [2.1e-5, 0.905, 1.127, 0.464, 0.571, 0.777], max |u| = 0.0
    fit_vb, same 10682 rows: sd_hat = [0.582, 1.256, 1.399, 0.812, 0.903, 1.011]

That is the joint-mode degeneracy of a variance component: the mode of the joint posterior over
(random effects, variances) sits at u = 0, sigma -> 0, where the ``log sigma`` term falls
without bound. It is not a bug in ``fit_map`` -- on a 10-participant synthetic set with a
sigma=1.5 random intercept it recovers sd = 1.15 -- it is what ``fit_map`` does once 124 fixed
effects can fit each participant well enough that the random effects are not needed.

Stage 2 divides by ``sd_hat``, so a 2e-5 intercept SD does not merely weaken the deviation, it
pins ``b_0`` to zero and the per-target intercept shift -- the whole point of the model -- never
happens. ``--stage1_fit vb`` is therefore the default and ``--stage1_fit map`` runs the literal
existing-model call; ``SD_FLOOR`` keeps either from dividing by zero. Worth knowing when reading
``main.py``'s runs too: its estimator is the ``fit_map`` one, and a collapsed ``vc_mean`` there
means its predictions carry no participant-specific term at all.

Outputs, in the run folder
--------------------------
``results/<target>/frozen_fe/<target>_w<W>_<methods>_r<R>x<B>_s<slopes>_<rule>-<pool>_seed-<src>[_s1-all]/``

    per_round_split<k>.csv   main.py's schema + a `model` column (frozen_fe_pooled/_own),
                             label_rule, pool, stage1_cohort, n_used, n_own_labeled,
                             n_persons_labeled, n_stage1, n_persons_stage1, b_int, b_norm
    queries_split<k>.csv     main.py's schema: every bought row and whose it was
    analysis/reference_auroc_split<k>.csv   `frozen_fe_full`, the matched ceiling

``frozen_fe_full`` is this same model given every label the configuration could ever buy -- the
same frozen population, stage 2 over the reachable pool under the same label rule -- so the
vertical distance to it reads as budget alone. Under ``--pool personal`` the reachable pool is
the target's own rows plus the seed, not the cohort's, because the acquisition could never have
reached further. It is an asymptote, not a bound: a curve may cross it where a subset of labels
happens to suit the held-out days better than all of them.

Checks
------
``--self_test`` runs the specification's five tests (see :func:`self_test`); every round of a
real run also calls :func:`assert_no_test_leak`, which compares row CONTENT rather than indices,
so a duplicated row landing on both sides of a split would be caught as well.
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from frozen_mixed_al import cohort_seed
from load_data import get_target, load
from main import build_strategy, initial_labels
from paths import (analysis_path, done_splits, run_dir, split_files, update_index,
                   write_config)
from preprocess_data import Split, canonical_ids, prepare_one
from utility import (attach_person, balanced_accuracy, block_days, feature_names, frame,
                     scores, select_slopes, vc_formulas)

try:                                     # the model works without scikit-activeml installed
    from skactiveml.base import SkactivemlClassifier
    from skactiveml.utils import MISSING_LABEL, is_labeled
except ImportError:                                                        # pragma: no cover
    SkactivemlClassifier, MISSING_LABEL = object, np.nan

    def is_labeled(y, missing_label=np.nan):
        return ~np.isnan(np.asarray(y, dtype=float))

SD_FLOOR = 1e-3        # stage 2 divides by sd_hat; see the docstring's deviation note
FE_P, VCP_P = 1.0, 0.5  # the repo's priors, not statsmodels' (fe_p=2, vcp_p=1)
BFGS_OPTS = dict(gtol=1e-8, maxiter=500)
METHODS = ("coreset", "typiclust", "probcover", "uncertainty", "random")
LABEL_RULES = ("pooled", "own")
POOLS = ("cohort", "personal")
# main.py's `laplace*` arms are NOT offered: they read the full mixed model's Laplace posterior
# off `clf.res_` (a statsmodels BayesMixedGLMResults; see laplace_variance.py). This estimator
# has no such object -- its posterior is 1+n_slopes dimensional and shared, not one joint
# covariance over every participant's random effects -- and offering the name with different
# algebra behind it would silently make two runs incomparable.


def model_name(label_rule):
    """The spec's model name for one label rule."""
    return f"frozen_fe_{label_rule}"


# =========================================================== stage 1: the frozen population
class Population:
    """The frozen half: ``beta_hat`` and ``sd_hat``, plus the random-effect column choice.

    Attributes
    ----------
    beta_hat    (1 + n_feat,) intercept first, aligned with ``[1, x]``
    sd_hat      (1 + n_slopes,) intercept first, aligned with the columns of ``w~``
    slope_idx   feature indices forming ``w``
    terms       names for ``sd_hat``'s entries, for the log
    n_fit       rows stage 1 was fitted on
    n_persons   participants stage 1 saw (the target is NOT one of them)
    failed      the stage-1 fit raised, or returned something non-finite
    """

    def __init__(self, beta_hat, sd_hat, slope_idx, terms, n_fit=0, n_persons=0,
                 failed=False, note=""):
        self.beta_hat = np.asarray(beta_hat, float)
        self.sd_hat = np.maximum(np.asarray(sd_hat, float), SD_FLOOR)
        self.slope_idx = tuple(int(k) for k in slope_idx)
        self.terms = list(terms)
        self.n_fit, self.n_persons = int(n_fit), int(n_persons)
        self.failed, self.note = bool(failed), str(note)
        assert len(self.sd_hat) == 1 + len(self.slope_idx), (
            f"sd_hat has {len(self.sd_hat)} entries for a w~ of width "
            f"{1 + len(self.slope_idx)}")

    def __repr__(self):
        return (f"<Population {len(self.beta_hat)} frozen fixed effects, sd_hat="
                f"{np.array2string(self.sd_hat, precision=3)}, {self.n_fit} rows from "
                f"{self.n_persons} participants{', FAILED' if self.failed else ''}>")

    def offset(self, Z):
        """``o = [1, x] beta_hat``. Frozen after stage 1, so this is a pure function of Z.

        Recomputed rather than carried as a stored column: the two are the same number by
        construction, and a recomputation cannot be misaligned with the rows it is handed.
        """
        Z = np.asarray(Z, float)
        return self.beta_hat[0] + Z @ self.beta_hat[1:]

    def design(self, Z):
        """``w~ = (1, w)``: a column of ones, then the random-effect features."""
        Z = np.asarray(Z, float)
        ones = np.ones((len(Z), 1))
        return np.hstack([ones, Z[:, list(self.slope_idx)]]) if self.slope_idx else ones


def term_names(slope_idx, cols=None):
    """``sd_hat``'s labels: the intercept, then one per random-effect feature."""
    return ["int"] + [(cols[k] if cols is not None else f"f{k}") for k in slope_idx]


def stage1(Z, y, pid, slope_idx, how="vb", fe_p=FE_P, vcp_p=VCP_P, cols=None, verbose=False):
    """Stage 1 on the rows it is given -- the CALLER excludes the target. -> :class:`Population`.

    ``how`` is ``"vb"`` (the default; see the module docstring's deviation note) or ``"map"``,
    which is ``utility.fit_mixed``'s literal call.
    """
    Z = np.asarray(Z, float)
    feats = feature_names(Z.shape[1])
    terms = term_names(slope_idx, cols)
    keys = ["person"] + [f"slope_f{k}" for k in slope_idx]        # utility.vc_formulas' keys
    n_persons = len(set(map(str, pid)))
    df = frame(Z, y, np.asarray(pid, dtype=object))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = BinomialBayesMixedGLM.from_formula(
                "y ~ " + " + ".join(feats), vc_formulas(list(slope_idx)), df,
                vcp_p=vcp_p, fe_p=fe_p)
            res = mod.fit_vb(verbose=False) if how == "vb" else mod.fit_map()
    except Exception as e:                                        # pragma: no cover
        return Population(np.zeros(1 + Z.shape[1]), np.ones(len(terms)), slope_idx, terms,
                          n_fit=len(y), n_persons=n_persons, failed=True,
                          note=f"{type(e).__name__}: {e}")

    # By NAME, never by position -- see the module docstring.
    fe = dict(zip(list(res.model.fep_names), np.asarray(res.fe_mean, float)))
    vcp = dict(zip(list(res.model.vcp_names), np.asarray(res.vcp_mean, float)))
    missing = ([k for k in keys if k not in vcp]
               + [f for f in ["Intercept"] + feats if f not in fe])
    if missing:                                                   # pragma: no cover
        raise RuntimeError(f"statsmodels named its parameters unexpectedly; missing "
                           f"{missing[:4]} from fep_names={list(fe)[:4]}... "
                           f"vcp_names={list(vcp)}")
    beta_hat = np.array([fe["Intercept"]] + [fe[f] for f in feats])
    sd_raw = np.exp(np.array([vcp[k] for k in keys]))
    assert len(sd_raw) == 1 + len(slope_idx), \
        f"exp(vcp_mean) gave {len(sd_raw)} SDs for a w~ of width {1 + len(slope_idx)}"

    bad = not (np.all(np.isfinite(beta_hat)) and np.all(np.isfinite(sd_raw)))
    note = ""
    if bad:
        note = "stage-1 fit returned non-finite parameters"
    elif sd_raw.min() < SD_FLOOR:
        note = (f"stage-1 sd_hat reached {sd_raw.min():.3g} on term "
                f"{terms[int(np.argmin(sd_raw))]!r} -- floored at {SD_FLOOR:g}; with "
                f"--stage1_fit map this is the expected collapse, see the module docstring")
    elif sd_raw.max() > 1e3:
        note = f"stage-1 sd_hat reached {sd_raw.max():.3g} -- the fit may be running away"
    if verbose and note:
        print(f"    stage 1: {note}", flush=True)
    return Population(beta_hat, sd_raw, slope_idx, terms, n_fit=len(y), n_persons=n_persons,
                      failed=bad, note=note)


def stage1_for_target(sp, uuid, slope_idx, args, cols=None, verbose=False):
    """``--stage1_cohort loo``: stage 1 on every OTHER participant. -> :class:`Population`.

    The target is excluded completely -- not just its test days, its training rows too, which is
    what the specification asks for and what makes ``o`` a genuinely out-of-person offset.
    ``sp.Z`` holds training rows only (``preprocess_data.build_pool``), so no test row of any
    participant can enter here.

    One fit PER TARGET, so a split pays for ``len(sp.users)`` of them. On computer_work split 0
    that withholds a median of 249 rows out of 10913 -- 2.3% of the pool -- so the 43 populations
    differ only slightly from each other and from the shared one.
    """
    keep = sp.owner != uuid
    assert keep.sum() > 0 and keep.sum() < len(sp.y), \
        f"stage 1 kept {keep.sum()} of {len(sp.y)} rows excluding {sp.ids.get(uuid, uuid)}"
    return stage1(sp.Z[keep], sp.y[keep], sp.pid[keep], slope_idx, how=args.stage1_fit,
                  fe_p=args.fe_p, vcp_p=args.vcp_p, cols=cols, verbose=verbose)


def stage1_on_seed(sp, seed_rows, slope_idx, args, cols=None, verbose=False):
    """``--stage1_cohort seed``: stage 1 on the SEED LABELS ONLY. -> :class:`Population`.

    The frozen part is fitted on exactly the labels the experiment has paid for at round 0 --
    under ``--seed_source cohort_balanced`` that is one positive and one negative from every
    participant, 2 x 43 = 86 rows -- and nothing else. Then it is frozen, and every later round
    moves only ``b``.

    This is the design in which the AL budget is the ONLY thing that separates the arms.
    ``all`` fits ``o`` on ~11,000 labels including the target's own, so round 0 already predicts
    the target well and 30 more labels cannot add much; ``loo`` fits it on ~10,700 labels of the
    other 42, which is weaker but still far more information than the loop ever buys. Here the
    offset knows exactly what the seed knows.

    The cost, and it is severe enough to state plainly: 86 rows for 125 fixed effects. The
    model is underdetermined by a factor of about 1.5, so ``beta_hat`` is dominated by the
    ``fe_p`` prior and the variance components rest on two rows per participant. Expect a weak,
    shrunken offset -- that is the intended consequence (it leaves something for ``b`` to do),
    but it also means ``o`` is a much noisier quantity than under ``all`` or ``loo``, and the
    recorded ``n_stage1`` is what to check when reading these curves against those.

    One fit PER TARGET, because the seed draw is per target (``run_target``'s rng is keyed by
    participant), so the 43 offsets in a split differ. It is cheap: 86 rows rather than 11,000.
    """
    assert len(seed_rows), "stage1_cohort=seed needs a non-empty seed set"
    rows = np.asarray(seed_rows, dtype=int)
    return stage1(sp.Z[rows], sp.y[rows], sp.pid[rows], slope_idx, how=args.stage1_fit,
                  fe_p=args.fe_p, vcp_p=args.vcp_p, cols=cols, verbose=verbose)


def stage1_shared(sp, slope_idx, args, cols=None, verbose=False):
    """``--stage1_cohort all``: stage 1 on the WHOLE cohort, the target included.

    -> ONE :class:`Population` that every target in the split then shares, so ``o`` and
    ``sd_hat`` are literally the same function for everybody and the only thing that differs
    between targets is ``b``. Fitted once per split rather than once per target, which is where
    the ~43x saving comes from.

    What it costs, and it is not nothing: the target's own TRAINING labels are in ``beta_hat``.
    No test row is (``sp.Z`` is the training matrix), so this does not inflate the score the way
    test leakage would -- but round 0 already knows something about the target that the AL
    budget never paid for, and the curve has to be read as "given a population fitted on
    everyone, what does buying labels add" rather than "...on everyone else". It is a departure
    from the specification's stage 1, which says all participants EXCEPT the target.
    """
    return stage1(sp.Z, sp.y, sp.pid, slope_idx, how=args.stage1_fit,
                  fe_p=args.fe_p, vcp_p=args.vcp_p, cols=cols, verbose=verbose)


# ==================================================================== stage 2: the deviation
def objective(b, Wt, y, o, sd):
    """The specification's penalised negative log-likelihood, and its analytic gradient.

    -> (value, gradient). One function for both so BFGS never evaluates them at different b.
    """
    b = np.asarray(b, float)
    eta = o + Wt @ b
    prec = 1.0 / (sd * sd)
    f = float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * np.sum(prec * b * b))
    g = Wt.T @ (expit(eta) - y) + prec * b
    return f, g


def stage2(Wt, y, o, sd, b0=None):
    """Refit ``b`` FROM ZERO by BFGS with the analytic gradient. -> b.

    ``b0`` exists only for the self-test's finite-difference check: a real round always starts
    at zero, as the specification requires, and the objective is strictly convex so the
    minimiser does not depend on where the search began.

    An empty labelled set returns exactly zeros -- which is also the minimiser of the remaining
    prior term, so the special case agrees with the general one rather than overriding it.
    """
    Wt = np.atleast_2d(np.asarray(Wt, float))
    k = Wt.shape[1]
    y = np.asarray(y, float)
    if len(y) == 0:
        return np.zeros(k)
    o = np.asarray(o, float)
    sd = np.asarray(sd, float)
    res = minimize(objective, np.zeros(k) if b0 is None else np.asarray(b0, float),
                   args=(Wt, y, o, sd), method="BFGS", jac=True, options=dict(BFGS_OPTS))
    b = np.asarray(res.x, float)
    if not np.all(np.isfinite(b)):                                # pragma: no cover
        return np.zeros(k)
    return b


class FrozenFE(SkactivemlClassifier):
    """The frozen-population model behind scikit-activeml's classifier interface.

    ``X`` carries the participant code as its LAST column (:func:`utility.attach_person`), the
    same convention as :class:`utility.MixedEffectsClassifier`, so a strategy wanting an
    estimator can be handed this one unchanged -- and an acquisition function must be given the
    features WITHOUT that column.

    The person code does NOT enter the prediction: ``b`` is shared, so
    ``decision_function`` is a pure function of the features. It is carried anyway because
    ``fit`` needs it: ``label_rule="own"`` has to know which labelled rows are the target's.

    Unlike :class:`utility.MixedEffectsClassifier` this estimator holds state that matters --
    the frozen population -- so the loop keeps ONE per (target, method) and refits it each
    round rather than constructing a fresh one.
    """

    def __init__(self, population, persons, target, label_rule="pooled", classes=None,
                 missing_label=MISSING_LABEL, cost_matrix=None, random_state=None):
        super().__init__(classes=classes, missing_label=missing_label,
                         cost_matrix=cost_matrix, random_state=random_state)
        # stored verbatim: sklearn's clone() requires get_params() to return what was passed
        self.population = population
        self.persons = persons
        self.target = target
        self.label_rule = label_rule

    def _split(self, X):
        X = np.asarray(X, float)
        persons = list(self.persons)
        return X[:, :-1], np.array([persons[int(c)] for c in X[:, -1]], dtype=object)

    def fit(self, X, y, sample_weight=None):
        pop = self.population
        Z, person = self._split(X)
        y = np.asarray(y, float)
        lab = is_labeled(y, missing_label=self.missing_label)
        if self.label_rule == "own":
            # The label rule, in one line: a row bought from somebody else is paid for and then
            # left out of the fit. Nothing upstream changes -- the query still saw it.
            lab = lab & (person == self.target)
        elif self.label_rule != "pooled":                         # pragma: no cover
            raise ValueError(f"label_rule must be one of {LABEL_RULES}, got "
                             f"{self.label_rule!r}")
        self.classes_ = np.array([0.0, 1.0]) if self.classes is None else np.asarray(self.classes)
        self.n_features_in_ = X.shape[1]
        self.fit_failed_ = bool(pop.failed)
        self.base_rate_ = float(y[lab].mean()) if lab.any() else 0.5
        self.n_used_ = int(lab.sum())
        self.n_persons_used_ = int(len(set(person[lab])))
        self.b_ = stage2(pop.design(Z[lab]), y[lab], pop.offset(Z[lab]), pop.sd_hat)
        return self

    def decision_function(self, X):
        """``o + w~ b``. The linear predictor, which is what AUROC should be computed on."""
        pop = self.population
        Z, _ = self._split(X)
        b = getattr(self, "b_", None)
        if b is None:                                             # pragma: no cover
            b = np.zeros(1 + len(pop.slope_idx))
        return pop.offset(Z) + pop.design(Z) @ b

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(float)


# ================================================================================ the ceiling
def reachable_rows(sp, uuid, seed_rows, pool):
    """Every row the acquisition could ever buy under this pool. -> sorted index array.

    ``cohort`` is the whole training pool; ``personal`` is the target's own rows plus the seed,
    because a cohort seed hands over rows the personal acquisition itself could not reach and
    the ceiling has to include what the curve actually started from.
    """
    if pool == "cohort":
        return np.arange(len(sp.y))
    return np.unique(np.concatenate([sp.rows_of(uuid), np.asarray(seed_rows, dtype=int)]))


def frozen_fe_full_row(sp, uuid, pop, args, split_id, seed_rows=()):
    """-> one ``frozen_fe_full`` row: this model with every reachable label. See the docstring."""
    rows = reachable_rows(sp, uuid, seed_rows, args.pool)
    if args.label_rule == "own":
        rows = rows[sp.owner[rows] == uuid]
    b = stage2(pop.design(sp.Z[rows]), sp.y[rows], pop.offset(sp.Z[rows]), pop.sd_hat)
    Zte, yte = sp.test_of(uuid)
    logit = pop.offset(Zte) + pop.design(Zte) @ b
    auroc, auprc = scores(yte, logit)
    return dict(split=split_id, target=sp.ids[uuid], model="frozen_fe_full",
                label_rule=args.label_rule, pool=args.pool,
                stage1_cohort=args.stage1_cohort,
                auroc=auroc, auprc=auprc, bal_acc=balanced_accuracy(yte, logit),
                n_test=int(len(yte)), n_pos_test=int(np.sum(yte == 1)),
                n_labeled=int(len(rows)), n_own_labeled=int(np.sum(sp.owner[rows] == uuid)),
                n_persons_labeled=int(len(set(sp.owner[rows]))),
                n_stage1=int(pop.n_fit), n_persons_stage1=int(pop.n_persons),
                b_int=float(b[0]), b_norm=float(np.linalg.norm(b)),
                fit_failed=bool(pop.failed), n_seed=int(len(seed_rows)))


# ============================================================================== the seed set
def seed_for_target(sp, uuid, own, days_of, tr_day, rng, args):
    """The rows already labelled when round 1 begins. -> (rows, flagged, skipped).

    ``--seed_source cohort_balanced`` (the default) is ONE POSITIVE AND ONE NEGATIVE from EVERY
    participant, the target included: ``frozen_mixed_al.cohort_seed``, imported rather than
    reimplemented, which draws through ``utility.seed_set`` so the two picks land on distinct
    DAYS where the participant has them. ``--n_seed_per_class`` scales it; 1 gives the 2 x 43 =
    86-label seed.

    Why balance rather than ``cohort``'s free draw: stage 2 fits ``b`` on the seed alone at
    round 0, and a participant contributing two negatives contributes nothing a logistic fit can
    use. Guaranteeing one of each makes round 0 identified for every participant and the same
    size for every target, so the curves start comparable.

    The cost is that a participant with no positive block at all CANNOT contribute, and
    ``cohort_seed`` names them in ``skipped`` rather than letting the seed quietly shrink. That
    count is logged as ``n_skipped_seed``.

    The other two sources are ``main.initial_labels``, unchanged: ``cohort`` takes
    ``n_seed_per_person`` blocks from everyone with no class balance imposed, and ``self`` takes
    ``n_seed`` of the target's own days.
    """
    if args.seed_source == "cohort_balanced":
        rows, skipped = cohort_seed(sp, days_of, rng, args.n_seed_per_class)
        return rows, False, skipped
    rows, flagged = initial_labels(sp, uuid, own, tr_day, rng, args)
    return rows, flagged, []


# =================================================================================== the loop
def assert_no_test_rows_in_pool(sp):
    """NO participant's test row is anywhere in the training pool. Raises AssertionError if so.

    The specification's second stage-1 sentence -- "never include any participant's test data"
    -- stated as a check rather than left as a property of the construction. With
    ``--stage1_cohort all`` stage 1 sees the WHOLE of ``sp.Z``, so "which rows are in it" stops
    being a per-target question and this is the assertion that covers it: one pass over every
    participant's test matrix against the pooled training rows, run once per split.

    Structurally it cannot fail -- ``build_pool`` stacks the day split's TRAIN side into
    ``sp.Z`` and keeps each test side in ``sp.Zte`` -- so what this really guards is an upstream
    change to the split that quietly lets a test day through. Compares row CONTENT, so a
    duplicated row landing on both sides would be caught too.
    """
    pool = {np.ascontiguousarray(r, float).tobytes() for r in sp.Z}
    for u in sp.users:
        Zte, _ = sp.test_of(u)
        bad = [i for i, r in enumerate(Zte)
               if np.ascontiguousarray(r, float).tobytes() in pool]
        assert not bad, (f"{len(bad)} test row(s) of {sp.ids.get(u, u)} are also in the "
                         f"training pool stage 1 fits on: {bad[:5]}")


def assert_no_test_leak(sp, uuid, rows, test_keys):
    """No labelled window is one of the target's test windows. Raises AssertionError if one is.

    Structurally impossible -- the pool is the training matrix and the day split holds out whole
    days -- so this guards against an upstream change that breaks that. It compares row CONTENT,
    not indices, so a duplicated row landing on both sides would be caught too.
    """
    rows = np.asarray(rows, dtype=int)
    assert rows.size == 0 or (rows.min() >= 0 and rows.max() < len(sp.y)), \
        "labelled index outside the training pool"
    bad = [int(i) for i in rows
           if np.ascontiguousarray(sp.Z[i], float).tobytes() in test_keys]
    assert not bad, (f"{len(bad)} labelled row(s) are identical to test rows of "
                     f"{sp.ids.get(uuid, uuid)}: {bad[:5]}")


def build_query(method, seed, args):
    """-> (strategy, None) for one (target, method); ``random`` needs no object.

    Built per target rather than once per run: CoreSet and ProbCover carry state about what is
    already covered, so one object shared across participants would leak one person's coverage
    into the next. Everything but ``uncertainty`` comes straight from ``main.build_strategy``,
    which is left untouched.
    """
    if method == "random":
        return None
    if method == "uncertainty":
        from skactiveml.pool import UncertaintySampling                       # noqa: PLC0415
        return UncertaintySampling(method=args.uncertainty_method, random_state=seed,
                                   missing_label=np.nan)
    return build_strategy(method, seed, args.typiclust_k)


def pick(method, qs, qrng, sp, y_al, own, clf, uuid, args):
    """-> this round's rows to buy, as indices into the full training matrix.

    ``--pool cohort`` queries the whole cohort's unlabelled rows; ``--pool personal`` hands every
    strategy the target's SUB-MATRIX and maps the indices back, exactly as ``personal_al.pick``
    does, so the clustering, the covering radius and the already-covered set are all computed
    inside this participant rather than over a cohort the acquisition cannot reach.

    ``uncertainty`` is the only arm that reads the model. It gets ``fit_clf=False``: ``clf`` was
    fitted at the end of the previous round on the labels the rule allows, and letting
    scikit-activeml refit it here would silently apply the `pooled` rule to an `own` run.
    """
    cohort = args.pool == "cohort"
    # `view` is None for the cohort pool rather than arange(n): the strategies are then handed
    # sp.Z itself, and 11 rounds x 5 methods x 43 targets do not each copy an 11k x 124 matrix.
    view = None if cohort else own
    y_view = y_al if cohort else np.where(np.isnan(y_al[own]), np.nan, sp.y[own])
    loc_cand = np.flatnonzero(np.isnan(y_view))
    if len(loc_cand) == 0:
        return np.array([], dtype=int)
    out = (lambda loc: np.asarray(loc, dtype=int)) if cohort else (lambda loc: own[np.asarray(loc, dtype=int)])
    batch = int(min(args.batch, len(loc_cand)))
    if method == "random":
        return out(qrng.choice(loc_cand, size=batch, replace=False))
    Zv = sp.Z if cohort else sp.Z[view]
    if method == "uncertainty":
        X = attach_person(Zv, sp.owner if cohort else sp.owner[view], sp.users)
        loc = qs.query(X=X, y=y_view, clf=clf, fit_clf=False, batch_size=batch)
    else:
        loc = qs.query(X=Zv, y=y_view, batch_size=batch)
    return out(loc)


def run_target(sp, uuid, tr_day, slope_idx, args, split_id, cols=None, verbose=False,
               pop=None, days_of=None):
    """One target's curves, every method from the same seed set and the same frozen population.

    -> (per_round rows, query rows, reference rows)

    Stage 1 is shared across methods, and that is not a shortcut: it does not look at the
    labelled set at all -- only at who the target is -- so it cannot depend on the acquisition,
    and sharing it is what makes the curves start from one identical frozen population.

    ``pop`` is the split's shared population under ``--stage1_cohort all``, passed in so it is
    fitted once rather than once per target. ``None`` means fit this target's own leave-one-out
    population here. ``days_of`` is the per-participant BLOCK day vector the balanced seed draw
    needs, built once per split for the same reason.
    """
    pid = sp.ids[uuid]
    own = sp.rows_of(uuid)
    if days_of is None:
        days_of = {u: block_days(tr_day[u], args.block) for u in sp.users}
    rng = np.random.default_rng([args.seed, split_id, int(pid[1:]), 11])
    seed_rows, flagged, skipped = seed_for_target(sp, uuid, own, days_of, tr_day, rng, args)
    if pop is None:
        # `seed` has to be fitted HERE rather than in run_split: the seed draw is per target.
        pop = (stage1_on_seed(sp, seed_rows, slope_idx, args, cols=cols, verbose=verbose)
               if args.stage1_cohort == "seed"
               else stage1_for_target(sp, uuid, slope_idx, args, cols=cols, verbose=verbose))

    Zte, yte = sp.test_of(uuid)
    o_te, Wt_te = pop.offset(Zte), pop.design(Zte)
    n_pos_te = int(np.sum(yte == 1))
    test_keys = {np.ascontiguousarray(r, float).tobytes() for r in Zte}

    # One acquisition stream per (target, split), independent of the method's position in
    # --methods, so `random` does not replay one draw for every target. Same construction as
    # main.py: its own generator, not a draw from `rng` above, which seed_set has consumed.
    strat_seed = int(np.random.default_rng(
        [args.seed, split_id, int(pid[1:]), 7]).integers(2 ** 31))

    Xclf = attach_person(sp.Z, sp.owner, sp.users)                 # person code as last column
    Xte = attach_person(Zte, [uuid] * len(yte), sp.users)
    mname = model_name(args.label_rule)

    # The ceiling first, off the population just fitted: it does not depend on the acquisition,
    # so it is one stage 2 per target rather than one per (target, method).
    refs = ([] if args.no_refs
            else [frozen_fe_full_row(sp, uuid, pop, args, split_id, seed_rows)])

    rows, queries = [], []
    for method in args.methods:
        qs = build_query(method, strat_seed, args)
        qrng = np.random.default_rng(strat_seed)
        y_al = np.full(len(sp.y), np.nan)
        y_al[seed_rows] = sp.y[seed_rows]
        bought = []
        clf = FrozenFE(population=pop, persons=sp.users, target=uuid,
                       label_rule=args.label_rule, classes=[0.0, 1.0], missing_label=np.nan)
        for rnd in range(args.rounds + 1):
            if rnd > 0:
                idx = pick(method, qs, qrng, sp, y_al, own, clf, uuid, args)
                if len(idx) == 0:                 # this pool is exhausted
                    break
                y_al[idx] = sp.y[idx]
                bought.extend(int(i) for i in idx)
                for i in idx:
                    queries.append(dict(split=split_id, target=pid, method=method, round=rnd,
                                        row=int(i), owner=sp.ids.get(sp.owner[i], sp.owner[i]),
                                        is_self=bool(sp.owner[i] == uuid)))
            lab_rows = np.flatnonzero(~np.isnan(y_al))
            assert_no_test_leak(sp, uuid, lab_rows, test_keys)
            clf.fit(Xclf, y_al)                                   # stage 2
            logit = o_te + Wt_te @ clf.b_
            assert np.allclose(logit, clf.decision_function(Xte)), \
                "stage 5 and the estimator disagree about the target's prediction"
            auroc, auprc = scores(yte, logit)
            n_lab = int(len(lab_rows))
            rows.append(dict(split=split_id, target=pid, method=method, round=rnd,
                             model=mname, label_rule=args.label_rule, pool=args.pool,
                             stage1_cohort=args.stage1_cohort,
                             n_labeled=n_lab, acquired=n_lab - len(seed_rows),
                             auroc=auroc, auprc=auprc,
                             bal_acc=np.nan if args.no_bal_acc
                             else balanced_accuracy(yte, logit),
                             n_test=int(len(yte)), n_pos_test=n_pos_te,
                             self_share=float(np.mean([sp.owner[i] == uuid for i in bought]))
                             if bought else np.nan,
                             n_own_labeled=int(np.sum(~np.isnan(y_al[own]))),
                             # what the FIT used, after the label rule -- `own` pays for every
                             # row in n_labeled and fits on n_used only, and the gap between
                             # the two columns is the rule
                             n_used=int(clf.n_used_),
                             n_persons_labeled=int(clf.n_persons_used_),
                             b_int=float(clf.b_[0]), b_norm=float(np.linalg.norm(clf.b_)),
                             n_stage1=int(pop.n_fit), n_persons_stage1=int(pop.n_persons),
                             fit_failed=bool(clf.fit_failed_), seed_flagged=bool(flagged),
                             n_seed=len(seed_rows), n_skipped_seed=len(skipped)))
    return rows, queries, refs


def run_split(data, cols, split_id, args, ids=None):
    """Prepare one split and run every eligible target through it."""
    t0 = time.time()
    sp, ids, (tr_day, _) = prepare_one(data, cols, seed=split_id, W=args.block, ids=ids)
    # --n_slopes 0 (the default) gives EVERY feature a random slope: the literal
    # specification, and the only setting that needs no slope selection, so nothing about the
    # random-effect structure is chosen with information an AL run would not have. A positive
    # value falls back to utility.select_slopes, which is fitted once on the FULL training
    # labels of the split -- fixed before round 1, so it cannot favour one acquisition over
    # another, but it does read the target's training labels where stage 1 does not.
    if args.n_slopes <= 0:
        slope_idx = list(range(sp.Z.shape[1]))
        print(f"  random slopes: all {len(slope_idx)} features -- stage 1 is "
              f"{len(slope_idx)} variance components x {len(sp.users)} participants and is "
              f"the run's whole cost; see the module docstring", flush=True)
    else:
        slope_idx = select_slopes(sp.Z, sp.y, sp.pid, args.n_slopes, cols, verbose=True)
    targets = [u for u in sp.users if np.sum(sp.yte[u] == 1) >= args.min_test_pos]
    if args.max_targets:
        targets = targets[:args.max_targets]
    print(f"  split {split_id}: {sp}, {len(targets)} targets", flush=True)

    # --stage1_cohort all: ONE population for the whole split, fitted here so the loop below
    # reuses the identical object -- `o` and `sd_hat` are then the same function for every
    # target and the fit is paid for once instead of len(targets) times. `loo` leaves this None
    # and each target fits its own inside run_target.
    # The spec's "never include any participant's test data", checked before stage 1 is
    # given the pool rather than trusted.
    assert_no_test_rows_in_pool(sp)
    # Per-participant BLOCK days, for the balanced seed draw. Built once: `tr_day` is per
    # MINUTE, W times too long to index blocks with (see utility.block_days).
    days_of = {u: block_days(tr_day[u], args.block) for u in sp.users}
    shared = None
    if args.stage1_cohort == "all":
        t1 = time.time()
        shared = stage1_shared(sp, slope_idx, args, cols=cols, verbose=True)
        print(f"  shared stage 1 (target INCLUDED): {shared} in {time.time() - t1:.0f}s",
              flush=True)

    rows, queries, refs = [], [], []
    for n, u in enumerate(targets, 1):
        r, q, f = run_target(sp, u, tr_day, slope_idx, args, split_id, cols=cols, verbose=n == 1,
                             pop=shared, days_of=days_of)
        rows += r
        queries += q
        refs += f
        if n % 5 == 0 or n == len(targets):
            print(f"    {n}/{len(targets)} targets, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(queries), pd.DataFrame(refs), ids


# ======================================================================= simulation + self-test
def simulate(n_person=10, n_feat=5, n_train=60, n_test=40, seed=0, n_days=4, n_slopes=None):
    """A small split with a real random intercept and slopes. -> (Split, days, slope_idx).

    ``n_slopes=None`` gives every feature a random slope, which is the run default.
    """
    n_slopes = n_feat if n_slopes is None else n_slopes
    rng = np.random.default_rng(seed)
    beta = rng.normal(0, 0.8, n_feat)
    sd = np.array([0.9] + [0.5] * n_slopes)
    users = [f"u{i}" for i in range(n_person)]
    ids = {u: f"M{i + 1}" for i, u in enumerate(users)}
    Ztr, ytr, owner, Zte, yte, days = [], [], [], {}, {}, {}
    for u in users:
        ui = rng.normal(0, sd)
        for which, n in (("tr", n_train), ("te", n_test)):
            Z = rng.normal(size=(n, n_feat))
            m = -0.4 + Z @ beta + ui[0] + Z[:, :n_slopes] @ ui[1:]
            y = (rng.random(n) < expit(m)).astype(float)
            if which == "tr":
                Ztr.append(Z)
                ytr.append(y)
                owner += [u] * n
                days[u] = np.repeat(np.arange(n_days), int(np.ceil(n / n_days)))[:n]
            else:
                Zte[u], yte[u] = Z, y
    sp = Split(np.vstack(Ztr), np.concatenate(ytr), np.array(owner), Zte, yte, None,
               users, [f"x{i}" for i in range(n_feat)], ids)
    return sp, days, list(range(n_slopes))


def self_test():
    """The specification's five tests, on simulated data. Writes nothing."""
    rng = np.random.default_rng(0)
    sp, days, slope_idx = simulate()
    # n_slopes=0 here so the SIMULATION exercises the widest w~ it can (its 5 features are
    # all genuinely heterogeneous); the run default is 5 selected features. The seed source and
    # the stage-1 cohort are the run defaults: one positive + one negative from every
    # participant, and a population fitted on all of them.
    args = argparse.Namespace(
        target="sim", block=1, methods=["random"], rounds=3, batch=3, n_seed=3, n_seed_pos=1,
        seed_source="cohort_balanced", n_seed_per_class=1, n_seed_per_person=2,
        n_slopes=0, typiclust_k=20,
        uncertainty_method="least_confident", stage1_cohort="loo", stage1_fit="vb",
        fe_p=FE_P, vcp_p=VCP_P,
        min_test_pos=1, max_targets=0, seed=0, label_rule="pooled", pool="cohort",
        no_refs=False, no_bal_acc=False)
    tgt = sp.users[0]
    pop = stage1_for_target(sp, tgt, slope_idx, args, cols=sp.cols, verbose=True)
    print(f"stage 1: {pop}")
    assert len(slope_idx) == sp.Z.shape[1], "the self-test is not giving every feature a slope"
    assert pop.n_persons == len(sp.users) - 1, "stage 1 saw the target"
    assert len(pop.beta_hat) == 1 + sp.Z.shape[1], "beta_hat is not [1, x]-shaped"
    assert len(pop.sd_hat) == 1 + len(slope_idx), "sd_hat is not w~-shaped"

    print("\n1. empty labelled set -> predictions are expit(o)")
    clf = FrozenFE(population=pop, persons=sp.users, target=tgt, label_rule="pooled",
                   classes=[0.0, 1.0], missing_label=np.nan)
    X = attach_person(sp.Z, sp.owner, sp.users)
    clf.fit(X, np.full(len(sp.y), np.nan))
    Zte, _ = sp.test_of(tgt)
    Xte = attach_person(Zte, [tgt] * len(Zte), sp.users)
    p = clf.predict_proba(Xte)[:, 1]
    print(f"   b = {np.array2string(clf.b_, precision=12)}")
    print(f"   max |p - expit(o)| = {np.max(np.abs(p - expit(pop.offset(Zte)))):.2e}")
    assert np.array_equal(clf.b_, np.zeros_like(clf.b_)), "b is not exactly zero"
    assert np.allclose(p, expit(pop.offset(Zte))), "predictions are not expit(o)"
    print("   OK")

    print("\n2. analytic gradient vs finite differences")
    worst = 0.0
    for n in (1, 7, 40):
        rows = rng.choice(len(sp.y), n, replace=False)
        Wt, yy, oo = pop.design(sp.Z[rows]), sp.y[rows], pop.offset(sp.Z[rows])
        for _ in range(3):
            b = rng.normal(0, 0.7, Wt.shape[1])
            _, g = objective(b, Wt, yy, oo, pop.sd_hat)
            h = 1e-6
            fd = np.array([(objective(b + h * e, Wt, yy, oo, pop.sd_hat)[0]
                            - objective(b - h * e, Wt, yy, oo, pop.sd_hat)[0]) / (2 * h)
                           for e in np.eye(len(b))])
            worst = max(worst, float(np.max(np.abs(g - fd) / np.maximum(np.abs(fd), 1.0))))
    print(f"   worst relative |analytic - finite| over 9 points = {worst:.2e}")
    assert worst < 1e-6, "the analytic gradient does not match finite differences"
    print("   OK")

    print("\n3. sd_hat -> 0 gives b -> 0; sd_hat -> inf matches an unpenalised GLM")
    import statsmodels.api as sm
    rows = rng.choice(len(sp.y), 400, replace=False)
    Wt, yy, oo = pop.design(sp.Z[rows]), sp.y[rows], pop.offset(sp.Z[rows])
    b_tiny = stage2(Wt, yy, oo, np.full(Wt.shape[1], 1e-6))
    b_huge = stage2(Wt, yy, oo, np.full(Wt.shape[1], 1e6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sm.GLM(yy, Wt, family=sm.families.Binomial(), offset=oo).fit()
    print(f"   sd=1e-6:  max |b| = {np.max(np.abs(b_tiny)):.2e}")
    print(f"   sd=1e+6:  b    = {np.array2string(b_huge, precision=6)}")
    print(f"             GLM  = {np.array2string(np.asarray(glm.params, float), precision=6)}")
    print(f"             max |diff| = {np.max(np.abs(b_huge - glm.params)):.2e}")
    assert np.max(np.abs(b_tiny)) < 1e-6, "a near-zero prior SD did not pin b to zero"
    assert np.allclose(b_huge, glm.params, atol=1e-4), \
        "a huge prior SD does not reproduce the unpenalised offset GLM"
    print("   OK")

    print('\n4. label_rule="own" ignores other participants\' labels')
    own = sp.rows_of(tgt)
    y_own = np.full(len(sp.y), np.nan)
    y_own[own[:12]] = sp.y[own[:12]]
    others = np.flatnonzero(sp.owner != tgt)
    y_both = y_own.copy()
    add = rng.choice(others, 150, replace=False)
    y_both[add] = sp.y[add]
    out = {}
    for rule in ("own", "pooled"):
        got = []
        for yv in (y_own, y_both):
            c = FrozenFE(population=pop, persons=sp.users, target=tgt, label_rule=rule,
                         classes=[0.0, 1.0], missing_label=np.nan).fit(X, yv)
            got.append((c.b_.copy(), c.n_used_))
        out[rule] = got
    (b1, n1), (b2, n2) = out["own"]
    (p1, m1), (p2, m2) = out["pooled"]
    print(f"   own:     n_used {n1} -> {n2}, max |b change| = {np.max(np.abs(b2 - b1)):.2e}")
    print(f"   pooled:  n_used {m1} -> {m2}, max |b change| = {np.max(np.abs(p2 - p1)):.2e}")
    assert n1 == n2 == 12, f"the own rule used {n1}/{n2} rows, expected 12"
    assert np.array_equal(b1, b2), "the own rule let another participant's labels move b"
    assert m2 == 162 and np.max(np.abs(p2 - p1)) > 1e-6, \
        "the pooled rule did not use the other participants' labels"
    print("   OK")

    print("\n5. the target's test rows never enter stage 1 or stage 2")
    keys = {np.ascontiguousarray(r, float).tobytes() for r in Zte}
    keep = sp.owner != tgt
    s1 = [i for i in np.flatnonzero(keep)
          if np.ascontiguousarray(sp.Z[i], float).tobytes() in keys]
    print(f"   stage 1: {int(keep.sum())} rows, {len(set(sp.pid[keep]))} participants, "
          f"0 of the target's own rows, {len(s1)} matching a test row")
    assert not s1 and not keep[sp.rows_of(tgt)].any(), "stage 1 reached the target"
    rows_r, queries_r, refs_r = run_target(sp, tgt, days, slope_idx, args, 0, cols=sp.cols)
    r0 = [r for r in rows_r if r["round"] == 0][0]
    print(f"   seed:    {r0['n_seed']} labels from {r0['n_persons_labeled']} of "
          f"{len(sp.users)} participants, {r0['n_own_labeled']} of them the target's own")
    assert r0["n_persons_labeled"] == len(sp.users) and r0["n_own_labeled"] > 0, \
        "the cohort seed did not reach every participant including the target"
    assert r0["n_seed"] == 2 * len(sp.users) - 2 * r0["n_skipped_seed"], \
        "the balanced seed is not 2 labels per contributing participant"
    # the thing actually asked for: EVERY contributing participant gives one 1 and one 0
    rng_s = np.random.default_rng([args.seed, 0, int(sp.ids[tgt][1:]), 11])
    srows, _flag, skipped = seed_for_target(sp, tgt, sp.rows_of(tgt), days, days, rng_s, args)
    per = {u: sorted(sp.y[[i for i in srows if sp.owner[i] == u]]) for u in sp.users}
    bad = {sp.ids.get(u, u): v for u, v in per.items() if v != [0.0, 1.0]}
    print(f"            {len(per) - len(bad)} of {len(sp.users)} participants gave exactly "
          f"[0.0, 1.0]; {len(skipped)} skipped for want of a class; offenders: {bad or 'none'}")
    assert not bad, f"these participants did not give one of each class: {bad}"
    allq = np.array([q["row"] for q in queries_r], dtype=int) if queries_r else np.array([], int)
    s2 = [int(i) for i in allq if np.ascontiguousarray(sp.Z[i], float).tobytes() in keys]
    print(f"   stage 2: {len(allq)} bought rows over {args.rounds} rounds, "
          f"{len(s2)} matching a test row (assert_no_test_leak also ran every round)")
    assert not s2, "a bought row is one of the target's test rows"
    print("   OK")

    print("\n6. --stage1_cohort all: one population, the target in it, shared verbatim")
    args_all = argparse.Namespace(**{**vars(args), "stage1_cohort": "all"})
    shared = stage1_shared(sp, slope_idx, args_all, cols=sp.cols)
    print(f"   shared:  {shared}")
    print(f"   loo:     {pop}")
    assert shared.n_persons == len(sp.users), "the shared fit did not see every participant"
    assert shared.n_fit == len(sp.y), "the shared fit did not use every training row"
    assert pop.n_fit < shared.n_fit, "the loo fit was not smaller than the shared one"
    # the same OBJECT reaches every target, so `o` cannot differ between them by construction
    seen = []
    for u in sp.users[:3]:
        got = run_target(sp, u, days, slope_idx, args_all, 0, cols=sp.cols, pop=shared)[0]
        seen.append(got[0])
    assert all(r["n_stage1"] == len(sp.y) and r["n_persons_stage1"] == len(sp.users)
               for r in seen), "a target did not use the shared population"
    o_spread = max(abs(a["b_int"] - b["b_int"]) for a in seen for b in seen)
    print(f"   3 targets all report n_stage1={seen[0]['n_stage1']}, "
          f"n_persons_stage1={seen[0]['n_persons_stage1']}; their b_int still differs by "
          f"up to {o_spread:.3f}, which is `b` doing the personalising, not `o`")
    print("   OK")

    print("\n   end-to-end: "
          + ", ".join(f"round {r['round']} AUPRC {r['auprc']:.4f}" for r in rows_r
                      if r["round"] in (0, args.rounds))
          + f" | ceiling {refs_r[0]['auprc']:.4f}")
    print("\nself-test passed")


# ================================================================================ entry point
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="computer_work", help="load_data.TARGETS key")
    ap.add_argument("--block", type=int, default=15, help="W: minutes per block (1 = none)")
    ap.add_argument("--label_rule", default="pooled", choices=list(LABEL_RULES),
                    help="whose labels stage 2 fits on: 'pooled' = all of L_r (the new "
                         "variant), 'own' = the target's rows only (the standard rule)")
    ap.add_argument("--pool", default="cohort", choices=list(POOLS),
                    help="where queries come from: 'cohort' = every participant's unlabelled "
                         "rows (main.py's design), 'personal' = the target's own only "
                         "(personal_al.py's design)")
    ap.add_argument("--methods", nargs="+", default=["random"], choices=list(METHODS),
                    help="acquisitions, from main.build_strategy; the laplace* arms need the "
                         "full mixed model's posterior and are not offered here")
    ap.add_argument("--splits", type=int, default=1)
    ap.add_argument("--first_split", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--batch", type=int, default=3, help="labels bought per round")
    ap.add_argument("--n_seed", type=int, default=3)
    ap.add_argument("--n_seed_pos", type=int, default=1)
    ap.add_argument("--seed_source", default="cohort_balanced",
                    choices=["cohort_balanced", "cohort", "self"],
                    help="where the INITIAL labels come from. 'cohort_balanced' (the default) "
                         "takes n_seed_per_class of EACH class from EVERY participant, the "
                         "target included -- one positive and one negative each by default, so "
                         "2 x 43 = 86 labels. 'cohort' takes n_seed_per_person blocks from "
                         "everyone with no class balance; 'self' takes n_seed of the target's "
                         "own days. The last two are main.initial_labels, unchanged")
    ap.add_argument("--n_seed_per_class", type=int, default=1,
                    help="--seed_source cohort_balanced: labels of EACH class taken from every "
                         "participant. A participant missing a class is skipped and counted in "
                         "n_skipped_seed rather than silently shrinking the seed")
    ap.add_argument("--n_seed_per_person", type=int, default=2,
                    help="--seed_source cohort: blocks taken from EACH participant, the "
                         "target included, with no class balance imposed")
    ap.add_argument("--n_slopes", type=int, default=5,
                    help="features forming w, kept via utility.select_slopes -- the repo's own "
                         "convention. 0 is EVERY feature, which is the literal specification "
                         "and needs no slope selection at all, but makes stage 1 a "
                         "124-variance-component fit run once per target per split")
    ap.add_argument("--stage1_cohort", default="all", choices=["all", "loo", "seed"],
                    help="whose training rows stage 1 fits on. 'all' (the default, and the "
                         "specification) is EVERY participant, the target included, fitted "
                         "ONCE per split and reused for every target, so beta_hat and sd_hat "
                         "are the same for everyone. 'loo' leaves the target out and refits "
                         "per target: label-clean with respect to the target, ~9x slower, and "
                         "gives 43 slightly different populations instead of one")
    ap.add_argument("--stage1_fit", default="vb", choices=["vb", "map"],
                    help="stage 1's fitter. 'map' is utility.fit_mixed's literal call and "
                         "collapses every variance component on this data -- see the module "
                         "docstring's deviation note before using it")
    ap.add_argument("--fe_p", type=float, default=FE_P, help="stage 1 fixed-effect prior SD")
    ap.add_argument("--vcp_p", type=float, default=VCP_P,
                    help="stage 1 prior SD on each log random-effect SD")
    ap.add_argument("--typiclust_k", type=int, default=20)
    ap.add_argument("--uncertainty_method", default="least_confident",
                    choices=["least_confident", "margin_sampling", "entropy"])
    ap.add_argument("--min_test_pos", type=int, default=1)
    ap.add_argument("--max_targets", type=int, default=0, help="debug: stop after N targets")
    ap.add_argument("--no_refs", action="store_true",
                    help="skip the matched ceiling `frozen_fe_full`. It is one extra stage 2 "
                         "per (split, target) -- milliseconds -- so it is on by default")
    ap.add_argument("--no_bal_acc", action="store_true", help="drop the bal_acc column")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="appended to the derived folder name")
    ap.add_argument("--reserve", action="store_true",
                    help="never write into a folder that already holds results")
    ap.add_argument("--resume", action="store_true", help="skip splits already written")
    ap.add_argument("--no_index", action="store_true",
                    help="do not touch results/index.csv -- for parallel jobs; run "
                         "`python paths.py --reindex` after")
    ap.add_argument("--out", default=None, help="override the derived folder")
    ap.add_argument("--self_test", action="store_true",
                    help="the specification's five tests on simulated data; writes nothing")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return

    t = get_target(args.target)
    args.target = t.name
    # The label rule, the pool and the seed source go in the folder NAME, not only in
    # config.json: two runs can share every other setting and must never land in one folder.
    # (n_slopes is already in the derived name as s<n>, so s0 = every feature is visible there.)
    # `loo` adds nothing, so folders written before --stage1_cohort existed keep their names
    # and resume normally; only the shared-population variant is marked.
    tag = (f"{args.label_rule}-{args.pool}_seed-{args.seed_source}"
           + ({"all": "_s1-all", "seed": "_s1-seed"}.get(args.stage1_cohort, ""))
           + (f"_{args.tag}" if args.tag else ""))
    out = args.out or run_dir(t.name, args.block, args.methods, args.rounds, args.batch,
                              args.n_slopes, tag=tag, reserve=args.reserve, scope="frozen_fe")
    os.makedirs(out, exist_ok=True)
    # `pool` is written as the repo's existing vocabulary -- "cohort" / "target_only", the
    # values personal_al.py and pooled_lr_al.py use -- because that is the key
    # plots/per_person_grid.py's MATCHED table and bal_acc_backfill.py read. The per-round rows
    # carry this run's own `pool` column with the CLI spelling, so both are recoverable.
    cfg = write_config(out, args, extra=dict(
        model=model_name(args.label_rule),
        pool="cohort" if args.pool == "cohort" else "target_only",
        seed_source=args.seed_source))
    print(f"{t.name}: frozen fixed effects + per-target deviation, label_rule="
          f"{args.label_rule}, pool={args.pool}")
    seed_desc = {
        "self": f"{args.n_seed} own seed",
        "cohort": f"{args.n_seed_per_person}/participant cohort seed (target included)",
        "cohort_balanced": f"{args.n_seed_per_class} pos + {args.n_seed_per_class} neg from "
                           f"EVERY participant (target included)",
    }[args.seed_source]
    print(f"  {' vs '.join(args.methods)}, W={args.block}, {seed_desc} + "
          f"{args.rounds} x {args.batch} acquired, {args.splits} split(s)")
    s1 = ("the seed labels only, one fit per target" if args.stage1_cohort == "seed"
          else "leave-the-target-out, one fit per target" if args.stage1_cohort == "loo"
          else "WHOLE cohort incl. the target, ONE fit shared by every target")
    print(f"  stage 1 = {s1}, BinomialBayesMixedGLM.fit_{args.stage1_fit}, "
          f"{'EVERY feature' if args.n_slopes <= 0 else args.n_slopes} random slope(s), "
          f"ceiling {'OFF' if args.no_refs else 'frozen_fe_full'}")
    if args.stage1_cohort == "all":
        print("  NOTE: the target's own TRAINING labels are in the frozen population, so "
              "round 0\n        already knows something the AL budget never paid for. No test "
              "row is used.", flush=True)
    if args.pool == "personal" and args.seed_source == "self":  # noqa: SIM102
        print("  NOTE: pool=personal with seed_source=self means every label is the target's "
              "own,\n        so --label_rule own and pooled are the same experiment here.",
              flush=True)
    print(f"  -> {out}", flush=True)

    data, cols = load(t, verbose=True)
    have = done_splits(out) if args.resume else []
    if have:
        print(f"  resuming: splits {have} already written", flush=True)
    ids = canonical_ids(data)
    for k in range(args.first_split, args.first_split + args.splits):
        if k in have:
            continue
        R, Q, F, ids = run_split(data, cols, k, args, ids)
        f_round, f_query = split_files(out, k)
        R.to_csv(f_round, index=False)
        Q.to_csv(f_query, index=False)
        # One file per split, never a shared one: concurrent array tasks would race on it.
        if len(F):
            F.to_csv(analysis_path(out, f"reference_auroc_split{k}.csv"), index=False)
        if not args.no_index:
            update_index(out, cfg)
        last = R[R["round"] == R["round"].max()]
        print(f"  split {k}: round {int(last['round'].iloc[0])} AUPRC "
              + ", ".join(f"{m} {g.auprc.mean():.4f}" for m, g in last.groupby("method"))
              + (f"  | frozen_fe_full {F.auprc.mean():.4f}" if len(F) else ""), flush=True)
    if not args.no_index:
        update_index(out, cfg)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
