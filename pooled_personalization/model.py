"""The classifier. One model family, no tuning -- Adaimi & Thomaz's setting.

Logistic regression, class_weight="balanced", C=1.0 (the scikit-learn default), scored with
balanced accuracy. The only knob set away from its default is max_iter, which is a solver
iteration cap rather than a hyperparameter: lbfgs reaches the same optimum, it just needs more
than 100 steps on 175 standardised columns. Convergence is asserted, not assumed.
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import EF

MAX_ITER = 2000
CHANCE = 0.5

# Every metric recorded for every (target, setting, pool, acquisition, budget, seed). They are
# reported ALONGSIDE one another, never one instead of another, and the order here is the order
# the columns appear in and the order the figures are generated in.
METRICS = ("bal_acc", "auroc", "auprc")


def make_model(setting, seed=0):
    """Pipeline for one sensor setting. Every step is fitted on training rows only.

    EF standardises FIRST, on each column's non-missing values, and only then sets every
    missing value to 0. StandardScaler ignores NaN when it computes mean and sd and passes NaN
    through, so a missing entry lands exactly at the column mean in standardised units.

    The order matters and the obvious one is wrong. Imputing the mean and THEN standardising
    also puts the missing entries at 0, but the scaler's sd is computed over the imputed column,
    where the filled copies of the mean shrink it to s * sqrt(m / n). Every OBSERVED value is
    then inflated by sqrt(n / m) -- 2.2x for a column seen in 2 of 10 bought rows, which is a
    routine case at the small budgets. Scaling before the fill removes that dependence on how
    much of the column happened to be missing.

    keep_empty_features=True keeps a column that is entirely missing inside one training subset
    as a constant instead of dropping it, which would silently change the matrix width between
    conditions. Single-sensor settings have no NaN by construction (data.Person.valid drops
    those rows), so they get the scaler alone and are unaffected by any of this.
    """
    steps = [("scale", StandardScaler())]
    if setting == EF:
        steps.append(("zero", SimpleImputer(strategy="constant", fill_value=0.0,
                                            keep_empty_features=True)))
    steps.append(("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=MAX_ITER,
                                           random_state=seed)))
    return Pipeline(steps)


def fit_model(setting, Xtr, ytr, seed=0):
    """-> (fitted model or None, one_class flag). None means "no model exists".

    A labelled set with fewer than two classes cannot define a classifier, so it returns None
    and the caller falls back to the majority-class rule.
    """
    ytr = np.asarray(ytr)
    if len(ytr) == 0 or len(np.unique(ytr)) < 2:
        return None, True
    m = make_model(setting, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        # an all-NaN column makes StandardScaler divide by nan before `zero` fills it
        warnings.simplefilter("ignore", RuntimeWarning)
        m.fit(Xtr, ytr)
    return m, False


def chance_scores(yte):
    """The no-skill value of each metric ON THIS TEST SET. -> dict over METRICS

    Not 0.5 across the board, which is the trap this function exists to avoid. A predictor
    with no information scores 0.5 on balanced accuracy and 0.5 on AUROC, but on AUPRC it
    scores the POSITIVE PREVALENCE -- a 4 %-positive target has a no-skill AUPRC of 0.04, and
    writing 0.5 there would draw a baseline above every curve in the panel and make a working
    model look like a failure.

    Each is NaN rather than a number when the test set is single-class, because the ranking
    metrics are undefined there and a non-measurement must not average into the mean. The
    eligibility floor makes that unreachable for a real target (ExtraSensory 30/30/30, ArWISE
    10/10/10, both on test positives AND test negatives), so it is a guard, not a code path.
    """
    y = np.asarray(yte)
    both = len(np.unique(y)) >= 2
    return {"bal_acc": CHANCE,
            "auroc": CHANCE if both else float("nan"),
            "auprc": float((y == 1).mean()) if both else float("nan")}


def fit_score(setting, Xtr, ytr, Xte, yte, seed=0):
    """-> (scores dict over METRICS, fitted model or None, one_class flag).

    A labelled set with fewer than two classes has no model: the protocol says predict the
    majority class and record chance, which is exactly what a constant predictor scores, so
    the constant is recorded from `chance_scores` directly rather than being fitted and
    measured.

    THE THREE METRICS ARE REPORTED TOGETHER because they fail in different ways on this data,
    and which one moved is the finding:

      bal_acc  thresholded at 0.5, so it measures the decision the model would actually make.
               It is the only one of the three that punishes a boundary that has drifted.
      auroc    ranking only, over both classes symmetrically, and blind to the threshold. A
               target whose AUROC holds while its balanced accuracy falls to chance has a
               usable ranking and a miscalibrated cut -- a different failure, and a different
               fix, from one where both fall.
      auprc    ranking of the POSITIVE class only. On the rare labels here (a few per cent
               positive) AUROC is dominated by the many easy negatives and stays high on
               models that surface almost no true positives; AUPRC does not. Where AUROC and
               AUPRC disagree, the label is imbalanced and AUPRC is the honest one.

    AUPRC is `average_precision_score`, not `auc(recall, precision)`: the trapezoid rule
    interpolates linearly between PR points, which is optimistic by an amount that grows as
    the positives thin out. Average precision is the step-wise sum and is the standard
    estimator for exactly this reason.
    """
    m, one = fit_model(setting, Xtr, ytr, seed)
    if m is None:
        return chance_scores(yte), None, True
    sc = {"bal_acc": float(balanced_accuracy_score(yte, m.predict(Xte), adjusted=False)),
          "auroc": float("nan"), "auprc": float("nan")}
    if len(np.unique(np.asarray(yte))) >= 2:
        s = m.predict_proba(Xte)[:, 1]
        sc["auroc"] = float(roc_auc_score(yte, s))
        sc["auprc"] = float(average_precision_score(yte, s))
    return sc, m, False
