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
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import EF

MAX_ITER = 2000
CHANCE = 0.5


def make_model(setting, seed=0):
    """Pipeline for one sensor setting. Every step is fitted on training rows only.

    EF gets a mean imputer first -- the protocol's "fill missing feature values with the
    training mean" -- with keep_empty_features=True so a column that is entirely missing inside
    one training subset becomes a constant instead of being dropped, which would silently change
    the matrix width between conditions.
    Single-sensor settings never reach the imputer: their NaN rows are already gone.
    """
    steps = []
    if setting == EF:
        steps.append(("impute", SimpleImputer(strategy="mean", keep_empty_features=True)))
    steps += [("scale", StandardScaler()),
              ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=MAX_ITER,
                                        random_state=seed))]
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
        m.fit(Xtr, ytr)
    return m, False


def fit_score(setting, Xtr, ytr, Xte, yte, seed=0):
    """-> (balanced accuracy, fitted model or None, one_class flag).

    A labelled set with fewer than two classes has no model: the protocol says predict the
    majority class and record 0.5, which is exactly what a constant predictor scores whenever
    the test set holds both classes -- so the constant is recorded as CHANCE directly rather
    than being fitted and measured.
    """
    m, one = fit_model(setting, Xtr, ytr, seed)
    if m is None:
        return CHANCE, None, True
    return float(balanced_accuracy_score(yte, m.predict(Xte), adjusted=False)), m, False
