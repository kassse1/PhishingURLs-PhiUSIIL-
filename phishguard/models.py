"""Model factories. Every model is a single sklearn Pipeline so that all preprocessing
(scaling, target encoding) is fitted *inside* each CV fold -> no leakage."""
from __future__ import annotations

import numpy as np
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, TargetEncoder

from .config import RANDOM_STATE

MODEL_NAMES = ("logreg", "random_forest", "lightgbm")


def _signed_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def _target_encoder() -> TargetEncoder:
    # sklearn>=1.9 takes a CV splitter and deprecates shuffle/random_state.
    # (params are validated at fit time, so decide by version, not try/except)
    major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 9):
        return TargetEncoder(target_type="binary",
                             cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    return TargetEncoder(target_type="binary", random_state=RANDOM_STATE)


def _preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    num_steps = [("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps) if scale else "passthrough", numeric)]
    if categorical:
        # sklearn's TargetEncoder cross-fits internally in fit_transform -> the encoding a
        # training row receives never uses its own label (no target leakage).
        cat = _target_encoder()
        transformers.append(("cat", Pipeline([("te", cat), ("scale", StandardScaler())])
                             if scale else cat, categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def make_model(name: str, numeric: list[str], categorical: list[str] | None = None,
               n_jobs: int = -1) -> Pipeline:
    categorical = categorical or []
    if name == "logreg":
        clf = LogisticRegression(C=1.0, max_iter=2000)
        return Pipeline([("prep", _preprocessor(numeric, categorical, scale=True)), ("clf", clf)])
    if name == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                                     n_jobs=n_jobs, random_state=RANDOM_STATE)
    elif name == "lightgbm":
        clf = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                             min_child_samples=40, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, n_jobs=n_jobs,
                             random_state=RANDOM_STATE, verbose=-1)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return Pipeline([("prep", _preprocessor(numeric, categorical, scale=False)), ("clf", clf)])
