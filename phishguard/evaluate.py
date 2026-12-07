"""Metrics, leakage-free splits and threshold selection under an FPR constraint.

Positive class = phishing. FPR = share of LEGITIMATE sites that would be blocked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold


# ----------------------------------------------------------------------------- splits
def group_train_test_split(y, groups, n_folds: int = 5, random_state: int = 42):
    """Hold out ~1/n_folds of *registered domains* as the test set (stratified)."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    assert not set(np.asarray(groups)[train_idx]) & set(np.asarray(groups)[test_idx])
    return train_idx, test_idx


def group_cv(y, groups, n_folds: int = 5, random_state: int = 42):
    return list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True,
                                     random_state=random_state).split(np.zeros(len(y)), y, groups))


# ---------------------------------------------------------------------------- metrics
def metrics_at(y_true, score, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def ranking_metrics(y_true, score) -> dict:
    return {"roc_auc": float(roc_auc_score(y_true, score)),
            "pr_auc": float(average_precision_score(y_true, score))}


def recall_at_fpr(y_true, score, fpr_levels=(0.001, 0.005, 0.01)) -> dict:
    fpr, tpr, _ = roc_curve(y_true, score)
    return {f"recall@fpr={lvl:g}": float(tpr[fpr <= lvl].max(initial=0.0)) for lvl in fpr_levels}


# ------------------------------------------------------------------- threshold choice
def choose_threshold(y_true, score, target_fpr: float) -> dict:
    """Lowest threshold (=max recall) whose FPR on the given (OOF) data is <= target_fpr.

    Must be called on out-of-fold predictions of the TRAIN part only; the chosen value is
    then frozen and applied to the untouched test set.
    """
    y_true = np.asarray(y_true)
    score = np.asarray(score, dtype=float)
    neg = np.sort(score[y_true == 0])[::-1]           # legitimate scores, descending
    k = int(np.floor(target_fpr * len(neg)))           # number of FPs we may afford
    if k >= len(neg):
        thr = float(np.min(score))
    else:
        # strictly above the (k+1)-th highest legit score -> at most k false positives
        thr = float(np.nextafter(neg[k], np.inf))
    # Same recall can be reached with a higher threshold (fewer FPs): move the threshold
    # up to the lowest phishing score that is still caught. Matters when classes are
    # (near-)separable -- otherwise we would "spend" the whole FPR budget for nothing.
    # Any threshold in the gap (highest score below that, lowest caught] gives identical
    # OOF metrics; take the midpoint (max margin -> less fragile on unseen data).
    caught = score[(y_true == 1) & (score >= thr)]
    if caught.size:
        upper = float(caught.min())
        below = score[score < upper]
        thr = (upper + float(below.max())) / 2 if below.size else upper
    out = metrics_at(y_true, score, thr)
    out["target_fpr"] = target_fpr
    return out


def threshold_table(y_true, score, thresholds=None) -> pd.DataFrame:
    thresholds = thresholds if thresholds is not None else [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
    return pd.DataFrame([metrics_at(y_true, score, t) for t in thresholds])
