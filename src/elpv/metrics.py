"""Evaluation metrics: T1 binary and T2/T3 defect-confidence levels, overall + mono + poly.

numpy/sklearn only, so it runs both locally and inside the cloud notebooks.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

N_LEVELS = 4
BINARY_THRESHOLD = 0.5


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def binary_metrics(y_true, score, threshold: float = BINARY_THRESHOLD) -> dict:
    """T1 metrics. y_true in {0,1} (1 = defective); score = predicted P(defective)."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    y_pred = (score >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)), "n_pos": int(y_true.sum()),
        "accuracy": _r(accuracy_score(y_true, y_pred)),
        "precision": _r(precision_score(y_true, y_pred, zero_division=0)),
        "recall": _r(recall_score(y_true, y_pred, zero_division=0)),
        "f1": _r(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _r(roc_auc_score(y_true, score)) if both else None,
        "pr_auc": _r(average_precision_score(y_true, score)) if both else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def level_metrics(level_true, level_pred, prob_true, prob_pred) -> dict:
    """T2/T3 metrics on the 4 defect-confidence levels (0..3) and on prob (0..1)."""
    level_true = np.asarray(level_true).astype(int)
    level_pred = np.asarray(level_pred).astype(int)
    labels = list(range(N_LEVELS))
    return {
        "n": int(len(level_true)),
        "macro_f1": _r(f1_score(level_true, level_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": _r(balanced_accuracy_score(level_true, level_pred)),
        "qwk": _r(cohen_kappa_score(level_true, level_pred, labels=labels, weights="quadratic")),
        "mae_prob": _r(np.abs(np.asarray(prob_true, float) - np.asarray(prob_pred, float)).mean()),
        "confusion": confusion_matrix(level_true, level_pred, labels=labels).tolist(),
    }


def evaluate(pred: pd.DataFrame, task: str) -> dict:
    """Metrics for one split's predictions, overall and per module type.

    `pred` needs: type, binary, binary_score; and for t2/t3 also level, level_pred, prob, prob_pred.
    T2/T3 runs also get T1-style binary metrics from their derived binary_score.
    """
    out = {}
    for name, g in [("overall", pred)] + [(t, pred[pred["type"] == t]) for t in ("mono", "poly")]:
        if len(g) == 0:
            continue
        m = {"binary": binary_metrics(g["binary"], g["binary_score"])}
        if task in ("t2", "t3"):
            m["levels"] = level_metrics(g["level"], g["level_pred"], g["prob"], g["prob_pred"])
        out[name] = m
    return out


def selection_metric(pred: pd.DataFrame, task: str) -> float:
    """Single number used to pick the best epoch on val (see CLAUDE.md)."""
    if task == "t1":
        return binary_metrics(pred["binary"], pred["binary_score"])["f1"]
    return level_metrics(pred["level"], pred["level_pred"], pred["prob"], pred["prob_pred"])["qwk"] or 0.0
