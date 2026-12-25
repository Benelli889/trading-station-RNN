"""Evaluation metrics for turning-point classification (none / pivot low / pivot high).

The headline metrics are macro averages over the two *pivot* classes. The dominant
"none" class is excluded from them: otherwise accuracy-like numbers would be driven
almost entirely by the majority class. ``accuracy`` is the exception and covers all
three classes, so it is reported together with ``majority_accuracy`` as reference.

Definitions (per pivot class, per-bar events):

* IoU       = TP / (TP + FP + FN)   (Jaccard index of predicted and true pivot bars)
* mAP       = mean over classes of average precision (ranking quality, threshold-free)
* ROC-AUC   = mean over classes of one-vs-rest ROC-AUC (threshold-free)
* precision, recall, F1 follow the usual definitions at the decision thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

from pivot_harness.features import CLASS_NAMES, HIGH, LOW, N_CLASSES, NONE
from walk_forward import select_threshold

FloatArray = npt.NDArray[np.float32 | np.float64]
IntArray = npt.NDArray[np.int_]

PIVOT_CLASSES = (LOW, HIGH)
MIN_THRESHOLD = 1e-12

# Objective name -> key in the metric dictionary.
OBJECTIVES = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "iou": "iou",
    "map": "average_precision",
    "roc_auc": "roc_auc",
}
MACRO_METRICS = ("precision", "recall", "f1", "iou", "average_precision", "roc_auc")


def _check_proba(proba: FloatArray, n_samples: int) -> None:
    if proba.shape != (n_samples, N_CLASSES):
        raise ValueError(f"proba must have shape ({n_samples}, {N_CLASSES}), got {proba.shape}")


def select_thresholds(y_true: IntArray, proba: FloatArray) -> tuple[float, float]:
    """Choose one probability threshold per pivot class (max F1, one-vs-rest).

    Meant to be called on validation data only.

    Returns:
        Thresholds for ``(pivot_low, pivot_high)``.
    """
    _check_proba(proba, len(y_true))
    low, high = (
        max(select_threshold((y_true == c).astype(float), proba[:, c]), MIN_THRESHOLD)
        for c in PIVOT_CLASSES
    )
    return low, high


def decide(proba: FloatArray, thresholds: Sequence[float]) -> IntArray:
    """Convert class probabilities to classes using per-pivot-class thresholds.

    A pivot class fires when its probability reaches its threshold. If both fire, the
    class with the larger ratio ``p / threshold`` wins; if none fires, the bar is
    ``NONE``. A plain argmax would almost never predict the rare pivot classes.
    """
    thr = np.maximum(np.asarray(thresholds, dtype=float), MIN_THRESHOLD)
    if thr.shape != (len(PIVOT_CLASSES),):
        raise ValueError("thresholds must contain one value per pivot class")
    ratio = np.asarray(proba)[:, list(PIVOT_CLASSES)] / thr
    fired = ratio.max(axis=1) >= 1.0
    chosen = np.asarray(PIVOT_CLASSES)[ratio.argmax(axis=1)]
    return np.where(fired, chosen, NONE).astype(np.int_)


def _class_counts(y_true: IntArray, y_pred: IntArray, cls: int) -> tuple[int, int, int]:
    true, pred = y_true == cls, y_pred == cls
    return int((true & pred).sum()), int((~true & pred).sum()), int((true & ~pred).sum())


def _class_metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    if tp + fp + fn == 0:  # class absent and never predicted: nothing to measure
        return {"precision": math.nan, "recall": math.nan, "f1": math.nan, "iou": math.nan}
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else math.nan,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "iou": tp / (tp + fp + fn),
    }


def _nan_mean(values: Sequence[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return float(np.mean(kept)) if kept else math.nan


def pivot_metrics(
    y_true: IntArray, proba: FloatArray, thresholds: Sequence[float]
) -> dict[str, float]:
    """Compute all metrics for one evaluation block.

    Args:
        y_true: True classes, shape ``(n,)``.
        proba: Class probabilities ``(n, 3)`` in the order none / low / high.
        thresholds: Decision thresholds for ``(pivot_low, pivot_high)``.

    Returns:
        ``accuracy``, ``majority_accuracy`` and the macro metrics (``precision``,
        ``recall``, ``f1``, ``iou``, ``average_precision`` = mAP, ``roc_auc``) plus the
        per-class variants prefixed with ``pivot_low_`` / ``pivot_high_``. Metrics that
        are undefined (e.g. ROC-AUC without positives of a class) are NaN and ignored
        by the macro average.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    _check_proba(proba, len(y_true))
    if len(y_true) == 0:
        raise ValueError("y_true must not be empty")
    y_pred = decide(proba, thresholds)

    metrics: dict[str, float] = {
        "accuracy": float((y_pred == y_true).mean()),
        "majority_accuracy": float((y_true == NONE).mean()),
    }
    per_class: dict[str, list[float]] = {name: [] for name in MACRO_METRICS}
    for cls in PIVOT_CLASSES:
        prefix = CLASS_NAMES[cls]
        is_true = y_true == cls
        values = _class_metrics(*_class_counts(y_true, y_pred, cls))
        has_both = 0 < is_true.sum() < len(is_true)
        values["average_precision"] = (
            float(average_precision_score(is_true, proba[:, cls])) if is_true.any() else math.nan
        )
        values["roc_auc"] = float(roc_auc_score(is_true, proba[:, cls])) if has_both else math.nan
        for name, value in values.items():
            metrics[f"{prefix}_{name}"] = value
            per_class[name].append(value)
        metrics[f"{prefix}_rate"] = float(is_true.mean())
    for name, values_list in per_class.items():
        metrics[name] = _nan_mean(values_list)
    return metrics


def confusion(y_true: IntArray, proba: FloatArray, thresholds: Sequence[float]) -> list[list[int]]:
    """Confusion matrix (rows = true, columns = predicted) in class order none/low/high."""
    matrix = confusion_matrix(y_true, decide(proba, thresholds), labels=list(range(N_CLASSES)))
    return [[int(v) for v in row] for row in matrix]


def objective_value(metrics: dict[str, float], objective: str) -> float:
    """Score used to rank trials; undefined (NaN) scores rank below every real score."""
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown objective {objective!r}; choose from {sorted(OBJECTIVES)}")
    value = metrics[OBJECTIVES[objective]]
    return -math.inf if math.isnan(value) else value
