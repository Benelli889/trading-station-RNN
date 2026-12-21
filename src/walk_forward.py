"""Walk-forward evaluation, baseline and cost-aware backtest for trough detection.

The module is independent of TensorFlow: models are passed in as ``Predictor``
callables, so the CNN and the logistic-regression baseline are evaluated under
identical conditions (same folds, same features, same threshold rule).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

FloatArray = npt.NDArray[np.float32 | np.float64]

# (X_train, y_train, X_validation, y_validation, X_test, seed) -> (validation_proba, test_proba)
Predictor = Callable[
    [FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, int],
    tuple[FloatArray, FloatArray],
]

METRIC_NAMES = (
    "positive_rate",
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "trades",
    "mean_trade_return",
    "total_return",
    "win_rate",
)


@dataclass(frozen=True)
class Fold:
    """Index ranges (over window samples) of one expanding-window fold."""

    train: slice
    validation: slice
    test: slice


@dataclass(frozen=True)
class Candidate:
    """A model under evaluation and the seeds it is run with."""

    name: str
    predictor: Predictor
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class BacktestResult:
    """Summary of one long-only backtest; returns are net of fees and slippage."""

    trades: int
    mean_trade_return: float
    total_return: float
    win_rate: float


@dataclass(frozen=True)
class RunResult:
    """Metrics of one model on one fold with one seed.

    ``metrics`` holds the classification metrics and the realistic backtest.
    ``reference`` holds the backtest without signal delay and costs, which
    shows how optimistic the naive evaluation would be.
    """

    fold: int
    seed: int
    metrics: dict[str, float]
    reference: dict[str, float]


def make_walk_forward_folds(
    n_samples: int,
    window: int,
    n_folds: int,
    initial_fraction: float = 0.4,
    validation_fraction: float = 0.2,
) -> list[Fold]:
    """Create expanding-window folds with chronologically ordered blocks.

    The first ``initial_fraction`` of the samples is the minimum training span.
    The rest is divided into ``n_folds`` consecutive test blocks. For each fold
    the data before the test block is split into train and validation (the last
    ``validation_fraction``). Consecutive blocks are separated by ``window``
    samples, because neighbouring windows share bars.

    Raises:
        ValueError: If a fold would contain an empty train/validation/test part.
    """
    initial = int(n_samples * initial_fraction)
    test_size = (n_samples - initial) // n_folds
    folds: list[Fold] = []
    for k in range(n_folds):
        test_start = initial + k * test_size
        test_end = n_samples if k == n_folds - 1 else test_start + test_size
        fit_end = test_start - window
        validation_start = int(fit_end * (1 - validation_fraction))
        train_end = validation_start - window
        if train_end <= 0 or fit_end <= validation_start or test_end <= test_start:
            raise ValueError("Zu wenig Fenster für die gewünschte Anzahl Folds.")
        folds.append(
            Fold(slice(0, train_end), slice(validation_start, fit_end), slice(test_start, test_end))
        )
    return folds


def select_threshold(y_true: FloatArray, proba: FloatArray) -> float:
    """Return the probability threshold with the best F1 score.

    Falls back to 0.5 if ``y_true`` contains no positives.
    """
    if not y_true.any():
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[f1.argmax()])


def classification_metrics(
    y_true: FloatArray, proba: FloatArray, threshold: float
) -> dict[str, float]:
    """Compute ranking and threshold metrics; ranking metrics are NaN for single-class data."""
    pred = (proba >= threshold).astype(int)
    has_both_classes = 0 < y_true.sum() < len(y_true)
    return {
        "positive_rate": float(y_true.mean()),
        "average_precision": (
            float(average_precision_score(y_true, proba)) if y_true.any() else math.nan
        ),
        "roc_auc": float(roc_auc_score(y_true, proba)) if has_both_classes else math.nan,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def backtest_long(
    close: FloatArray,
    entry_bars: Sequence[int],
    hold_bars: int,
    fee: float,
    slippage: float,
) -> BacktestResult:
    """Simulate long trades entered at ``close[entry]`` and exited ``hold_bars`` later.

    Entry and exit each pay ``slippage`` (adverse price move) and ``fee`` (both as
    fractions). Signals that fall into an open position, or whose exit lies behind
    the end of the data, are skipped.
    """
    returns: list[float] = []
    last_exit = -1
    for entry in sorted(entry_bars):
        exit_bar = entry + hold_bars
        if entry <= last_exit or exit_bar >= len(close):
            continue
        buy = close[entry] * (1 + slippage) * (1 + fee)
        sell = close[exit_bar] * (1 - slippage) * (1 - fee)
        returns.append(float(sell / buy - 1))
        last_exit = exit_bar
    if not returns:
        return BacktestResult(0, math.nan, 0.0, math.nan)
    return BacktestResult(
        trades=len(returns),
        mean_trade_return=float(np.mean(returns)),
        total_return=float(np.prod(1 + np.asarray(returns)) - 1),
        win_rate=float(np.mean(np.asarray(returns) > 0)),
    )


def _backtest_metrics(result: BacktestResult) -> dict[str, float]:
    return {
        "trades": float(result.trades),
        "mean_trade_return": result.mean_trade_return,
        "total_return": result.total_return,
        "win_rate": result.win_rate,
    }


def logistic_regression_predictor(
    x_train: FloatArray,
    y_train: FloatArray,
    x_validation: FloatArray,
    y_validation: FloatArray,
    x_test: FloatArray,
    seed: int,
) -> tuple[FloatArray, FloatArray]:
    """Baseline: class-balanced logistic regression on the flattened window features.

    The scaler is fitted on the training part only. ``y_validation`` and ``seed``
    are unused (the solver is deterministic) and only match the ``Predictor`` API.
    """
    del y_validation, seed
    scaler = StandardScaler()
    train_flat = scaler.fit_transform(x_train.reshape(len(x_train), -1))
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(train_flat, y_train)

    def proba(x: FloatArray) -> FloatArray:
        flat = scaler.transform(x.reshape(len(x), -1))
        return np.asarray(model.predict_proba(flat)[:, 1])

    return proba(x_validation), proba(x_test)


def run_walk_forward(
    x: FloatArray,
    y: FloatArray,
    centers: npt.NDArray[np.int_],
    close: FloatArray,
    candidates: Sequence[Candidate],
    folds: Sequence[Fold],
    window: int,
    hold_bars: int,
    fee: float,
    slippage: float,
) -> dict[str, list[RunResult]]:
    """Evaluate every candidate on every fold and seed.

    The threshold is chosen on the validation part and applied once to the test
    block. The realistic backtest enters at the last bar of the window
    (``center + window // 2``), the earliest moment the local minimum can be
    confirmed, and pays fees and slippage. The reference backtest enters at the
    centre bar itself without costs.
    """
    delay = window // 2
    results: dict[str, list[RunResult]] = {c.name: [] for c in candidates}
    for fold_number, fold in enumerate(folds):
        for candidate in candidates:
            for seed in candidate.seeds:
                validation_proba, test_proba = candidate.predictor(
                    x[fold.train],
                    y[fold.train],
                    x[fold.validation],
                    y[fold.validation],
                    x[fold.test],
                    seed,
                )
                threshold = select_threshold(y[fold.validation], validation_proba)
                test_centers = centers[fold.test][test_proba >= threshold]
                metrics = classification_metrics(y[fold.test], test_proba, threshold)
                entries = (test_centers + delay).tolist()
                metrics.update(
                    _backtest_metrics(backtest_long(close, entries, hold_bars, fee, slippage))
                )
                reference = _backtest_metrics(
                    backtest_long(close, test_centers.tolist(), hold_bars, 0.0, 0.0)
                )
                results[candidate.name].append(RunResult(fold_number, seed, metrics, reference))
    return results


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation, ignoring NaN; (NaN, NaN) if nothing is left."""
    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    if array.size == 0:
        return math.nan, math.nan
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


def summarize(runs: Sequence[RunResult], reference: bool = False) -> dict[str, tuple[float, float]]:
    """Aggregate metrics over all runs (folds x seeds) as (mean, std)."""
    names = METRIC_NAMES[5:] if reference else METRIC_NAMES
    return {
        name: mean_std([(run.reference if reference else run.metrics)[name] for run in runs])
        for name in names
    }


def _cell(value: tuple[float, float], percent: bool = False) -> str:
    mean, std = value
    if math.isnan(mean):
        return "n/a"
    scale = 100 if percent else 1
    digits = 2 if percent else 3
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def format_report(results: dict[str, list[RunResult]]) -> str:
    """Render mean ± std tables (classification and backtest) for all candidates."""
    lines = [
        "Walk-Forward-Auswertung (Mittelwert ± Streuung über Folds x Seeds)",
        f"{'Modell':<24}{'Runs':>5}{'Pos.-Rate':>16}{'AP':>16}{'ROC-AUC':>16}"
        f"{'Precision':>16}{'Recall':>16}",
    ]
    for name, runs in results.items():
        s = summarize(runs)
        lines.append(
            f"{name:<24}{len(runs):>5}{_cell(s['positive_rate']):>16}"
            f"{_cell(s['average_precision']):>16}{_cell(s['roc_auc']):>16}"
            f"{_cell(s['precision']):>16}{_cell(s['recall']):>16}"
        )
    lines += [
        "",
        "Backtest je Fold, Rendite in % (Long, feste Haltedauer)",
        f"{'Variante':<54}{'Trades':>14}{'Ø Trade-Ren.':>16}{'Gesamt-Ren.':>16}"
        f"{'Trefferquote':>16}",
    ]
    for name, runs in results.items():
        for label, is_reference in (
            ("Verzögerung+Kosten", False),
            ("ohne Verzögerung/Kosten", True),
        ):
            s = summarize(runs, reference=is_reference)
            lines.append(
                f"{f'{name} ({label})':<54}{_cell(s['trades']):>14}"
                f"{_cell(s['mean_trade_return'], True):>16}{_cell(s['total_return'], True):>16}"
                f"{_cell(s['win_rate']):>16}"
            )
    return "\n".join(lines)
