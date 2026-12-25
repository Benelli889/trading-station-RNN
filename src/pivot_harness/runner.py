"""Nested walk-forward harness: tune a pivot CNN against a chosen metric and evaluate it.

Procedure per expanding-window fold (train < validation < test, chronological, separated
by an embargo):

1. Fit the feature scaler on the bars of the training part only.
2. Train every hyper-parameter trial on the training part (early stopping on validation).
3. Pick per-class decision thresholds on validation and score the trial there.
4. Select the trial with the best validation score for the chosen objective.
5. Evaluate only that trial on the untouched test block.

Because the selection of a fold never sees that fold's test block, the reported test
metrics are not biased by the search. Each fold repeats the search on its own data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
from sklearn.preprocessing import StandardScaler

from pivot_harness.features import (
    PivotDataset,
    build_dataset,
    load_ohlcv,
    make_windows,
    window_labels,
)
from pivot_harness.metrics import (
    OBJECTIVES,
    confusion,
    objective_value,
    pivot_metrics,
    select_thresholds,
)
from pivot_harness.model import (
    CnnParams,
    Trainer,
    generate_trials,
    logistic_regression_trainer,
    make_cnn_trainer,
)
from walk_forward import Fold, make_walk_forward_folds, mean_std

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float32 | np.float64]

REPORT_METRICS = (
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("iou", "IoU"),
    ("average_precision", "mAP"),
    ("roc_auc", "ROC-AUC"),
)


@dataclass(frozen=True)
class HarnessConfig:
    """All experiment parameters; stored with every run for reproducibility."""

    data_path: Path
    objective: str = "f1"
    sequence_length: int = 32
    pivot_left: int = 5
    pivot_right: int = 5
    n_folds: int = 4
    initial_fraction: float = 0.4
    validation_fraction: float = 0.2
    n_trials: int = 8
    seed: int = 42
    max_epochs: int = 200
    patience: int = 15
    include_baseline: bool = True

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(
                f"Unknown objective {self.objective!r}; choose from {sorted(OBJECTIVES)}"
            )
        if self.n_folds < 1:
            raise ValueError("n_folds must be at least 1")
        if not 0 < self.initial_fraction < 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("initial_fraction and validation_fraction must be in (0, 1)")
        if self.max_epochs < 1 or self.patience < 1:
            raise ValueError("max_epochs and patience must be at least 1")


@dataclass(frozen=True)
class ModelSpec:
    """A model family, its trainer and the hyper-parameter trials to search."""

    name: str
    trainer: Trainer
    trials: tuple[CnnParams, ...]


@dataclass(frozen=True)
class FoldResult:
    """Outcome of one model on one fold; ``test`` is for the selected trial only."""

    fold: int
    model: str
    params: dict[str, float]
    thresholds: tuple[float, float]
    validation_score: float
    trial_scores: tuple[float, ...]
    validation: dict[str, float]
    test: dict[str, float]
    confusion: list[list[int]]
    fit_seconds: float
    sizes: dict[str, int] = field(default_factory=dict)


def embargo_for(config: HarnessConfig) -> int:
    """Gap (in samples) between consecutive blocks.

    Windows of neighbouring samples share bars, and a label looks ``pivot_right`` bars
    ahead; ``sequence_length + pivot_right`` keeps both from crossing a block boundary.
    """
    return config.sequence_length + config.pivot_right


def make_folds(dataset: PivotDataset, config: HarnessConfig) -> list[Fold]:
    """Expanding-window folds over the dataset's samples (see ``embargo_for``)."""
    return make_walk_forward_folds(
        dataset.n_samples,
        embargo_for(config),
        config.n_folds,
        config.initial_fraction,
        config.validation_fraction,
    )


def scale_features_for_fold(dataset: PivotDataset, fold: Fold) -> FloatArray:
    """Standardise all bars with statistics from the training bars only."""
    last_train_bar = fold.train.stop - 1 + dataset.sequence_length - 1
    scaler = StandardScaler().fit(dataset.features[: last_train_bar + 1])
    return np.asarray(scaler.transform(dataset.features))


def evaluate_fold(
    dataset: PivotDataset,
    fold: Fold,
    fold_number: int,
    config: HarnessConfig,
    models: Sequence[ModelSpec],
) -> list[FoldResult]:
    """Run the search for every model on one fold and evaluate the winner on test."""
    length = dataset.sequence_length
    scaled = scale_features_for_fold(dataset, fold)
    x_train = make_windows(scaled, length, fold.train)
    x_val = make_windows(scaled, length, fold.validation)
    x_test = make_windows(scaled, length, fold.test)
    y_train = window_labels(dataset.labels, length, fold.train)
    y_val = window_labels(dataset.labels, length, fold.validation)
    y_test = window_labels(dataset.labels, length, fold.test)
    sizes = {"train": len(y_train), "validation": len(y_val), "test": len(y_test)}

    results: list[FoldResult] = []
    for spec in models:
        started = time.perf_counter()
        best_score = -math.inf
        best_index = -1
        best_predict = None
        best_validation: dict[str, float] = {}
        best_thresholds = (0.5, 0.5)
        scores: list[float] = []
        for trial_index, params in enumerate(spec.trials):
            predict = spec.trainer(
                x_train, y_train, x_val, y_val, params, config.seed + trial_index
            )
            validation_proba = predict(x_val)
            thresholds = select_thresholds(y_val, validation_proba)
            validation = pivot_metrics(y_val, validation_proba, thresholds)
            score = objective_value(validation, config.objective)
            scores.append(score)
            logger.info(
                "fold=%d model=%s trial=%d %s(validation)=%.4f",
                fold_number,
                spec.name,
                trial_index,
                config.objective,
                score,
            )
            if best_predict is None or score > best_score:
                best_score, best_index, best_predict = score, trial_index, predict
                best_validation, best_thresholds = validation, thresholds

        assert best_predict is not None  # every spec has at least one trial
        test_proba = best_predict(x_test)
        results.append(
            FoldResult(
                fold=fold_number,
                model=spec.name,
                params={k: float(v) for k, v in asdict(spec.trials[best_index]).items()},
                thresholds=best_thresholds,
                validation_score=best_score,
                trial_scores=tuple(scores),
                validation=best_validation,
                test=pivot_metrics(y_test, test_proba, best_thresholds),
                confusion=confusion(y_test, test_proba, best_thresholds),
                fit_seconds=time.perf_counter() - started,
                sizes=sizes,
            )
        )
    return results


def default_models(config: HarnessConfig) -> list[ModelSpec]:
    """CNN with random search plus (optionally) the logistic-regression baseline."""
    models = [
        ModelSpec(
            "CNN",
            make_cnn_trainer(config.max_epochs, config.patience),
            generate_trials(config.n_trials, config.seed),
        )
    ]
    if config.include_baseline:
        models.append(ModelSpec("Logistic regression", logistic_regression_trainer, (CnnParams(),)))
    return models


def run_harness(
    dataset: PivotDataset, config: HarnessConfig, models: Sequence[ModelSpec]
) -> list[FoldResult]:
    """Evaluate all models on all walk-forward folds."""
    results: list[FoldResult] = []
    for fold_number, fold in enumerate(make_folds(dataset, config)):
        results += evaluate_fold(dataset, fold, fold_number, config, models)
    return results


def _cell(values: Sequence[float]) -> str:
    mean, std = mean_std(values)
    return "n/a" if math.isnan(mean) else f"{mean:.3f}±{std:.3f}"


def format_report(results: Sequence[FoldResult], config: HarnessConfig) -> str:
    """Render mean ± std (over folds) of the test metrics plus selected hyper-parameters."""
    lines = [
        f"Walk-Forward-Auswertung (Testblöcke, Mittelwert ± Streuung über Folds); "
        f"Optimierungsziel: {config.objective} (auf Validierung)",
        f"{'Modell':<22}{'Folds':>6}" + "".join(f"{label:>14}" for _, label in REPORT_METRICS),
    ]
    models = list(dict.fromkeys(r.model for r in results))
    for model in models:
        rows = [r for r in results if r.model == model]
        lines.append(
            f"{model:<22}{len(rows):>6}"
            + "".join(f"{_cell([r.test[key] for r in rows]):>14}" for key, _ in REPORT_METRICS)
        )
    rows = list(results)
    lines += [
        "",
        "Referenz: Accuracy der Mehrheitsklasse "
        f"{_cell([r.test['majority_accuracy'] for r in rows])}; "
        "Zufalls-AP je Klasse = Positivrate (Tief "
        f"{_cell([r.test['pivot_low_rate'] for r in rows])}, "
        f"Hoch {_cell([r.test['pivot_high_rate'] for r in rows])})",
        "",
        "Gewählte CNN-Parameter je Fold (Validierungsscore → Test):",
    ]
    for r in results:
        if r.model != "CNN":
            continue
        shown = " ".join(f"{k}={v:g}" for k, v in r.params.items())
        lines.append(
            f"  Fold {r.fold}: val_{config.objective}={r.validation_score:.3f} "
            f"test_{config.objective}={_objective_test(r, config):.3f} | {shown}"
        )
    return "\n".join(lines)


def _objective_test(result: FoldResult, config: HarnessConfig) -> float:
    value = objective_value(result.test, config.objective)
    return math.nan if value == -math.inf else value


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def environment_info() -> dict[str, str]:
    """Versions needed to reproduce a run (TensorFlow only if installed)."""
    import importlib.metadata as metadata

    info = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "tensorflow", "keras"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            info[package] = "not installed"
    return info


def save_run(
    output_dir: Path,
    config: HarnessConfig,
    dataset: PivotDataset,
    results: Sequence[FoldResult],
    report: str,
) -> Path:
    """Write configuration, data fingerprint, environment and all results as JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(config.data_path.read_bytes()).hexdigest()
    payload = {
        "config": asdict(config),
        "data_sha256": digest,
        "feature_names": list(dataset.feature_names),
        "n_bars": len(dataset.labels),
        "n_samples": dataset.n_samples,
        "environment": environment_info(),
        "results": [asdict(r) for r in results],
        "report": report,
    }
    path = output_dir / f"pivot_harness_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(_json_safe(payload), file, indent=2)
    return path


def run_from_config(config: HarnessConfig, output_dir: Path | None = None) -> str:
    """Load data, run the harness, and return (and optionally persist) the report."""
    dataset = build_dataset(
        load_ohlcv(config.data_path), config.sequence_length, config.pivot_left, config.pivot_right
    )
    labels = np.bincount(dataset.labels, minlength=3)
    logger.info(
        "bars=%d samples=%d features=%d class_counts(none/low/high)=%s",
        len(dataset.labels),
        dataset.n_samples,
        len(dataset.feature_names),
        labels.tolist(),
    )
    results = run_harness(dataset, config, default_models(config))
    report = format_report(results, config)
    if output_dir is not None:
        path = save_run(output_dir, config, dataset, results, report)
        logger.info("results written to %s", path)
    return report
