import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pivot_harness.features import (
    HIGH,
    LOW,
    NONE,
    WARMUP_BARS,
    PivotDataset,
    build_dataset,
    build_feature_frame,
    load_ohlcv,
    make_pivot_labels,
    make_windows,
    validate_ohlcv,
    window_labels,
)
from pivot_harness.metrics import (
    decide,
    objective_value,
    pivot_metrics,
    select_thresholds,
)
from pivot_harness.model import (
    SEARCH_SPACE,
    CnnParams,
    class_weights,
    generate_trials,
    logistic_regression_trainer,
)
from pivot_harness.runner import (
    HarnessConfig,
    ModelSpec,
    embargo_for,
    format_report,
    make_folds,
    run_harness,
    save_run,
    scale_features_for_fold,
)

SEQUENCE_LENGTH = 8
PIVOT_RIGHT = 3


def make_ohlcv(n_bars: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n_bars)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.002, n_bars)) * close
    index = pd.date_range("2026-01-01", periods=n_bars, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "volume": rng.uniform(100, 1000, n_bars),
        },
        index=index,
    )


def make_synthetic_dataset(n_bars: int = 600, seed: int = 1) -> PivotDataset:
    """Feature 0/1 are (noisy-free) indicators of pivot low/high, feature 2 is noise."""
    rng = np.random.default_rng(seed)
    labels = np.full(n_bars, NONE, dtype=np.int8)
    labels[rng.random(n_bars) < 0.08] = LOW
    labels[(rng.random(n_bars) < 0.08) & (labels == NONE)] = HIGH
    features = np.column_stack([labels == LOW, labels == HIGH, rng.normal(size=n_bars)]).astype(
        float
    )
    return PivotDataset(
        features=features,
        labels=labels,
        feature_names=("is_low", "is_high", "noise"),
        index=pd.date_range("2026-01-01", periods=n_bars, freq="15min", tz="UTC"),
        close=np.ones(n_bars),
        sequence_length=SEQUENCE_LENGTH,
        pivot_left=2,
        pivot_right=PIVOT_RIGHT,
    )


def synthetic_config(**overrides: object) -> HarnessConfig:
    values: dict[str, object] = {
        "data_path": Path("unused.csv"),
        "sequence_length": SEQUENCE_LENGTH,
        "pivot_right": PIVOT_RIGHT,
        "n_folds": 3,
    }
    values.update(overrides)
    return HarnessConfig(**values)  # type: ignore[arg-type]


def oracle_trainer(x_train, y_train, x_validation, y_validation, params, seed):
    """Reads the label indicators from the last bar; filters==8 is right, anything else inverted."""
    del x_train, y_train, x_validation, y_validation, seed
    inverted = params.filters != 8

    def predict(windows):
        low = (windows[:, -1, 0] > 0).astype(float)
        high = (windows[:, -1, 1] > 0).astype(float)
        if inverted:
            low, high = 1 - low, 1 - high
        none = np.clip(1 - low - high, 0, 1)
        return np.column_stack([none, low, high])

    return predict


# ---------------------------------------------------------------- features


def test_should_label_bar_t_with_flag_at_t_plus_right_when_making_pivot_labels():
    flags = np.zeros(12)
    flags[5], flags[10] = -1, 1

    labels = make_pivot_labels(flags, pivot_right=5)

    assert len(labels) == 12 - 5
    assert labels[0] == LOW
    assert labels[5] == HIGH
    assert np.count_nonzero(labels) == 2


def test_should_label_the_true_turning_bar_when_price_forms_a_v():
    n_bars, bottom = 200, 120
    close = 100 + 0.5 * np.abs(np.arange(n_bars) - bottom)
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.full(n_bars, 500.0),
        },
        index=pd.date_range("2026-01-01", periods=n_bars, freq="15min", tz="UTC"),
    )

    dataset = build_dataset(frame, SEQUENCE_LENGTH, pivot_left=5, pivot_right=5)

    low_bars = np.flatnonzero(dataset.labels == LOW) + WARMUP_BARS
    assert low_bars.tolist() == [bottom]


def test_should_not_use_future_bars_when_building_features():
    ohlcv = make_ohlcv(300)

    full = build_feature_frame(ohlcv, 5, 5)
    truncated = build_feature_frame(ohlcv.iloc[:200], 5, 5)

    np.testing.assert_allclose(
        truncated.iloc[WARMUP_BARS:].to_numpy(),
        full.iloc[WARMUP_BARS:200].to_numpy(),
        rtol=1e-9,
        atol=1e-12,
    )


def test_should_return_finite_features_and_unlabeled_tail_dropped_when_building_dataset():
    ohlcv = make_ohlcv(300)

    dataset = build_dataset(ohlcv, SEQUENCE_LENGTH, 5, 5)

    assert np.isfinite(dataset.features).all()
    assert len(dataset.features) == len(dataset.labels) == 300 - WARMUP_BARS - 5
    assert dataset.features.shape[1] == len(dataset.feature_names) == 19
    assert dataset.index[0] == ohlcv.index[WARMUP_BARS]


def test_should_cut_windows_aligned_with_last_bar_label():
    features = np.arange(20, dtype=float).reshape(-1, 1)
    labels = np.arange(20, dtype=np.int8)

    windows = make_windows(features, 4, slice(2, 5))
    targets = window_labels(labels, 4, slice(2, 5))

    assert windows.shape == (3, 4, 1)
    assert windows[0, :, 0].tolist() == [2, 3, 4, 5]
    assert targets.tolist() == [5, 6, 7]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda f: f.drop(columns="volume"), "Missing OHLCV"),
        (lambda f: f.iloc[::-1], "increasing"),
        (lambda f: f.assign(close=-1.0), "positive"),
        (lambda f: f.assign(high=f["low"] - 1, low=f["low"]), "high < low|positive"),
    ],
)
def test_should_raise_value_error_when_ohlcv_is_invalid(mutation, message):
    with pytest.raises(ValueError, match=message):
        validate_ohlcv(mutation(make_ohlcv(60)))


def test_should_raise_value_error_when_too_few_bars():
    with pytest.raises(ValueError, match="Too few bars"):
        build_dataset(make_ohlcv(WARMUP_BARS + 10), SEQUENCE_LENGTH, 5, 5)


def test_should_load_csv_with_utc_index(tmp_path):
    path = tmp_path / "bars.csv"
    make_ohlcv(60).rename_axis("timestamp").to_csv(path)

    frame = load_ohlcv(path)

    assert len(frame) == 60
    assert str(frame.index.tz) == "UTC"


def test_should_reject_unsupported_file_type(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        load_ohlcv(tmp_path / "bars.parquet")


# ----------------------------------------------------------------- metrics


def test_should_score_one_when_probabilities_are_perfect():
    y = np.array([0, 1, 0, 2, 0, 1, 2, 0])
    proba = np.eye(3)[y]

    metrics = pivot_metrics(y, proba, (0.5, 0.5))

    for key in ("accuracy", "precision", "recall", "f1", "iou", "average_precision", "roc_auc"):
        assert metrics[key] == pytest.approx(1.0)


def test_should_compute_iou_precision_recall_from_hand_counted_example():
    # pivot_low: TP=1, FP=1, FN=1; pivot_high: TP=1, FP=0, FN=0
    y = np.array([1, 1, 0, 0, 2])
    pred = np.array([1, 0, 1, 0, 2])
    proba = np.eye(3)[pred]

    metrics = pivot_metrics(y, proba, (0.5, 0.5))

    assert metrics["pivot_low_iou"] == pytest.approx(1 / 3)
    assert metrics["pivot_low_precision"] == pytest.approx(0.5)
    assert metrics["pivot_low_recall"] == pytest.approx(0.5)
    assert metrics["pivot_low_f1"] == pytest.approx(0.5)
    assert metrics["iou"] == pytest.approx((1 / 3 + 1) / 2)
    assert metrics["accuracy"] == pytest.approx(3 / 5)
    assert metrics["majority_accuracy"] == pytest.approx(2 / 5)


def test_should_ignore_class_without_positives_in_macro_average():
    y = np.array([0, 0, 1, 1, 0, 0])
    proba = np.array([[0.9, 0.1, 0.0]] * 2 + [[0.1, 0.9, 0.0]] * 2 + [[0.8, 0.2, 0.0]] * 2)

    metrics = pivot_metrics(y, proba, (0.5, 0.5))

    assert math.isnan(metrics["pivot_high_roc_auc"])
    assert metrics["roc_auc"] == pytest.approx(metrics["pivot_low_roc_auc"])


def test_should_prefer_larger_threshold_ratio_when_both_pivot_classes_fire():
    proba = np.array([[0.0, 0.6, 0.7], [0.0, 0.1, 0.1]])

    decided = decide(proba, (0.3, 0.6))

    assert decided.tolist() == [LOW, NONE]


def test_should_raise_value_error_when_proba_shape_is_wrong():
    with pytest.raises(ValueError, match="shape"):
        select_thresholds(np.array([0, 1]), np.zeros((2, 2)))


def test_should_rank_nan_below_any_real_score_and_reject_unknown_objective():
    assert objective_value({"f1": math.nan}, "f1") == -math.inf
    with pytest.raises(ValueError, match="Unknown objective"):
        objective_value({}, "sharpe")


# ------------------------------------------------------------------- model


def test_should_generate_deterministic_unique_trials_with_default_first():
    first = generate_trials(10, seed=3)
    second = generate_trials(10, seed=3)

    assert first == second
    assert first[0] == CnnParams()
    assert len(set(first)) == 10
    assert all(getattr(t, name) in SEARCH_SPACE[name] for t in first[1:] for name in SEARCH_SPACE)


def test_should_raise_value_error_when_trial_count_is_invalid():
    with pytest.raises(ValueError, match="n_trials"):
        generate_trials(0, seed=1)


def test_should_raise_value_error_when_a_class_is_missing_in_training():
    with pytest.raises(ValueError, match="Every class"):
        class_weights(np.array([0, 0, 1, 1]))


def test_should_weight_rare_classes_higher():
    weights = class_weights(np.array([0] * 8 + [1] + [2]))

    assert weights[1] > weights[0]
    assert weights[1] == pytest.approx(weights[2])


# ------------------------------------------------------------------ runner


def test_should_reject_unknown_objective_in_config():
    with pytest.raises(ValueError, match="Unknown objective"):
        synthetic_config(objective="sharpe")


def test_should_keep_folds_chronological_with_embargo_when_making_folds():
    dataset = make_synthetic_dataset()
    config = synthetic_config()

    folds = make_folds(dataset, config)

    embargo = embargo_for(config)
    assert embargo == SEQUENCE_LENGTH + PIVOT_RIGHT
    for fold in folds:
        assert fold.train.stop + embargo <= fold.validation.start
        assert fold.validation.stop + embargo <= fold.test.start
    assert folds[-1].test.stop == dataset.n_samples


def test_should_fit_scaler_on_training_bars_only():
    dataset = make_synthetic_dataset()
    fold = make_folds(dataset, synthetic_config())[0]
    last_train_bar = fold.train.stop - 1 + SEQUENCE_LENGTH - 1
    shifted = dataset.features.copy()
    shifted[fold.validation.start :] += 1e6  # must not influence the scaler
    other = PivotDataset(**{**dataset.__dict__, "features": shifted})

    scaled = scale_features_for_fold(dataset, fold)
    scaled_other = scale_features_for_fold(other, fold)

    np.testing.assert_allclose(scaled[: last_train_bar + 1], scaled_other[: last_train_bar + 1])
    np.testing.assert_allclose(scaled[: last_train_bar + 1].mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(scaled[: last_train_bar + 1].std(axis=0), 1, atol=1e-9)


def test_should_select_trial_on_validation_and_evaluate_test_once_per_fold():
    dataset = make_synthetic_dataset()
    config = synthetic_config(objective="f1")
    trials = (CnnParams(filters=16), CnnParams(filters=8))  # the second one is the oracle
    test_sizes = {
        len(range(*f.test.indices(dataset.n_samples))) for f in make_folds(dataset, config)
    }
    test_predictions: list[int] = []

    def counting_trainer(*args):
        predict = oracle_trainer(*args)

        def wrapped(windows):
            if len(windows) in test_sizes:
                test_predictions.append(len(windows))
            return predict(windows)

        return wrapped

    results = run_harness(dataset, config, [ModelSpec("oracle", counting_trainer, trials)])

    assert [r.params["filters"] for r in results] == [8.0] * config.n_folds
    assert all(r.test["f1"] == pytest.approx(1.0) for r in results)
    assert all(r.trial_scores[1] > r.trial_scores[0] for r in results)
    assert len(test_predictions) == config.n_folds  # test touched only for the winner


def test_should_run_logistic_regression_baseline_and_report_all_metrics():
    dataset = make_synthetic_dataset()
    config = synthetic_config()
    models = [ModelSpec("Baseline", logistic_regression_trainer, (CnnParams(),))]

    results = run_harness(dataset, config, models)
    report = format_report(results, config)

    assert len(results) == config.n_folds
    for label in ("Accuracy", "Precision", "Recall", "F1", "IoU", "mAP", "ROC-AUC"):
        assert label in report
    assert "Baseline" in report


def test_should_persist_run_as_valid_json_with_nan_as_null(tmp_path):
    dataset = make_synthetic_dataset()
    data_path = tmp_path / "bars.csv"
    data_path.write_text("timestamp,open\n", encoding="utf-8")
    config = synthetic_config(data_path=data_path, n_folds=2)
    results = run_harness(
        dataset, config, [ModelSpec("oracle", oracle_trainer, (CnnParams(filters=8),))]
    )

    path = save_run(tmp_path / "out", config, dataset, results, "report")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["feature_names"] == ["is_low", "is_high", "noise"]
    assert len(payload["results"]) == 2
    assert len(payload["data_sha256"]) == 64
    assert payload["config"]["objective"] == "f1"


# ------------------------------------------------------------ tensorflow


@pytest.mark.tensorflow
def test_should_build_cnn_with_causal_input_output_shapes():
    pytest.importorskip("tensorflow")
    from pivot_harness.model import build_cnn

    model = build_cnn(SEQUENCE_LENGTH, 5, CnnParams(n_blocks=3))

    assert model.input_shape == (None, SEQUENCE_LENGTH, 5)
    assert model.output_shape == (None, 3)


@pytest.mark.tensorflow
@pytest.mark.slow
def test_should_train_cnn_and_return_probabilities_that_sum_to_one():
    pytest.importorskip("tensorflow")
    from pivot_harness.model import make_cnn_trainer

    dataset = make_synthetic_dataset(300)
    windows = make_windows(dataset.features, SEQUENCE_LENGTH, slice(0, dataset.n_samples))
    y = window_labels(dataset.labels, SEQUENCE_LENGTH, slice(0, dataset.n_samples))

    predict = make_cnn_trainer(max_epochs=2, patience=1)(
        windows[:200], y[:200], windows[200:250], y[200:250], CnnParams(filters=4), 0
    )
    proba = predict(windows[250:])

    assert proba.shape == (len(windows) - 250, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
