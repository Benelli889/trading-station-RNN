import itertools
import math

import numpy as np
import pytest

from walk_forward import (
    Candidate,
    backtest_long,
    classification_metrics,
    format_report,
    logistic_regression_predictor,
    make_walk_forward_folds,
    mean_std,
    run_walk_forward,
    select_threshold,
)

WINDOW = 13


def test_should_keep_folds_chronological_and_separated_by_window_when_creating_folds():
    folds = make_walk_forward_folds(n_samples=500, window=WINDOW, n_folds=4)

    assert len(folds) == 4
    for fold in folds:
        assert fold.train.start == 0
        assert fold.train.stop + WINDOW <= fold.validation.start
        assert fold.validation.stop + WINDOW <= fold.test.start
    for previous, current in itertools.pairwise(folds):
        assert previous.test.stop == current.test.start
        assert current.train.stop > previous.train.stop
    assert folds[-1].test.stop == 500


def test_should_raise_value_error_when_too_few_samples_for_folds():
    with pytest.raises(ValueError, match="Zu wenig Fenster"):
        make_walk_forward_folds(n_samples=60, window=WINDOW, n_folds=4)


def test_should_deduct_fees_and_slippage_when_backtesting_flat_prices():
    close = np.full(30, 100.0)

    result = backtest_long(close, [2], hold_bars=5, fee=0.001, slippage=0.001)

    expected = (1 - 0.001) ** 2 / (1 + 0.001) ** 2 - 1
    assert result.trades == 1
    assert result.mean_trade_return == pytest.approx(expected)
    assert result.win_rate == 0.0


def test_should_skip_overlapping_and_out_of_range_signals_when_backtesting():
    close = np.linspace(100, 130, 30)

    result = backtest_long(close, [2, 4, 10, 28], hold_bars=5, fee=0.0, slippage=0.0)

    # 2 -> exit 7; 4 overlaps; 10 -> exit 15; 28 would exit beyond the data.
    assert result.trades == 2
    assert result.total_return == pytest.approx((close[7] / close[2]) * (close[15] / close[10]) - 1)


def test_should_return_zero_trades_when_no_signals():
    result = backtest_long(np.ones(10), [], hold_bars=2, fee=0.0, slippage=0.0)

    assert result.trades == 0
    assert math.isnan(result.mean_trade_return)
    assert result.total_return == 0.0


def test_should_return_nan_ranking_metrics_when_test_has_single_class():
    y = np.zeros(10, dtype=np.float32)

    metrics = classification_metrics(y, np.linspace(0, 1, 10), threshold=0.5)

    assert math.isnan(metrics["roc_auc"])
    assert math.isnan(metrics["average_precision"])
    assert metrics["recall"] == 0.0


def test_should_fall_back_to_half_when_validation_has_no_positives():
    assert select_threshold(np.zeros(5), np.linspace(0, 1, 5)) == 0.5


def test_should_ignore_nan_when_computing_mean_std():
    assert mean_std([1.0, 3.0, math.nan]) == pytest.approx((2.0, math.sqrt(2.0)))
    assert all(math.isnan(v) for v in mean_std([math.nan]))


def test_should_run_all_folds_and_seeds_with_baseline_and_cost_aware_backtest():
    rng = np.random.default_rng(0)
    n = 400
    close = 100 + np.cumsum(rng.normal(0, 0.3, n + WINDOW - 1))
    centers = np.arange(n) + WINDOW // 2
    x = rng.normal(size=(n, WINDOW, 5)).astype(np.float32)
    y = (rng.random(n) < 0.15).astype(np.float32)
    # Make the label learnable: the first feature of the centre bar reveals it.
    x[:, WINDOW // 2, 0] += 3 * y
    folds = make_walk_forward_folds(n, WINDOW, 3)
    candidates = [Candidate("LR", logistic_regression_predictor, (0,))]

    results = run_walk_forward(
        x, y, centers, close, candidates, folds, WINDOW, hold_bars=6, fee=0.0006, slippage=0.0005
    )

    runs = results["LR"]
    assert [run.fold for run in runs] == [0, 1, 2]
    assert all(run.metrics["roc_auc"] > 0.8 for run in runs)
    assert "LR (Verzögerung+Kosten)" in format_report(results)
