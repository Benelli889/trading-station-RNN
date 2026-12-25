"""Data loading, feature engineering, pivot labels and sliding windows.

Tensor layout used throughout the harness::

    windows : (samples, sequence_length, features)   float32
    labels  : (bars,)                                int8, one label per bar

Sample ``j`` covers the bars ``j .. j + sequence_length - 1``; its label is the label of
its *last* bar. Every feature at bar ``t`` only uses bars ``<= t`` (causal).

Target definition: the label of bar ``t`` says whether ``t`` is a confirmed pivot low
(``LOW``), pivot high (``HIGH``) or neither (``NONE``). A pivot needs ``pivot_right``
following bars for confirmation, so the *label* looks ``pivot_right`` bars ahead while
the *input window* never does. Consequently the trailing ``pivot_right`` bars are
unlabeled and dropped, and splits must keep a gap (see ``runner.embargo_for``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from indicators import (
    MACD,
    Pivot_Points,
    Stochastic_Oscillator,
    bollinger_bands,
    on_balance_volume,
    parabolic_sar,
    rma,
    rsi,
    supertrend,
)

FloatArray = npt.NDArray[np.float32 | np.float64]
IntArray = npt.NDArray[np.int_]

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")

NONE, LOW, HIGH = 0, 1, 2
CLASS_NAMES = ("none", "pivot_low", "pivot_high")
N_CLASSES = len(CLASS_NAMES)

WARMUP_BARS = 50  # indicator start-up bars (MACD/EMA/Wilder smoothing) that are discarded
RMA_PERIOD = 20
OBV_WINDOW = 14


@dataclass(frozen=True)
class PivotDataset:
    """Unscaled bar features and aligned labels, ready for windowing.

    Attributes:
        features: Unscaled features, shape ``(bars, n_features)``.
        labels: Class per bar (``NONE``/``LOW``/``HIGH``), shape ``(bars,)``.
        feature_names: Column order of ``features``; fixed for training and inference.
        index: Timestamp of every bar.
        close: Close price of every bar (for reference / later backtests).
        sequence_length: Bars per window.
        pivot_left: Left bars of the pivot definition.
        pivot_right: Right (confirmation) bars of the pivot definition.
    """

    features: FloatArray
    labels: IntArray
    feature_names: tuple[str, ...]
    index: pd.DatetimeIndex
    close: FloatArray
    sequence_length: int
    pivot_left: int
    pivot_right: int

    @property
    def n_samples(self) -> int:
        """Number of windows that fit into the data."""
        return len(self.labels) - self.sequence_length + 1


def validate_ohlcv(frame: pd.DataFrame) -> None:
    """Check the OHLCV frame at the system boundary.

    Raises:
        ValueError: On missing columns, a non-increasing index, non-finite values,
            non-positive prices, negative volume or ``high < low``.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns: {missing}")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Index must be strictly increasing timestamps")
    values = frame[list(OHLCV_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("OHLCV contains NaN or infinite values")
    if (frame[["open", "high", "low", "close"]] <= 0).to_numpy().any():
        raise ValueError("Prices must be positive")
    if (frame["volume"] < 0).any():
        raise ValueError("Volume must not be negative")
    if (frame["high"] < frame["low"]).any():
        raise ValueError("Found bars with high < low")


def load_ohlcv(path: Path) -> pd.DataFrame:
    """Load OHLCV bars from a CSV or plain-array HDF5 file indexed by UTC timestamp.

    The HDF5 files of this repository store one array per column with int64 nanosecond
    timestamps (not pandas' HDFStore format).

    Raises:
        ValueError: For unsupported file types or invalid data.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
    elif suffix in {".h5", ".hdf5"}:
        import h5py

        with h5py.File(path, "r") as h5_file:
            frame = pd.DataFrame({name: h5_file[name][:] for name in h5_file})
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ns", utc=True)
        frame = frame.set_index("timestamp")
    else:
        raise ValueError(f"Unsupported file type: {path.suffix!r} (use .csv or .h5)")
    frame = frame.sort_index()
    validate_ohlcv(frame)
    return frame[list(OHLCV_COLUMNS)].astype(float)


def build_feature_frame(ohlcv: pd.DataFrame, pivot_left: int, pivot_right: int) -> pd.DataFrame:
    """Compute scale-free, causal model features for every bar.

    Price-level indicators are expressed relative to the close, so that the series is
    comparable across price regimes. The first ``WARMUP_BARS`` rows contain unstable or
    undefined values and must be discarded by the caller. The ``pivot_flag`` feature is
    the *confirmed* pivot signal: at bar ``t`` it reports a pivot that happened at
    ``t - pivot_right``, which is information that is available at ``t``.
    """
    close = ohlcv["close"]
    previous_close = close.shift()
    features = pd.DataFrame(index=ohlcv.index)

    for column in ("open", "high", "low", "close"):
        features[f"ret_{column}"] = np.log(ohlcv[column] / previous_close)
    features["log_volume"] = np.log1p(ohlcv["volume"])

    features["rsi"] = rsi(ohlcv)
    stoch_k, stoch_d = Stochastic_Oscillator(ohlcv)
    features["stoch_k"], features["stoch_d"] = stoch_k, stoch_d
    macd, macd_signal = MACD(ohlcv)
    features["macd"] = macd / close
    features["macd_signal"] = macd_signal / close
    features["macd_hist"] = (macd - macd_signal) / close

    pivots = Pivot_Points(ohlcv[["high", "low"]].copy(), pivot_left, pivot_right)
    features["pivot_flag"] = pivots["pivot_lowhigh"].astype(float)

    features["rma_dist"] = (close - rma(close, RMA_PERIOD)) / close
    st_line, st_direction = supertrend(ohlcv)
    features["supertrend_dist"] = (close - st_line) / close
    features["supertrend_dir"] = st_direction.astype(float)
    features["sar_dist"] = (close - parabolic_sar(ohlcv)) / close

    bands = ohlcv[["close"]].copy()
    bollinger_bands(bands)
    band_width = bands["bb_upper"] - bands["bb_lower"]
    features["bb_pct_b"] = (close - bands["bb_lower"]) / band_width
    features["bb_width"] = band_width / bands["bb_mid"]

    obv = on_balance_volume(ohlcv)
    features["obv_slope"] = (obv - obv.shift(OBV_WINDOW)) / ohlcv["volume"].rolling(
        OBV_WINDOW
    ).sum()

    # Zero ranges (flat bars) yield inf/NaN; carrying the last value forward is causal.
    return features.replace([np.inf, -np.inf], np.nan).ffill()


def make_pivot_labels(feature_flags: FloatArray, pivot_right: int) -> IntArray:
    """Turn confirmed-pivot flags into per-bar classes.

    The flag at bar ``i`` marks a pivot at ``i - pivot_right``, so the label of bar ``t``
    is ``flags[t + pivot_right]``. The result is ``pivot_right`` entries shorter than the
    input: the trailing bars cannot be confirmed yet and have no label.

    Args:
        feature_flags: ``pivot_lowhigh`` values (+1 high, -1 low, 0 none) per bar.
        pivot_right: Confirmation bars of the pivot definition.
    """
    confirmed = np.asarray(feature_flags)[pivot_right:]
    return np.select([confirmed < 0, confirmed > 0], [LOW, HIGH], default=NONE).astype(np.int8)


def build_dataset(
    ohlcv: pd.DataFrame, sequence_length: int, pivot_left: int, pivot_right: int
) -> PivotDataset:
    """Build features and labels, dropping warm-up bars and unlabeled trailing bars.

    Raises:
        ValueError: On invalid parameters, too little data, or non-finite features.
    """
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    if pivot_left < 1 or pivot_right < 1:
        raise ValueError("pivot_left and pivot_right must be at least 1")
    if pivot_left + pivot_right >= WARMUP_BARS:
        raise ValueError("pivot_left + pivot_right must be smaller than the warm-up")
    validate_ohlcv(ohlcv)

    frame = build_feature_frame(ohlcv, pivot_left, pivot_right)
    labels = make_pivot_labels(frame["pivot_flag"].to_numpy(), pivot_right)
    stop = len(ohlcv) - pivot_right
    usable = frame.iloc[WARMUP_BARS:stop]
    if len(usable) < sequence_length + 1:
        raise ValueError(
            f"Too few bars ({len(ohlcv)}) for warm-up={WARMUP_BARS}, "
            f"pivot_right={pivot_right} and sequence_length={sequence_length}"
        )
    values = usable.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        bad = [name for name in usable.columns if not np.isfinite(usable[name]).all()]
        raise ValueError(f"Non-finite feature values after warm-up in: {bad}")
    return PivotDataset(
        features=values,
        labels=labels[WARMUP_BARS:],
        feature_names=tuple(usable.columns),
        index=pd.DatetimeIndex(usable.index),
        close=ohlcv["close"].to_numpy(dtype=float)[WARMUP_BARS:stop],
        sequence_length=sequence_length,
        pivot_left=pivot_left,
        pivot_right=pivot_right,
    )


def make_windows(scaled_features: FloatArray, sequence_length: int, samples: slice) -> FloatArray:
    """Cut sliding windows ``(samples, sequence_length, features)`` for a sample range.

    Args:
        scaled_features: Features per bar, shape ``(bars, n_features)``.
        sequence_length: Bars per window.
        samples: Sample indices to materialise (sample ``j`` ends at bar
            ``j + sequence_length - 1``).
    """
    view = sliding_window_view(scaled_features, sequence_length, axis=0)  # (N, F, L)
    return np.ascontiguousarray(view[samples].transpose(0, 2, 1), dtype=np.float32)


def window_labels(labels: IntArray, sequence_length: int, samples: slice) -> IntArray:
    """Labels of the *last* bar of every sample in ``samples``."""
    return labels[sequence_length - 1 :][samples]
