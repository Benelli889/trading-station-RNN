#!/usr/bin/python3
import h5py
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Conv1D, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from walk_forward import (
    Candidate,
    format_report,
    logistic_regression_predictor,
    make_walk_forward_folds,
    run_walk_forward,
    select_threshold,
)


WINDOW_BEFORE = 3   # rows before the trough for display
WINDOW_AFTER = 2    # rows after the trough for display

target_feature = 'close'     # Die Spalte, die vorhergesagt werden soll
sequence_length = 60         # Anzahl der vergangenen Zeitschritte zur Vorhersage des nächsten (z.B. 60 Tage)
batch_size_num = 32          # Batch-Größe für das Training [17]
epochs_num = 50              # Anzahl der Trainingsepochen

WALK_FORWARD_FOLDS = 4          # aufeinanderfolgende Testblöcke (expandierendes Trainingsfenster)
WALK_FORWARD_SEEDS = (42, 43, 44)  # Seeds des CNN je Fold
HOLD_BARS = 12                  # Haltedauer im Backtest (12 x 15m = 3 h)
FEE_PER_SIDE = 0.0006           # Annahme: Taker-Gebühr 0,06 % je Seite
SLIPPAGE_PER_SIDE = 0.0005      # Annahme: 0,05 % Slippage je Seite

# Muss mit initial_fraction in make_walk_forward_folds() übereinstimmen: der Scaler für
# die Tiefpunktfenster darf nur auf dem Abschnitt gefittet werden, der vor dem Testbereich
# jedes Walk-Forward-Folds (und vor dem finalen 60/20/20-Split) liegt, damit nichts leakt.
SCALER_FIT_FRACTION = 0.4

window = 13          # 6 Bars vor + Tiefpunkt + 6 Bars danach; Label = lokales Minimum innerhalb ±6


def build_cnn_model(
    sequence_length,
    feature_count,
    filters=16,
    kernel_size=3,
    dropout=0.3,
    l2_weight=1e-3,
    learning_rate=1e-3,
):
    """Build a regularized causal 1D CNN predicting P(next close rises)."""
    regularizer = regularizers.l2(l2_weight)
    model = Sequential(
        [
            Input(shape=(sequence_length, feature_count)),
            Conv1D(
                filters,
                kernel_size,
                padding="causal",
                activation="relu",
                kernel_regularizer=regularizer,
            ),
            BatchNormalization(),
            Dropout(dropout),
            Conv1D(
                filters,
                kernel_size,
                padding="causal",
                dilation_rate=2,
                activation="relu",
                kernel_regularizer=regularizer,
            ),
            BatchNormalization(),
            Dropout(dropout),
            # Flatten statt Mittelung bewahrt die zeitliche Struktur des Fensters.
            Flatten(),
            Dense(1, activation="sigmoid", kernel_regularizer=regularizer),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model

# Funktionen zum Erstellen von Sequenzen und Labels aus den Preisdaten
def create_sequences_and_labels(data, sequence_length):
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(data[i + sequence_length])
    return np.array(X), np.array(y)



def load_h5_dataframe(data_file: str) -> pd.DataFrame:
    """Load the HDF5 file into a DataFrame indexed by UTC timestamps.

    The file stores one plain HDF5 array per column (not pandas' HDFStore format),
    so pd.read_hdf cannot read it; timestamps are int64 nanoseconds since epoch.

    Args:
        data_file (str): Path to the HDF5 file.

    Returns:
        pd.DataFrame: HDF5 data indexed by the UTC timestamp.
    """
    with h5py.File(data_file, "r") as h5_file:
        data = pd.DataFrame({name: h5_file[name][:] for name in h5_file})
    data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ns", utc=True)
    return data.set_index("timestamp")


def load_and_preprocess_data(data_file: str, target_column: str, sequence_length: int, test_size: float = 0.2) -> tuple:
    """Build sequences of log returns and labels for next-step direction.

    Each sample holds ``sequence_length`` consecutive log returns of ``target_column``.
    Its label is 1 if the following return is positive, i.e. the next close is
    higher than the current one.

    Args:
        data_file (str): Path to the HDF5 file.
        target_column (str): Name of the column to predict.
        sequence_length (int): Number of past returns per sample.
        test_size (float): Share of the chronologically last data used for testing.

    Returns:
        tuple: (X_train, y_train, X_test, y_test) with X shaped
            (samples, sequence_length, 1) and y as float32 labels in {0, 1}.
    """
    data = load_h5_dataframe(data_file)
    prices = data[target_column].to_numpy(dtype=float)
    returns = np.diff(np.log(prices))  # returns[k] = log(price[k+1] / price[k])

    # Chronologisch aufteilen (ohne Shuffle)
    split = int(len(returns) * (1 - test_size))
    raw_train = returns[:split]
    # Die letzten sequence_length Trainingswerte dienen als Kontext für die ersten
    # Testlabels; ohne sie wäre der Testbereich kürzer als eine Sequenz.
    raw_test = returns[split - sequence_length:]

    # Scaler nur auf den Trainingsdaten fitten (kein Leakage)
    scaler = StandardScaler()
    train_data = scaler.fit_transform(raw_train.reshape(-1, 1))
    test_data = scaler.transform(raw_test.reshape(-1, 1))

    X_train, _ = create_sequences_and_labels(train_data, sequence_length)
    X_test, _ = create_sequences_and_labels(test_data, sequence_length)
    # Labels aus den ungeskalierten Renditen, damit das Vorzeichen erhalten bleibt
    y_train = (raw_train[sequence_length:] > 0).astype(np.float32)
    y_test = (raw_test[sequence_length:] > 0).astype(np.float32)

    return X_train, y_train, X_test, y_test


def make_trough_windows(data_file, window=13, scaler_fit_fraction=SCALER_FIT_FRACTION):
    """Cut the series into windows labelled 1 if their centre bar is a local minimum.

    The label is 1 when the centre close is the lowest close of the window, i.e. a
    local minimum within ±(window // 2) bars. It depends only on the window's own
    bars.

    Features are no longer normalised per window (each window independently rebased
    to its own first close, i.e. many disconnected "Blöcke"). Instead OHLC log
    returns (relative to the previous bar's close) and log volume are standardised
    once with statistics from the whole file, so every window shares the same global
    scale. The scaler is fitted only on the first ``scaler_fit_fraction`` of the file
    -- the same chronological anchor used as the minimum training span in
    ``make_walk_forward_folds`` -- so that no walk-forward fold's test part and no
    part of the final 60/20/20 split can leak into the fitted statistics.
    """
    data = load_h5_dataframe(data_file).sort_index()

    ohlc = data[["open", "high", "low", "close"]].to_numpy(dtype=float)
    log_volume = np.log1p(data["volume"].to_numpy(dtype=float))

    # OHLC je Bar als Log-Return relativ zum Close des Vorgänger-Bars; Bar 0 hat keinen
    # Vorgänger und bleibt bei 0 (keine Information).
    log_ohlc = np.log(ohlc)
    returns = np.zeros_like(log_ohlc)
    returns[1:] = log_ohlc[1:] - log_ohlc[:-1, 3:4]

    n_windows = len(data) - window + 1
    fit_end = max(window, int(n_windows * scaler_fit_fraction))
    price_scaler = StandardScaler().fit(returns[:fit_end])
    scaled_returns = price_scaler.transform(returns)
    volume_scaler = StandardScaler().fit(log_volume[:fit_end].reshape(-1, 1))
    scaled_volume = volume_scaler.transform(log_volume.reshape(-1, 1)).ravel()

    half = window // 2
    X, y, centers = [], [], []
    for start in range(n_windows):
        end = start + window
        X.append(np.column_stack([scaled_returns[start:end], scaled_volume[start:end]]))
        center = start + half
        centers.append(center)
        y.append(float(ohlc[center, 3] <= ohlc[start:end, 3].min()))

    y = np.asarray(y, dtype=np.float32)
    centers = np.asarray(centers)
    if not y.any():
        raise ValueError("Keine Tiefpunkte gefunden.")
    troughs = centers[y == 1]

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(centers),
        troughs,
        data,
    )


def fit_predict_cnn(X_train, y_train, X_validation, y_validation, X_test, seed):
    """Train the trough CNN on one split and predict validation and test probabilities.

    The validation part is used for early stopping only; the test part is never seen
    during training.
    """
    # Tiefpunkte sind selten -> seltene Klasse höher gewichten.
    positives = y_train.sum()
    if positives == 0:
        raise ValueError("Keine Tiefpunkte im Trainingsbereich.")
    class_weight = {0: 1.0, 1: (len(y_train) - positives) / positives}

    tf.keras.utils.set_random_seed(seed)
    model = build_cnn_model(X_train.shape[1], X_train.shape[2], filters=8, dropout=0.3)
    model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=300,
        batch_size=16,
        class_weight=class_weight,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True)
        ],
        verbose=0,
    )
    return (
        model.predict(X_validation, verbose=0).ravel(),
        model.predict(X_test, verbose=0).ravel(),
    )


def Train_Model_CNN(file_path_h5):

    data_file = str(file_path_h5)
    chart_data = load_h5_dataframe(file_path_h5)
    # close_values = chart_data["close"].to_numpy(dtype=float)

    # trough_indices, trough_properties = find_peaks(
    #     -close_values,
    #     distance=24,
    #     prominence=0,
    # )
    # print(f"Geladen: {data_file} Anzahl Zeilen: {len(chart_data)}")

    columns = ["open", "high", "low", "close", "volume", "pivot_lowhigh"]
    pivot_indices = np.flatnonzero(chart_data["pivot_lowhigh"].to_numpy() != 0)
    for position, pivot_index in enumerate(pivot_indices, start=1):
        start = max(0, pivot_index - WINDOW_BEFORE)
        end = min(len(chart_data), pivot_index + WINDOW_AFTER + 1)  # +1: end is exclusive
        kind = "Low" if chart_data["pivot_lowhigh"].iloc[pivot_index] < 0 else "High"

        print(f"\nPivot {position} ({kind}, Zeile {pivot_index}):")
        pivot_window = chart_data.iloc[start:end][columns].copy()
        print(pivot_window.to_string())


    # 1. Richtungsmodell: sagt voraus, ob der nächste Close über dem aktuellen liegt
    X_train, y_train, X_test, y_test = load_and_preprocess_data(
        data_file, target_feature, sequence_length
    )
    print(f"Richtung Train: Fenster={len(y_train)} Anteil steigend={y_train.mean():.3f}")
    print(f"Richtung Test : Fenster={len(y_test)} Anteil steigend={y_test.mean():.3f}")

    tf.keras.utils.set_random_seed(42)
    # Build and train direction model (CNN)
    direction_model = build_cnn_model(sequence_length, X_train.shape[2])
    direction_model.fit(
        X_train,
        y_train,
        validation_split=0.2,  # letzte 20 % der Trainingsfenster, ungemischt
        epochs=epochs_num,
        batch_size=batch_size_num,
        callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
        verbose=0,
    )
    test_proba = direction_model.predict(X_test, verbose=0).ravel()
    test_pred = (test_proba >= 0.5).astype(int)
    majority_share = max(y_test.mean(), 1 - y_test.mean())
    print(f"Richtung Accuracy : {accuracy_score(y_test, test_pred):.3f}"
          f"  (Mehrheitsklasse ≈ {majority_share:.3f})")
    print(f"Richtung ROC-AUC  : {roc_auc_score(y_test, test_proba):.3f}")

    # 2. Tiefpunkterkennung
    X, y, centers, troughs, trough_data = make_trough_windows(data_file, window)

    # Chronologische Aufteilung 60/20/20; die Fenster überlappen sich nicht über die Grenzen.
    train_end = int(len(X) * 0.6)
    validation_end = int(len(X) * 0.8)
    train = slice(0, train_end - window)
    validation = slice(train_end, validation_end - window)
    test = slice(validation_end, len(X))

    for name, part in (("train", train), ("validation", validation), ("test", test)):
        print(f"{name:10s} Fenster={len(y[part]):3d}  Tiefpunkte={int(y[part].sum()):3d}")

    validation_proba, test_proba = fit_predict_cnn(
        X[train], y[train], X[validation], y[validation], X[test], seed=42
    )
    # Schwelle auf der Validierung wählen (max. F1), dann einmalig auf Test anwenden.
    threshold = select_threshold(y[validation], validation_proba)
    test_pred = (test_proba >= threshold).astype(int)

    print(f"Schwelle (Validierung): {threshold:.3f}")
    # ROC AUC (Receiver Operating Characteristic – Area Under the Curve) 
    # Kennzahl misst, wie gut ein Klassifikationsmodell positive von negativen Fällen trennt
    print(f"ROC-AUC           : {roc_auc_score(y[test], test_proba):.3f}")
    # Average Precision (AP) misst die Qualität der Rangordnung der Vorhersagen.
    print(f"Average Precision : {average_precision_score(y[test], test_proba):.3f}"
        f"  (Zufall ≈ {y[test].mean():.3f})")
    # Precision misst den Anteil der korrekt vorhergesagten positiven Fälle an allen vorhergesagten positiven Fällen
    print(f"Precision         : {precision_score(y[test], test_pred, zero_division=0):.3f}")
    # Recall misst den Anteil der korrekt vorhergesagten positiven Fälle an allen tatsächlichen positiven Fällen
    print(f"Recall            : {recall_score(y[test], test_pred, zero_division=0):.3f}")

    # Belastbarere Messung: Walk-Forward über mehrere Zeitabschnitte und Seeds
    # mit logistischer Regression als Baseline.
    results = run_walk_forward(
        X,
        y,
        centers,
        trough_data["close"].to_numpy(dtype=float),
        candidates=[
            Candidate("CNN", fit_predict_cnn, WALK_FORWARD_SEEDS),
            Candidate("Logistische Regression", logistic_regression_predictor, (0,)),
        ],
        folds=make_walk_forward_folds(len(X), window, WALK_FORWARD_FOLDS),
        window=window,
        hold_bars=HOLD_BARS,
        fee=FEE_PER_SIDE,
        slippage=SLIPPAGE_PER_SIDE,
    )
    print()
    print(format_report(results))

    fig, ax = plt.subplots(figsize=(12, 5))
    test_centers = centers[test]
    ax.plot(trough_data.index, trough_data["close"], label="Close")
    ax.scatter(
        trough_data.index[troughs],
        trough_data["close"].iloc[troughs],
        color="red", marker="v", s=80, zorder=5, label="Tiefpunkte",
    )
    ax2 = ax.twinx()
    ax2.plot(
        trough_data.index[test_centers], test_proba,
        color="green", alpha=0.7, label="P(Tiefpunkt)",
    )
    ax2.axhline(threshold, color="green", linestyle="--", alpha=0.5)
    ax.set(title="CNN-Tiefpunkterkennung (Testbereich)", ylabel="Price")
    ax2.set_ylabel("P(Tiefpunkt)")
    fig.legend(loc="upper left")
    fig.autofmt_xdate()
    plt.show()
