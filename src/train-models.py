#!/usr/bin/python3
import h5py
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import tensorflow as tf
from pathlib import Path
from scipy.signal import find_peaks
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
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


WINDOW_BEFORE = 3   # rows before the trough for display
WINDOW_AFTER = 2    # rows after the trough for display

target_feature = 'close'     # Die Spalte, die vorhergesagt werden soll
sequence_length = 60         # Anzahl der vergangenen Zeitschritte zur Vorhersage des nächsten (z.B. 60 Tage)
batch_size_num = 32          # Batch-Größe für das Training [17]
epochs_num = 50              # Anzahl der Trainingsepochen

window = 13          # 6 Bars vor + Tiefpunkt + 6 Bars danach
distance = 24        # Mindestabstand zwischen zwei Tiefpunkten (wie in der Darstellung)
tolerance = 1        # Fenster mit Tiefpunkt bis +-1 Bar neben der Mitte zählen als positiv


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



def load_h5_dataframe(data_file):
    """Load the HDF5 file into a DataFrame with a UTC ``timestamp`` column.

    The file stores one plain HDF5 array per column (not pandas' HDFStore format),
    so pd.read_hdf cannot read it; timestamps are int64 nanoseconds since epoch.

    Args:
        data_file (str): Path to the HDF5 file.

    Returns:
        pd.DataFrame: One column per HDF5 dataset.
    """
    with h5py.File(data_file, "r") as h5_file:
        data = pd.DataFrame({name: h5_file[name][:] for name in h5_file})
    data["timestamp"] = pd.to_datetime(data["timestamp"], unit="ns", utc=True)
    return data


def load_and_preprocess_data(data_file, target_column, sequence_length, test_size=0.2):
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


def make_trough_windows(data_file, window=13, distance=24, tolerance=1):
    """Cut the series into windows labelled 1 if their centre bar is a trough.

    Prices are normalised per window (percent relative to the first close), so no
    scaler has to be fitted and nothing leaks between train and test.
    """
    data = load_h5_dataframe(data_file).sort_values("timestamp").reset_index(drop=True)

    ohlc = data[["open", "high", "low", "close"]].to_numpy(dtype=float)
    log_volume = np.log1p(data["volume"].to_numpy(dtype=float))
    troughs, _ = find_peaks(-ohlc[:, 3], distance=distance, prominence=0)
    if troughs.size == 0:
        raise ValueError("Keine Tiefpunkte gefunden.")

    half = window // 2
    X, y, centers = [], [], []
    for start in range(len(data) - window + 1):
        end = start + window
        prices = (ohlc[start:end] / ohlc[start, 3] - 1) * 100
        volume = log_volume[start:end]
        volume = (volume - volume.mean()) / (volume.std() + 1e-8)
        X.append(np.column_stack([prices, volume]))
        center = start + half
        centers.append(center)
        y.append(float(np.abs(troughs - center).min() <= tolerance))

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        np.asarray(centers),
        troughs,
        data,
    )


def Train_Model_CNN(file_path_h5):
   
    data_file = str(file_path_h5)
    chart_data = load_h5_dataframe(file_path_h5)
    close_values = chart_data["close"].to_numpy(dtype=float)
    
    trough_indices, trough_properties = find_peaks(
        -close_values,
        distance=24,
        prominence=0,
    )
    print(f"Geladen: {data_file} Anzahl Zeilen: {len(chart_data)}")

    columns = ["timestamp", "open", "high", "low", "close", "volume", "pivot_lowhigh"]
    pivot_indices = np.flatnonzero(chart_data["pivot_lowhigh"].to_numpy() != 0)
    for position, pivot_index in enumerate(pivot_indices, start=1):
        start = max(0, pivot_index - WINDOW_BEFORE)
        end = min(len(chart_data), pivot_index + WINDOW_AFTER + 1)  # +1: end is exclusive
        kind = "Low" if chart_data["pivot_lowhigh"].iloc[pivot_index] < 0 else "High"

        print(f"\nPivot {position} ({kind}, Zeile {pivot_index}):")
        print(chart_data.iloc[start:end][columns].to_string(index=False))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(chart_data["timestamp"], chart_data["close"], label="Close")
    ax.set(title="Close Price Over Time", xlabel="Time", ylabel="Price")

    if trough_indices.size:
        
        ranked_indices = trough_indices[
            np.argsort(trough_properties["prominences"])[-5:]
        ]
    else:
        ranked_indices = np.array([], dtype=int)

    # Annotate the five most prominent troughs on the price chart.
    for index in ranked_indices:
        ax.annotate(
            f"{chart_data['close'].iloc[index]:.2f}",
            (
                chart_data["timestamp"].iloc[index],
                chart_data["close"].iloc[index],
            ),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            color="red",
        )

    ax.grid(True)
    ax.legend()
    fig.autofmt_xdate()
    # plt.show()
    
    # 1. Richtungsmodell: sagt voraus, ob der nächste Close über dem aktuellen liegt
    X_train, y_train, X_test, y_test = load_and_preprocess_data(
        data_file, target_feature, sequence_length
    )
    print(f"Richtung Train: Fenster={len(y_train)} Anteil steigend={y_train.mean():.3f}")
    print(f"Richtung Test : Fenster={len(y_test)} Anteil steigend={y_test.mean():.3f}")

    tf.keras.utils.set_random_seed(42)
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
    X, y, centers, troughs, trough_data = make_trough_windows(
        data_file, window, distance, tolerance
    )
    
    # Chronologische Aufteilung 60/20/20; die Fenster überlappen sich nicht über die Grenzen.
    train_end = int(len(X) * 0.6)
    validation_end = int(len(X) * 0.8)
    train = slice(0, train_end - window)
    validation = slice(train_end, validation_end - window)
    test = slice(validation_end, len(X))

    for name, part in (("train", train), ("validation", validation), ("test", test)):
        print(f"{name:10s} Fenster={len(y[part]):3d}  Tiefpunkte={int(y[part].sum()):3d}")

    # Tiefpunkte sind selten -> seltene Klasse höher gewichten.
    positives = y[train].sum()
    class_weight = {0: 1.0, 1: (len(y[train]) - positives) / positives}

    tf.keras.utils.set_random_seed(42)
    trough_model = build_cnn_model(window, X.shape[2], filters=8, dropout=0.3)

    history = trough_model.fit(
        X[train],
        y[train],
        validation_data=(X[validation], y[validation]),
        epochs=300,
        batch_size=16,
        class_weight=class_weight,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True)
        ],
        verbose=0,
    )
    print(f"Trainiert für {len(history.history['loss'])} Epochen")

    # Schwelle auf der Validierung wählen (max. F1), dann einmalig auf Test anwenden.
    validation_proba = trough_model.predict(X[validation], verbose=0).ravel()
    precision, recall, thresholds = precision_recall_curve(y[validation], validation_proba)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    threshold = float(thresholds[f1.argmax()])
    test_proba = trough_model.predict(X[test], verbose=0).ravel()
    test_pred = (test_proba >= threshold).astype(int)
    
    print(f"Schwelle (Validierung): {threshold:.3f}")
    print(f"ROC-AUC           : {roc_auc_score(y[test], test_proba):.3f}")
    print(f"Average Precision : {average_precision_score(y[test], test_proba):.3f}"
        f"  (Zufall ≈ {y[test].mean():.3f})")
    print(f"Precision         : {precision_score(y[test], test_pred, zero_division=0):.3f}")
    print(f"Recall            : {recall_score(y[test], test_pred, zero_division=0):.3f}")

    fig, ax = plt.subplots(figsize=(12, 5))
    test_centers = centers[test]
    ax.plot(trough_data["timestamp"], trough_data["close"], label="Close")
    ax.scatter(
        trough_data["timestamp"].iloc[troughs],
        trough_data["close"].iloc[troughs],
        color="red", marker="v", s=80, zorder=5, label="Tiefpunkte",
    )
    ax2 = ax.twinx()
    ax2.plot(
        trough_data["timestamp"].iloc[test_centers], test_proba,
        color="green", alpha=0.7, label="P(Tiefpunkt)",
    )
    ax2.axhline(threshold, color="green", linestyle="--", alpha=0.5)
    ax.set(title="CNN-Tiefpunkterkennung (Testbereich)", ylabel="Price")
    ax2.set_ylabel("P(Tiefpunkt)")
    fig.legend(loc="upper left")
    fig.autofmt_xdate()
    plt.show()
