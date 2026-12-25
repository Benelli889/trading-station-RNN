"""CNN model, logistic-regression baseline and the hyper-parameter search space.

TensorFlow is imported lazily so the rest of the harness (features, metrics, runner
logic) works and can be tested without it.

Model input is ``(batch, sequence_length, features)``; the output is a softmax over
``(none, pivot_low, pivot_high)``. All convolutions are causal, so no output position
sees bars after its own timestep.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression

from pivot_harness.features import N_CLASSES

if TYPE_CHECKING:
    from tensorflow import keras

FloatArray = npt.NDArray[np.float32 | np.float64]
IntArray = npt.NDArray[np.int_]

# windows (n, L, F) -> class probabilities (n, 3)
Predict = Callable[[FloatArray], FloatArray]
# (x_train, y_train, x_validation, y_validation, params, seed) -> predict function
Trainer = Callable[[FloatArray, IntArray, FloatArray, IntArray, "CnnParams", int], Predict]

PREDICT_BATCH_SIZE = 256


@dataclass(frozen=True)
class CnnParams:
    """Tunable CNN hyper-parameters (the window length is fixed per experiment)."""

    filters: int = 16
    kernel_size: int = 3
    n_blocks: int = 2
    dropout: float = 0.3
    l2_weight: float = 1e-3
    learning_rate: float = 1e-3
    batch_size: int = 32


SEARCH_SPACE: dict[str, tuple[float, ...]] = {
    "filters": (8, 16, 32),
    "kernel_size": (3, 5),
    "n_blocks": (1, 2, 3),
    "dropout": (0.2, 0.3, 0.5),
    "l2_weight": (1e-4, 1e-3, 1e-2),
    "learning_rate": (3e-4, 1e-3, 3e-3),
    "batch_size": (16, 32, 64),
}


def generate_trials(n_trials: int, seed: int) -> tuple[CnnParams, ...]:
    """Deterministic random search: the default configuration first, then unique samples.

    Raises:
        ValueError: If ``n_trials`` is smaller than 1 or exceeds the search-space size.
    """
    space_size = int(np.prod([len(v) for v in SEARCH_SPACE.values()]))
    if not 1 <= n_trials <= space_size:
        raise ValueError(f"n_trials must be in [1, {space_size}]")
    rng = random.Random(seed)
    trials = [CnnParams()]
    while len(trials) < n_trials:
        drawn = {name: rng.choice(choices) for name, choices in SEARCH_SPACE.items()}
        candidate = CnnParams(
            filters=int(drawn["filters"]),
            kernel_size=int(drawn["kernel_size"]),
            n_blocks=int(drawn["n_blocks"]),
            dropout=drawn["dropout"],
            l2_weight=drawn["l2_weight"],
            learning_rate=drawn["learning_rate"],
            batch_size=int(drawn["batch_size"]),
        )
        if candidate not in trials:
            trials.append(candidate)
    return tuple(trials)


def class_weights(y_train: IntArray) -> dict[int, float]:
    """Inverse-frequency class weights.

    Raises:
        ValueError: If a class does not occur in the training data.
    """
    counts = np.bincount(y_train, minlength=N_CLASSES)
    if (counts == 0).any():
        raise ValueError(f"Every class needs training samples, got counts {counts.tolist()}")
    return {c: float(len(y_train) / (N_CLASSES * counts[c])) for c in range(N_CLASSES)}


def build_cnn(sequence_length: int, feature_count: int, params: CnnParams) -> keras.Model:
    """Build and compile the causal dilated Conv1D classifier.

    Block ``b`` uses dilation ``2**b`` so the receptive field grows with depth. Flatten
    (instead of pooling over time) keeps the position of patterns inside the window.
    """
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    regularizer = regularizers.l2(params.l2_weight)
    stack: list[keras.layers.Layer] = [keras.Input(shape=(sequence_length, feature_count))]
    for block in range(params.n_blocks):
        stack += [
            layers.Conv1D(
                params.filters,
                params.kernel_size,
                padding="causal",
                dilation_rate=2**block,
                activation="relu",
                kernel_regularizer=regularizer,
            ),
            layers.BatchNormalization(),
            layers.Dropout(params.dropout),
        ]
    stack += [
        layers.Flatten(),
        layers.Dense(N_CLASSES, activation="softmax", kernel_regularizer=regularizer),
    ]
    model = keras.Sequential(stack)
    model.compile(
        optimizer=keras.optimizers.Adam(params.learning_rate),
        loss="sparse_categorical_crossentropy",
    )
    return model


def make_cnn_trainer(max_epochs: int, patience: int) -> Trainer:
    """Create a CNN trainer. Validation data is used for early stopping only."""

    def train(
        x_train: FloatArray,
        y_train: IntArray,
        x_validation: FloatArray,
        y_validation: IntArray,
        params: CnnParams,
        seed: int,
    ) -> Predict:
        from tensorflow import keras

        weights = class_weights(y_train)
        keras.utils.set_random_seed(seed)
        model = build_cnn(x_train.shape[1], x_train.shape[2], params)
        model.fit(
            x_train,
            y_train,
            validation_data=(x_validation, y_validation),
            epochs=max_epochs,
            batch_size=params.batch_size,
            class_weight=weights,
            shuffle=True,  # shuffles windows within the training block only
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=patience, restore_best_weights=True
                )
            ],
            verbose=0,
        )

        def predict(windows: FloatArray) -> FloatArray:
            return np.asarray(model.predict(windows, batch_size=PREDICT_BATCH_SIZE, verbose=0))

        return predict

    return train


def logistic_regression_trainer(
    x_train: FloatArray,
    y_train: IntArray,
    x_validation: FloatArray,
    y_validation: IntArray,
    params: CnnParams,
    seed: int,
) -> Predict:
    """Baseline: class-balanced multinomial logistic regression on flattened windows.

    ``x_validation``, ``y_validation``, ``params`` and ``seed`` are unused (the solver
    is deterministic and has no tuned parameters); they only match the ``Trainer`` API.
    """
    del x_validation, y_validation, params, seed
    class_weights(y_train)  # fail early and consistently when a class is missing
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(x_train.reshape(len(x_train), -1), y_train)

    def predict(windows: FloatArray) -> FloatArray:
        return np.asarray(model.predict_proba(windows.reshape(len(windows), -1)))

    return predict
