"""
models.py

Defines every model architecture used in the project.

Models
------
1. Linear Regression
2. Random Forest Regressor
3. Simple LSTM
4. Stacked LSTM
5. CNN-LSTM Hybrid
6. Bidirectional LSTM

Each builder function returns an untrained model instance.

Author : Senior ML Engineer
Version: 1.1.0
"""

from typing import Tuple

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from utils import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Scikit-learn models
# ──────────────────────────────────────────────
def build_linear_regression() -> LinearRegression:
    """
    Model 1 – Linear Regression baseline
    """
    logger.info("Built LinearRegression")
    return LinearRegression()


def build_random_forest(
    n_estimators: int = 200,
    max_depth: int = 15,
    random_state: int = 42,
) -> RandomForestRegressor:

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )

    logger.info(
        "Built RandomForest (n_estimators=%d, max_depth=%d)",
        n_estimators,
        max_depth,
    )

    return model


# ──────────────────────────────────────────────
# Deep Learning Models
# ──────────────────────────────────────────────

def build_simple_lstm(
    input_shape: Tuple[int, int],
    units: int = 64,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Model 3 – Simple LSTM
    """

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),

            layers.LSTM(
                units,
                dropout=dropout,
                recurrent_dropout=0.1,
            ),

            layers.Dropout(dropout),
            layers.Dense(1),
        ],
        name="Simple_LSTM",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )

    logger.info("Built Simple LSTM (%s params)", f"{model.count_params():,}")

    return model


def build_stacked_lstm(
    input_shape: Tuple[int, int],
    units_1: int = 64,
    units_2: int = 32,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Model 4 – Stacked LSTM
    """

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),

            layers.LSTM(
                units_1,
                return_sequences=True,
                dropout=dropout,
                recurrent_dropout=0.1,
            ),

            layers.Dropout(dropout),

            layers.LSTM(
                units_2,
                dropout=dropout,
                recurrent_dropout=0.1,
            ),

            layers.Dense(1),
        ],
        name="Stacked_LSTM",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )

    logger.info("Built Stacked LSTM (%s params)", f"{model.count_params():,}")

    return model


def build_bidirectional_lstm(
    input_shape: Tuple[int, int],
    units: int = 64,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Model 5 – Bidirectional LSTM
    """

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),

            layers.Bidirectional(
                layers.LSTM(
                    units,
                    dropout=dropout,
                    recurrent_dropout=0.1,
                )
            ),

            layers.Dropout(dropout),

            layers.Dense(1),
        ],
        name="Bidirectional_LSTM",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )

    logger.info(
        "Built Bidirectional LSTM (%s params)",
        f"{model.count_params():,}",
    )

    return model


def build_cnn_lstm(
    input_shape: Tuple[int, int],
    filters: int = 64,
    kernel_size: int = 3,
    lstm_units: int = 50,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """
    Model 6 – CNN-LSTM Hybrid
    """

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),

            layers.Conv1D(
                filters,
                kernel_size,
                padding="same",
            ),

            layers.BatchNormalization(),

            layers.Activation("relu"),

            layers.MaxPooling1D(pool_size=2),

            layers.LSTM(
                lstm_units,
                dropout=0.2,
                recurrent_dropout=0.1,
            ),

            layers.Dense(1),
        ],
        name="CNN_LSTM",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )

    logger.info("Built CNN-LSTM (%s params)", f"{model.count_params():,}")

    return model


# ──────────────────────────────────────────────
# Model Factory
# ──────────────────────────────────────────────
def get_all_models(input_shape: Tuple[int, int]) -> dict:
    """
    Returns a dictionary of all models.
    """

    return {
        "Linear_Regression": build_linear_regression(),
        "Random_Forest": build_random_forest(),
        "Simple_LSTM": build_simple_lstm(input_shape),
        "Stacked_LSTM": build_stacked_lstm(input_shape),
        "Bidirectional_LSTM": build_bidirectional_lstm(input_shape),
        "CNN_LSTM": build_cnn_lstm(input_shape),
    }


# ──────────────────────────────────────────────
if __name__ == "__main__":

    dummy_shape = (24, 15)

    models = get_all_models(dummy_shape)

    print(f"Built {len(models)} models:")

    for name, m in models.items():

        if hasattr(m, "count_params"):
            print(f"{name:25s} {m.count_params():>10,} params")

        else:
            print(f"{name:25s} (sklearn)")