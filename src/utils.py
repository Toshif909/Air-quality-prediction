"""
utils.py

Utility module containing:
    - Structured logging configuration
    - Metric computation helpers
    - Model saving / loading helpers
    - Directory management utilities
"""

import os
import sys
import json
import logging
from typing import Any, Dict, Optional, Union
from pathlib import Path

import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# ──────────────────────────────────────────────
# Project-wide constants
# ──────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"

DEFAULT_WINDOW_SIZE: int = 24
DEFAULT_TEST_RATIO: float = 0.2
DEFAULT_EPOCHS: int = 50
DEFAULT_BATCH_SIZE: int = 32


# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:

    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)

    logger.addHandler(console)

    ensure_dir(OUTPUTS_DIR)

    file_handler = logging.FileHandler(
        OUTPUTS_DIR / "training.log",
        mode="a",
    )

    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    return logger


# ──────────────────────────────────────────────
# Directory helpers
# ──────────────────────────────────────────────
def ensure_dir(path: Union[str, Path]) -> Path:

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    return path


# ──────────────────────────────────────────────
# Metric helpers
# ──────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:

    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    # ── New Metric: MAPE ───────────────────────
    epsilon = 1e-8
    mape = float(
        np.mean(
            np.abs((y_true - y_pred) / (y_true + epsilon))
        ) * 100
    )

    return {
        "MAE": round(mae, 6),
        "RMSE": round(rmse, 6),
        "R2": round(r2, 6),
        "MAPE": round(mape, 6),
    }


# ──────────────────────────────────────────────
# Model saving / loading helpers
# ──────────────────────────────────────────────
def save_sklearn_model(model: Any, name: str) -> Path:

    ensure_dir(MODELS_DIR)

    path = MODELS_DIR / f"{name}.joblib"

    joblib.dump(model, path)

    return path


def load_sklearn_model(name: str) -> Any:

    path = MODELS_DIR / f"{name}.joblib"

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)


def save_keras_model(model: Any, name: str) -> Path:

    ensure_dir(MODELS_DIR)

    path = MODELS_DIR / f"{name}.keras"

    model.save(path)

    return path


def load_keras_model(name: str) -> Any:

    import tensorflow as tf

    path = MODELS_DIR / f"{name}.keras"

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return tf.keras.models.load_model(path)


def save_json(
    data: Dict,
    filename: str,
    directory: Optional[Path] = None,
) -> Path:

    directory = directory or OUTPUTS_DIR

    ensure_dir(directory)

    path = Path(directory) / filename

    with open(path, "w") as fp:
        json.dump(data, fp, indent=2)

    return path


def load_json(
    filename: str,
    directory: Optional[Path] = None,
) -> Dict:

    directory = directory or OUTPUTS_DIR

    path = Path(directory) / filename

    if not path.exists():
        raise FileNotFoundError(f"JSON not found: {path}")

    with open(path) as fp:
        return json.load(fp)


def save_scaler(scaler: Any, name: str) -> Path:

    ensure_dir(MODELS_DIR / "scalers")

    path = MODELS_DIR / "scalers" / f"{name}.joblib"

    joblib.dump(scaler, path)

    return path


def load_scaler(name: str) -> Any:

    path = MODELS_DIR / "scalers" / f"{name}.joblib"

    if not path.exists():
        raise FileNotFoundError(f"Scaler not found: {path}")

    return joblib.load(path)