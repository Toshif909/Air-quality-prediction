"""
preprocessing.py

Handles:
    1. Imputation of remaining NaN values
    2. Dropping high-missing columns
    3. MinMaxScaler normalisation
    4. Sliding-window sequence creation for LSTM / CNN-LSTM
    5. Chronological train / test split

Author : Senior ML Engineer
Version: 1.0.1
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from utils import (
    DEFAULT_TEST_RATIO,
    DEFAULT_WINDOW_SIZE,
    get_logger,
    save_scaler,
)

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────
def preprocess(
    df: pd.DataFrame,
    target_col: str,
    window_size: int = DEFAULT_WINDOW_SIZE,
    test_ratio: float = DEFAULT_TEST_RATIO,
    drop_threshold: float = 0.40,
) -> Dict:
    """
    Full preprocessing pipeline.

    Returns dictionary containing:
        X_train, y_train
        X_test, y_test
        feature_cols
        scalers
    """

    logger.info("Starting preprocessing pipeline")

    df = df.copy()

    # 1. Drop columns with excessive missing values
    df = _drop_high_missing(df, threshold=drop_threshold)

    # 2. Impute remaining NaN
    df = _impute(df)

    # 3. Identify features
    feature_cols = [c for c in df.columns if c != target_col]

    logger.info("Features (%d): %s", len(feature_cols), feature_cols)

    # ──────────────────────────────────────────────
    # 4. TRAIN / TEST SPLIT (FIRST)
    # ──────────────────────────────────────────────
    split_idx = int(len(df) * (1 - test_ratio))

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    logger.info(
        "Chronological split → Train %d rows | Test %d rows",
        len(train_df),
        len(test_df),
    )

    # ──────────────────────────────────────────────
    # 5. SCALE (FIT ONLY ON TRAIN)
    # ──────────────────────────────────────────────
    f_scaler = MinMaxScaler()
    t_scaler = MinMaxScaler()

    f_scaler.fit(train_df[feature_cols])
    t_scaler.fit(train_df[[target_col]])

    train_df[feature_cols] = f_scaler.transform(train_df[feature_cols])
    test_df[feature_cols] = f_scaler.transform(test_df[feature_cols])

    train_df[[target_col]] = t_scaler.transform(train_df[[target_col]])
    test_df[[target_col]] = t_scaler.transform(test_df[[target_col]])

    logger.info("Scaling complete (fit on training data only)")

    # ──────────────────────────────────────────────
    # 6. CREATE SEQUENCES
    # ──────────────────────────────────────────────
    X_train, y_train = _create_sequences(
        train_df,
        feature_cols,
        target_col,
        window_size,
    )

    X_test, y_test = _create_sequences(
        test_df,
        feature_cols,
        target_col,
        window_size,
    )

    logger.info(
        "Sequences created → Train %s | Test %s",
        X_train.shape,
        X_test.shape,
    )

    # ──────────────────────────────────────────────
    # 7. SAVE SCALERS
    # ──────────────────────────────────────────────
    save_scaler(f_scaler, "feature_scaler")
    save_scaler(t_scaler, "target_scaler")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "target_col": target_col,
        "feature_scaler": f_scaler,
        "target_scaler": t_scaler,
        "window_size": window_size,
    }


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _drop_high_missing(
    df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Drop columns whose missing fraction exceeds threshold."""

    ratios = df.isnull().mean()
    to_drop = ratios[ratios > threshold].index.tolist()

    if to_drop:
        logger.warning("Dropping high-missing columns: %s", to_drop)
        df = df.drop(columns=to_drop)

    return df


def _impute(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values.

    Strategy:
    1. Linear interpolation
    2. Forward fill
    3. Back fill
    """

    df = df.interpolate(method="linear", limit=6)
    df = df.ffill(limit=3).bfill(limit=3)

    remaining = df.isnull().sum().sum()

    if remaining:
        logger.warning("Dropping rows still containing NaN")
        df = df.dropna()

    logger.info("After imputation: %d rows × %d cols", *df.shape)

    return df


def _create_sequences(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert dataframe to LSTM sequences.

    X → (samples, window, features)
    y → (samples,)
    """

    features = df[feature_cols].values
    target = df[target_col].values

    X, y = [], []

    for i in range(len(df) - window_size):
        X.append(features[i : i + window_size])
        y.append(target[i + window_size])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y


# ──────────────────────────────────────────────
if __name__ == "__main__":

    from data_loader import load_dataset
    from feature_engineering import engineer_features

    raw = load_dataset()
    featured, target = engineer_features(raw)

    bundle = preprocess(featured, target)

    print("Train X:", bundle["X_train"].shape)
    print("Test  X:", bundle["X_test"].shape)