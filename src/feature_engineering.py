"""
feature_engineering.py

Create informative features for the air-quality prediction task.

Feature Groups
--------------
1. **Lag features**      – PM2.5_lag_1, PM2.5_lag_3, PM2.5_lag_6, PM2.5_lag_12, PM2.5_lag_24
2. **Rolling statistics** – rolling_mean_6, rolling_std_6, rolling_mean_12, rolling_std_12
3. **Time features**      – hour_sin, hour_cos, day_sin, day_cos

The module also selects a *target proxy* column.  The UCI dataset
does not contain a literal ``PM2.5`` column, so we default to
``PT08.S5(O3)`` (Indium-oxide O₃ sensor) as a close proxy.
The user can override via the ``target_col`` parameter.

Author : Senior ML Engineer
Version: 1.0.0
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import get_logger

logger = get_logger(__name__)

# Default proxy for PM2.5
DEFAULT_TARGET: str = "PT08.S5(O3)"


def engineer_features(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Apply all feature-engineering steps.

    Parameters
    ----------
    df         : cleaned DataFrame with DatetimeIndex
    target_col : column to treat as PM2.5 proxy
                 (default ``PT08.S5(O3)``)

    Returns
    -------
    (featured_df, target_col)
        DataFrame with new columns appended and no NaN rows,
        plus the resolved target column name.
    """
    target_col = _resolve_target(df, target_col)
    logger.info("Target column resolved to: %s", target_col)

    df = df.copy()

    # ── 1. Lag features ──────────────────────────────────────
    df = _add_lag_features(df, target_col, lags=[1, 3, 6, 12, 24])

    # ── 2. Rolling statistics ────────────────────────────────
    df = _add_rolling_features(df, target_col)

    # ── 3. Time-based features ───────────────────────────────
    df = _add_time_features(df)

    # ── 4. Drop rows with NaN introduced by lags / rolling ──
    before = len(df)
    df = df.dropna()
    after = len(df)
    logger.info("Dropped %d NaN rows (lag/rolling artefacts)", before - after)

    logger.info(
        "Feature engineering complete  →  %d rows × %d columns",
        df.shape[0],
        df.shape[1],
    )

    return df, target_col


# ──────────────────────────────────────────────
# Individual feature builders
# ──────────────────────────────────────────────
def _add_lag_features(
    df: pd.DataFrame,
    target: str,
    lags: List[int],
) -> pd.DataFrame:
    """
    Create shifted copies of the target column.

    ``PM2.5_lag_1`` = value one time-step ago, etc.
    """
    for lag in lags:
        col_name = f"PM2.5_lag_{lag}"
        df[col_name] = df[target].shift(lag)
        logger.info("  Created %s", col_name)
    return df


def _add_rolling_features(
    df: pd.DataFrame,
    target: str,
) -> pd.DataFrame:
    """Rolling mean and standard deviation over windows."""
    df["rolling_mean_6"] = df[target].rolling(window=6).mean()
    df["rolling_std_6"]  = df[target].rolling(window=6).std()

    df["rolling_mean_12"] = df[target].rolling(window=12).mean()
    df["rolling_std_12"]  = df[target].rolling(window=12).std()

    logger.info("  Created rolling_mean_6, rolling_std_6")
    logger.info("  Created rolling_mean_12, rolling_std_12")

    return df


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract cyclical hour-of-day and day-of-week features."""
    hours = df.index.hour
    days = df.index.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24)

    df["day_sin"] = np.sin(2 * np.pi * days / 7)
    df["day_cos"] = np.cos(2 * np.pi * days / 7)

    logger.info("  Created hour_sin, hour_cos, day_sin, day_cos")

    return df


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _resolve_target(df: pd.DataFrame, target_col: Optional[str]) -> str:
    """Pick the first available target column."""
    candidates = [
        target_col,
        DEFAULT_TARGET,
        "C6H6(GT)",
        "CO(GT)",
        "NOx(GT)",
    ]
    for col in candidates:
        if col and col in df.columns:
            return col

    # Fallback: first numeric column
    numeric = df.select_dtypes(include=[np.number]).columns
    if len(numeric) == 0:
        raise ValueError("No numeric columns found in dataset")
    return str(numeric[0])


# ──────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import load_dataset

    raw = load_dataset()
    featured, target = engineer_features(raw)
    print(featured.head())
    print(f"\nTarget   : {target}")
    print(f"Shape    : {featured.shape}")
    print(f"Columns  : {featured.columns.tolist()}")