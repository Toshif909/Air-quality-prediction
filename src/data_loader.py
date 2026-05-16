"""
data_loader.py

Responsibilities
-----------------
1.  Load the UCI Air Quality CSV from ``data/air_quality.csv``.
2.  Replace the sensor-convention *-200* placeholder with ``NaN``.
3.  Merge **Date** and **Time** into a proper ``DatetimeIndex``.
4.  Sort chronologically and return a clean DataFrame.

Dataset reference
-----------------
https://archive.ics.uci.edu/dataset/360/air+quality

Columns after loading
~~~~~~~~~~~~~~~~~~~~~
CO(GT), PT08.S1(CO), NMHC(GT), C6H6(GT), PT08.S2(NMHC),
NOx(GT), PT08.S3(NOx), NO2(GT), PT08.S4(NO2), PT08.S5(O3),
T, RH, AH

Author : Senior ML Engineer
Version: 1.0.0
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from utils import DATA_DIR, get_logger

logger = get_logger(__name__)

# The sensor array uses -200 to flag missing readings
_MISSING_SENTINEL: int = -200


def load_dataset(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load, clean, and return the UCI Air Quality dataset.

    Parameters
    ----------
    filepath : explicit path to the CSV.
               Falls back to ``data/air_quality.csv``.

    Returns
    -------
    pd.DataFrame with a ``DatetimeIndex`` named *DateTime*,
    sorted ascending, no completely-empty rows / columns,
    and -200 values replaced with ``NaN``.
    """
    filepath = filepath or DATA_DIR / "air_quality.csv"
    logger.info("Loading dataset from %s", filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Place AirQualityUCI.csv (renamed to air_quality.csv) "
            "in the data/ directory."
        )

    # European CSV: semicolon delimiter, comma decimal
    df: pd.DataFrame = pd.read_csv(
        filepath,
        sep=";",
        decimal=",",
        na_values=_MISSING_SENTINEL,
    )

    logger.info("Raw shape: %s", df.shape)

    # ── Drop unnamed / empty artefact columns ────────────────
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.dropna(how="all", axis=1)
    df = df.dropna(how="all", axis=0)

    # ── Replace remaining -200 values ────────────────────────
    df = df.replace(_MISSING_SENTINEL, np.nan)
    df = df.replace(float(_MISSING_SENTINEL), np.nan)

    # ── Parse DateTime ───────────────────────────────────────
    df = _parse_datetime(df)

    logger.info(
        "Clean shape: %s  |  Date range: %s → %s",
        df.shape,
        df.index.min(),
        df.index.max(),
    )

    _log_missing(df)

    return df


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────
def _parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Combine Date + Time into a DatetimeIndex and drop originals."""
    if "Date" not in df.columns or "Time" not in df.columns:
        raise KeyError("Expected 'Date' and 'Time' columns in dataset.")

    df = df.copy()

    df["DateTime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H.%M.%S",
        errors="coerce",
    )

    n_bad = df["DateTime"].isna().sum()
    if n_bad:
        logger.warning("Dropped %d rows with unparseable dates", n_bad)
        df = df.dropna(subset=["DateTime"])

    df = df.drop(columns=["Date", "Time"])
    df = df.set_index("DateTime").sort_index()

    # Remove duplicate timestamps
    n_dup = df.index.duplicated().sum()
    if n_dup:
        logger.warning("Removed %d duplicate timestamps", n_dup)
        df = df[~df.index.duplicated(keep="first")]

    return df


def _log_missing(df: pd.DataFrame) -> None:
    """Log per-column missing-value counts."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        logger.info("No missing values remain")
    else:
        for col, cnt in missing.items():
            pct = cnt / len(df) * 100
            logger.info("  %-20s %5d missing (%5.1f%%)", col, cnt, pct)


# ──────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    data = load_dataset()
    print(data.head())
    print(f"\nShape : {data.shape}")
    print(f"Dtypes:\n{data.dtypes}")