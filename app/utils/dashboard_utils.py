# app/utils/dashboard_utils.py
"""
Shared utility functions for the dashboard.
No Material Icon tokens — only emoji where needed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st


# ─── Project paths ───────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


# ─── Model file listing ─────────────────────────────────────────────

def list_saved_models() -> list[str]:
    """Return sorted list of model filenames in models/ directory."""
    if not MODELS_DIR.exists():
        return []
    extensions = {".h5", ".keras", ".pkl", ".joblib", ".pt", ".pth", ".onnx", ".json"}
    files = [
        f.name
        for f in MODELS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ]
    return sorted(files)


# ─── Model loading ──────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model(filename: str):
    """Load a model by filename from models/ directory."""
    path = MODELS_DIR / filename
    if not path.exists():
        return None

    suffix = path.suffix.lower()

    try:
        if suffix in (".h5", ".keras"):
            try:
                from tensorflow.keras.models import load_model as keras_load
                return keras_load(str(path), compile=False)
            except ImportError:
                try:
                    from keras.models import load_model as keras_load2
                    return keras_load2(str(path), compile=False)
                except ImportError:
                    return None

        elif suffix in (".pkl", ".joblib"):
            try:
                import joblib
                return joblib.load(path)
            except ImportError:
                import pickle
                with open(path, "rb") as f:
                    return pickle.load(f)

        elif suffix in (".pt", ".pth"):
            import torch
            return torch.load(path, map_location="cpu")

    except Exception as e:
        st.error(f"❌ Error loading `{filename}`: {e}")
        return None


# ─── Load test data ─────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_x_test() -> np.ndarray | None:
    """Load X_test.npy from outputs/ directory."""
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "sequences" / "X_test.npy",
        OUTPUTS_DIR / "X_test.npy",
        OUTPUTS_DIR / "x_test.npy",
        PROJECT_ROOT / "data" / "X_test.npy",
    ]
    for p in candidates:
        if p.exists():
            try:
                return np.load(str(p), allow_pickle=True)
            except Exception:
                continue
    return None


@st.cache_data(show_spinner=False)
def load_y_test() -> np.ndarray | None:
    """Load y_test.npy from outputs/ directory."""
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "sequences" / "y_test.npy",
        OUTPUTS_DIR / "y_test.npy",
        OUTPUTS_DIR / "Y_test.npy",
        PROJECT_ROOT / "data" / "y_test.npy",
    ]
    for p in candidates:
        if p.exists():
            try:
                return np.load(str(p), allow_pickle=True)
            except Exception:
                continue
    return None


# ─── Load scaler ────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_scaler():
    """Load the saved scaler (joblib or pickle)."""
    candidates = [
        MODELS_DIR / "scalers" / "target_scaler.joblib",
        OUTPUTS_DIR / "scaler.pkl",
        OUTPUTS_DIR / "scaler.joblib",
        MODELS_DIR / "scaler.pkl",
        MODELS_DIR / "scaler.joblib",
    ]
    for p in candidates:
        if p.exists():
            try:
                import joblib
                return joblib.load(p)
            except ImportError:
                import pickle
                with open(p, "rb") as f:
                    return pickle.load(f)
            except Exception:
                continue
    return None


# ─── Metrics loading & parsing ───────────────────────────────────────

@st.cache_data(show_spinner=False, ttl=300)
def load_model_metrics() -> dict[str, Any] | list | None:
    """Load metrics JSON from outputs/ directory."""
    candidates = [
        OUTPUTS_DIR / "model_metrics.json",
        OUTPUTS_DIR / "metrics.json",
        OUTPUTS_DIR / "results.json",
        PROJECT_ROOT / "model_metrics.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                with open(p) as f:
                    return json.load(f)
            except Exception:
                continue
    return None


def metrics_to_dataframe(raw: dict | list | None) -> pd.DataFrame | None:
    """Convert raw metrics (various formats) into a clean DataFrame."""
    if raw is None:
        return None

    try:
        # Format: {"model_name": {"MAE": ..., "RMSE": ..., "R2": ...}, ...}
        if isinstance(raw, dict) and not any(
            k.upper() in ("MAE", "RMSE", "R2", "MAPE", "MSE") for k in raw
        ):
            rows = []
            for model_name, metrics in raw.items():
                if isinstance(metrics, dict):
                    row = {"Model": model_name, **metrics}
                    rows.append(row)
            if rows:
                return pd.DataFrame(rows)

        # Format: [{"Model": ..., "MAE": ...}, ...]
        if isinstance(raw, list):
            return pd.DataFrame(raw)

        # Format: {"MAE": [...], "RMSE": [...], ...}  (column-oriented)
        if isinstance(raw, dict):
            return pd.DataFrame(raw)

    except Exception:
        return None

    return None


def find_column(df: pd.DataFrame, target: str) -> str | None:
    """
    Case-insensitive column finder.
    find_column(df, "R2") matches "R2", "r2", "R2_score", "r2_score", etc.
    """
    target_lower = target.lower().replace("_", "").replace(" ", "")

    # Exact match first
    for col in df.columns:
        if col.lower().replace("_", "").replace(" ", "") == target_lower:
            return col

    # Partial match
    for col in df.columns:
        cleaned = col.lower().replace("_", "").replace(" ", "")
        if target_lower in cleaned:
            return col

    return None