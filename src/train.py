"""
train.py

Master training script.

Calling ``python src/train.py`` will:

1.  Load the UCI Air Quality dataset
2.  Engineer features
3.  Preprocess & create sequences
4.  Build all five models
5.  Train each model sequentially
6.  Evaluate on the test set
7.  Save models, scalers, metrics, and plots

Author : Senior ML Engineer
Version: 1.0.0
"""

import os
import sys
import time
from pathlib import Path

# Ensure ``src/`` is on the import path regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import random
import tensorflow as tf

# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_WINDOW_SIZE,
    MODELS_DIR,
    OUTPUTS_DIR,
    compute_metrics,
    ensure_dir,
    get_logger,
    save_json,
    save_keras_model,
    save_sklearn_model,
)

from data_loader import load_dataset
from feature_engineering import engineer_features
from preprocessing import preprocess
from models import get_all_models
from evaluate import evaluate_all_models

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
WINDOW_SIZE: int  = DEFAULT_WINDOW_SIZE
EPOCHS: int       = DEFAULT_EPOCHS
BATCH_SIZE: int   = DEFAULT_BATCH_SIZE
TEST_RATIO: float = 0.20


# ──────────────────────────────────────────────
# Keras callbacks
# ──────────────────────────────────────────────
def _keras_callbacks(model_name: str):
    """Return a standard callback list for Keras training."""
    ckpt_dir = ensure_dir(MODELS_DIR / model_name)
    return [
        ModelCheckpoint(
            filepath=str(ckpt_dir / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ──────────────────────────────────────────────
# Sklearn helper
# ──────────────────────────────────────────────
def _flatten_for_sklearn(X: np.ndarray) -> np.ndarray:
    """Reshape (samples, window, features) → (samples, window*features)."""
    return X.reshape(X.shape[0], -1)


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────
def main() -> None:
    """End-to-end training pipeline."""

    wall_start = time.time()

    logger.info("=" * 70)
    logger.info("  AIR QUALITY PREDICTION – TRAINING PIPELINE")
    logger.info("=" * 70)

    # ── 1. Load data ─────────────────────────────────────────
    logger.info("STEP 1 / 6 : Loading dataset")
    raw_df = load_dataset()

    # ── 2. Feature engineering ───────────────────────────────
    logger.info("STEP 2 / 6 : Feature engineering")
    featured_df, target_col = engineer_features(raw_df)

    # ── 3. Preprocess ────────────────────────────────────────
    logger.info("STEP 3 / 6 : Preprocessing")
    bundle = preprocess(
        featured_df,
        target_col=target_col,
        window_size=WINDOW_SIZE,
        test_ratio=TEST_RATIO,
    )

    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_test  = bundle["X_test"]
    y_test  = bundle["y_test"]
    t_scaler = bundle["target_scaler"]

    # Save test sequences for predict.py
    seq_dir = ensure_dir(Path("data") / "processed" / "sequences")
    np.save(seq_dir / "X_test.npy", X_test)
    np.save(seq_dir / "y_test.npy", y_test)

    input_shape = (X_train.shape[1], X_train.shape[2])
    logger.info("Input shape for Keras: %s", input_shape)

    # ── 4. Build models ──────────────────────────────────────
    logger.info("STEP 4 / 6 : Building models")
    models = get_all_models(input_shape)

    # ── 5. Train ─────────────────────────────────────────────
    logger.info("STEP 5 / 6 : Training")
    sklearn_names = {"Linear_Regression", "Random_Forest"}
    results = {}

    # Directory for saving training histories
    history_dir = ensure_dir(OUTPUTS_DIR / "history")

    for name, model in models.items():
        logger.info("─" * 60)
        logger.info("Training: %s", name)
        t0 = time.time()

        if name in sklearn_names:
            # Flatten sequences for sklearn
            X_tr_flat = _flatten_for_sklearn(X_train)
            X_te_flat = _flatten_for_sklearn(X_test)

            model.fit(X_tr_flat, y_train)
            y_pred = model.predict(X_te_flat)

            save_sklearn_model(model, name)

        else:
            # Keras model
            history = model.fit(
                X_train,
                y_train,
                validation_split=0.1,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                callbacks=_keras_callbacks(name),
                shuffle=False,
                verbose=1,
            )

            # Save training history
            save_json(
                history.history,
                f"{name}_history.json",
                directory=history_dir,
            )

            y_pred = model.predict(X_test, verbose=0).flatten()
            save_keras_model(model, name)

        elapsed = time.time() - t0

        m = compute_metrics(
            t_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten(),
            t_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten(),
        )

        results[name] = {
            "y_pred": y_pred,
            "metrics": m,
            "train_time": round(elapsed, 1),
        }

        logger.info(
            "  %-22s  RMSE=%.4f  R²=%.4f  ⏱ %.1fs",
            name, m["RMSE"], m["R2"], elapsed,
        )

    # ── 6. Evaluate & report ─────────────────────────────────
    logger.info("STEP 6 / 6 : Evaluation & reporting")
    metrics = evaluate_all_models(results, t_scaler, y_test)

    # Identify best model
    best_name = min(metrics, key=lambda k: metrics[k]["RMSE"])

    # Save training config for predict.py
    save_json(
        {
            "best_model": best_name,
            "window_size": WINDOW_SIZE,
            "target_col": target_col,
            "input_shape": list(input_shape),
        },
        "training_config.json",
    )

    wall_elapsed = time.time() - wall_start

    logger.info("=" * 70)
    logger.info("  ✅  TRAINING COMPLETE  (%.1f s total)", wall_elapsed)
    logger.info("  🏆  Best model : %s", best_name)
    logger.info("  📁  Models     : %s", MODELS_DIR)
    logger.info("  📊  Metrics    : %s", OUTPUTS_DIR / "model_metrics.json")
    logger.info("  📈  Figures    : %s", OUTPUTS_DIR / "figures")
    logger.info("=" * 70)


# ──────────────────────────────────────────────
if __name__ == "__main__":
    main()