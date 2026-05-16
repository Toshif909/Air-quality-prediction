"""
predict.py

Inference module.

Usage
-----
::

    python src/predict.py

Loads the best saved model and predicts the next PM2.5 value
from the most recent input window of the test set.

Author : Senior ML Engineer
Version: 1.0.0
"""

import numpy as np

from utils import (
    get_logger,
    load_json,
    load_keras_model,
    load_scaler,
    load_sklearn_model,
    MODELS_DIR,
)

logger = get_logger(__name__)


def predict_next(
    latest_sequence: np.ndarray,
    model_name: str | None = None,
) -> float:
    """
    Predict the next PM2.5 value given a window of recent data.

    Parameters
    ----------
    latest_sequence : array of shape ``(window_size, n_features)``
                      (already scaled)
    model_name      : override which model to load.
                      Defaults to the best model from training.

    Returns
    -------
    float   predicted PM2.5 value in **original** scale
    """
    # ── Resolve model name ───────────────────────────────────
    if model_name is None:
        config = load_json("training_config.json")
        model_name = config.get("best_model", "Simple_LSTM")
    logger.info("Using model: %s", model_name)

    # ── Load model ───────────────────────────────────────────
    sklearn_models = {"Linear_Regression", "Random_Forest"}
    if model_name in sklearn_models:
        model = load_sklearn_model(model_name)
        X = latest_sequence.reshape(1, -1)
        y_scaled = model.predict(X)
    else:
        model = load_keras_model(model_name)
        X = latest_sequence.reshape(1, *latest_sequence.shape)
        y_scaled = model.predict(X, verbose=0)

    # ── Inverse-transform ────────────────────────────────────
    target_scaler = load_scaler("target_scaler")
    y_original = target_scaler.inverse_transform(
        np.array(y_scaled).reshape(-1, 1)
    ).flatten()[0]

    logger.info("Predicted PM2.5 (original scale): %.4f", y_original)
    return float(y_original)


def get_aqi_status(value: float) -> dict:
    """
    Map a concentration value to an AQI-like category.

    Thresholds are approximate for demonstration.
    """
    if value < 400:
        return {"status": "Good",      "emoji": "🟢", "msg": "Air quality is satisfactory."}
    elif value < 800:
        return {"status": "Moderate",  "emoji": "🟡", "msg": "Acceptable; sensitive groups take care."}
    elif value < 1200:
        return {"status": "Unhealthy", "emoji": "🟠", "msg": "Limit prolonged outdoor exertion."}
    else:
        return {"status": "Hazardous", "emoji": "🔴", "msg": "Health warning – avoid outdoors."}


# ──────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys

    # Load test data to grab the last window
    seq_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "processed", "sequences",
    )

    try:
        X_test = np.load(os.path.join(seq_dir, "X_test.npy"))
    except FileNotFoundError:
        logger.error("Run train.py first to generate test sequences.")
        sys.exit(1)

    last_window = X_test[-1]
    prediction = predict_next(last_window)

    aqi = get_aqi_status(prediction)
    print(f"\n{'='*50}")
    print(f"  {aqi['emoji']}  Predicted PM2.5 : {prediction:.2f}")
    print(f"  Status          : {aqi['status']}")
    print(f"  Advisory        : {aqi['msg']}")
    print(f"{'='*50}\n")