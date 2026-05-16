"""
evaluate.py

Evaluate trained models on the held-out test set.

Outputs
-------
* outputs/model_metrics.json
* outputs/figures/
"""

from typing import Dict

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (
    FIGURES_DIR,
    OUTPUTS_DIR,
    compute_metrics,
    ensure_dir,
    get_logger,
    save_json,
)

logger = get_logger(__name__)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────
def evaluate_all_models(
    results: Dict[str, Dict],
    target_scaler,
    y_test_scaled: np.ndarray,
) -> Dict[str, Dict[str, float]]:

    ensure_dir(FIGURES_DIR)
    ensure_dir(OUTPUTS_DIR)

    y_true = target_scaler.inverse_transform(
        y_test_scaled.reshape(-1, 1)
    ).flatten()

    metrics = {}

    for name, info in results.items():

        y_pred_scaled = info["y_pred"]

        y_pred = target_scaler.inverse_transform(
            y_pred_scaled.reshape(-1, 1)
        ).flatten()

        m = compute_metrics(y_true, y_pred)

        metrics[name] = m

        logger.info(
            "%-25s  MAE=%.4f  RMSE=%.4f  R²=%.4f  MAPE=%.2f%%",
            name,
            m["MAE"],
            m["RMSE"],
            m["R2"],
            m["MAPE"],
        )

        results[name]["y_true_orig"] = y_true
        results[name]["y_pred_orig"] = y_pred

    save_json(metrics, "model_metrics.json")

    logger.info("Metrics saved → outputs/model_metrics.json")

    _print_comparison_table(metrics)

    _plot_predictions(results)

    _plot_comparison_bars(metrics)

    return metrics


# ──────────────────────────────────────────────
# Console table
# ──────────────────────────────────────────────
def _print_comparison_table(metrics):

    df = pd.DataFrame(metrics).T

    df.index.name = "Model"

    df = df.sort_values("RMSE")

    separator = "─" * 80

    header = f"{'Model':<25s} {'MAE':>10s} {'RMSE':>10s} {'R²':>10s} {'MAPE':>10s}"

    print(f"\n{separator}")
    print("MODEL COMPARISON")
    print(separator)
    print(header)
    print(separator)

    for model, row in df.iterrows():

        print(
            f"{model:<25s} "
            f"{row['MAE']:>10.4f} "
            f"{row['RMSE']:>10.4f} "
            f"{row['R2']:>10.4f} "
            f"{row['MAPE']:>9.2f}%"
        )

    print(separator)

    best = df.index[0]

    print(
        f"Best model: {best}  (RMSE = {df.loc[best, 'RMSE']:.4f})"
    )

    print(f"{separator}\n")


# ──────────────────────────────────────────────
# Prediction plot
# ──────────────────────────────────────────────
def _plot_predictions(results):

    n = len(results)

    fig, axes = plt.subplots(
        n,
        1,
        figsize=(16, 4 * n),
        sharex=True,
    )

    if n == 1:
        axes = [axes]

    for ax, (name, info) in zip(axes, results.items()):

        y_true = info["y_true_orig"]
        y_pred = info["y_pred_orig"]

        n_show = min(300, len(y_true))

        ax.plot(
            y_true[-n_show:],
            label="Actual",
            color="#1E88E5",
        )

        ax.plot(
            y_pred[-n_show:],
            label="Predicted",
            color="#E53935",
        )

        ax.set_title(
            f"{name} (R² = {compute_metrics(y_true, y_pred)['R2']:.3f})"
        )

        ax.legend()

        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time step")

    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "predictions.png", dpi=150)

    plt.close()

    logger.info("Saved predictions.png")


# ──────────────────────────────────────────────
# Model comparison plot
# ──────────────────────────────────────────────
def _plot_comparison_bars(metrics):

    df = pd.DataFrame(metrics).T.sort_values("RMSE")

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    labels = df.index.tolist()

    metrics_list = ["MAE", "RMSE", "R2", "MAPE"]

    for i, metric in enumerate(metrics_list):

        vals = df[metric].values

        axes[i].bar(labels, vals)

        axes[i].set_title(metric)

        axes[i].tick_params(axis="x", rotation=35)

        for x, v in enumerate(vals):

            axes[i].text(
                x,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.suptitle("Model Comparison", fontsize=14)

    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)

    plt.close()

    logger.info("Saved model_comparison.png")


# ──────────────────────────────────────────────
if __name__ == "__main__":

    print("Run via train.py – this module is not standalone.")