"""Evaluation metrics for Knowledge Tracing (AUC, Accuracy, RMSE, MAE)."""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score


def compute_kt_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
) -> Dict[str, float]:
    """
    Computes standard KT evaluation metrics on flattened masked predictions and targets.

    Args:
        preds:   1D float array of predicted probabilities in [0, 1].
        targets: 1D float/int array of binary ground-truth responses in {0, 1}.

    Returns:
        Dictionary with `auc`, `acc`, `rmse`, `mae`, and `n_samples`.
    """
    n_samples = int(len(targets))
    if n_samples == 0:
        return {"auc": 0.0, "acc": 0.0, "rmse": 0.0, "mae": 0.0, "n_samples": 0}

    preds = np.clip(preds.astype(np.float64), 1e-7, 1.0 - 1e-7)
    targets = targets.astype(np.float64)

    if len(np.unique(targets)) > 1:
        auc = float(roc_auc_score(targets, preds))
    else:
        auc = 0.5

    acc = float(np.mean((preds >= 0.5) == (targets >= 0.5)))
    rmse = float(np.sqrt(mean_squared_error(targets, preds)))
    mae = float(mean_absolute_error(targets, preds))

    return {
        "auc": auc,
        "acc": acc,
        "rmse": rmse,
        "mae": mae,
        "n_samples": n_samples,
    }
