"""Evaluation metrics for affinity regression."""

from __future__ import annotations

import numpy as np


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray, chunk: int = 512) -> float:
    """Fraction of correctly ordered pairs.

    Prediction ties count as half. Larger is better; 0.5 is chance.

    Computed in row chunks to bound memory; pairs are counted twice (once from
    each ordering) which cancels in the ratio.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n = len(y_true)
    num = den = 0.0
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        t_i, p_i = y_true[start:end, None], y_pred[start:end, None]
        t_j, p_j = y_true[None, :], y_pred[None, :]
        differ = t_i != t_j
        concordant = (t_i - t_j) * (p_i - p_j) > 0
        num += concordant[differ].sum() + 0.5 * ((p_i == p_j) & differ).sum()
        den += differ.sum()
    return float(num / den) if den else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
