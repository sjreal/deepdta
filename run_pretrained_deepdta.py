"""Evaluate the pretrained DeepPurpose 'DeepDTA' (CNN_CNN_DAVIS) on Davis.

Loads the public checkpoint via :mod:`deepdta.pretrained` and scores the
official DeepDTA test fold, reporting CI / Pearson / RMSE.

Usage:
    uv run run_pretrained_deepdta.py
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from deepdta.pretrained import DeepDTAPredictor

DATA = Path("data/davis")


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray, chunk: int = 512) -> float:
    """Fraction of correctly ordered pairs (prediction ties count as half)."""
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
    return float(num / den)


def main() -> None:
    proteins = json.loads((DATA / "proteins.txt").read_text())
    ligands = json.loads((DATA / "ligands_can.txt").read_text())
    Y = pickle.loads((DATA / "Y").read_bytes(), encoding="latin1")

    protein_names = list(proteins.keys())
    drug_ids = list(ligands.keys())

    row_inds, col_inds = np.where(~np.isnan(Y))
    test_inds = json.loads((DATA / "folds" / "test_fold_setting1.txt").read_text())
    d_idx, p_idx = row_inds[test_inds], col_inds[test_inds]

    y_true = 9.0 - np.log10(Y[d_idx, p_idx])  # pKd, the training scale

    model = DeepDTAPredictor()
    print(f"device : {model.device}")
    print(f"test   : {len(y_true)} pairs (official DeepDTA test fold)")
    print(f"true pKd range: {y_true.min():.2f} - {y_true.max():.2f}")
    print()

    t0 = time.perf_counter()
    y_pred = model.predict_batch(
        [ligands[drug_ids[i]] for i in d_idx],
        [proteins[protein_names[i]] for i in p_idx],
    )
    elapsed = time.perf_counter() - t0

    err = np.abs(y_true - y_pred)
    print(f"Concordance index (CI) : {concordance_index(y_true, y_pred):.4f}")
    print(f"Pearson r              : {np.corrcoef(y_true, y_pred)[0, 1]:.4f}")
    print(f"RMSE                   : {np.sqrt((err ** 2).mean()):.4f}")
    print(f"median |error|         : {np.median(err):.4f} pKd")
    print(f"pairs within 1.0 pKd   : {100 * (err <= 1.0).mean():.1f}%")
    print(f"time                   : {elapsed:.2f} s "
          f"({1000 * elapsed / len(y_true):.2f} ms/pair batched)")


if __name__ == "__main__":
    main()
