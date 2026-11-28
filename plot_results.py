"""Generate one PNG per chart from the DeepDTA run logs.

Writes to figures/ — one file per chart, no multi-panel figures.

Usage:
    uv run plot_results.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from deepdta import DeepDTA
from deepdta.encoding import PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE
from deepdta.metrics import concordance_index, rmse
from deepdta.plots import (
    COL,
    apply_style,
    draw_epoch_time,
    draw_loss,
    draw_pred_vs_measured,
    draw_residuals,
    draw_session_progress,
    draw_step_loss,
    draw_test_ci_bars,
    draw_val_ci,
    draw_val_ci_curves,
    draw_val_rmse,
    predict_pairs,
    read_jsonl,
    session_boundaries,
    summary_metric,
)
from train_davis import load_davis

FIGDIR = Path("figures")
FULL = sorted(Path(".").glob("logs/*deepdta-davis100pct"))[-1]
SMALL = sorted(Path(".").glob("logs/*deepdta-davis10pct"))[-1]


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGDIR / name)
    plt.close(fig)
    print(f"wrote figures/{name}")


def main() -> None:
    apply_style()
    FIGDIR.mkdir(exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"full run : {FULL}\n10% run  : {SMALL}\ndevice   : {device}\n")

    epochs = read_jsonl(FULL / "epochs.jsonl")
    steps = read_jsonl(FULL / "train.jsonl")
    sessions = read_jsonl(FULL / "sessions.jsonl")
    bounds = session_boundaries(FULL)

    # --- training curves, one chart each -------------------------------- #
    fig, ax = plt.subplots(figsize=(9, 5))
    draw_loss(ax, epochs, bounds)
    save(fig, "loss.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_val_ci(ax, epochs, bounds)
    save(fig, "val_ci.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_val_rmse(ax, epochs, bounds)
    save(fig, "val_rmse.png")

    fig, ax = plt.subplots(figsize=(9, 4))
    draw_epoch_time(ax, epochs, bounds)
    save(fig, "epoch_time.png")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    draw_step_loss(ax, steps, bounds)
    save(fig, "step_loss.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_session_progress(ax, sessions, bounds)
    save(fig, "session_progress.png")

    # --- test-fold evaluation ------------------------------------------- #
    data = load_davis(1.0, 0.10, 42)
    model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE)
    model.load_state_dict(torch.load(FULL / "best.pt", map_location="cpu")["model"])
    model.to(device)
    y_true = data["Y"][data["test"][0], data["test"][1]]
    y_pred = predict_pairs(model, data, data["test"], device)
    ci = concordance_index(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6.5))
    hb = draw_pred_vs_measured(ax, y_true, y_pred)
    fig.colorbar(hb, ax=ax, label="pairs (log)")
    save(fig, "pred_vs_measured.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_residuals(ax, y_true, y_pred)
    save(fig, "residuals.png")

    # --- comparisons ----------------------------------------------------- #
    small_ci = summary_metric(SMALL, "test CI")
    fig, ax = plt.subplots(figsize=(7, 5))
    draw_test_ci_bars(
        ax,
        ["10% of Davis\n(2,254 pairs)", "Full Davis\n(22,542 pairs)"],
        [small_ci, ci],
        [COL["small"], COL["ci"]],
    )
    save(fig, "test_ci_bars.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    draw_val_ci_curves(ax, {
        "10% of Davis": read_jsonl(SMALL / "epochs.jsonl"),
        "full Davis": epochs,
    })
    save(fig, "val_ci_curves.png")

    print(f"\ntest CI = {ci:.4f}   RMSE = {rmse(y_true, y_pred):.4f}")
    print(f"10% run test CI = {small_ci:.4f}")


if __name__ == "__main__":
    main()
