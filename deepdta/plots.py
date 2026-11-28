"""Shared plotting helpers for DeepDTA training results.

Each ``draw_*`` function renders exactly one chart onto a supplied ``Axes``,
so callers decide the layout: one figure per chart (script) or one cell per
chart (notebook).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PAPER_CI = 0.878  # Öztürk et al. 2018, Davis
COL = {
    "train": "#1f77b4",
    "val": "#d62728",
    "ci": "#2ca02c",
    "rmse": "#9467bd",
    "time": "#8c564b",
    "best": "gold",
    "small": "#8c8c8c",
}

STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
}


def apply_style() -> None:
    plt.rcParams.update(STYLE)


# --------------------------------------------------------------------------- #
# Log loading
# --------------------------------------------------------------------------- #
def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).open()]


def session_boundaries(run_dir: str | Path) -> list[int]:
    """Epoch numbers where a session ended, i.e. the resume points."""
    sessions = read_jsonl(Path(run_dir) / "sessions.jsonl")
    return [r["last_epoch"] for r in sessions if r["event"] == "end"][:-1]


def summary_metric(run_dir: str | Path, key: str) -> float:
    text = (Path(run_dir) / "summary.txt").read_text()
    return float(re.search(rf"{re.escape(key)}\s*:\s*([0-9.]+)", text).group(1))


def series(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows])


def _mark_boundaries(ax, boundaries, stop_epoch=None) -> None:
    for b in boundaries:
        ax.axvline(b + 0.5, color="grey", ls=":", lw=0.9, alpha=0.8)
    if stop_epoch is not None:
        ax.axvline(stop_epoch + 0.5, color="crimson", ls="--", lw=1.1, alpha=0.8)
    ax.set_xlabel("epoch")


def _note(ax, text="dotted = resume point") -> None:
    ax.text(0.99, 0.02, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color="grey")


# --------------------------------------------------------------------------- #
# Chart 1: loss
# --------------------------------------------------------------------------- #
def draw_loss(ax, epochs: list[dict], boundaries: list[int]) -> None:
    ep = series(epochs, "epoch")
    train, val = series(epochs, "train_loss"), series(epochs, "val_loss")
    bi = int(np.argmin(val))

    ax.plot(ep, train, color=COL["train"], lw=1.4, label="train")
    ax.plot(ep, val, color=COL["val"], lw=1.4, label="validation")
    ax.plot(ep[bi], val[bi], marker="*", ms=15, color=COL["best"],
            markeredgecolor="k", zorder=5, label=f"best (ep {ep[bi]})")
    ax.set_yscale("log")
    ax.set_ylabel("loss (MSE, log scale)")
    ax.set_title("Training and validation loss")
    _mark_boundaries(ax, boundaries, ep[-1])
    ax.legend(fontsize=8)


# --------------------------------------------------------------------------- #
# Chart 2: validation concordance index
# --------------------------------------------------------------------------- #
def draw_val_ci(ax, epochs: list[dict], boundaries: list[int]) -> None:
    ep, ci = series(epochs, "epoch"), series(epochs, "val_ci")
    ci_i = int(np.argmax(ci))

    ax.plot(ep, ci, color=COL["ci"], lw=1.5)
    ax.axhline(PAPER_CI, color="black", ls="-.", lw=1.0, alpha=0.7,
               label=f"paper DeepDTA ≈ {PAPER_CI}")
    ax.plot(ep[ci_i], ci[ci_i], marker="*", ms=15, color=COL["best"],
            markeredgecolor="k", zorder=5, label=f"max (ep {ep[ci_i]})")
    ax.set_ylabel("validation CI")
    ax.set_title("Validation concordance index")
    _mark_boundaries(ax, boundaries, ep[-1])
    ax.legend(fontsize=8, loc="lower right")


# --------------------------------------------------------------------------- #
# Chart 3: validation RMSE
# --------------------------------------------------------------------------- #
def draw_val_rmse(ax, epochs: list[dict], boundaries: list[int]) -> None:
    ep, vrmse = series(epochs, "epoch"), series(epochs, "val_rmse")
    bi = int(np.argmin(series(epochs, "val_loss")))

    ax.plot(ep, vrmse, color=COL["rmse"], lw=1.5)
    ax.plot(ep[bi], vrmse[bi], marker="*", ms=15, color=COL["best"],
            markeredgecolor="k", zorder=5, label=f"best-loss epoch {ep[bi]}")
    ax.set_ylabel("validation RMSE (pKd)")
    ax.set_title("Validation RMSE")
    _mark_boundaries(ax, boundaries, ep[-1])
    ax.legend(fontsize=8)


# --------------------------------------------------------------------------- #
# Chart 4: epoch wall time
# --------------------------------------------------------------------------- #
def draw_epoch_time(ax, epochs: list[dict], boundaries: list[int]) -> None:
    ep, sec = series(epochs, "epoch"), series(epochs, "epoch_s")

    ax.plot(ep, sec, color=COL["time"], lw=1.2)
    ax.axhline(np.median(sec), color="grey", ls=":", lw=1.0,
               label=f"median {np.median(sec):.0f} s")
    ax.set_ylabel("seconds")
    ax.set_title("Epoch wall time (batch 128, MPS)")
    _mark_boundaries(ax, boundaries, ep[-1])
    ax.legend(fontsize=8)


# --------------------------------------------------------------------------- #
# Chart 5: per-step loss
# --------------------------------------------------------------------------- #
def draw_step_loss(ax, steps: list[dict], boundaries: list[int], window: int = 177) -> None:
    gs, loss = series(steps, "global_step"), series(steps, "loss")
    smooth = np.convolve(loss, np.ones(window) / window, mode="valid")

    ax.plot(gs, loss, color=COL["train"], lw=0.4, alpha=0.35, label="per-step loss")
    ax.plot(gs[window - 1:], smooth, color=COL["val"], lw=2.0,
            label=f"{window}-step rolling mean")
    for b in boundaries:
        ax.axvline(b * window, color="grey", ls=":", lw=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("global step (batch = 128)")
    ax.set_ylabel("MSE loss (log scale)")
    ax.set_title(f"Per-step training loss — {len(steps):,} steps")
    ax.legend(fontsize=9)
    ax.text(0.99, 0.95, "dotted = resume point", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color="grey")


# --------------------------------------------------------------------------- #
# Chart 6: predicted vs measured
# --------------------------------------------------------------------------- #
def draw_pred_vs_measured(ax, y_true: np.ndarray, y_pred: np.ndarray):
    hb = ax.hexbin(y_true, y_pred, gridsize=45, cmap="viridis", bins="log", mincnt=1)
    lims = [min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3]
    ax.plot(lims, lims, color="crimson", ls="--", lw=1.4, label="perfect prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("measured pKd")
    ax.set_ylabel("predicted pKd")
    ax.set_title("Test fold — predicted vs measured")
    ax.legend(fontsize=8, loc="upper left")
    return hb


# --------------------------------------------------------------------------- #
# Chart 7: residual distribution
# --------------------------------------------------------------------------- #
def draw_residuals(ax, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    from deepdta.metrics import concordance_index, rmse

    resid = y_pred - y_true
    ax.hist(resid, bins=70, color="#4c72b0", alpha=0.85)
    ax.axvline(0, color="crimson", ls="--", lw=1.4)
    ax.set_xlabel("residual (predicted − measured, pKd)")
    ax.set_ylabel("pairs")
    ax.set_title("Test fold — residual distribution")
    ax.text(0.03, 0.97,
            f"CI      = {concordance_index(y_true, y_pred):.4f}\n"
            f"RMSE    = {rmse(y_true, y_pred):.4f}\n"
            f"mean    = {resid.mean():+.3f}\n"
            f"median  = {np.median(resid):+.3f}\n"
            f"stdev   = {resid.std():.3f}",
            transform=ax.transAxes, va="top", ha="left", family="monospace",
            fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="grey", alpha=0.9))


# --------------------------------------------------------------------------- #
# Chart 8: test CI bars
# --------------------------------------------------------------------------- #
def draw_test_ci_bars(ax, labels: list[str], values: list[float], colors: list[str]) -> None:
    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.axhline(PAPER_CI, color="black", ls="-.", lw=1.1, label=f"paper ≈ {PAPER_CI}")
    ax.set_ylabel("test concordance index")
    ax.set_ylim(0.70, 0.93)
    ax.set_title("Test CI by training-set size")
    ax.legend(fontsize=8, loc="lower right")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}",
                ha="center", va="bottom", fontweight="bold", fontsize=10)


# --------------------------------------------------------------------------- #
# Chart 9: validation CI curves for both runs
# --------------------------------------------------------------------------- #
def draw_val_ci_curves(ax, curves: dict[str, list[dict]]) -> None:
    for (label, rows), color in zip(curves.items(), [COL["small"], COL["ci"]]):
        ax.plot(series(rows, "epoch"), series(rows, "val_ci"), color=color,
                lw=1.7, label=label)
    ax.axhline(PAPER_CI, color="black", ls="-.", lw=1.0, alpha=0.7,
               label=f"paper ≈ {PAPER_CI}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation CI")
    ax.set_title("Validation CI vs epoch, by training-set size")
    ax.legend(fontsize=9, loc="lower right")


# --------------------------------------------------------------------------- #
# Chart 10: per-session progress
# --------------------------------------------------------------------------- #
def draw_session_progress(ax, sessions: list[dict], boundaries: list[int]) -> None:
    ends = [s for s in sessions if s["event"] == "end"]
    labels = [f"{i}\n→ ep {s['last_epoch']}" for i, s in enumerate(ends, 1)]
    values = [s["best_val"] for s in ends]

    bars = ax.bar(labels, values, color=COL["small"], width=0.6)
    bars[-1].set_color(COL["val"])
    ax.set_xlabel("resume session  (each ran 10 epochs, then exited)")
    ax.set_ylabel("best val_loss reached")
    ax.set_title("Best validation loss after each resume session")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(values) * 1.18)


# --------------------------------------------------------------------------- #
# Model inference on the test fold
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_pairs(model, data: dict, idx, device, batch_size: int = 256) -> np.ndarray:
    d_idx, p_idx = idx
    model.eval()
    out = []
    for start in range(0, len(d_idx), batch_size):
        sl = slice(start, start + batch_size)
        p = data["prots"][p_idx[sl]].to(device)
        s = data["drugs"][d_idx[sl]].to(device)
        out.append(model(p, s).squeeze(1).cpu().numpy())
    return np.concatenate(out)
