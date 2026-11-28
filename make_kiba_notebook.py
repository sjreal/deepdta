"""Build the one-chart-per-cell DeepDTAGen KIBA conditional results notebook."""

from __future__ import annotations

import nbformat as nbf

SETUP = """\
%matplotlib inline

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})
FIGDIR = Path("figures")
FIGDIR.mkdir(exist_ok=True)
RUN = Path("kaggle/kiba_output/kiba_conditional_tuning")
FINAL = RUN / "final_finetune"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def save_and_show(fig, name):
    fig.tight_layout()
    fig.savefig(FIGDIR / name)
    plt.show()


with (RUN / "tuning_results.csv").open() as handle:
    trials = list(csv.DictReader(handle))
all_epochs = read_jsonl(FINAL / "epochs.jsonl")
epochs = [row for row in all_epochs if "val_loss" in row]
generation = [row for row in all_epochs if row.get("event") == "conditional_generation"]
metrics = json.loads((FINAL / "metrics.json").read_text())
gpu_logs = read_jsonl(FINAL / "gpu.jsonl")
print(f"ASHA trials: {len(trials)}; final epochs: {len(epochs)}; generation diagnostics: {len(generation)}")"""

ASHA = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
labels = [row["trial_id"] for row in trials]
values = [float(row["best_val_loss"]) for row in trials]
colors = ["#2ca02c" if value == min(values) else "#4c72b0" for value in values]
bars = ax.bar(labels, values, color=colors)
ax.set_ylabel("best validation MSE")
ax.set_title("KIBA conditional ASHA — best validation MSE by trial")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.01, f"{value:.3f}", ha="center", fontsize=8)
save_and_show(fig, "deepdtagen_kiba_asha.png")"""

VAL_MSE = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
x = [row["epoch"] for row in epochs]
ax.plot(x, [row["train_mse"] for row in epochs], marker="o", label="train MSE")
ax.plot(x, [row["val_loss"] for row in epochs], marker="o", label="validation MSE")
best = min(epochs, key=lambda row: row["val_loss"])
ax.scatter([best["epoch"]], [best["val_loss"]], marker="*", s=180, color="gold", edgecolor="black", label="best", zorder=5)
ax.set_xlabel("epoch")
ax.set_ylabel("MSE")
ax.set_title("Full 45k conditional fine-tuning — affinity MSE")
ax.legend()
save_and_show(fig, "deepdtagen_kiba_val_mse.png")"""

VAL_CI = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(x, [row["val_ci"] for row in epochs], marker="o", color="#2ca02c")
ax.set_xlabel("epoch")
ax.set_ylabel("validation CI")
ax.set_title("Full 45k conditional fine-tuning — concordance index")
save_and_show(fig, "deepdtagen_kiba_val_ci.png")"""

VAL_RMSE = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(x, [row["val_rmse"] for row in epochs], marker="o", color="#9467bd")
ax.set_xlabel("epoch")
ax.set_ylabel("validation RMSE")
ax.set_title("Full 45k conditional fine-tuning — RMSE")
save_and_show(fig, "deepdtagen_kiba_val_rmse.png")"""

TRAIN_LM = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(x, [row["train_lm"] for row in epochs], label="train")
ax.plot(x, [row["val_lm"] for row in epochs], label="validation")
ax.set_xlabel("epoch")
ax.set_ylabel("token-mean cross-entropy")
ax.set_title("Conditional fine-tuning — SMILES reconstruction")
ax.legend()
save_and_show(fig, "deepdtagen_kiba_lm.png")"""

TRAIN_KL = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(x, [row["train_kl"] for row in epochs], label="train")
ax.plot(x, [row["val_kl"] for row in epochs], label="validation")
ax.set_xlabel("epoch")
ax.set_ylabel("graph-mean KL")
ax.set_title("Conditional fine-tuning — KL divergence")
ax.legend()
save_and_show(fig, "deepdtagen_kiba_kl.png")"""

GENERATION = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot([row["epoch"] for row in generation], [row["validity"] for row in generation], marker="o", color="#dd8452")
ax.set_xlabel("epoch")
ax.set_ylabel("valid SMILES fraction")
ax.set_ylim(0, 1)
ax.set_title("Conditional validation generation — validity")
save_and_show(fig, "deepdtagen_kiba_generation_validity.png")"""

GPU = """\
fig, ax = plt.subplots(figsize=(10, 4.5))
for index, color, label in [(0, "#4c72b0", "GPU 0"), (1, "#dd8452", "GPU 1")]:
    points = [(row["elapsed_s"], device) for row in gpu_logs for device in row["devices"] if device["index"] == index]
    ax.plot([point[0] for point in points], [point[1]["utilization_pct"] for point in points], lw=1, alpha=0.8, label=label)
ax.set_xlabel("elapsed seconds")
ax.set_ylabel("utilization (%)")
ax.set_ylim(0, 100)
ax.set_title("Full conditional fine-tuning — dual-T4 utilization")
ax.legend()
save_and_show(fig, "deepdtagen_kiba_gpu.png")"""

PREDICTIONS = """\
with (FINAL / "predictions.csv").open() as handle:
    predictions = list(csv.DictReader(handle))
y_true = np.array([float(row["affinity_true"]) for row in predictions])
y_pred = np.array([float(row["affinity_pred"]) for row in predictions])
fig, ax = plt.subplots(figsize=(7, 6.5))
hexbin = ax.hexbin(y_true, y_pred, gridsize=45, cmap="viridis", bins="log", mincnt=1)
limits = [min(y_true.min(), y_pred.min()) - 0.2, max(y_true.max(), y_pred.max()) + 0.2]
ax.plot(limits, limits, color="crimson", ls="--", label="perfect prediction")
ax.set_xlim(limits)
ax.set_ylim(limits)
ax.set_xlabel("measured KIBA affinity")
ax.set_ylabel("predicted KIBA affinity")
ax.set_title("One-time official test fold — predicted vs measured")
fig.colorbar(hexbin, ax=ax, label="pairs (log)")
ax.legend(loc="upper left")
save_and_show(fig, "deepdtagen_kiba_test_predictions.png")"""

RESIDUALS = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
residuals = y_pred - y_true
ax.hist(residuals, bins=60, color="#4c72b0", alpha=0.85)
ax.axvline(0, color="crimson", ls="--")
ax.set_xlabel("residual (predicted - measured)")
ax.set_ylabel("pairs")
ax.set_title("One-time official test fold — residuals")
save_and_show(fig, "deepdtagen_kiba_test_residuals.png")"""

SUMMARY = """\
print("DeepDTAGen conditional KIBA summary")
print("=" * 45)
print(f"winner: {metrics.get('winner', json.loads((RUN / 'complete.json').read_text()).get('winner'))}")
print(f"best validation MSE: {metrics['best_val_loss']:.6f} @ epoch {metrics['best_epoch']}")
print(f"test MSE           : {metrics['mse']:.6f}")
print(f"test RMSE          : {metrics['rmse']:.6f}")
print(f"test CI            : {metrics['ci']:.6f}")
print(f"conditional validity: {metrics['generation']['valid']}/{metrics['generation']['samples']} ({metrics['generation']['validity']:.2%})")
print(f"conditional novelty : {metrics['generation']['novelty']:.2%}")"""


def main() -> None:
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        md("# DeepDTAGen target-conditioned KIBA fine-tuning\n\nOne chart per cell. ASHA uses validation MSE only; the official test fold is evaluated once after selection."),
        md("## Load results"),
        code(SETUP),
        md("## ASHA selection"),
        code(ASHA),
        md("## Full-data fine-tuning"),
        code(VAL_MSE),
        md("### Validation concordance index"),
        code(VAL_CI),
        md("### Validation RMSE"),
        code(VAL_RMSE),
        md("### SMILES reconstruction"),
        code(TRAIN_LM),
        md("### KL divergence"),
        code(TRAIN_KL),
        md("## Conditional generation diagnostic"),
        code(GENERATION),
        md("## Dual-GPU audit"),
        code(GPU),
        md("## One-time official test evaluation"),
        code(PREDICTIONS),
        md("### Residual distribution"),
        code(RESIDUALS),
        md("## Summary"),
        code(SUMMARY),
    ]
    nbf.write(notebook, "deepdtagen_kiba_results.ipynb")


if __name__ == "__main__":
    main()
