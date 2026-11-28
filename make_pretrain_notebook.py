"""Build the one-chart-per-cell DeepDTAGen pretraining results notebook."""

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
ASHA = Path("kaggle/pretrain_output/chembl_pretrain_tuning")
EXT = Path("kaggle/pretrain_extend_output/pretrain_extend")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def save_and_show(fig, name):
    fig.tight_layout()
    fig.savefig(FIGDIR / name)
    plt.show()


with (ASHA / "tuning_results.csv").open() as handle:
    trials = list(csv.DictReader(handle))
initial_epochs = read_jsonl(ASHA / "final_pretrain" / "epochs.jsonl")
extension_epochs = read_jsonl(EXT / "epochs.jsonl")
initial_metrics = json.loads((ASHA / "final_pretrain" / "metrics.json").read_text())
extension_metrics = json.loads((EXT / "metrics.json").read_text())
print(f"ASHA trials: {len(trials)}")
print(f"initial epochs: {len(initial_epochs)}; extension epochs: {len(extension_epochs)}")"""

ASHA_CHART = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
labels = [row["trial_id"] for row in trials]
values = [float(row["best_val_loss"]) for row in trials]
colors = ["#2ca02c" if value == min(values) else "#4c72b0" for value in values]
bars = ax.bar(labels, values, color=colors)
ax.set_ylabel("best validation loss")
ax.set_title("ChEMBL 25k ASHA — best validation loss by trial")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)
save_and_show(fig, "deepdtagen_pretrain_asha.png")"""

INITIAL_LOSS = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
epochs = [row["epoch"] for row in initial_epochs]
ax.plot(epochs, [row["train_loss"] for row in initial_epochs], marker="o", label="train")
ax.plot(epochs, [row["val_loss"] for row in initial_epochs], marker="o", label="validation")
best = min(initial_epochs, key=lambda row: row["val_loss"])
ax.scatter([best["epoch"]], [best["val_loss"]], marker="*", s=180, color="gold", edgecolor="black", label="best", zorder=5)
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Initial full 40k pretraining — loss")
ax.legend()
save_and_show(fig, "deepdtagen_pretrain_initial_loss.png")"""

EXT_LOSS = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
epochs = [row["epoch"] for row in extension_epochs]
ax.plot(epochs, [row["train_loss"] for row in extension_epochs], marker="o", ms=3, label="train")
ax.plot(epochs, [row["val_loss"] for row in extension_epochs], marker="o", ms=3, label="validation")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Resumed pretraining epochs 9–30 — loss")
ax.legend()
save_and_show(fig, "deepdtagen_pretrain_extension_loss.png")"""

LM_CHART = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(epochs, [row["train_lm"] for row in extension_epochs], label="train reconstruction")
ax.plot(epochs, [row["val_lm"] for row in extension_epochs], label="validation reconstruction")
ax.set_xlabel("epoch")
ax.set_ylabel("SMILES cross-entropy")
ax.set_title("Resumed pretraining — reconstruction loss")
ax.legend()
save_and_show(fig, "deepdtagen_pretrain_extension_lm.png")"""

KL_CHART = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(epochs, [row["train_kl"] for row in extension_epochs], label="train KL")
ax.plot(epochs, [row["val_kl"] for row in extension_epochs], label="validation KL")
ax.set_xlabel("epoch")
ax.set_ylabel("KL")
ax.set_title("Resumed pretraining — KL divergence")
ax.legend()
save_and_show(fig, "deepdtagen_pretrain_extension_kl.png")"""

VALIDITY_CHART = """\
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = ["Epoch 8\\n(n=128)", "Epoch 30\\n(n=256)"]
values = [initial_metrics["validity"], extension_metrics["validity"]]
counts = [initial_metrics["valid"], extension_metrics["valid"]]
bars = ax.bar(labels, values, color=["#4c72b0", "#dd8452"])
ax.set_ylabel("valid SMILES fraction")
ax.set_ylim(0, max(values) * 1.35 if max(values) else 0.1)
ax.set_title("Standalone unconditional generation — validity")
for bar, value, count in zip(bars, values, counts):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{count} valid\\n{value:.2%}", ha="center", fontsize=9)
save_and_show(fig, "deepdtagen_pretrain_validity.png")"""

QED_CHART = """\
fig, ax = plt.subplots(figsize=(8, 4.5))
labels = ["Epoch 8", "Epoch 30"]
values = [initial_metrics["mean_qed"], extension_metrics["mean_qed"]]
bars = ax.bar(labels, values, color=["#4c72b0", "#dd8452"])
ax.set_ylabel("mean QED among valid molecules")
ax.set_ylim(0, 1)
ax.set_title("Standalone unconditional generation — QED")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center")
save_and_show(fig, "deepdtagen_pretrain_qed.png")"""

GPU_CHART = """\
fig, ax = plt.subplots(figsize=(10, 4.5))
for index, color, label in [(0, "#4c72b0", "GPU 0"), (1, "#dd8452", "GPU 1")]:
    rows = [row for row in extension_metrics["gpu_samples"] if row["index"] == index]
    ax.plot(np.arange(1, len(rows) + 1), [row["utilization_pct"] for row in rows], lw=1, alpha=0.8, label=label)
ax.set_xlabel("periodic sample")
ax.set_ylabel("utilization (%)")
ax.set_ylim(0, 100)
ax.set_title("Resumed pretraining — dual-T4 utilization samples")
ax.legend()
save_and_show(fig, "deepdtagen_pretrain_gpu.png")"""

SUMMARY = """\
print("DeepDTAGen ChEMBL pretraining summary")
print("=" * 42)
print(f"ASHA winner: {min(trials, key=lambda row: float(row['best_val_loss']))['trial_id']}")
print(f"Epoch 8 validation loss : {initial_metrics['best_val_loss']:.6f}")
print(f"Epoch 30 validation loss: {extension_metrics['best_val_loss']:.6f}")
print(f"Epoch 8 validity        : {initial_metrics['valid']}/{initial_metrics['samples']} ({initial_metrics['validity']:.2%})")
print(f"Epoch 30 validity       : {extension_metrics['valid']}/{extension_metrics['samples']} ({extension_metrics['validity']:.2%})")
print("Conclusion: reconstruction improved; standalone generation validity did not.")"""


def main() -> None:
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        md("# DeepDTAGen ChEMBL pretraining\n\nOne chart per cell. Data come from the completed Kaggle ASHA, initial 8-epoch, and resumed epoch-30 runs."),
        md("## Load results"),
        code(SETUP),
        md("## Hyperparameter selection"),
        code(ASHA_CHART),
        md("## Initial full-data run"),
        code(INITIAL_LOSS),
        md("## Resumed epoch 9–30 run"),
        code(EXT_LOSS),
        md("### Reconstruction loss"),
        code(LM_CHART),
        md("### KL divergence"),
        code(KL_CHART),
        md("## Unconditional generation quality"),
        code(VALIDITY_CHART),
        md("### QED among valid molecules"),
        code(QED_CHART),
        md("## Dual-GPU audit"),
        code(GPU_CHART),
        md("## Summary"),
        code(SUMMARY),
    ]
    nbf.write(notebook, "deepdtagen_pretrain_results.ipynb")


if __name__ == "__main__":
    main()
