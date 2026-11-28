"""Build deepdta_tuning_results.ipynb — one tuning chart per cell.

Run with:
    uv run make_tuning_notebook.py
    uv run jupyter nbconvert --to notebook --execute --inplace deepdta_tuning_results.ipynb
"""

from __future__ import annotations

import nbformat as nbf

SETUP = """\
%matplotlib inline

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("kaggle/tuning_output/tuning")
FIGDIR = Path("figures/tuning")
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summary_metric(path, key):
    text = Path(path).read_text()
    return float(re.search(rf"{re.escape(key)}\\s*:\\s*([0-9.]+)", text).group(1))


def save_and_show(fig, name):
    fig.tight_layout()
    fig.savefig(FIGDIR / name)
    plt.show()


lr_records = read_jsonl(ROOT / "lr_range_test/train.jsonl")
lr_summary = json.loads((ROOT / "lr_range_test/summary.json").read_text())
state = json.loads((ROOT / "tuning_state.json").read_text())
final_metrics = json.loads((ROOT / "final/metrics.json").read_text())
gpu_rows = read_jsonl(ROOT / "gpu.jsonl")
with (ROOT / "final/predictions.csv").open() as handle:
    prediction_rows = list(csv.DictReader(handle))
y_true = np.array([float(r["pKd_true"]) for r in prediction_rows])
y_pred = np.array([float(r["pKd_pred"]) for r in prediction_rows])
trial_005_epochs = read_jsonl(ROOT / "trials/trial_005/epochs.jsonl")

print(f"LR candidates: {lr_summary['candidate_lrs']}")
print(f"Selected trial: {final_metrics['selected_trial']}")
print(f"Test CI: {final_metrics['test_ci']:.6f}")
print(f"Test RMSE: {final_metrics['test_rmse_pKd']:.6f}")"""

LR_CHART = """\
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot([r["lr"] for r in lr_records], [r["smoothed_loss"] for r in lr_records], marker=".", ms=3)
ax.axvline(lr_summary["anchor_lr"], color="crimson", ls="--", label=f"anchor {lr_summary['anchor_lr']:.2g}")
ax.set_xscale("log")
ax.set_xlabel("Learning rate")
ax.set_ylabel("Smoothed training loss")
ax.set_title(f"Learning-rate range test — stopped after {lr_summary['steps']} steps ({lr_summary['stop_reason']})")
ax.legend()
save_and_show(fig, "lr_range_test.png")"""

ASHA_CHART = """\
records = [state["records"][cfg["trial_id"]] for cfg in state["configs"]]
fig, ax = plt.subplots(figsize=(9, 5.2))
for rec in records:
    promoted = rec["trial_id"] in {"trial_005", "trial_012", "trial_011", "trial_009"}
    finalist = rec["trial_id"] in {"trial_005", "trial_012"}
    ax.scatter(
        rec["last_epoch"], rec["best_val_loss"],
        s=150 if finalist else 65,
        marker="*" if finalist else "o",
        color="gold" if rec["trial_id"] == "trial_005" else ("crimson" if finalist else "steelblue"),
        edgecolor="black", zorder=4 if finalist else 2,
    )
    ax.annotate(rec["trial_id"].replace("trial_", ""), (rec["last_epoch"], rec["best_val_loss"]),
                xytext=(5, 4), textcoords="offset points", fontsize=8)
ax.axvline(12, color="grey", ls=":", label="rung 1")
ax.axvline(30, color="grey", ls="--", label="rung 2")
ax.set_xlabel("Epochs reached")
ax.set_ylabel("Best validation loss")
ax.set_title("ASHA trial outcomes — stars are finalists")
ax.legend()
save_and_show(fig, "asha_trials.png")"""

LOSS_CHART = """\
ep = np.array([r["epoch"] for r in trial_005_epochs])
train = np.array([r["train_loss"] for r in trial_005_epochs])
val = np.array([r["val_loss"] for r in trial_005_epochs])
best_i = int(np.argmin(val))
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(ep, train, label="train", color="#1f77b4")
ax.plot(ep, val, label="validation", color="#d62728")
ax.plot(ep[best_i], val[best_i], marker="*", ms=16, color="gold", markeredgecolor="black",
        label=f"best epoch {ep[best_i]}")
ax.axvline(ep[-1] + 0.5, color="crimson", ls="--", label=f"early stop at {ep[-1]}")
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE loss (log scale)")
ax.set_title("Selected trial 005 — significant-improvement early stopping")
ax.legend()
save_and_show(fig, "trial_005_loss.png")"""

LR_SCHEDULE_CHART = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.step(ep, [r["lr_after_scheduler"] for r in trial_005_epochs], where="post", color="#9467bd")
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning rate")
ax.set_title("Selected trial 005 — ReduceLROnPlateau schedule")
save_and_show(fig, "trial_005_lr_schedule.png")"""

PRED_CHART = """\
fig, ax = plt.subplots(figsize=(7, 6.2))
hb = ax.hexbin(y_true, y_pred, gridsize=45, cmap="viridis", bins="log", mincnt=1)
lims = [min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3]
ax.plot(lims, lims, color="crimson", ls="--", label="perfect prediction")
ax.set(xlim=lims, ylim=lims, xlabel="measured pKd", ylabel="predicted pKd",
       title="ASHA winner — test-fold predicted vs measured")
ax.legend(loc="upper left")
fig.colorbar(hb, ax=ax, label="pairs (log)")
save_and_show(fig, "final_pred_vs_measured.png")"""

RESIDUAL_CHART = """\
resid = y_pred - y_true
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.hist(resid, bins=70, color="#4c72b0", alpha=0.85)
ax.axvline(0, color="crimson", ls="--")
ax.set(xlabel="residual (predicted − measured, pKd)", ylabel="pairs",
       title="ASHA winner — test-fold residual distribution")
ax.text(0.03, 0.97,
        f"CI = {final_metrics['test_ci']:.4f}\\nRMSE = {final_metrics['test_rmse_pKd']:.4f}\\n"
        f"mean = {resid.mean():+.3f}\\nmedian = {np.median(resid):+.3f}",
        transform=ax.transAxes, va="top", family="monospace",
        bbox=dict(boxstyle="round", fc="white", ec="grey", alpha=0.9))
save_and_show(fig, "final_residuals.png")"""

GROUP_CHART = """\
fig, ax = plt.subplots(figsize=(6.5, 4.8))
labels = ["Censored\\n(pKd = 5)", "Measured\\nbinders"]
values = [final_metrics["censored"]["rmse"], final_metrics["binders"]["rmse"]]
bars = ax.bar(labels, values, color=["#8c8c8c", "#2ca02c"], width=0.55)
ax.set_ylabel("RMSE (pKd)")
ax.set_title("ASHA winner — test RMSE by pair type")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontweight="bold")
save_and_show(fig, "final_group_rmse.png")"""

GPU_CHART = """\
sample = gpu_rows[::10]
elapsed = np.array([r["elapsed_s"] for r in sample]) / 60
fig, ax = plt.subplots(figsize=(10, 4.8))
for gpu in (0, 1):
    util = [next(d["utilization_pct"] for d in r["devices"] if d["index"] == gpu) for r in sample]
    ax.plot(elapsed, util, lw=1.0, label=f"GPU {gpu}")
ax.set(xlabel="Elapsed tuning time (minutes)", ylabel="Utilization (%)", ylim=(0, 105),
       title="Dual-T4 utilization during LR test and ASHA tuning")
ax.legend()
save_and_show(fig, "gpu_utilization.png")"""

COMPARE_CHART = """\
m1_ci = summary_metric("logs/20260929-150118-deepdta-davis100pct/summary.txt", "test CI")
speed_ci = summary_metric("kaggle/output/logs/20261127-110922-deepdta-davis100pct/summary.txt", "test CI")
asha_ci = final_metrics["test_ci"]
low, high = final_metrics["test_ci_bootstrap_95"]
fig, ax = plt.subplots(figsize=(7.5, 5))
labels = ["M1\\nbatch 128", "Kaggle speed\\nbatch 1024", "Kaggle ASHA\\nbatch 128"]
values = [m1_ci, speed_ci, asha_ci]
bars = ax.bar(labels, values, color=["#8c8c8c", "#4c72b0", "#2ca02c"], width=0.55)
ax.errorbar(2, asha_ci, yerr=[[asha_ci - low], [high - asha_ci]], fmt="none", ecolor="black", capsize=5)
ax.axhline(0.878, color="black", ls="-.", label="paper ≈ 0.878")
ax.set_ylim(0.80, 0.92)
ax.set_ylabel("Test concordance index")
ax.set_title("Test CI across training runs")
ax.legend(loc="lower right")
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.4f}", ha="center", fontweight="bold")
save_and_show(fig, "test_ci_comparison.png")"""

SUMMARY = """\
cfg = final_metrics["selected_config"]
print("ASHA TUNING SUMMARY")
print("=" * 48)
print(f"selected trial       : {final_metrics['selected_trial']}")
print(f"lr / batch / wd      : {cfg['lr']} / {cfg['batch_size']} / {cfg['weight_decay']}")
print(f"best epoch / stopped : {final_metrics['selection_epoch']} / 58")
print(f"best validation loss : {final_metrics['best_val_loss']:.6f}")
print(f"test CI              : {final_metrics['test_ci']:.6f}")
print(f"bootstrap 95% CI     : {final_metrics['test_ci_bootstrap_95']}")
print(f"test RMSE            : {final_metrics['test_rmse_pKd']:.6f}")
print(f"total tuning time    : 70.01 min")
print(f"ASHA steps on 2 GPUs : 38,469 / 38,469")"""


def main() -> None:
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# DeepDTA — learning-rate test and ASHA tuning\n\n"
           "Kaggle 2×T4 run. Model selection used validation loss only; the official test fold was evaluated once for the selected checkpoint. "
           "Each chart has its own cell."),
        md("## Setup"),
        code(SETUP),
        md("## Learning-rate range test"),
        code(LR_CHART),
        md("## ASHA search\n\n12 trials at 12 epochs, top 4 at 30 epochs, top 2 at 70 epochs. "
           "Early stopping required validation-loss improvement greater than 0.002 with patience 8."),
        code(ASHA_CHART),
        md("## Selected trial"),
        code(LOSS_CHART),
        code(LR_SCHEDULE_CHART),
        md("## Final test-fold evaluation"),
        code(PRED_CHART),
        code(RESIDUAL_CHART),
        code(GROUP_CHART),
        md("## Hardware and comparison"),
        code(GPU_CHART),
        code(COMPARE_CHART),
        md("## Summary"),
        code(SUMMARY),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.9"},
    }
    nbf.validate(nb)
    nbf.write(nb, "deepdta_tuning_results.ipynb")
    print(f"wrote deepdta_tuning_results.ipynb ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
