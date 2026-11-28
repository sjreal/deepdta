"""Build deepdta_results.ipynb — one chart per notebook cell.

Run once to (re)generate the notebook:

    uv run make_notebook.py
"""

from __future__ import annotations

import nbformat as nbf

SETUP = """\
%matplotlib inline

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

apply_style()
FIGDIR = Path("figures")
FIGDIR.mkdir(exist_ok=True)

FULL = sorted(Path(".").glob("logs/*deepdta-davis100pct"))[-1]
SMALL = sorted(Path(".").glob("logs/*deepdta-davis10pct"))[-1]
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def save_and_show(fig, name):
    \"\"\"Write the figure to figures/ and render it inline.\"\"\"
    fig.tight_layout()
    fig.savefig(FIGDIR / name)
    plt.show()


print(f"full run : {FULL}")
print(f"10% run  : {SMALL}")
print(f"device   : {device}")
print(f"torch    : {torch.__version__}")"""

LOAD_LOGS = """\
epochs = read_jsonl(FULL / "epochs.jsonl")
steps = read_jsonl(FULL / "train.jsonl")
sessions = read_jsonl(FULL / "sessions.jsonl")
bounds = session_boundaries(FULL)

print(f"epochs        : {len(epochs)}")
print(f"step records  : {len(steps):,}")
print(f"sessions      : {len([s for s in sessions if s['event'] == 'start'])}")
print(f"resume points : {bounds}")"""

C_LOSS = """\
fig, ax = plt.subplots(figsize=(9, 5))
draw_loss(ax, epochs, bounds)
save_and_show(fig, "loss.png")"""

C_VAL_CI = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
draw_val_ci(ax, epochs, bounds)
save_and_show(fig, "val_ci.png")"""

C_VAL_RMSE = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
draw_val_rmse(ax, epochs, bounds)
save_and_show(fig, "val_rmse.png")"""

C_EPOCH_TIME = """\
fig, ax = plt.subplots(figsize=(9, 4))
draw_epoch_time(ax, epochs, bounds)
save_and_show(fig, "epoch_time.png")"""

C_STEP_LOSS = """\
fig, ax = plt.subplots(figsize=(12, 4.5))
draw_step_loss(ax, steps, bounds)
save_and_show(fig, "step_loss.png")"""

C_SESSIONS = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
draw_session_progress(ax, sessions, bounds)
save_and_show(fig, "session_progress.png")"""

C_PREDICT = """\
data = load_davis(1.0, 0.10, 42)
model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE)
model.load_state_dict(torch.load(FULL / "best.pt", map_location="cpu")["model"])
model.to(device)

d_idx, p_idx = data["test"]
y_true = data["Y"][d_idx, p_idx]
y_pred = predict_pairs(model, data, data["test"], device)

print(f"test pairs : {len(y_true):,}")
print(f"CI         : {concordance_index(y_true, y_pred):.4f}")
print(f"RMSE       : {rmse(y_true, y_pred):.4f} pKd")"""

C_PRED_VS_MEASURED = """\
fig, ax = plt.subplots(figsize=(7, 6.5))
hb = draw_pred_vs_measured(ax, y_true, y_pred)
fig.colorbar(hb, ax=ax, label="pairs (log)")
save_and_show(fig, "pred_vs_measured.png")"""

C_RESIDUALS = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
draw_residuals(ax, y_true, y_pred)
save_and_show(fig, "residuals.png")"""

C_TEST_CI = """\
small_ci = summary_metric(SMALL, "test CI")
full_ci = concordance_index(y_true, y_pred)

fig, ax = plt.subplots(figsize=(7, 5))
draw_test_ci_bars(
    ax,
    ["10% of Davis\\n(2,254 pairs)", "Full Davis\\n(22,542 pairs)"],
    [small_ci, full_ci],
    [COL["small"], COL["ci"]],
)
save_and_show(fig, "test_ci_bars.png")"""

C_CI_CURVES = """\
fig, ax = plt.subplots(figsize=(9, 5))
draw_val_ci_curves(ax, {
    "10% of Davis": read_jsonl(SMALL / "epochs.jsonl"),
    "full Davis": epochs,
})
save_and_show(fig, "val_ci_curves.png")"""

SUMMARY = """\
ends = [s for s in sessions if s["event"] == "end"]
best = min(epochs, key=lambda r: r["val_loss"])
best_ci = max(epochs, key=lambda r: r["val_ci"])
resid = y_pred - y_true

print("RUN SUMMARY — DeepDTA on full Davis")
print("=" * 52)
print(f"epochs completed      : {len(epochs)}")
print(f"sessions (stop/resume): {len(ends)}")
print(f"total train time      : {sum(s['session_s'] for s in ends) / 60:.1f} min")
print(f"step records          : {len(steps):,}")
print(f"best val_loss         : {best['val_loss']:.4f}  @ epoch {best['epoch']}")
print(f"best val_ci           : {best_ci['val_ci']:.4f}  @ epoch {best_ci['epoch']}")
print()
print(f"TEST FOLD (best.pt, epoch {best['epoch']})")
print(f"  concordance index   : {full_ci:.4f}")
print(f"  RMSE                : {rmse(y_true, y_pred):.4f} pKd")
print(f"  mean |residual|     : {np.abs(resid).mean():.4f} pKd")
print(f"  within 1.0 pKd      : {100 * (np.abs(resid) <= 1.0).mean():.1f}%")
print()
print(f"PAPER REFERENCE       : CI ~ 0.878")
print(f"10% DATA (same arch)  : CI {small_ci:.4f}")
print()
print("Per-session progress")
print("-" * 52)
for i, s in enumerate(ends, 1):
    print(f"  session {i}: epochs -> {s['last_epoch']:>3}   best_val {s['best_val']:.4f}")"""


def main() -> None:
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(
            "# DeepDTA on Davis — training and results\n"
            "\n"
            "One chart per cell, generated from the JSONL logs in `logs/` and the best\n"
            "checkpoint.\n"
            "\n"
            "The full run trained the original DeepDTA architecture on the official Davis\n"
            "training folds (22,542 pairs), validating on 2,504 held-out pairs and reporting\n"
            "on the official 5,010-pair test fold. Training ran as **8 stop/resume sessions**,\n"
            "each 10 epochs, resuming from a full-state checkpoint (`latest.pt`).\n"
            "\n"
            "Run with: `uv run jupyter lab deepdta_results.ipynb`"
        ),
        md("## Setup"),
        code(SETUP),
        md("## Load the run logs"),
        code(LOAD_LOGS),
        md("## Training curves"),
        md("### Training and validation loss\n"
           "Log scale. Dotted lines are resume points, the red dashed line is where early\n"
           "stopping fired, the star marks the best epoch."),
        code(C_LOSS),
        md("### Validation concordance index\n"
           "Compared against the paper's reported ≈ 0.878."),
        code(C_VAL_CI),
        md("### Validation RMSE\n"
           "In pKd units; lower is better."),
        code(C_VAL_RMSE),
        md("### Epoch wall time\n"
           "Batch size 128 on MPS."),
        code(C_EPOCH_TIME),
        md(
            "## Resume behaviour\n"
            "The run was split into 8 sessions of 10 epochs. These two charts show that\n"
            "resuming continued the trajectory rather than restarting it."
        ),
        md("### Per-step loss across all sessions\n"
           "All 12,567 steps with a 177-step (one epoch) rolling mean."),
        code(C_STEP_LOSS),
        md("### Best validation loss after each resume session"),
        code(C_SESSIONS),
        md(
            "## Test-fold evaluation\n"
            "Best checkpoint (epoch 61) scored on the 5,010 held-out pairs."
        ),
        code(C_PREDICT),
        md("### Predicted vs measured pKd\n"
           "The vertical band at measured pKd = 5.0 is the assay ceiling\n"
           "(Kd = 10,000 nM); the model compresses predictions toward the mean at both\n"
           "extremes."),
        code(C_PRED_VS_MEASURED),
        md("### Residual distribution"),
        code(C_RESIDUALS),
        md("## Comparisons\n"
           "Same architecture, same encoding, same official splits — only the amount of\n"
           "training data differs."),
        md("### Test CI by training-set size"),
        code(C_TEST_CI),
        md("### Validation CI vs epoch"),
        code(C_CI_CURVES),
        md("## Summary"),
        code(SUMMARY),
    ]
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12.9"},
    }
    nbf.validate(nb)
    nbf.write(nb, "deepdta_results.ipynb")
    n_code = sum(1 for c in nb.cells if c.cell_type == "code")
    print(f"wrote deepdta_results.ipynb ({len(nb.cells)} cells, {n_code} code)")


if __name__ == "__main__":
    main()
