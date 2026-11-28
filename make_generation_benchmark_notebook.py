"""Build the one-chart-per-cell group-held-out generation benchmark notebook."""

from __future__ import annotations

import nbformat as nbf

SETUP = """\
%matplotlib inline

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
ROOT = Path("kaggle/kiba_benchmark_output/kiba_generation_benchmark")
summary = json.loads((ROOT / "complete.json").read_text())
MODES = ["target_held_out", "drug_held_out"]
CONDITIONS = ["conditional", "unconditional"]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def save_and_show(fig, name):
    fig.tight_layout()
    fig.savefig(FIGDIR / name)
    plt.show()


def metric(mode, conditioning, key):
    return summary["modes"][mode]["generation"][conditioning][key]


print(json.dumps(summary["modes"], indent=2)[:1200])"""

VALIDATION = """\
fig, ax = plt.subplots(figsize=(9, 4.5))
for mode, color in zip(MODES, ["#4c72b0", "#dd8452"]):
    rows = [row for row in read_jsonl(ROOT / mode / "model" / "epochs.jsonl") if "val_loss" in row]
    ax.plot([row["epoch"] for row in rows], [row["val_loss"] for row in rows], marker="o", label=mode, color=color)
ax.set_xlabel("epoch")
ax.set_ylabel("validation MSE")
ax.set_title("Group-disjoint training — validation MSE")
ax.legend()
save_and_show(fig, "generation_benchmark_validation_mse.png")"""


def bar_chart(key: str, title: str, ylabel: str, filename: str, ylim=None) -> str:
    limit = f", ylim={ylim}" if ylim is not None else ""
    return f"""\
fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(MODES))
width = 0.36
for offset, conditioning, color in [(-width / 2, "conditional", "#4c72b0"), (width / 2, "unconditional", "#dd8452")]:
    values = [metric(mode, conditioning, "{key}") for mode in MODES]
    bars = ax.bar(x + offset, values, width, label=conditioning, color=color)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{{value:.3f}}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x, MODES)
ax.set_ylabel("{ylabel}")
ax.set_title("{title}")
{("ax.set_ylim" + repr(ylim)) if ylim is not None else ""}
ax.legend()
save_and_show(fig, "{filename}")"""


SUMMARY = """\
print("Group-held-out generation benchmark")
print("=" * 42)
for mode in MODES:
    print(mode)
    for conditioning in CONDITIONS:
        row = summary["modes"][mode]["generation"][conditioning]
        print(
            f"  {conditioning:12s} valid={row['valid']}/{row['samples']} "
            f"novelty={row['novelty']:.3f} diversity={row['diversity']:.3f} "
            f"QED={row['mean_qed']:.3f} SA={row['mean_sa']:.3f}"
        )
print(f"all training steps used both GPUs: {summary['all_steps_used_both_gpus']}")
print(f"all training losses finite: {summary['all_losses_finite']}")"""


def main() -> None:
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        md("# DeepDTAGen group-held-out generation benchmark\n\nOne chart per cell. Models are selected on disjoint validation groups; benchmark partitions are evaluated once. Affinity scores are an in-distribution frozen-model proxy."),
        md("## Load results"),
        code(SETUP),
        md("## Validation selection"),
        code(VALIDATION),
        md("## Generation quality"),
        md("### Validity"),
        code(bar_chart("validity", "Held-out generation — validity", "valid fraction", "generation_benchmark_validity.png", (0, 1))),
        md("### Uniqueness"),
        code(bar_chart("uniqueness", "Held-out generation — uniqueness", "unique fraction", "generation_benchmark_uniqueness.png", (0, 1))),
        md("### Novelty against fit plus benchmark"),
        code(bar_chart("novelty_against_benchmark", "Held-out generation — novelty", "novel fraction", "generation_benchmark_novelty.png", (0, 1))),
        md("### Diversity"),
        code(bar_chart("diversity", "Held-out generation — Tanimoto diversity", "mean pairwise Tanimoto", "generation_benchmark_diversity.png", (0, 1))),
        md("### Drug-likeness"),
        code(bar_chart("mean_qed", "Held-out generation — QED", "mean QED", "generation_benchmark_qed.png", (0, 1))),
        md("### Synthetic accessibility"),
        code(bar_chart("mean_sa", "Held-out generation — synthetic accessibility", "mean SA (lower is easier)", "generation_benchmark_sa.png")),
        md("### Lipinski compliance"),
        code(bar_chart("lipinski_compliance", "Held-out generation — Lipinski compliance", "compliant fraction", "generation_benchmark_lipinski.png", (0, 1))),
        md("### Similarity to benchmark drugs"),
        code(bar_chart("mean_nearest_tanimoto", "Held-out generation — nearest benchmark Tanimoto", "mean nearest Tanimoto", "generation_benchmark_similarity.png", (0, 1))),
        md("### Frozen-model affinity proxy"),
        code(bar_chart("affinity_score_mean", "Held-out generation — frozen affinity proxy", "mean predicted affinity", "generation_benchmark_affinity.png")),
        md("## Summary"),
        code(SUMMARY),
    ]
    nbf.write(notebook, "deepdtagen_generation_benchmark_results.ipynb")


if __name__ == "__main__":
    main()
