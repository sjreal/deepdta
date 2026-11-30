"""Generate the figures used in the Group 3 final paper.

Every figure is produced directly from the audited experiment artefacts in this
repository so that the paper figures remain reproducible.  Run with:

    .venv-deepdtagen/bin/python make_paper_figures.py \
        --output-dir /Users/siddharthjain/dta-literature-review/paper/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, RED, GREY = "#1f4e79", "#d95f02", "#2ca02c", "#c0392b", "#7f7f7f"
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------------------- #
# 1. Pipeline schematic
# --------------------------------------------------------------------------- #
def figure_pipeline(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    stages = [
        (1.5, 15, "Raw data\nDavis / KIBA /\nChEMBL 50k", "#eaf1f8"),
        (18.0, 15, "Audit layer\nlabel scale\nsplit hashes\nsentinel filter", "#e6f4ea"),
        (34.5, 15, "Encoders\nSMILES CNN\nGIN graph CNN\ngated CNN", "#fff4e5"),
        (51.0, 16, "Multi-task training\nDeepDTA / GraphDTA\nDeepDTAGen: KL + LM\n+ affinity", "#fde9e7"),
        (68.5, 16, "Gated evaluation\nvalidation-only\nselection, held-out\nscorer, one-shot", "#ede7f6"),
        (86.0, 12.5, "Outputs\nCI / RMSE\nvalidity / novelty\ntarget enrichment", "#e8eaf6"),
    ]
    for x, w, label, color in stages:
        ax.add_patch(plt.Rectangle((x, 7), w, 16, facecolor=color, edgecolor="#34495e", linewidth=1.0))
        ax.text(x + w / 2, 15, label, ha="center", va="center", fontsize=7.0, linespacing=1.35)
    for x in (16.5, 33.0, 51.0, 67.0, 86.0):
        ax.annotate("", xy=(x + 1.4, 15), xytext=(x - 0.4, 15),
                    arrowprops=dict(arrowstyle="->", color="#34495e", linewidth=1.2))
    ax.text(50, 27, "Single pipeline, three architectures, one evaluation protocol",
            ha="center", fontsize=9.5, fontweight="bold")
    ax.text(50, 2.5,
            "Every checkpoint carries the SHA-256 identity of its data, tokenizer and split; "
            "benchmarks are consumed exactly once.",
            ha="center", fontsize=7.6, color="#34495e", style="italic")
    save(fig, path)


# --------------------------------------------------------------------------- #
# 2. Label-scale audit
# --------------------------------------------------------------------------- #
def figure_label_scale(path: Path) -> None:
    davis = np.asarray(pickle.loads((REPO / "data/davis/Y").read_bytes(), encoding="latin1"), dtype=float)
    kiba = np.asarray(pickle.loads((REPO / "data/kiba/Y").read_bytes(), encoding="latin1"), dtype=float)
    davis_pk = 9.0 - np.log10(davis[np.isfinite(davis)])
    kiba_raw = kiba[np.isfinite(kiba) & (kiba > 0)]
    kiba_bad = 9.0 - np.log10(kiba_raw)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9))
    panels = [
        (davis_pk, "Davis labels\n$9-\\log_{10}(K_d)$", BLUE),
        (kiba_raw, "KIBA labels\nraw pKd (correct)", GREEN),
        (kiba_bad, "KIBA after Davis transform\n$9-\\log_{10}(\\mathrm{pKd})$ (defect)", RED),
    ]
    for ax, (values, title, color) in zip(axes, panels):
        ax.hist(values, bins=60, color=color, alpha=0.85, edgecolor="none")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("label value")
        ax.text(
            0.5, 0.96,
            f"mean {values.mean():.3f}\nsd {values.std():.4f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor=color),
        )
    axes[0].set_ylabel("pair count")
    fig.suptitle("Label-scale audit: the same transform compresses the KIBA label distribution",
                 fontsize=10, y=1.04)
    save(fig, path)


# --------------------------------------------------------------------------- #
# 3. DeepDTA seed stability
# --------------------------------------------------------------------------- #
def figure_deepdta_seeds(path: Path) -> None:
    data = json.loads((REPO / "kaggle/deepdta_seed_output/deepdta_seed_confirm/complete.json").read_text())
    runs = data["runs"]
    seeds = sorted(runs, key=int)
    ci = [runs[s]["test_ci"] for s in seeds]
    rmse = [runs[s]["test_rmse"] for s in seeds]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    colors = [BLUE, ORANGE, GREEN]
    axes[0].bar([f"seed {s}" for s in seeds], ci, color=colors, width=0.55)
    axes[0].axhline(np.mean(ci), color=RED, ls="--", lw=1.1, label=f"mean {np.mean(ci):.4f}")
    axes[0].set_ylim(0.85, 0.89)
    axes[0].set_ylabel("test concordance index")
    axes[0].set_title("Test CI across seeds", fontsize=9)
    axes[0].legend(fontsize=7.5)

    axes[1].bar([f"seed {s}" for s in seeds], rmse, color=colors, width=0.55)
    axes[1].axhline(np.mean(rmse), color=RED, ls="--", lw=1.1, label=f"mean {np.mean(rmse):.4f}")
    axes[1].set_ylim(0.45, 0.55)
    axes[1].set_ylabel("test RMSE (pKd)")
    axes[1].set_title("Test RMSE across seeds", fontsize=9)
    axes[1].legend(fontsize=7.5)
    save(fig, path)


# --------------------------------------------------------------------------- #
# 4. GraphDTA KIBA six-fold out-of-fold predictions
# --------------------------------------------------------------------------- #
def figure_kiba_sixfold(path: Path) -> None:
    root = REPO / "kaggle/graphdta_kiba_raw_output/graphdta_kiba_sixfold_raw"
    rows = list(csv.DictReader((root / "oof_predictions.csv").open()))
    y = np.array([float(r["affinity_true"]) for r in rows])
    p = np.array([float(r["affinity_pred"]) for r in rows])
    fold_ci = []
    for i in range(1, 7):
        m = json.loads((root / f"fold_{i}" / "metrics.json").read_text())
        fold_ci.append(m["test_ci"])

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    ax = axes[0]
    ax.hexbin(y, p, gridsize=60, cmap="viridis", mincnt=1, linewidths=0)
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax.plot(lim, lim, color=RED, ls="--", lw=1.2, label="perfect prediction")
    ax.set_xlabel("measured KIBA pKd")
    ax.set_ylabel("predicted pKd")
    ax.set_title(f"Out-of-fold predictions ({len(y):,} pairs)", fontsize=9)
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.bar([f"fold {i}" for i in range(1, 7)], fold_ci, color=BLUE, width=0.6)
    ax.axhline(np.mean(fold_ci), color=RED, ls="--", lw=1.1, label=f"mean {np.mean(fold_ci):.4f}")
    ax.axhline(0.5, color=GREY, ls=":", lw=1.2, label="chance (0.5)")
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("test concordance index")
    ax.set_title("Per-fold CI, corrected raw-pKd protocol", fontsize=9)
    ax.legend(fontsize=7.5)
    save(fig, path)


# --------------------------------------------------------------------------- #
# 5. Decoding trade-off
# --------------------------------------------------------------------------- #
def figure_decoding_tradeoff(path: Path) -> None:
    root = REPO / "kaggle/decoding_validation_output"
    families = {
        "target_held_out": ("seed-conditioned (target)", BLUE, "o"),
        "target_held_out_aggressive": ("seed-conditioned, hot/latent-sweep", "#4c72b0", "s"),
        "target_held_out_latent": ("prior-only latent", ORANGE, "^"),
        "target_held_out_blend25": ("blend 0.25", GREEN, "v"),
        "target_held_out_blend50": ("blend 0.50", "#8fbb6b", "v"),
        "target_held_out_blend75": ("blend 0.75", "#5a8f3c", "v"),
        "drug_held_out": ("seed-conditioned (drug)", "#c44e52", "o"),
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.add_patch(plt.Rectangle((0.70, 0.50), 0.31, 0.51, facecolor="#e8f5e9", edgecolor=GREEN,
                               alpha=0.45, lw=1.1, zorder=0))
    ax.text(0.855, 0.985, "gate region", ha="center", va="top", fontsize=8, color="#1b5e20")
    for name, (label, color, marker) in families.items():
        path_json = root / name / "decoding_tuning.json"
        if not path_json.exists():
            continue
        data = json.loads(path_json.read_text())
        xs = [r["metrics"]["validity"] for r in data["results"]]
        ys = [r["metrics"]["novelty"] for r in data["results"]]
        ax.scatter(xs, ys, c=color, marker=marker, s=34, alpha=0.85, edgecolors="none", label=label)
    ax.axvline(0.70, color=GREEN, ls="--", lw=1.0)
    ax.axhline(0.50, color=GREEN, ls="--", lw=1.0)
    ax.set_xlabel("validity")
    ax.set_ylabel("novelty versus fit chemistry")
    ax.set_title("Validation decoding: no configuration enters the gate region", fontsize=9.5)
    ax.legend(fontsize=7.4, loc="upper left")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    save(fig, path)


# --------------------------------------------------------------------------- #
# 6. Selective repair: epoch-wise generation behaviour
# --------------------------------------------------------------------------- #
def figure_selective_epochs(path: Path) -> None:
    runs = {
        "256-sample gated rerun": REPO / "kaggle/deepdtagen_selective_gated256_output/deepdtagen_selective_gated256/selective_beta005_gated256/epochs.jsonl",
        "128-sample gated rerun": REPO / "kaggle/deepdtagen_selective_gated_repair_output/deepdtagen_selective_gated_repair/selective_beta005_gated/epochs.jsonl",
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    colors = {"256-sample gated rerun": BLUE, "128-sample gated rerun": ORANGE}
    for label, path_json in runs.items():
        if not path_json.exists():
            continue
        rows = [json.loads(line) for line in path_json.read_text().splitlines()]
        gen = {r["epoch"]: r for r in rows if r.get("event") == "conditional_generation"}
        epochs = sorted(gen)
        axes[0].plot(epochs, [100 * gen[e]["validity"] for e in epochs], "o-", ms=3.5,
                     color=colors[label], label=label)
        axes[1].plot(epochs, [100 * gen[e]["novelty"] for e in epochs], "o-", ms=3.5,
                     color=colors[label], label=label)
    axes[0].axhline(70, color=GREEN, ls="--", lw=1.1)
    axes[0].set_ylabel("validity (%)")
    axes[0].set_title("Validity across training epochs", fontsize=9)
    axes[1].axhline(50, color=GREEN, ls="--", lw=1.1)
    axes[1].set_ylabel("novelty (%)")
    axes[1].set_title("Novelty across training epochs", fontsize=9)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7.4)
    save(fig, path)


# --------------------------------------------------------------------------- #
# 7. Target enrichment across scorer variants
# --------------------------------------------------------------------------- #
def figure_target_enrichment(path: Path) -> None:
    root = REPO / "kaggle/target_enrichment_validation"
    variants = [
        ("per_target.csv", "MSE-only held-out scorer", GREY),
        ("target_ranking_per_target.csv", "random-negative ranking", ORANGE),
        ("target_triplet_per_target.csv", "verified-triplet scorer", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    width = 0.26
    for index, (name, label, color) in enumerate(variants):
        path_csv = root / name
        if not path_csv.exists():
            continue
        rows = list(csv.DictReader(path_csv.open()))
        rows.sort(key=lambda r: int(r["target_index"]))
        values = [float(r["conditional_specificity"]) for r in rows]
        ax.bar(np.arange(len(values)) + (index - 1) * width, values, width=width,
               color=color, label=label)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xlabel("held-out validation target")
    ax.set_ylabel("own-target minus other-target score")
    ax.set_title("Target enrichment of generated molecules (held-out scorer)", fontsize=9.5)
    ax.legend(fontsize=7.6)
    save(fig, path)


# --------------------------------------------------------------------------- #
# 8. Held-out scorer variants
# --------------------------------------------------------------------------- #
def figure_scorer_variants(path: Path) -> None:
    sources = {
        "MSE only": REPO / "kaggle/heldout_affinity_output/heldout_affinity_scorers",
        "random-negative ranking": REPO / "kaggle/heldout_target_ranking_output/heldout_target_ranking_scorers",
        "verified triplets": REPO / "kaggle/heldout_target_triplet_output/heldout_target_triplet_scorers",
    }
    labels, target_mse, drug_mse, spec = [], [], [], []
    for label, root in sources.items():
        if not (root / "complete.json").exists():
            continue
        complete = json.loads((root / "complete.json").read_text())
        modes = complete["modes"]
        labels.append(label)
        target_mse.append(modes["target_held_out"]["best_val_loss"])
        drug_mse.append(modes["drug_held_out"]["best_val_loss"])
        rows = [json.loads(line) for line in (root / "target_held_out" / "epochs.jsonl").read_text().splitlines()]
        best = next(r for r in rows if r.get("epoch") == modes["target_held_out"]["best_epoch"])
        spec.append(best.get("val_target_triplet_accuracy", best.get("val_target_pairwise_accuracy", float("nan"))))

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1))
    x = np.arange(len(labels))
    axes[0].bar(x - 0.19, target_mse, 0.36, color=BLUE, label="target-held-out")
    axes[0].bar(x + 0.19, drug_mse, 0.36, color=ORANGE, label="drug-held-out")
    axes[0].axhline(0.7504, color=GREY, ls=":", lw=1.2, label="constant baseline (target)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.6)
    axes[0].set_ylabel("validation MSE")
    axes[0].set_title("Global affinity regression", fontsize=9)
    axes[0].legend(fontsize=7.4)

    axes[1].bar(x, spec, 0.5, color=[BLUE, ORANGE, GREEN][: len(x)])
    axes[1].axhline(0.5, color=RED, ls="--", lw=1.1, label="chance")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.6)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("pairwise / triplet accuracy")
    axes[1].set_title("Target-ordering objective", fontsize=9)
    axes[1].legend(fontsize=7.4)
    save(fig, path)


def box(ax, x, y, w, h, text, color, fontsize=7.4, edge="#34495e"):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color="#34495e", style="-|>", ls="-", lw=1.1):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, linewidth=lw, linestyle=ls))


def new_canvas(figsize=(11, 3.4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------- #
# Architecture: DeepDTA
# --------------------------------------------------------------------------- #
def figure_architecture_deepdta(path: Path) -> None:
    fig, ax = new_canvas()
    drug = "#eaf1f8"
    protein = "#e6f4ea"
    head = "#fff4e5"

    ax.text(50, 34.4, "DeepDTA: sequence encoders for both sides of the interaction",
            ha="center", fontsize=9.6, fontweight="bold")
    ax.text(24, 30.6, "Drug branch (SMILES)", ha="center", fontsize=8, color="#1f4e79", fontweight="bold")
    ax.text(24, 17.4, "Protein branch (sequence)", ha="center", fontsize=8, color="#1b5e20", fontweight="bold")

    y_drug, y_prot = 25.0, 11.0
    drug_boxes = [
        (1.5, 11, "SMILES\nstring"),
        (14.0, 9, "Tokenise\n65 tokens"),
        (24.5, 10, "Embedding\n65 x 32"),
        (36.0, 13, "3 x Conv1D\n(32, 64, 96)"),
        (50.5, 10, "Global\nmax pool"),
    ]
    prot_boxes = [
        (1.5, 11, "Amino-acid\nsequence"),
        (14.0, 9, "Tokenise\n21 tokens"),
        (24.5, 10, "Embedding\n21 x 32"),
        (36.0, 13, "3 x Conv1D\n(32, 64, 96)"),
        (50.5, 10, "Global\nmax pool"),
    ]
    for x, w, label in drug_boxes:
        box(ax, x, y_drug, w, 5.4, label, drug)
    for x, w, label in prot_boxes:
        box(ax, x, y_prot, w, 5.4, label, protein)
    for row, y in ((drug_boxes, y_drug), (prot_boxes, y_prot)):
        for (x, w, _), (nx, nw, _) in zip(row, row[1:]):
            arrow(ax, x + w + 0.4, y + 2.7, nx - 0.4, y + 2.7)

    box(ax, 63.5, 17.0, 9, 6.0, "Concatenate\n192", "#e8eaf6")
    arrow(ax, 61.0, y_drug + 2.7, 63.0, 22.0)
    arrow(ax, 61.0, y_prot + 2.7, 63.0, 18.0)
    box(ax, 75.0, 17.0, 9, 6.0, "FC 1024\nDropout", head)
    box(ax, 86.0, 17.0, 8, 6.0, "FC 512\nDropout", head)
    box(ax, 95.0, 17.0, 4.5, 6.0, "FC 1", "#fde9e7")
    arrow(ax, 72.8, 20.0, 74.6, 20.0)
    arrow(ax, 84.2, 20.0, 85.6, 20.0)
    arrow(ax, 94.2, 20.0, 94.6, 20.0)
    ax.text(97.2, 25.2, "$\\widehat{pK_d}$", ha="center", fontsize=8.5)

    ax.text(50, 5.6,
            "Loss: mean squared error on $pK_d$   |   Metrics: MSE, RMSE, concordance index   |   "
            "$\\approx 1.93$M parameters",
            ha="center", fontsize=7.8, color="#34495e", style="italic")
    save(fig, path)


# --------------------------------------------------------------------------- #
# Architecture: GraphDTA
# --------------------------------------------------------------------------- #
def figure_architecture_graphdta(path: Path) -> None:
    fig, ax = new_canvas()

    # molecular graph
    ax.text(11, 27.5, "Drug branch (molecular graph)", ha="center", fontsize=8, color="#1f4e79", fontweight="bold")
    import math
    centre = (11, 20.5)
    radius = 3.6
    nodes = []
    for i in range(6):
        angle = math.pi / 3 * i + math.pi / 6
        nodes.append((centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle)))
    nodes.append((centre[0] - 5.6, centre[1] + 3.0))
    nodes.append((centre[0] + 5.6, centre[1] + 3.0))
    for i in range(6):
        ax.plot([nodes[i][0], nodes[(i + 1) % 6][0]], [nodes[i][1], nodes[(i + 1) % 6][1]], color="#34495e", lw=1.4, zorder=1)
    ax.plot([nodes[6][0], nodes[0][0]], [nodes[6][1], nodes[0][1]], color="#34495e", lw=1.4, zorder=1)
    ax.plot([nodes[7][0], nodes[2][0]], [nodes[7][1], nodes[2][1]], color="#34495e", lw=1.4, zorder=1)
    for x, y in nodes:
        ax.add_patch(plt.Circle((x, y), 0.85, facecolor="#d6e6f5", edgecolor="#1f4e79", lw=1.1, zorder=2))
    ax.text(centre[0], centre[1] - 6.4, "78-dim atom features\ntyped bonds", ha="center", fontsize=7.2, color="#34495e")

    ax.text(44, 27.5, "Graph encoder (replaces the SMILES CNN)", ha="center", fontsize=8, color="#1f4e79", fontweight="bold")
    box(ax, 22.0, 17.5, 12, 6.0, "GIN conv 1\nedge-aware", "#eaf1f8")
    box(ax, 36.0, 17.5, 12, 6.0, "GIN conv 2\nsum aggregation", "#eaf1f8")
    box(ax, 50.0, 17.5, 12, 6.0, "GIN conv 3", "#eaf1f8")
    box(ax, 64.0, 17.5, 11, 6.0, "Global\nmax pool", "#e8eaf6")
    arrow(ax, 16.5, 20.5, 21.5, 20.5)
    arrow(ax, 34.4, 20.5, 35.6, 20.5)
    arrow(ax, 48.4, 20.5, 49.6, 20.5)
    arrow(ax, 62.4, 20.5, 63.6, 20.5)
    ax.text(75.5, 24.3, "128-d", ha="center", fontsize=7.4, color="#34495e")

    ax.text(24, 12.0, "Protein branch (unchanged from DeepDTA)", ha="center", fontsize=8, color="#1b5e20", fontweight="bold")
    y_prot = 5.8
    prot_boxes = [
        (1.5, 11, "Amino-acid\nsequence"),
        (14.0, 9, "Tokenise\n21 tokens"),
        (24.5, 10, "Embedding\n21 x 32"),
        (36.0, 13, "3 x Conv1D\n(32, 64, 96)"),
        (50.5, 10, "Global\nmax pool"),
    ]
    for x, w, label in prot_boxes:
        box(ax, x, y_prot, w, 5.4, label, "#e6f4ea")
    for (x, w, _), (nx, nw, _) in zip(prot_boxes, prot_boxes[1:]):
        arrow(ax, x + w + 0.4, y_prot + 2.7, nx - 0.4, y_prot + 2.7)

    box(ax, 77.0, 13.5, 9, 6.0, "Concatenate\n224", "#e8eaf6")
    arrow(ax, 69.5, 17.5, 76.6, 19.0)
    arrow(ax, 61.0, y_prot + 2.7, 76.6, 16.5)
    box(ax, 88.0, 13.5, 10, 6.0, "FC layers\nDropout", "#fff4e5")
    arrow(ax, 86.4, 16.5, 87.6, 16.5)

    ax.text(50, 1.8,
            "Only the drug encoder changes: the molecular graph replaces the SMILES convolution stack, "
            "while the protein branch and the affinity head are shared with DeepDTA.",
            ha="center", fontsize=7.8, color="#34495e", style="italic")
    save(fig, path)


# --------------------------------------------------------------------------- #
# Architecture: our multi-task DeepDTAGen port
# --------------------------------------------------------------------------- #
def figure_architecture_multitask(path: Path) -> None:
    fig, ax = new_canvas((11, 3.9))
    ax.set_ylim(0, 40)

    ax.text(50, 38.4, "Our DeepDTAGen port: one shared representation, three objectives",
            ha="center", fontsize=9.6, fontweight="bold")

    box(ax, 1.5, 22.0, 11, 5.6, "Compound\ngraph", "#eaf1f8")
    box(ax, 15.0, 22.0, 12, 5.6, "GCN layers 1-3\n(graph encoder)", "#eaf1f8")
    arrow(ax, 13.0, 24.8, 14.6, 24.8)

    box(ax, 30.0, 27.0, 12, 5.4, "Drug_FCs\n+ max pool", "#e8eaf6")
    box(ax, 30.0, 19.0, 12, 5.4, "mean / log-variance\n(VAE head)", "#e8eaf6")
    arrow(ax, 27.4, 24.8, 29.6, 29.6)
    arrow(ax, 27.4, 24.8, 29.6, 21.6)

    box(ax, 45.0, 29.0, 10, 5.4, "Affinity\nhead", "#fde9e7")
    arrow(ax, 42.4, 29.6, 44.6, 31.6)
    ax.text(50, 36.2, "$\\widehat{y}$", ha="center", fontsize=8.5)

    box(ax, 1.5, 8.0, 11, 5.6, "Protein\nsequence", "#e6f4ea")
    box(ax, 15.0, 8.0, 12, 5.6, "Gated-CNN\n(3 blocks)", "#e6f4ea")
    arrow(ax, 13.0, 10.8, 14.6, 10.8)
    box(ax, 30.0, 8.0, 12, 5.6, "Protein vector\n+ condition", "#e6f4ea")
    arrow(ax, 27.4, 10.8, 29.6, 10.8)

    box(ax, 46.0, 16.0, 12, 5.6, "$z$ sample\n(from the VAE)", "#e8eaf6")
    arrow(ax, 42.4, 21.6, 45.6, 19.0)
    box(ax, 46.0, 8.0, 12, 5.6, "target condition\n+ affinity value", "#e6f4ea")
    arrow(ax, 42.4, 10.8, 45.6, 10.8)

    box(ax, 62.0, 12.0, 13, 5.8, "Transformer decoder\n(8 layers)", "#fff4e5")
    arrow(ax, 58.4, 18.8, 61.6, 16.0)
    arrow(ax, 58.4, 10.8, 61.6, 13.4)
    arrow(ax, 50.0, 29.6, 66.0, 18.0, color="#c0392b", style="-|>", ls="--")
    ax.text(63.5, 21.5, "affinity condition", fontsize=7.2, color="#c0392b")

    box(ax, 78.0, 12.0, 11, 5.8, "SMILES\nstring", "#fde9e7")
    arrow(ax, 75.4, 14.9, 77.6, 14.9)

    box(ax, 91.0, 25.0, 8, 5.4, "$\\mathcal{L}_{aff}$\nMSE", "#fde9e7")
    box(ax, 91.0, 17.0, 8, 5.4, "$\\mathcal{L}_{LM}$\ncross-entropy", "#fff4e5")
    box(ax, 91.0, 9.0, 8, 5.4, "$\\beta D_{KL}$\nprior match", "#e8eaf6")
    ax.text(50, 3.4,
            "Total objective:  $\\mathcal{L} = w_{aff}\\,\\mathrm{MSE}(\\hat{y},y) + w_{LM}\\,\\mathcal{L}_{LM} + \\beta\\,D_{KL}(q(z|x)\\,\\|\\,p(z))$"
            "   |   FetterGrad aligns the task gradients in the shared latent space.",
            ha="center", fontsize=7.8, color="#34495e", style="italic")
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    figure_pipeline(out / "fig_pipeline.png")
    figure_architecture_deepdta(out / "fig_architecture_deepdta.png")
    figure_architecture_graphdta(out / "fig_architecture_graphdta.png")
    figure_architecture_multitask(out / "fig_architecture_multitask.png")
    figure_label_scale(out / "fig_label_scale.png")
    figure_deepdta_seeds(out / "fig_deepdta_seeds.png")
    figure_kiba_sixfold(out / "fig_kiba_sixfold.png")
    figure_decoding_tradeoff(out / "fig_decoding_tradeoff.png")
    figure_selective_epochs(out / "fig_selective_epochs.png")
    figure_target_enrichment(out / "fig_target_enrichment.png")
    figure_scorer_variants(out / "fig_scorer_variants.png")


if __name__ == "__main__":
    main()
