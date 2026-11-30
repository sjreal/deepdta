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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    figure_pipeline(out / "fig_pipeline.png")
    figure_label_scale(out / "fig_label_scale.png")
    figure_deepdta_seeds(out / "fig_deepdta_seeds.png")
    figure_kiba_sixfold(out / "fig_kiba_sixfold.png")
    figure_decoding_tradeoff(out / "fig_decoding_tradeoff.png")
    figure_selective_epochs(out / "fig_selective_epochs.png")
    figure_target_enrichment(out / "fig_target_enrichment.png")
    figure_scorer_variants(out / "fig_scorer_variants.png")


if __name__ == "__main__":
    main()
