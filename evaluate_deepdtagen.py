"""Evaluate official DeepDTAGen affinity checkpoints on Davis/KIBA/BindingDB."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_data import DeepDTAGenPairDataset
from deepdta.metrics import concordance_index, rmse


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    residual = y_pred - y_true
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    pearson = float(np.corrcoef(y_true, y_pred)[0, 1]) if y_true.std() > 0 and y_pred.std() > 0 else float("nan")
    true_order = np.argsort(y_true, kind="mergesort")
    pred_order = np.argsort(y_pred, kind="mergesort")
    true_ranks = np.empty(len(y_true), dtype=np.float64)
    pred_ranks = np.empty(len(y_true), dtype=np.float64)
    true_ranks[true_order] = np.arange(1, len(y_true) + 1)
    pred_ranks[pred_order] = np.arange(1, len(y_true) + 1)
    spearman = float(np.corrcoef(true_ranks, pred_ranks)[0, 1]) if true_ranks.std() > 0 and pred_ranks.std() > 0 else float("nan")
    return {
        "mse": float(np.mean(residual**2)),
        "rmse": rmse(y_true, y_pred),
        "ci": concordance_index(y_true, y_pred),
        "r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
        "pearson": pearson,
        "spearman": spearman,
        "mean_residual": float(residual.mean()),
        "median_abs_error": float(np.median(np.abs(residual))),
    }


def average_precision(y_binary: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = np.asarray(y_binary, dtype=np.int64)[order]
    total_positive = int(y.sum())
    if total_positive == 0:
        return float("nan")
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float(np.sum(precision * y) / total_positive)


def evaluate(args: argparse.Namespace) -> dict:
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    checkpoint = Path(args.checkpoint) if args.checkpoint else Path(args.data_dir) / "models" / f"deepdtagen_model_{args.dataset}.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    csv_path = Path(args.data_dir) / f"{args.dataset}_test.csv"
    dataset = DeepDTAGenPairDataset(csv_path)
    if args.limit:
        dataset.rows = dataset.rows[: args.limit]
    model = DeepDTAGenAffinity.from_official_checkpoint(checkpoint, device=device)
    model.eval()

    predictions: list[float] = []
    targets: list[float] = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(dataset), args.batch_size):
            indices = np.arange(start, min(start + args.batch_size, len(dataset)))
            x, edge_index, batch, target, y = dataset.batch(indices, device=device)
            out = model(x, edge_index, batch, target).squeeze(1)
            predictions.extend(out.float().cpu().tolist())
            targets.extend(y.float().cpu().tolist())
            if start == 0 or (start // args.batch_size + 1) % 10 == 0:
                print(f"evaluated {min(start + args.batch_size, len(dataset))}/{len(dataset)}", flush=True)

    y_true = np.asarray(targets)
    y_pred = np.asarray(predictions)
    metrics = regression_metrics(y_true, y_pred)
    aupr_threshold = 12.1 if args.dataset == "kiba" else 7.0
    metrics["aupr"] = average_precision(y_true > aupr_threshold, y_pred)
    metrics["aupr_threshold"] = aupr_threshold
    metrics["pairs"] = len(dataset)
    metrics["device"] = str(device)
    metrics["elapsed_s"] = round(time.perf_counter() - started, 3)
    metrics["checkpoint"] = str(checkpoint)

    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["compound_iso_smiles", "target_sequence", "affinity_true", "affinity_pred"])
            for row, true, pred in zip(dataset.rows, y_true, y_pred):
                writer.writerow([row["compound_iso_smiles"], row["target_sequence"], f"{true:.8f}", f"{pred:.8f}"])
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["davis", "kiba", "bindingdb"], required=True)
    parser.add_argument("--data-dir", default="references/DeepDTAGen/data")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
