"""GraphDTA deterministic six-fold cross-validation on KIBA."""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUTPUT = Path("/kaggle/working/graphdta_kiba_sixfold_raw")
SEED = 42
FOLDS = 6
EPOCHS = 40


def locate(relative: str) -> Path:
    for root in (Path("/kaggle/input"), Path("/kaggle/src"), Path.cwd()):
        if not root.exists():
            continue
        if (root / relative).exists():
            return root / relative
        matches = sorted(root.rglob(relative))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {relative}")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def preflight() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA GPUs")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    print("GraphDTA KIBA GPUs:", names, flush=True)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("train_graphdta.py").parent
    data_dir = locate("Y").parent
    sys.path.insert(0, str(code_dir))
    from deepdta.metrics import concordance_index, rmse

    started = time.perf_counter()
    summary = {
        "seed": SEED,
        "folds": FOLDS,
        "epochs": EPOCHS,
        "config": {"lr": 1e-4, "batch_size": 128, "weight_decay": 1e-4, "dropout": 0.1},
        "selection_metric": "validation MSE",
        "folds_completed": {},
    }
    for fold_index in range(FOLDS):
        run_dir = OUTPUT / f"fold_{fold_index + 1}"
        if not (run_dir / "metrics.json").exists() or not (run_dir / "predictions.csv").exists():
            command = [
                sys.executable, str(code_dir / "train_graphdta.py"),
                "--data-dir", str(data_dir),
                "--device", "cuda",
                "--run-dir", str(run_dir),
                "--fold-index", str(fold_index),
                "--num-folds", str(FOLDS),
                "--epochs", str(EPOCHS),
                "--batch-size", "128",
                "--lr", "0.0001",
                "--weight-decay", "0.0001",
                "--dropout", "0.1",
                "--patience", "8",
                "--min-delta", "0.002",
                "--checkpoint-every", "5",
                "--seed", str(SEED),
                "--no-log-transform",
        "--final-eval",
            ]
            print("FOLD:", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        else:
            print(f"Preserving completed fold {fold_index + 1}", flush=True)
        summary["folds_completed"][str(fold_index + 1)] = json.loads((run_dir / "metrics.json").read_text())
        write_json(OUTPUT / "progress.json", summary)

    all_rows = []
    seen_pairs = set()
    for fold_index in range(FOLDS):
        with (OUTPUT / f"fold_{fold_index + 1}" / "predictions.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                pair = (row["drug_id"], row["protein_id"])
                if pair in seen_pairs:
                    raise RuntimeError(f"Duplicate out-of-fold pair: {pair}")
                seen_pairs.add(pair)
                all_rows.append(row)
    Y = pickle.loads((data_dir / "Y").read_bytes(), encoding="latin1")
    expected_pairs = int(np.sum(np.isfinite(np.asarray(Y, dtype=np.float64))))
    if len(all_rows) != expected_pairs:
        raise RuntimeError(f"Out-of-fold coverage mismatch: {len(all_rows)} != {expected_pairs}")
    y_true = np.array([float(row["affinity_true"]) for row in all_rows])
    y_pred = np.array([float(row["affinity_pred"]) for row in all_rows])
    with (OUTPUT / "oof_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["drug_id", "protein_id", "affinity_true", "affinity_pred"])
        writer.writeheader()
        writer.writerows(all_rows)
    summary["out_of_fold"] = {
        "pairs": len(all_rows),
        "mse": float(np.mean((y_true - y_pred) ** 2)),
        "rmse": rmse(y_true, y_pred),
        "ci": concordance_index(y_true, y_pred),
    }
    total_steps = both_steps = finite_steps = 0
    gpu_rows = []
    for train_log in OUTPUT.glob("fold_*/train.jsonl"):
        for line in train_log.read_text().splitlines():
            row = json.loads(line)
            total_steps += 1
            both_steps += row.get("forward_devices") == [0, 1]
            finite_steps += math.isfinite(row["loss"])
    for gpu_log in OUTPUT.glob("fold_*/gpu.jsonl"):
        for line in gpu_log.read_text().splitlines():
            gpu_rows.extend(json.loads(line).get("devices", []))
    summary.update({
        "elapsed_s": time.perf_counter() - started,
        "total_steps": total_steps,
        "both_gpu_steps": both_steps,
        "finite_loss_steps": finite_steps,
        "all_steps_used_both_gpus": total_steps == both_steps,
        "all_losses_finite": total_steps == finite_steps,
        "gpu_samples": len(gpu_rows),
        "max_utilization_pct": {
            str(index): max((row["utilization_pct"] for row in gpu_rows if row["index"] == index), default=0)
            for index in (0, 1)
        },
    })
    write_json(OUTPUT / "complete.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
