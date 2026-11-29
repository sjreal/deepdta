#!/usr/bin/env python3
"""Validation-only selective DeepDTAGen repair experiments."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

OUTPUT = Path("/kaggle/working/deepdtagen_selective_gated_repair")
CACHE_ROOT = Path("/kaggle/tmp/deepdtagen_selective_repair_cache")
EPOCHS = 12
RUNS = (
    ("selective_beta005_gated", 0.05, 1.0),
)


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
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=True) + "\n")
    os.replace(tmp, path)


def training_complete(run_dir: Path) -> bool:
    if not (run_dir / "best.pt").exists() or not (run_dir / "segment_metrics.json").exists():
        return False
    sessions = run_dir / "sessions.jsonl"
    return sessions.exists() and any(
        json.loads(line).get("event") == "segment_complete"
        for line in sessions.read_text().splitlines()
    )


def run_command(code_dir: Path, data_dir: Path, model_dir: Path, affinity_path: Path, run_dir: Path, beta: float, lm_weight: float) -> list[str]:
    return [
        sys.executable, str(code_dir / "finetune_deepdtagen.py"),
        "--data-dir", str(data_dir),
        "--train-csv", "fit.csv",
        "--val-csv", "validation.csv",
        "--skip-test",
        "--checkpoint", str(model_dir / "model.pt"),
        "--tokenizer", str(model_dir / "tokenizer.pkl"),
        "--affinity-checkpoint", str(affinity_path),
        "--cache-dir", str(CACHE_ROOT / "target-heldout"),
        "--device", "cuda",
        "--run-dir", str(run_dir),
        "--epochs", str(EPOCHS),
        "--batch-size", "64",
        "--lr", "0.0001",
        "--weight-decay", "0.00001",
        "--beta", str(beta),
        "--affinity-weight", "1.0",
        "--lm-weight", str(lm_weight),
        "--freeze-epochs", "2",
        "--unfreeze-mode", "latent_decoder",
        "--selection-metric", "affinity_novelty",
        "--novelty-weight", "1.0",
        "--patience", "8",
        "--min-delta", "0.002",
        "--checkpoint-every", "1",
        "--generation-samples", "128",
        "--generation-every", "1",
        "--generation-affinity", "11.5",
        "--seed", "42",
    ]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA GPUs")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("finetune_deepdtagen.py").parent
    data_dir = locate("metadata.json").parent / "target_held_out"
    model_dir = locate("tokenizer.pkl").parent
    affinity_path = locate("deepdtagen_model_kiba.pth")
    print("Selective repair GPUs:", names, flush=True)
    print("Initialization:", model_dir, flush=True)

    started = time.perf_counter()
    summary = {
        "epochs": EPOCHS,
        "selection_metric": "validation MSE - validation novelty, gated by validity/novelty/QED/SA",
        "test_or_benchmark_used": False,
        "initialization": "corrected ChEMBL epoch 30 plus official KIBA affinity head",
        "runs": {},
    }
    for name, beta, lm_weight in RUNS:
        run_dir = OUTPUT / name
        if not training_complete(run_dir):
            command = run_command(code_dir, data_dir, model_dir, affinity_path, run_dir, beta, lm_weight)
            print("RUN:", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        else:
            print(f"Preserving completed {name}", flush=True)
        segment = json.loads((run_dir / "segment_metrics.json").read_text())
        epoch_rows = [json.loads(line) for line in (run_dir / "epochs.jsonl").read_text().splitlines()]
        best_row = next(row for row in epoch_rows if row.get("epoch") == segment["best_epoch"] and "val_loss" in row)
        generation_row = next(
            (row for row in epoch_rows if row.get("event") == "conditional_generation" and row.get("epoch") == segment["best_epoch"]),
            None,
        )
        summary["runs"][name] = {
            "beta": beta,
            "lm_weight": lm_weight,
            "segment": segment,
            "best_validation": best_row,
            "best_generation": generation_row,
        }
        write_json(OUTPUT / "progress.json", summary)

    total = both = finite = 0
    gpu_rows = []
    for train_log in OUTPUT.glob("*/train.jsonl"):
        for line in train_log.read_text().splitlines():
            row = json.loads(line)
            total += 1
            both += row.get("forward_devices") == [0, 1]
            finite += math.isfinite(row["loss"])
    for gpu_log in OUTPUT.glob("*/gpu.jsonl"):
        for line in gpu_log.read_text().splitlines():
            gpu_rows.extend(json.loads(line).get("devices", []))
    summary.update({
        "elapsed_s": time.perf_counter() - started,
        "total_steps": total,
        "both_gpu_steps": both,
        "finite_loss_steps": finite,
        "all_steps_used_both_gpus": total == both,
        "all_losses_finite": total == finite,
        "gpu_samples": len(gpu_rows),
        "max_utilization_pct": {
            str(index): max((row["utilization_pct"] for row in gpu_rows if row["index"] == index), default=0)
            for index in (0, 1)
        },
    })
    write_json(OUTPUT / "complete.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
