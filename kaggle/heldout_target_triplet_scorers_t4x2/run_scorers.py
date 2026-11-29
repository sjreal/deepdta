#!/usr/bin/env python3
"""Train separate held-out affinity scorers for both generation protocols."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

OUTPUT = Path("/kaggle/working/heldout_target_triplet_scorers")
CACHE_ROOT = Path("/kaggle/tmp/heldout_affinity_cache")
MODES = ("target_held_out", "drug_held_out")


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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA GPUs")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("train_heldout_affinity.py").parent
    data_root = locate("metadata.json").parent
    tokenizer_path = locate("tokenizer.pkl")
    print("Held-out scorer GPUs:", names, flush=True)
    started = time.perf_counter()
    summary = {"selection_metric": "validation MSE", "benchmark_used_during_training": False, "modes": {}}
    for mode in MODES:
        run_dir = OUTPUT / mode
        if not (run_dir / "metrics.json").exists():
            command = [
                sys.executable, str(code_dir / "train_heldout_affinity.py"),
                "--data-dir", str(data_root / mode),
                "--tokenizer", str(tokenizer_path),
                "--cache-dir", str(CACHE_ROOT / mode),
                "--run-dir", str(run_dir),
                "--epochs", "40",
                "--batch-size", "128",
                "--lr", "0.0001",
                "--weight-decay", "0.0001",
                "--patience", "8",
                "--min-delta", "0.002",
                "--target-ranking-weight", "0.2",
                "--target-ranking-margin", "0.5",
                "--triplet-batch-size", "32",
                "--seed", "42",
            ]
            print("TRAIN SCORER:", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        else:
            print(f"Preserving completed {mode} scorer", flush=True)
        summary["modes"][mode] = json.loads((run_dir / "metrics.json").read_text())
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
