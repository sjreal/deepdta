"""Run selected-config DeepDTA confirmation for seeds 42, 123, and 456."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUTPUT = Path("/kaggle/working/deepdta_seed_confirm")
SEEDS = (42, 123, 456)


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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA GPUs")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    code_dir = locate("train_deepdta_seeds.py").parent
    data_dir = locate("proteins.txt").parent
    print("DeepDTA seed GPUs:", names, flush=True)
    started = time.perf_counter()
    summary = {
        "seeds": list(SEEDS),
        "config": {"lr": 1e-4, "batch_size": 128, "weight_decay": 1e-5, "dropout": 0.1, "optimizer": "AdamW"},
        "runs": {},
    }
    for seed in SEEDS:
        run_dir = OUTPUT / f"seed_{seed}"
        if not (run_dir / "metrics.json").exists():
            command = [
                sys.executable, str(code_dir / "train_deepdta_seeds.py"),
                "--data-dir", str(data_dir),
                "--run-dir", str(run_dir),
                "--seed", str(seed),
                "--epochs", "70",
                "--batch-size", "128",
                "--lr", "0.0001",
                "--weight-decay", "0.00001",
                "--dropout", "0.1",
                "--patience", "8",
                "--min-delta", "0.002",
                "--bootstrap-samples", "500",
            ]
            print("SEED:", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        else:
            print(f"Preserving completed seed {seed}", flush=True)
        summary["runs"][str(seed)] = json.loads((run_dir / "metrics.json").read_text())
        write_json(OUTPUT / "progress.json", summary)

    for key in ("best_val_loss", "test_ci", "test_rmse"):
        values = [summary["runs"][str(seed)][key] for seed in SEEDS]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values, ddof=1))
    total_steps = both_steps = finite_steps = 0
    gpu_rows = []
    for train_log in OUTPUT.glob("seed_*/train.jsonl"):
        for line in train_log.read_text().splitlines():
            row = json.loads(line)
            total_steps += 1
            both_steps += row.get("forward_devices") == [0, 1]
            finite_steps += math.isfinite(row["loss"])
    for gpu_log in OUTPUT.glob("seed_*/gpu.jsonl"):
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
