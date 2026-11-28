#!/usr/bin/env python3
"""Fresh corrected ChEMBL DeepDTAGen pretraining on Kaggle T4 x2."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

OUTPUT = Path("/kaggle/working/pretrain_corrected")
CACHE = Path("/kaggle/tmp/deepdtagen_graph_cache_full")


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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA GPUs")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("pretrain_deepdtagen.py").parent
    data_dir = locate("train.csv").parent
    command = [
        sys.executable,
        str(code_dir / "pretrain_deepdtagen.py"),
        "--data-dir", str(data_dir),
        "--cache-dir", str(CACHE),
        "--device", "cuda",
        "--run-dir", str(OUTPUT),
        "--epochs", "30",
        "--batch-size", "64",
        "--lr", "0.0001",
        "--weight-decay", "0.0",
        "--beta", "0.1",
        "--patience", "8",
        "--min-delta", "0.002",
        "--checkpoint-every", "1",
        "--generation-samples", "256",
        "--seed", "42",
        "--final-eval",
    ]
    print("GPUs:", names, flush=True)
    print("RUN:", " ".join(command), flush=True)
    started = time.perf_counter()
    subprocess.run(command, check=True)
    steps = [json.loads(line) for line in (OUTPUT / "train.jsonl").read_text().splitlines()]
    gpu_rows = []
    for line in (OUTPUT / "gpu.jsonl").read_text().splitlines():
        gpu_rows.extend(json.loads(line).get("devices", []))
    summary = {
        "target_epoch": 30,
        "elapsed_s": time.perf_counter() - started,
        "total_steps": len(steps),
        "both_gpu_steps": sum(row.get("forward_devices") == [0, 1] for row in steps),
        "finite_loss_steps": sum(math.isfinite(row["loss"]) for row in steps),
        "gpu_samples": len(gpu_rows),
        "max_utilization_pct": {
            str(index): max((row["utilization_pct"] for row in gpu_rows if row["index"] == index), default=0)
            for index in (0, 1)
        },
        "corrected_reductions": True,
        "vae_statistics_fp32": True,
    }
    tmp = OUTPUT / "complete.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp, OUTPUT / "complete.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
