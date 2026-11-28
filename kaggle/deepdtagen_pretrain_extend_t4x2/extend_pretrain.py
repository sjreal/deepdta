#!/usr/bin/env python3
"""Resume ChEMBL DeepDTAGen pretraining from epoch 8 to epoch 30."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

OUTPUT = Path("/kaggle/working/pretrain_extend")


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
    checkpoint = locate("latest.pt")
    print("GPUs:", names, flush=True)
    print("code:", code_dir, flush=True)
    print("data:", data_dir, flush=True)
    print("checkpoint:", checkpoint, flush=True)

    shutil.copy2(checkpoint, OUTPUT / "latest.pt")
    shutil.copy2(checkpoint, OUTPUT / "best.pt")
    config_source = checkpoint.parent / "config.json"
    if config_source.exists():
        shutil.copy2(config_source, OUTPUT / "config.json")

    command = [
        sys.executable,
        str(code_dir / "pretrain_deepdtagen.py"),
        "--data-dir", str(data_dir),
        "--cache-dir", "/kaggle/tmp/deepdtagen_graph_cache_full",
        "--device", "cuda",
        "--run-dir", str(OUTPUT),
        "--epochs", "30",
        "--batch-size", "64",
        "--lr", "0.0001",
        "--weight-decay", "0.0",
        "--beta", "0.1",
        "--seed", "42",
        "--generation-samples", "256",
        "--final-eval",
    ]
    started = time.perf_counter()
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    (OUTPUT / "complete.json").write_text(
        json.dumps({"elapsed_s": time.perf_counter() - started, "target_epoch": 30}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
