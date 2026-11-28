#!/usr/bin/env python3
"""Train and benchmark group-disjoint target/drug-held-out DeepDTAGen models."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

OUTPUT = Path(os.environ.get("DEEPDTA_BENCHMARK_OUTPUT", "/kaggle/working/kiba_generation_benchmark"))
CACHE_ROOT = Path(os.environ.get("DEEPDTA_BENCHMARK_CACHE_ROOT", "/kaggle/tmp/deepdtagen_kiba_benchmark"))
MODES = ("target_held_out", "drug_held_out")
EPOCHS = 12
SAMPLES = 256


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=True) + "\n")
    os.replace(tmp, path)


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


def preflight() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Expected two CUDA GPUs")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    print("Benchmark GPUs:", names, flush=True)


def train_command(code_dir: Path, data_dir: Path, model_dir: Path, run_dir: Path) -> list[str]:
    return [
        sys.executable, str(code_dir / "finetune_deepdtagen.py"),
        "--data-dir", str(data_dir),
        "--train-csv", "fit.csv",
        "--val-csv", "validation.csv",
        "--skip-test",
        "--checkpoint", str(model_dir / "model.pt"),
        "--tokenizer", str(model_dir / "tokenizer.pkl"),
        "--cache-dir", str(CACHE_ROOT / f"{data_dir.name}-train"),
        "--device", "cuda",
        "--run-dir", str(run_dir),
        "--epochs", str(EPOCHS),
        "--batch-size", "64",
        "--lr", "0.0001",
        "--weight-decay", "0.00001",
        "--beta", "0.01",
        "--affinity-weight", "1.0",
        "--lm-weight", "1.0",
        "--freeze-epochs", "2",
        "--patience", "8",
        "--min-delta", "0.002",
        "--checkpoint-every", "1",
        "--generation-samples", "128",
        "--generation-every", "5",
        "--seed", "42",
    ]


def benchmark_command(code_dir: Path, data_dir: Path, model_dir: Path, affinity_path: Path, mode: str, conditioning: str, output_dir: Path) -> list[str]:
    command = [
        sys.executable, str(code_dir / "benchmark_generation.py"),
        "--mode", mode,
        "--conditioning", conditioning,
        "--split-dir", str(data_dir),
        "--checkpoint", str(output_dir.parent / "model" / "best.pt"),
        "--tokenizer", str(model_dir / "tokenizer.pkl"),
        "--affinity-checkpoint", str(affinity_path),
        "--affinity-scope", "in_distribution_proxy",
        "--cache-path", str(CACHE_ROOT / f"{mode}-benchmark.pt"),
        "--num-pairs", str(SAMPLES),
        "--samples-per-pair", "1",
        "--batch-size", "32",
        "--desired-affinity", "7.0",
        "--max-len", "120",
        "--seed", "42",
        "--device", "cuda",
        "--output-dir", str(output_dir),
    ]
    if conditioning == "conditional":
        command.extend(["--seed-mode", "benchmark" if mode == "target_held_out" else "fit"])
    return command


def training_complete(model_run: Path) -> bool:
    segment_path = model_run / "segment_metrics.json"
    sessions_path = model_run / "sessions.jsonl"
    if not (model_run / "best.pt").exists() or not segment_path.exists() or not sessions_path.exists():
        return False
    try:
        json.loads(segment_path.read_text())
        sessions = [json.loads(line) for line in sessions_path.read_text().splitlines()]
    except (OSError, ValueError):
        return False
    return any(row.get("event") == "segment_complete" for row in sessions)


def benchmark_complete(output_dir: Path) -> bool:
    metrics_path = output_dir / "metrics.json"
    if not metrics_path.exists() or not (output_dir / "generated.csv").exists():
        return False
    try:
        json.loads(metrics_path.read_text())
    except (OSError, ValueError):
        return False
    return True


def audit_training() -> dict:
    total = both = finite = 0
    gpu_rows = []
    for train_log in (OUTPUT / mode / "model" / "train.jsonl" for mode in MODES):
        if not train_log.exists():
            continue
        for line in train_log.read_text().splitlines():
            row = json.loads(line)
            total += 1
            both += row.get("forward_devices") == [0, 1]
            finite += math.isfinite(row["loss"])
    for gpu_log in (OUTPUT / mode / "model" / "gpu.jsonl" for mode in MODES):
        if gpu_log.exists():
            for line in gpu_log.read_text().splitlines():
                gpu_rows.extend(json.loads(line).get("devices", []))
    return {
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
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("benchmark_generation.py").parent
    data_root = locate("metadata.json").parent
    model_dir = locate("tokenizer.pkl").parent
    affinity_path = locate("deepdtagen_model_kiba.pth")
    try:
        target_checkpoint_dir = locate("target_heldout_best.pt").parent
    except FileNotFoundError:
        target_checkpoint_dir = None
    print(f"code dir: {code_dir}", flush=True)
    print(f"split root: {data_root}", flush=True)
    print(f"initialization: {model_dir}", flush=True)

    started = time.perf_counter()
    summary = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "epochs": EPOCHS,
        "samples_per_mode": SAMPLES,
        "selection_metric": "validation MSE",
        "benchmark_partition_used_during_training": False,
        "affinity_score_scope": "in_distribution_proxy",
        "modes": {},
    }
    for mode in MODES:
        data_dir = data_root / mode
        model_run = OUTPUT / mode / "model"
        if mode == "target_held_out" and target_checkpoint_dir is not None and not training_complete(model_run):
            model_run.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target_checkpoint_dir / "target_heldout_best.pt", model_run / "best.pt")
            for name in ("config.json", "epochs.jsonl", "gpu.jsonl", "train.jsonl", "sessions.jsonl", "segment_metrics.json"):
                source = target_checkpoint_dir / name
                if source.exists():
                    shutil.copy2(source, model_run / name)
            for source in target_checkpoint_dir.glob("generated_conditional_epoch_*.csv"):
                shutil.copy2(source, model_run / source.name)
            print("Restored completed target-held-out training checkpoint", flush=True)
        if not training_complete(model_run):
            command = train_command(code_dir, data_dir, model_dir, model_run)
            print("TRAIN:", " ".join(command), flush=True)
            subprocess.run(command, check=True)
        else:
            print(f"Reusing completed {mode} training checkpoint", flush=True)
        segment_path = model_run / "segment_metrics.json"
        segment = json.loads(segment_path.read_text()) if segment_path.exists() else {}
        summary["modes"][mode] = {"training": segment, "generation": {}}
        for conditioning in ("conditional", "unconditional"):
            output_dir = OUTPUT / mode / conditioning
            if not benchmark_complete(output_dir):
                command = benchmark_command(code_dir, data_dir, model_dir, affinity_path, mode, conditioning, output_dir)
                print("BENCHMARK:", " ".join(command), flush=True)
                subprocess.run(command, check=True)
            else:
                print(f"Preserving completed {mode}/{conditioning} benchmark", flush=True)
            metrics_path = output_dir / "metrics.json"
            summary["modes"][mode]["generation"][conditioning] = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        write_json(OUTPUT / "progress.json", summary)

    summary["elapsed_s"] = time.perf_counter() - started
    summary.update(audit_training())
    write_json(OUTPUT / "complete.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
