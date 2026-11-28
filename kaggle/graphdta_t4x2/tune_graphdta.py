#!/usr/bin/env python3
"""GraphDTA ASHA tuning on Kaggle GPU T4 x2."""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

OUTPUT = Path(os.environ.get("DEEPDTA_GRAPH_OUTPUT", "/kaggle/working/graphdta_tuning"))
SEED = 42
MIN_DELTA = 0.002
PATIENCE = 8
RUNGS = (8, 20, 40)
PROMOTIONS = (3, 1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def locate(relative: str) -> Path:
    roots = [Path("/kaggle/input"), Path("/kaggle/src"), Path.cwd()]
    for root in roots:
        if not root.exists():
            continue
        direct = root / relative
        if direct.exists():
            return direct
        matches = sorted(root.rglob(relative))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate {relative} under {roots}")


def preflight() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError(f"Expected two CUDA GPUs, found {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two T4s, got {names}")
    print("GraphDTA GPUs:", names, flush=True)


def build_configs() -> list[dict]:
    rng = random.Random(SEED)
    lrs = [1e-4, 3e-4, 1e-3, 1e-4, 3e-4, 1e-3, 3e-4, 1e-3]
    batches = [128, 128, 256, 256, 512, 512, 256, 128]
    configs = []
    for i, (lr, batch_size) in enumerate(zip(lrs, batches), start=1):
        configs.append(
            {
                "trial_id": f"trial_{i:03d}",
                "lr": lr,
                "batch_size": batch_size,
                "weight_decay": rng.choice([0.0, 1e-5, 1e-4]),
                "dropout": rng.choice([0.1, 0.2]),
                "seed": SEED,
                "min_delta": MIN_DELTA,
                "patience": PATIENCE,
            }
        )
    return configs


def run_segment(code_dir: Path, data_dir: Path, cfg: dict, target_epoch: int) -> dict:
    trial_dir = OUTPUT / "trials" / cfg["trial_id"]
    command = [
        sys.executable,
        str(code_dir / "train_graphdta.py"),
        "--data-dir", str(data_dir),
        "--device", "cuda",
        "--run-dir", str(trial_dir),
        "--epochs", str(target_epoch),
        "--batch-size", str(cfg["batch_size"]),
        "--lr", str(cfg["lr"]),
        "--weight-decay", str(cfg["weight_decay"]),
        "--dropout", str(cfg["dropout"]),
        "--seed", str(cfg["seed"]),
        "--min-delta", str(cfg["min_delta"]),
        "--patience", str(cfg["patience"]),
    ]
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    metrics_path = trial_dir / "segment_metrics.json"
    record = json.loads(metrics_path.read_text())
    record["config"] = cfg
    return record


def write_results(state: dict) -> None:
    fields = ["trial_id", "lr", "batch_size", "weight_decay", "dropout", "last_epoch", "best_epoch", "best_val_loss"]
    with (OUTPUT / "tuning_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cfg in state["configs"]:
            record = state["records"].get(cfg["trial_id"])
            if not record:
                continue
            writer.writerow({
                "trial_id": cfg["trial_id"],
                "lr": cfg["lr"],
                "batch_size": cfg["batch_size"],
                "weight_decay": cfg["weight_decay"],
                "dropout": cfg["dropout"],
                "last_epoch": record["last_epoch"],
                "best_epoch": record["best_epoch"],
                "best_val_loss": record["best_val_loss"],
            })


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    import rdkit

    print(f"RDKit: {rdkit.__version__}", flush=True)
    code_dir = locate("train_graphdta.py").parent
    data_dir = locate("proteins.txt").parent
    print(f"code dir: {code_dir}", flush=True)
    print(f"data dir: {data_dir}", flush=True)
    sys.path.insert(0, str(code_dir))

    resume = os.environ.get("DEEPDTA_GRAPH_RESUME", "0") == "1"
    state_path = OUTPUT / "tuning_state.json"
    if resume and state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        configs = build_configs()
        state = {"configs": configs, "records": {}, "promotions": {}, "current_rung": 0}
        write_json(OUTPUT / "trial_configs.json", {"configs": configs})
        write_json(state_path, state)

    global_best_path = OUTPUT / "global_best.json"
    global_best = json.loads(global_best_path.read_text()) if global_best_path.exists() else {"val_loss": float("inf")}
    started = time.perf_counter()

    for rung_idx, target_epoch in enumerate(RUNGS):
        if rung_idx < state["current_rung"]:
            continue
        active = [cfg["trial_id"] for cfg in state["configs"]] if rung_idx == 0 else state["promotions"][str(rung_idx - 1)]
        configs = {cfg["trial_id"]: cfg for cfg in state["configs"]}
        print(f"ASHA rung {rung_idx + 1}: {active} -> {target_epoch} epochs", flush=True)
        for trial_id in active:
            record = run_segment(code_dir, data_dir, configs[trial_id], target_epoch)
            state["records"][trial_id] = record
            if record["best_val_loss"] < global_best["val_loss"] - MIN_DELTA:
                shutil.copy2(OUTPUT / "trials" / trial_id / "best.pt", OUTPUT / "overall_best.pt")
                global_best = {
                    "trial_id": trial_id,
                    "config": configs[trial_id],
                    "epoch": record["best_epoch"],
                    "val_loss": record["best_val_loss"],
                    "updated_utc": now(),
                }
                write_json(global_best_path, global_best)
            write_json(state_path, state)
            write_results(state)

        ranked = sorted(active, key=lambda tid: state["records"][tid]["best_val_loss"])
        if rung_idx < len(PROMOTIONS):
            promoted = ranked[: PROMOTIONS[rung_idx]]
            state["promotions"][str(rung_idx)] = promoted
            promoted_set = set(promoted)
            for trial_id in active:
                if trial_id not in promoted_set:
                    for name in ("latest.pt", "best.pt"):
                        (OUTPUT / "trials" / trial_id / name).unlink(missing_ok=True)
            print(f"Promoted: {promoted}", flush=True)
        state["current_rung"] = rung_idx + 1
        write_json(state_path, state)

    winner = min(state["records"], key=lambda tid: state["records"][tid]["best_val_loss"])
    winner_record = state["records"][winner]
    winner_cfg = next(cfg for cfg in state["configs"] if cfg["trial_id"] == winner)
    final_command = [
        sys.executable,
        str(code_dir / "train_graphdta.py"),
        "--data-dir", str(data_dir),
        "--device", "cuda",
        "--run-dir", str(OUTPUT / "trials" / winner),
        "--epochs", str(winner_record["last_epoch"]),
        "--batch-size", str(winner_cfg["batch_size"]),
        "--lr", str(winner_cfg["lr"]),
        "--weight-decay", str(winner_cfg["weight_decay"]),
        "--dropout", str(winner_cfg["dropout"]),
        "--seed", str(winner_cfg["seed"]),
        "--min-delta", str(winner_cfg["min_delta"]),
        "--patience", str(winner_cfg["patience"]),
        "--final-eval",
    ]
    print("FINAL EVALUATION:", winner, flush=True)
    subprocess.run(final_command, check=True)
    final_dir = OUTPUT / "final"
    final_dir.mkdir(exist_ok=True)
    for name in ("metrics.json", "predictions.csv", "summary.txt"):
        shutil.copy2(OUTPUT / "trials" / winner / name, final_dir / name)

    total_steps = both_steps = 0
    gpu_rows = []
    for train_log in (OUTPUT / "trials").glob("*/train.jsonl"):
        for line in train_log.read_text().splitlines():
            record = json.loads(line)
            total_steps += 1
            both_steps += record.get("forward_devices") == [0, 1]
    for gpu_log in (OUTPUT / "trials").glob("*/gpu.jsonl"):
        for line in gpu_log.read_text().splitlines():
            gpu_rows.extend(json.loads(line).get("devices", []))
    gpu_summary = {
        "total_steps": total_steps,
        "both_gpu_steps": both_steps,
        "all_steps_used_both_gpus": total_steps == both_steps,
        "gpu_samples": len(gpu_rows),
        "max_utilization_pct": {
            str(i): max((row["utilization_pct"] for row in gpu_rows if row["index"] == i), default=0)
            for i in (0, 1)
        },
        "winner": winner,
        "elapsed_s": time.perf_counter() - started,
    }
    write_json(OUTPUT / "gpu_summary.json", gpu_summary)
    write_json(OUTPUT / "complete.json", {"winner": winner, "elapsed_s": time.perf_counter() - started})
    print(json.dumps(gpu_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
