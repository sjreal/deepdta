#!/usr/bin/env python3
"""ASHA tuning for unconditional DeepDTAGen pretraining on Kaggle GPU T4 x2."""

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

import torch

OUTPUT = Path(os.environ.get("DEEPDTA_PRETRAIN_OUTPUT", "/kaggle/working/chembl_pretrain_tuning"))
CACHE_ROOT = Path(os.environ.get("DEEPDTA_CACHE_ROOT", "/kaggle/tmp"))
SEED = 42
RUNGS = (1, 2, 5)
PROMOTIONS = (2, 1)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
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
    print("Pretraining GPUs:", names, flush=True)


def build_configs() -> list[dict]:
    rng = random.Random(SEED)
    lrs = [1e-5, 3e-5, 1e-4, 1e-5, 3e-5, 1e-4]
    batches = [64, 128, 256, 128, 256, 64]
    betas = [0.001, 0.01, 0.1, 0.01, 0.001, 0.1]
    configs = []
    for index, (lr, batch_size, beta) in enumerate(zip(lrs, batches, betas), start=1):
        configs.append(
            {
                "trial_id": f"trial_{index:03d}",
                "lr": lr,
                "batch_size": batch_size,
                "beta": beta,
                "weight_decay": rng.choice([0.0, 1e-5, 1e-4]),
                "seed": SEED,
            }
        )
    return configs


def command_for(code_dir: Path, data_dir: Path, cfg: dict, target_epoch: int, run_dir: Path, limit: int | None, final_eval: bool = False) -> list[str]:
    command = [
        sys.executable,
        str(code_dir / "pretrain_deepdtagen.py"),
        "--data-dir", str(data_dir),
        "--cache-dir", str(CACHE_ROOT / ("deepdtagen_graph_cache_25k" if limit is not None else "deepdtagen_graph_cache_full")),
        "--device", "cuda",
        "--run-dir", str(run_dir),
        "--epochs", str(target_epoch),
        "--batch-size", str(cfg["batch_size"]),
        "--lr", str(cfg["lr"]),
        "--weight-decay", str(cfg["weight_decay"]),
        "--beta", str(cfg["beta"]),
        "--seed", str(cfg["seed"]),
        "--generation-samples", "128",
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if final_eval:
        command.append("--final-eval")
    return command


def run_segment(code_dir: Path, data_dir: Path, cfg: dict, target_epoch: int) -> dict:
    run_dir = OUTPUT / "trials" / cfg["trial_id"]
    command = command_for(code_dir, data_dir, cfg, target_epoch, run_dir, limit=25000)
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    record = json.loads((run_dir / "segment_metrics.json").read_text())
    record["config"] = cfg
    return record


def write_results(state: dict) -> None:
    fields = ["trial_id", "lr", "batch_size", "beta", "weight_decay", "last_epoch", "best_epoch", "best_val_loss"]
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
                "beta": cfg["beta"],
                "weight_decay": cfg["weight_decay"],
                "last_epoch": record["last_epoch"],
                "best_epoch": record["best_epoch"],
                "best_val_loss": record["best_val_loss"],
            })


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("pretrain_deepdtagen.py").parent
    data_dir = locate("train.csv").parent
    print(f"code dir: {code_dir}", flush=True)
    print(f"data dir: {data_dir}", flush=True)

    resume = os.environ.get("DEEPDTA_PRETRAIN_RESUME", "0") == "1"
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
        print(f"ASHA rung {rung_idx + 1}: {active} -> {target_epoch} epochs on 25k", flush=True)
        for trial_id in active:
            record = run_segment(code_dir, data_dir, configs[trial_id], target_epoch)
            state["records"][trial_id] = record
            if record["best_val_loss"] < global_best["val_loss"] - 0.002:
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
    winner_cfg = next(cfg for cfg in state["configs"] if cfg["trial_id"] == winner)
    final_dir = OUTPUT / "final_pretrain"
    final_command = command_for(code_dir, data_dir, winner_cfg, 8, final_dir, limit=None, final_eval=True)
    print("FULL 50k PRETRAIN:", winner, flush=True)
    subprocess.run(final_command, check=True)
    for name in ("metrics.json", "generated_samples.csv", "summary.txt", "best.pt", "latest.pt"):
        source = final_dir / name
        if source.exists():
            (OUTPUT / "final").mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, OUTPUT / "final" / name)

    total_steps = both_steps = 0
    gpu_rows = []
    for train_log in OUTPUT.rglob("train.jsonl"):
        for line in train_log.read_text().splitlines():
            record = json.loads(line)
            total_steps += 1
            both_steps += record.get("forward_devices") == [0, 1]
    for gpu_log in OUTPUT.rglob("gpu.jsonl"):
        for line in gpu_log.read_text().splitlines():
            gpu_rows.extend(json.loads(line).get("devices", []))
    summary = {
        "winner": winner,
        "winner_config": winner_cfg,
        "total_steps": total_steps,
        "both_gpu_steps": both_steps,
        "all_steps_used_both_gpus": total_steps == both_steps,
        "gpu_samples": len(gpu_rows),
        "max_utilization_pct": {
            str(i): max((row["utilization_pct"] for row in gpu_rows if row["index"] == i), default=0)
            for i in (0, 1)
        },
        "elapsed_s": time.perf_counter() - started,
    }
    write_json(OUTPUT / "complete.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
