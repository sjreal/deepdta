#!/usr/bin/env python3
"""Reduced-budget ASHA for target-conditioned DeepDTAGen on Kaggle T4 x2."""

from __future__ import annotations

import csv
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

OUTPUT = Path(os.environ.get("DEEPDTA_KIBA_OUTPUT", "/kaggle/working/kiba_conditional_tuning"))
CACHE_ROOT = Path(os.environ.get("DEEPDTA_KIBA_CACHE_ROOT", "/kaggle/tmp/deepdtagen_kiba"))
SEED = 42
TUNING_LIMIT = 25000
RUNGS = (1, 2, 5)
PROMOTIONS = (2, 1)
FINAL_EPOCHS = 8


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=True) + "\n")
    os.replace(tmp, path)


def locate(relative: str) -> Path:
    for root in (Path("/kaggle/input"), Path("/kaggle/src"), Path.cwd()):
        if not root.exists():
            continue
        direct = root / relative
        if direct.exists():
            return direct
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
    print("Conditional fine-tuning GPUs:", names, flush=True)


def build_configs() -> list[dict]:
    values = [
        # lr, batch, beta, affinity weight, LM weight, weight decay, frozen epochs
        (1e-4, 64, 0.01, 1.0, 1.0, 1e-5, 2),
        (3e-4, 64, 0.1, 1.0, 0.5, 0.0, 2),
        (1e-4, 128, 0.1, 1.0, 1.0, 1e-5, 2),
        (3e-5, 128, 0.001, 1.0, 0.5, 1e-4, 2),
        (1e-4, 64, 0.01, 2.0, 1.0, 1e-5, 5),
        (3e-4, 128, 0.1, 1.0, 1.0, 0.0, 5),
    ]
    return [
        {
            "trial_id": f"trial_{index:03d}",
            "lr": lr,
            "batch_size": batch,
            "beta": beta,
            "affinity_weight": affinity_weight,
            "lm_weight": lm_weight,
            "weight_decay": weight_decay,
            "freeze_epochs": freeze_epochs,
            "seed": SEED,
        }
        for index, (lr, batch, beta, affinity_weight, lm_weight, weight_decay, freeze_epochs) in enumerate(values, start=1)
    ]


def command_for(
    code_dir: Path,
    data_dir: Path,
    model_dir: Path,
    cfg: dict,
    target_epoch: int,
    run_dir: Path,
    limit: int | None,
    final_eval: bool,
) -> list[str]:
    cache_name = f"cache_{limit}" if limit is not None else "cache_full"
    command = [
        sys.executable,
        str(code_dir / "finetune_deepdtagen.py"),
        "--data-dir", str(data_dir),
        "--checkpoint", str(model_dir / "model.pt"),
        "--tokenizer", str(model_dir / "tokenizer.pkl"),
        "--cache-dir", str(CACHE_ROOT / cache_name),
        "--device", "cuda",
        "--run-dir", str(run_dir),
        "--epochs", str(target_epoch),
        "--batch-size", str(cfg["batch_size"]),
        "--lr", str(cfg["lr"]),
        "--weight-decay", str(cfg["weight_decay"]),
        "--beta", str(cfg["beta"]),
        "--affinity-weight", str(cfg["affinity_weight"]),
        "--lm-weight", str(cfg["lm_weight"]),
        "--freeze-epochs", str(cfg["freeze_epochs"]),
        "--patience", "8",
        "--min-delta", "0.002",
        "--checkpoint-every", "1",
        "--generation-samples", "128",
        "--generation-every", "5",
        "--seed", str(cfg["seed"]),
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if final_eval:
        command.append("--final-eval")
    return command


def run_segment(code_dir: Path, data_dir: Path, model_dir: Path, cfg: dict, target_epoch: int, run_dir: Path, limit: int | None, final_eval: bool = False) -> dict:
    command = command_for(code_dir, data_dir, model_dir, cfg, target_epoch, run_dir, limit, final_eval)
    print("RUN:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    record = json.loads((run_dir / "segment_metrics.json").read_text())
    record["config"] = cfg
    record["rung_epochs"] = target_epoch
    return record


def write_results(state: dict) -> None:
    fields = [
        "trial_id", "rung_epochs", "lr", "batch_size", "beta", "affinity_weight", "lm_weight",
        "weight_decay", "freeze_epochs", "last_epoch", "best_epoch", "best_val_loss", "validity",
    ]
    with (OUTPUT / "tuning_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cfg in state["configs"]:
            record = state["records"].get(cfg["trial_id"])
            if not record:
                continue
            generation = record.get("last_generation") or {}
            writer.writerow({
                "trial_id": cfg["trial_id"],
                "rung_epochs": record["rung_epochs"],
                "lr": cfg["lr"],
                "batch_size": cfg["batch_size"],
                "beta": cfg["beta"],
                "affinity_weight": cfg["affinity_weight"],
                "lm_weight": cfg["lm_weight"],
                "weight_decay": cfg["weight_decay"],
                "freeze_epochs": cfg["freeze_epochs"],
                "last_epoch": record["last_epoch"],
                "best_epoch": record["best_epoch"],
                "best_val_loss": record["best_val_loss"],
                "validity": generation.get("validity", ""),
            })


def copy_final_artifacts(final_dir: Path) -> None:
    destination = OUTPUT / "final"
    destination.mkdir(parents=True, exist_ok=True)
    names = [
        "config.json", "epochs.jsonl", "train.jsonl", "gpu.jsonl", "sessions.jsonl",
        "segment_metrics.json", "metrics.json", "predictions.csv", "generated_conditional.csv",
        "best.pt", "latest.pt",
    ]
    names.extend(path.name for path in final_dir.glob("generated_conditional_epoch_*.csv"))
    for name in names:
        source = final_dir / name
        if source.exists():
            shutil.copy2(source, destination / name)


def audit_gpu_logs() -> dict:
    total_steps = both_steps = finite_steps = 0
    gpu_rows = []
    log_roots = [OUTPUT / "trials", OUTPUT / "final_finetune"]
    for train_log in (path for root in log_roots for path in root.rglob("train.jsonl")):
        for line in train_log.read_text().splitlines():
            record = json.loads(line)
            total_steps += 1
            both_steps += record.get("forward_devices") == [0, 1]
            finite_steps += math.isfinite(record["loss"])
    for gpu_log in (path for root in log_roots for path in root.rglob("gpu.jsonl")):
        for line in gpu_log.read_text().splitlines():
            gpu_rows.extend(json.loads(line).get("devices", []))
    return {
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
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preflight()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit"], check=True)
    code_dir = locate("finetune_deepdtagen.py").parent
    data_dir = locate("train.csv").parent
    model_dir = locate("tokenizer.pkl").parent
    print(f"code dir: {code_dir}", flush=True)
    print(f"data dir: {data_dir}", flush=True)
    print(f"pretrained model dir: {model_dir}", flush=True)

    state_path = OUTPUT / "tuning_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        configs = build_configs()
        state = {"configs": configs, "records": {}, "promotions": {}, "completed": {}, "current_rung": 0}
        write_json(OUTPUT / "trial_configs.json", {"configs": configs})
        write_json(state_path, state)

    started = time.perf_counter()
    configs = {cfg["trial_id"]: cfg for cfg in state["configs"]}
    for rung_index, target_epoch in enumerate(RUNGS):
        if rung_index < state["current_rung"]:
            continue
        active = list(configs) if rung_index == 0 else state["promotions"][str(rung_index - 1)]
        print(f"ASHA rung {rung_index + 1}: {active} -> {target_epoch} epochs on {TUNING_LIMIT} pairs", flush=True)
        for trial_id in active:
            completion_key = f"{rung_index}:{trial_id}"
            if state["completed"].get(completion_key):
                print(f"Already completed {completion_key}", flush=True)
                continue
            run_dir = OUTPUT / "trials" / trial_id
            record = run_segment(code_dir, data_dir, model_dir, configs[trial_id], target_epoch, run_dir, TUNING_LIMIT)
            state["records"][trial_id] = record
            state["completed"][completion_key] = True
            write_json(state_path, state)
            write_results(state)
        ranked = sorted(active, key=lambda trial_id: state["records"][trial_id]["best_val_loss"])
        if rung_index < len(PROMOTIONS):
            promoted = ranked[: PROMOTIONS[rung_index]]
            state["promotions"][str(rung_index)] = promoted
            promoted_set = set(promoted)
            for trial_id in active:
                if trial_id not in promoted_set:
                    for name in ("latest.pt", "best.pt"):
                        (OUTPUT / "trials" / trial_id / name).unlink(missing_ok=True)
            print(f"Promoted: {promoted}", flush=True)
        state["current_rung"] = rung_index + 1
        write_json(state_path, state)

    winner = state["promotions"][str(len(RUNGS) - 2)][0]
    winner_cfg = configs[winner]
    final_dir = OUTPUT / "final_finetune"
    if not (final_dir / "metrics.json").exists():
        print(f"FULL 45k CONDITIONAL FINE-TUNE: {winner}", flush=True)
        run_segment(code_dir, data_dir, model_dir, winner_cfg, FINAL_EPOCHS, final_dir, None, final_eval=True)
    else:
        print("Final evaluation already complete; preserving the one-time test result", flush=True)
    gpu_audit = audit_gpu_logs()
    copy_final_artifacts(final_dir)

    summary = {
        "winner": winner,
        "winner_config": winner_cfg,
        "rungs": list(RUNGS),
        "tuning_pairs": TUNING_LIMIT,
        "full_train_pairs": 45000,
        "final_target_epochs": FINAL_EPOCHS,
        "selection_metric": "validation MSE",
        "test_evaluated_once": True,
        "elapsed_s": time.perf_counter() - started,
        **gpu_audit,
    }
    write_json(OUTPUT / "complete.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
