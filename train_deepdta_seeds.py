"""Confirm the selected DeepDTA configuration across fixed random seeds."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from torch import nn

from deepdta.encoding import PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE
from deepdta.metrics import concordance_index, rmse
from deepdta.model import DeepDTA
from train_davis import RunLogger, batches, load_davis

UTC = timezone.utc  # noqa: UP017 - Python 3.10 compatibility


def query_gpu_stats() -> list[dict]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0:
        return []
    rows = []
    for line in proc.stdout.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 4:
            rows.append({"index": int(fields[0]), "utilization_pct": int(float(fields[1])), "memory_used_mib": int(float(fields[2])), "power_w": float(fields[3])})
    return rows


def log_gpu_stats(logger: RunLogger, rows: list[dict], elapsed_s: float) -> None:
    with (logger.dir / "gpu.jsonl").open("a") as handle:
        handle.write(json.dumps({"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "elapsed_s": round(elapsed_s, 2), "devices": rows}) + "\n")


class AuditedDeepDTA(DeepDTA):
    _forward_devices: ClassVar[list[int]] = []

    def forward(self, protein: torch.Tensor, smiles: torch.Tensor) -> torch.Tensor:
        if protein.is_cuda:
            AuditedDeepDTA._forward_devices.append(torch.cuda.current_device())
        return super().forward(protein, smiles)


def underlying(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def save_checkpoint(path: Path, model, opt, scheduler, scaler, **state) -> None:
    payload = {
        "model": underlying(model).state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        **state,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, data: dict, indices, batch_size: int):
    model.eval()
    d_idx, p_idx = indices
    predictions, targets = [], []
    devices_seen: set[int] = set()
    total_loss = 0.0
    loss_fn = nn.MSELoss(reduction="sum")
    for start in range(0, len(d_idx), batch_size):
        sl = slice(start, start + batch_size)
        protein = data["prots_gpu"][p_idx[sl]]
        smiles = data["drugs_gpu"][d_idx[sl]]
        target = data["Y_gpu"][d_idx[sl], p_idx[sl]]
        AuditedDeepDTA._forward_devices.clear()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            prediction = model(protein, smiles).float().squeeze(1)
        total_loss += loss_fn(prediction, target).item()
        devices_seen.update(AuditedDeepDTA._forward_devices)
        predictions.append(prediction.cpu().numpy())
        targets.append(target.cpu().numpy())
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    return total_loss / len(y_true), rmse(y_true, y_pred), concordance_index(y_true, y_pred), y_pred, y_true, sorted(devices_seen)


def concordance_index_fast(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    order = np.argsort(y_pred, kind="mergesort")
    yt = y_true[order]
    yp = y_pred[order]
    _, true_rank = np.unique(yt, return_inverse=True)
    size = int(true_rank.max()) + 1
    bit = [0] * (size + 1)

    def add(index: int) -> None:
        while index <= size:
            bit[index] += 1
            index += index & -index

    def prefix(index: int) -> int:
        total = 0
        while index > 0:
            total += bit[index]
            index -= index & -index
        return total

    numerator = denominator = 0.0
    total_previous = 0
    index = 0
    while index < len(yt):
        end = index + 1
        while end < len(yt) and yp[end] == yp[index]:
            end += 1
        ranks = true_rank[index:end]
        counts = np.unique(ranks, return_counts=True)[1]
        within = len(ranks) * (len(ranks) - 1) // 2 - int(np.sum(counts * (counts - 1) // 2))
        numerator += 0.5 * within
        denominator += within
        for rank in ranks:
            rank = int(rank) + 1
            less = prefix(rank - 1)
            equal = prefix(rank) - less
            greater = total_previous - less - equal
            numerator += less
            denominator += less + greater
        for rank in ranks:
            add(int(rank) + 1)
        total_previous += len(ranks)
        index = end
    return float(numerator / denominator) if denominator else float("nan")


def write_predictions(path: Path, data: dict, indices, y_pred: np.ndarray) -> None:
    d_idx, p_idx = indices
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug_id", "protein_id", "pKd_true", "pKd_pred"])
        for drug, protein, prediction in zip(d_idx, p_idx, y_pred):
            writer.writerow([data["drug_ids"][drug], data["protein_names"][protein], f"{data['Y'][drug, protein]:.8f}", f"{prediction:.8f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/davis"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("DeepDTA seed confirmation requires exactly two CUDA GPUs")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    run_dir = args.run_dir
    fresh = not (run_dir / "latest.pt").exists()
    checkpoint = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False) if not fresh else None
    if checkpoint is not None:
        for key in ("seed", "batch_size", "lr", "weight_decay", "dropout", "patience", "min_delta"):
            saved = checkpoint["config"][key]
            if getattr(args, key) != saved:
                setattr(args, key, saved)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    data = load_davis(1.0, 0.10, args.seed, args.data_dir)
    data["prots_gpu"] = data["prots"].cuda(0)
    data["drugs_gpu"] = data["drugs"].cuda(0)
    data["Y_gpu"] = torch.from_numpy(data["Y"]).float().cuda(0)

    model = nn.DataParallel(AuditedDeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE, dropout=args.dropout).cuda(0), device_ids=[0, 1], output_device=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(args.seed)

    start_epoch, best_val, best_epoch = 1, float("inf"), 0
    global_step = samples_seen = 0
    if checkpoint is not None:
        underlying(model).load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_val, best_epoch = checkpoint["best_val"], checkpoint["best_epoch"]
        global_step, samples_seen = checkpoint["global_step"], checkpoint["samples_seen"]
        rng.bit_generator.state = checkpoint["batch_rng"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])

    logger = RunLogger(run_dir, fresh=fresh)
    gpu_rows: list[dict] = []
    started_at = time.perf_counter()
    completed_epoch = start_epoch - 1
    config = {
        "model": "DeepDTA selected-config seed confirmation",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau",
        "patience": args.patience,
        "min_delta": args.min_delta,
        "train_pairs": len(data["train"][0]),
        "val_pairs": len(data["val"][0]),
        "test_pairs": len(data["test"][0]),
        "device": "cuda:0,cuda:1",
        "amp": "float16",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    if fresh:
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.session(event="start", resumed_from_epoch=completed_epoch, target_epoch=args.epochs, seed=args.seed)
    print(json.dumps(config, indent=2), flush=True)

    def checkpoint_state() -> dict:
        return {
            "epoch": completed_epoch,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "global_step": global_step,
            "samples_seen": samples_seen,
            "batch_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "config": config,
        }

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            epoch_loss = 0.0
            count = 0
            epoch_started = time.perf_counter()
            for step, selection in enumerate(batches(len(data["train"][0]), args.batch_size, rng), start=1):
                d_selection = data["train"][0][selection]
                p_selection = data["train"][1][selection]
                protein = data["prots_gpu"][p_selection]
                smiles = data["drugs_gpu"][d_selection]
                target = data["Y_gpu"][d_selection, p_selection]
                AuditedDeepDTA._forward_devices.clear()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = model(protein, smiles).float().squeeze(1)
                    loss = loss_fn(prediction, target)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch} step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize()
                devices = sorted(set(AuditedDeepDTA._forward_devices))
                if devices != [0, 1]:
                    raise RuntimeError(f"Training step used GPUs {devices}")
                batch_count = len(selection)
                epoch_loss += loss.item() * batch_count
                count += batch_count
                samples_seen += batch_count
                global_step += 1
                logger.step(
                    epoch=epoch, step=step, global_step=global_step, loss=round(loss.item(), 6),
                    lr=optimizer.param_groups[0]["lr"], grad_scale=round(scaler.get_scale(), 2),
                    grad_norm=round(float(grad_norm.item()), 5), samples=batch_count,
                    samples_seen=samples_seen, forward_devices=devices,
                    elapsed_s=round(time.perf_counter() - started_at, 2),
                )
                if global_step % 25 == 0:
                    rows = query_gpu_stats()
                    gpu_rows.extend(rows)
                    log_gpu_stats(logger, rows, time.perf_counter() - started_at)

            train_loss = epoch_loss / count
            val_loss, val_rmse, val_ci, _, _, val_devices = evaluate(model, data, data["val"], args.batch_size)
            if val_devices != [0, 1]:
                raise RuntimeError(f"Validation used GPUs {val_devices}")
            scheduler.step(val_loss)
            completed_epoch = epoch
            is_best = val_loss < best_val - args.min_delta
            if is_best:
                best_val, best_epoch = val_loss, epoch
                save_checkpoint(run_dir / "best.pt", model, optimizer, scheduler, scaler, **checkpoint_state())
            epoch_seconds = time.perf_counter() - epoch_started
            rows = query_gpu_stats()
            gpu_rows.extend(rows)
            log_gpu_stats(logger, rows, time.perf_counter() - started_at)
            logger.epoch(
                epoch=epoch, train_loss=round(train_loss, 6), val_loss=round(val_loss, 6),
                val_rmse=round(val_rmse, 6), val_ci=round(val_ci, 6), epoch_s=round(epoch_seconds, 2),
                lr_after_scheduler=optimizer.param_groups[0]["lr"], is_best=is_best,
                best_val_so_far=round(best_val, 6) if is_best else None,
                val_forward_devices=val_devices,
            )
            print(f"seed {args.seed} epoch {epoch:2d}/{args.epochs} train {train_loss:.4f} val {val_loss:.4f} rmse {val_rmse:.4f} ci {val_ci:.4f} {epoch_seconds:.1f}s{' *best*' if is_best else ''}", flush=True)
            if epoch % 5 == 0:
                save_checkpoint(run_dir / "latest.pt", model, optimizer, scheduler, scaler, **checkpoint_state())
            if epoch - best_epoch >= args.patience:
                print(f"early stopping after {args.patience} non-improving epochs", flush=True)
                break

        save_checkpoint(run_dir / "latest.pt", model, optimizer, scheduler, scaler, **checkpoint_state())
        best_checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        underlying(model).load_state_dict(best_checkpoint["model"])
        test_loss, test_rmse, test_ci, y_pred, y_true, test_devices = evaluate(model, data, data["test"], args.batch_size)
        if test_devices != [0, 1]:
            raise RuntimeError(f"Test evaluation used GPUs {test_devices}")
        if abs(concordance_index_fast(y_true, y_pred) - test_ci) > 1e-8:
            raise RuntimeError("Concordance-index implementations disagree")
        write_predictions(run_dir / "predictions.csv", data, data["test"], y_pred)
        bootstrap_rng = np.random.default_rng(args.seed + 1000)
        bootstrap = []
        for _ in range(args.bootstrap_samples):
            indices = bootstrap_rng.integers(0, len(y_true), size=len(y_true))
            bootstrap.append(concordance_index_fast(y_true[indices], y_pred[indices]))
        ci_low, ci_high = np.percentile(bootstrap, [2.5, 97.5])
        metrics = {
            **config,
            "best_epoch": best_epoch,
            "last_epoch": completed_epoch,
            "best_val_loss": best_val,
            "test_loss": test_loss,
            "test_rmse": test_rmse,
            "test_ci": test_ci,
            "test_ci_bootstrap_95": [float(ci_low), float(ci_high)],
            "bootstrap_samples": args.bootstrap_samples,
            "test_forward_devices": test_devices,
            "gpu_samples": gpu_rows,
            "global_steps": global_step,
            "elapsed_s": time.perf_counter() - started_at,
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        summary = (
            f"seed: {args.seed}\nbest epoch: {best_epoch}\nbest val loss: {best_val:.6f}\n"
            f"test CI: {test_ci:.6f} (95% bootstrap {ci_low:.6f}-{ci_high:.6f})\n"
            f"test RMSE: {test_rmse:.6f}\ntest GPUs: {test_devices}\n"
        )
        (run_dir / "summary.txt").write_text(summary)
        logger.session(event="complete", **metrics)
        print(summary, flush=True)
    except BaseException as exc:
        (run_dir / "error.json").write_text(json.dumps({"error": str(exc), "ts": datetime.now(UTC).isoformat()}, indent=2) + "\n")
        logger.session(event="error", error=str(exc), last_epoch=completed_epoch)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
