"""Train GraphDTA on Davis/KIBA with resumable checkpoints and JSONL logs."""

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

import numpy as np
import torch
from torch import nn

from deepdta.graphdta import GINConvNet, GraphDTADataParallel
from deepdta.graphdta_data import GraphDTAPairDataset, load_graphdta_data
from deepdta.metrics import concordance_index, rmse
from train_davis import RunLogger

LOGS = Path("logs")
UTC = timezone.utc  # noqa: UP017 - Python 3.10 compatibility


def query_gpu_stats() -> list[dict]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=False,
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
def evaluate(model, dataset: GraphDTAPairDataset, device: torch.device, batch_size: int, use_amp: bool):
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total_loss = 0.0
    predictions, targets = [], []
    devices_seen: set[int] = set()
    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))
        x, edge_index, batch, target, y = dataset.batch(start, end, device=device)
        GINConvNet._forward_devices.clear()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x, edge_index, batch, target).float().squeeze(1)
        total_loss += loss_fn(out, y).item()
        devices_seen.update(GINConvNet._forward_devices)
        predictions.append(out.cpu().numpy())
        targets.append(y.cpu().numpy())
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    return total_loss / len(y_true), rmse(y_true, y_pred), concordance_index(y_true, y_pred), y_pred, y_true, sorted(devices_seen)


def write_predictions(path: Path, data: dict, dataset: GraphDTAPairDataset, y_pred: np.ndarray) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug_id", "protein_id", "affinity_true", "affinity_pred"])
        for drug, protein, pred in zip(dataset.d_idx, dataset.p_idx, y_pred):
            writer.writerow([data["drug_ids"][drug], data["protein_names"][protein], f"{data['Y'][drug, protein]:.8f}", f"{pred:.8f}"])


def resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/davis")
    parser.add_argument("--log-transform", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-index", type=int, default=None)
    parser.add_argument("--num-folds", type=int, default=6)
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-eval", action="store_true", help="evaluate best.pt on the test fold after this segment")
    args = parser.parse_args()

    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    if device.type == "cuda" and torch.cuda.device_count() != 2:
        raise RuntimeError(f"GraphDTA CUDA training requires exactly two GPUs; found {torch.cuda.device_count()}")

    if args.run_dir is not None:
        run_dir = args.run_dir
        fresh = not (run_dir / "latest.pt").exists()
    elif args.resume:
        candidates = [path for path in LOGS.glob("*graphdta*") if (path / "latest.pt").exists()]
        if not candidates:
            raise FileNotFoundError("No resumable GraphDTA run found")
        run_dir = max(candidates)
        fresh = False
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        fold_suffix = f"-fold{args.fold_index + 1}" if args.fold_index is not None else ""
        run_dir = LOGS / f"{stamp}-graphdta-{Path(args.data_dir).name}{fold_suffix}"
        fresh = True

    ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False) if not fresh else None
    if ckpt is not None:
        for key in ("fraction", "val_fraction", "batch_size", "lr", "weight_decay", "dropout", "patience", "min_delta", "seed", "fold_index", "num_folds"):
            saved = ckpt["config"][key]
            if getattr(args, key) != saved:
                print(f"restoring {key}={saved} from checkpoint")
                setattr(args, key, saved)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    data = load_graphdta_data(args.data_dir, args.fraction, args.val_fraction, args.seed, args.log_transform, args.fold_index, args.num_folds)
    train_data = GraphDTAPairDataset(data, "train")
    val_data = GraphDTAPairDataset(data, "val")
    test_data = GraphDTAPairDataset(data, "test")
    if ckpt is not None and (len(train_data), len(val_data)) != (ckpt["train_pairs"], ckpt["val_pairs"]):
        raise RuntimeError("Resume data-size mismatch")

    model = GINConvNet(dropout=args.dropout)
    if device.type == "cuda":
        model = GraphDTADataParallel(model.cuda(0), device_ids=[0, 1], output_device=0)
    else:
        model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(args.seed)

    start_epoch, best_val, best_epoch = 1, float("inf"), 0
    global_step = samples_seen = 0
    if ckpt is not None:
        underlying(model).load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val, best_epoch = ckpt["best_val"], ckpt["best_epoch"]
        global_step, samples_seen = ckpt["global_step"], ckpt["samples_seen"]
        rng.bit_generator.state = ckpt["batch_rng"]
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng"]])
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])

    logger = RunLogger(run_dir, fresh=fresh)
    gpu_samples: list[dict] = []
    started_at = time.perf_counter()
    completed_epoch = start_epoch - 1

    config = {
        "model": "GraphDTA-GINConvNet",
        "data_dir": str(args.data_dir),
        "device": str(device),
        "data_parallel": [0, 1] if device.type == "cuda" else None,
        "amp": use_amp,
        "fraction": args.fraction,
        "val_fraction": args.val_fraction,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "checkpoint_every": args.checkpoint_every,
        "seed": args.seed,
        "fold_index": args.fold_index,
        "num_folds": args.num_folds if args.fold_index is not None else None,
        "log_transform": args.log_transform,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_pairs": len(train_data),
        "val_pairs": len(val_data),
        "test_pairs": len(test_data),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    if fresh:
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.session(event="start", resumed_from_epoch=completed_epoch, target_epoch=args.epochs, device=str(device))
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
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "config": config,
            "train_pairs": len(train_data),
            "val_pairs": len(val_data),
        }

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            epoch_loss, n_seen = 0.0, 0
            epoch_started = time.perf_counter()
            order = rng.permutation(len(train_data))
            for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
                sel = order[start : start + args.batch_size]
                selected = train_data.subset(sel)
                x, edge_index, batch, target, y = selected.batch(0, len(sel), device=device)
                GINConvNet._forward_devices.clear()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(x, edge_index, batch, target).float().squeeze(1)
                    loss = loss_fn(out, y)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite GraphDTA loss at epoch {epoch} step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if device.type == "mps":
                    torch.mps.synchronize()
                elif device.type == "cuda":
                    torch.cuda.synchronize()
                devices = sorted(set(GINConvNet._forward_devices))
                if device.type == "cuda" and devices != [0, 1]:
                    raise RuntimeError(f"GraphDTA batch did not use both GPUs: {devices}")
                bs = len(sel)
                epoch_loss += loss.item() * bs
                n_seen += bs
                samples_seen += bs
                global_step += 1
                logger.step(
                    epoch=epoch, step=step, global_step=global_step, loss=round(loss.item(), 6),
                    lr=opt.param_groups[0]["lr"], grad_scale=round(scaler.get_scale(), 2),
                    grad_norm=round(float(grad_norm.item()), 5), samples=bs,
                    forward_devices=devices, samples_seen=samples_seen,
                    elapsed_s=round(time.perf_counter() - started_at, 2),
                )
                if global_step % 25 == 0:
                    rows = query_gpu_stats()
                    gpu_samples.extend(rows)
                    log_gpu_stats(logger, rows, time.perf_counter() - started_at)

            train_loss = epoch_loss / n_seen
            val_loss, val_rmse, val_ci, _, _, val_devices = evaluate(model, val_data, device, args.batch_size, use_amp)
            if device.type == "cuda" and val_devices != [0, 1]:
                raise RuntimeError(f"GraphDTA validation used {val_devices}")
            scheduler.step(val_loss)
            completed_epoch = epoch
            is_best = val_loss < best_val - args.min_delta
            if is_best:
                best_val, best_epoch = val_loss, epoch
                save_checkpoint(run_dir / "best.pt", model, opt, scheduler, scaler, **checkpoint_state())
            epoch_s = time.perf_counter() - epoch_started
            logger.epoch(
                epoch=epoch, train_loss=round(train_loss, 6), val_loss=round(val_loss, 6),
                val_rmse=round(val_rmse, 6), val_ci=round(val_ci, 6), epoch_s=round(epoch_s, 2),
                lr_after_scheduler=opt.param_groups[0]["lr"], is_best=is_best,
                best_val_so_far=round(best_val, 6) if is_best else None,
                val_forward_devices=val_devices,
            )
            if device.type == "cuda":
                rows = query_gpu_stats()
                gpu_samples.extend(rows)
                log_gpu_stats(logger, rows, time.perf_counter() - started_at)
            print(
                f"epoch {epoch:3d}/{args.epochs} train {train_loss:.4f} val {val_loss:.4f} "
                f"rmse {val_rmse:.4f} ci {val_ci:.4f} {epoch_s:.1f}s{' *best*' if is_best else ''}",
                flush=True,
            )
            if epoch % args.checkpoint_every == 0:
                save_checkpoint(run_dir / "latest.pt", model, opt, scheduler, scaler, **checkpoint_state())
            if epoch - best_epoch >= args.patience:
                print(f"early stopping: no improvement > {args.min_delta} for {args.patience} epochs", flush=True)
                break

        save_checkpoint(run_dir / "latest.pt", model, opt, scheduler, scaler, **checkpoint_state())
        segment_metrics = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "last_epoch": completed_epoch,
            "target_epoch": args.epochs,
            "train_pairs": len(train_data),
            "val_pairs": len(val_data),
            "elapsed_s": time.perf_counter() - started_at,
        }
        (run_dir / "segment_metrics.json").write_text(json.dumps(segment_metrics, indent=2) + "\n")
        if not args.final_eval:
            logger.session(event="segment_complete", **segment_metrics)
            print(json.dumps(segment_metrics, indent=2), flush=True)
            return
        best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        underlying(model).load_state_dict(best_ckpt["model"])
        test_loss, test_rmse, test_ci, y_pred, _, test_devices = evaluate(model, test_data, device, args.batch_size, use_amp)
        if device.type == "cuda" and test_devices != [0, 1]:
            raise RuntimeError(f"GraphDTA test evaluation used {test_devices}")
        write_predictions(run_dir / "predictions.csv", data, test_data, y_pred)
        elapsed = time.perf_counter() - started_at
        metrics = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "last_epoch": completed_epoch,
            "test_pairs": len(test_data),
            "test_loss": test_loss,
            "test_rmse": test_rmse,
            "test_ci": test_ci,
            "elapsed_s": elapsed,
            "device": str(device),
            "test_forward_devices": test_devices,
            "gpu_samples": gpu_samples,
        }
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        summary = (
            f"last epoch: {completed_epoch}/{args.epochs}\nbest epoch: {best_epoch} (val_loss {best_val:.6f})\n"
            f"elapsed: {elapsed / 60:.2f} min\ntest loss: {test_loss:.6f}\ntest RMSE: {test_rmse:.6f}\n"
            f"test CI: {test_ci:.6f}\ntest GPUs: {test_devices}\n"
        )
        (run_dir / "summary.txt").write_text(summary)
        logger.session(event="complete", last_epoch=completed_epoch, test_ci=test_ci, test_rmse=test_rmse)
        print(summary, flush=True)
    except BaseException as exc:
        (run_dir / "error.json").write_text(json.dumps({"error": str(exc), "ts": datetime.now(UTC).isoformat()}, indent=2) + "\n")
        logger.session(event="error", error=str(exc), last_epoch=completed_epoch)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
