"""Train a held-out DeepDTAGen affinity scorer on a generation-benchmark fit split.

An existing ``latest.pt`` in ``--run-dir`` is resumed automatically. The saved
configuration, data/tokenizer hashes, optimizer, scheduler, scaler, and RNG states
are restored; ``best.pt`` remains validation-selected only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from deepdta.cache_identity import values_sha256
from deepdta.conditional_data import DeepDTAGenPairDataset
from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_generation import load_tokenizer
from deepdta.graphdta import GraphDTADataParallel
from deepdta.metrics import concordance_index, rmse
from train_davis import RunLogger
from train_graphdta import log_gpu_stats, query_gpu_stats

UTC = timezone.utc  # noqa: UP017 - Python 3.10 compatibility


def underlying(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def target_ranking_loss(prediction: torch.Tensor, negative_prediction: torch.Tensor, affinity: torch.Tensor, margin: float) -> torch.Tensor:
    centered = affinity - affinity.mean()
    scale = affinity.std(unbiased=False).clamp_min(1e-6)
    weights = torch.sigmoid(centered / scale)
    pairwise = nn.functional.softplus(-(prediction - negative_prediction) / margin)
    return (pairwise * weights).sum() / weights.sum().clamp_min(1e-6)


def build_target_triplets(rows: list[dict]) -> list[tuple[int, int]]:
    """Build verified same-drug high/low-affinity target triplets."""
    by_drug: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_drug[row["compound_iso_smiles"]].append(index)
    triplets = []
    for indices in by_drug.values():
        by_target: dict[str, int] = {}
        for index in indices:
            row = rows[index]
            sequence = row["target_sequence"]
            if sequence not in by_target or row["affinity"] > rows[by_target[sequence]]["affinity"]:
                by_target[sequence] = index
        ordered = sorted(by_target.values(), key=lambda index: rows[index]["affinity"])
        if len(ordered) >= 2 and rows[ordered[-1]]["affinity"] > rows[ordered[0]]["affinity"]:
            triplets.append((ordered[-1], ordered[0]))
    return sorted(triplets)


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
def evaluate(
    model,
    dataset: DeepDTAGenPairDataset,
    device: torch.device,
    batch_size: int,
    ranking_weight: float = 0.0,
    triplets: list[tuple[int, int]] | None = None,
):
    model.eval()
    predictions, targets = [], []
    total_loss = 0.0
    total_pairwise_correct = total_pairwise_count = 0
    count = 0
    devices_seen: set[int] = set()
    loss_fn = nn.MSELoss(reduction="sum")
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        x, edge_index, batch, _, target, affinity, _ = dataset.batch(indices, device=device)
        DeepDTAGenAffinity._forward_devices.clear()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            prediction = model(x, edge_index, batch, target).float().squeeze(1)
        total_loss += loss_fn(prediction, affinity).item()
        devices_seen.update(DeepDTAGenAffinity._forward_devices)
        if triplets is None and ranking_weight > 0 and len(indices) > 1:
            DeepDTAGenAffinity._forward_devices.clear()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                negative_prediction = model(x, edge_index, batch, torch.roll(target, shifts=1, dims=0)).float().squeeze(1)
            devices_seen.update(DeepDTAGenAffinity._forward_devices)
            total_pairwise_correct += int((prediction > negative_prediction).sum().item())
            total_pairwise_count += len(indices)
        predictions.append(prediction.cpu().numpy())
        targets.append(affinity.cpu().numpy())
        count += len(indices)
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    metrics = {
        "mse": total_loss / count,
        "rmse": rmse(y_true, y_pred),
        "ci": concordance_index(y_true, y_pred),
        "pairs": count,
    }
    if triplets is not None:
        triplet_correct = triplet_count = 0
        for start in range(0, len(triplets), batch_size):
            selected = triplets[start : start + batch_size]
            indices = np.asarray([index for pair in selected for index in pair], dtype=int)
            x, edge_index, batch, _, target, _, _ = dataset.batch(indices, device=device)
            DeepDTAGenAffinity._forward_devices.clear()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                prediction = model(x, edge_index, batch, target).float().squeeze(1)
            devices_seen.update(DeepDTAGenAffinity._forward_devices)
            positive = prediction[0::2]
            negative = prediction[1::2]
            triplet_correct += int((positive > negative).sum().item())
            triplet_count += len(selected)
        metrics["target_triplet_accuracy"] = triplet_correct / triplet_count if triplet_count else float("nan")
        metrics["target_triplets"] = triplet_count
    elif ranking_weight > 0:
        metrics["target_pairwise_accuracy"] = total_pairwise_correct / total_pairwise_count if total_pairwise_count else float("nan")
    if device.type == "cuda" and sorted(devices_seen) != [0, 1]:
        raise RuntimeError(f"Validation used GPUs {sorted(devices_seen)}")
    return metrics, sorted(devices_seen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--target-ranking-weight", type=float, default=0.0)
    parser.add_argument("--target-ranking-margin", type=float, default=0.5)
    parser.add_argument("--triplet-batch-size", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be at least 1")
    if args.target_ranking_weight < 0 or args.target_ranking_margin <= 0:
        parser.error("target ranking weight must be non-negative and margin positive")
    if args.triplet_batch_size < 0 or 2 * args.triplet_batch_size >= args.batch_size:
        parser.error("triplet batch must be non-negative and leave room for pair samples")
    if args.triplet_batch_size > 0 and args.target_ranking_weight <= 0:
        parser.error("triplet training requires a positive target ranking weight")

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Held-out affinity scorer training requires exactly two CUDA GPUs")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.run_dir / "latest.pt"
    checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False) if latest_path.exists() else None
    if checkpoint is not None:
        saved_config = checkpoint["config"]
        for key in ("epochs", "batch_size", "lr", "weight_decay", "patience", "min_delta", "target_ranking_weight", "target_ranking_margin", "triplet_batch_size", "checkpoint_every", "seed"):
            saved_value = saved_config.get(key, getattr(args, key))
            if getattr(args, key) != saved_value:
                print(f"restoring {key}={saved_value} from checkpoint", flush=True)
                setattr(args, key, saved_value)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = load_tokenizer(args.tokenizer)
    train_data = DeepDTAGenPairDataset(args.data_dir / "fit.csv", tokenizer, args.cache_dir / "fit.pt")
    val_data = DeepDTAGenPairDataset(args.data_dir / "validation.csv", tokenizer, args.cache_dir / "validation.pt")
    train_triplets = build_target_triplets(train_data.rows) if args.triplet_batch_size > 0 else []
    val_triplets = build_target_triplets(val_data.rows) if args.triplet_batch_size > 0 else []
    if args.triplet_batch_size > 0 and not train_triplets:
        raise RuntimeError("No verified same-drug target triplets found in fit data")
    train_triplets_sha256 = values_sha256(f"{positive}:{negative}" for positive, negative in train_triplets)
    val_triplets_sha256 = values_sha256(f"{positive}:{negative}" for positive, negative in val_triplets)
    model = GraphDTADataParallel(DeepDTAGenAffinity().cuda(0), device_ids=[0, 1], output_device=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(args.seed)
    logger = RunLogger(args.run_dir, fresh=checkpoint is None)
    started_at = time.perf_counter()
    start_epoch = 1
    completed_epoch = 0
    best_val, best_epoch = float("inf"), 0
    global_step = 0
    if checkpoint is not None:
        saved_config = checkpoint["config"]
        identity_fields = {
            "fit_csv_sha256": train_data.csv_sha256,
            "validation_csv_sha256": val_data.csv_sha256,
            "tokenizer_sha256": train_data.tokenizer_sha256,
            "train_drugs_sha256": values_sha256(row["compound_iso_smiles"] for row in train_data.rows),
            "train_targets_sha256": values_sha256(row["target_sequence"] for row in train_data.rows),
        }
        if args.triplet_batch_size > 0:
            identity_fields.update({
                "train_triplets_sha256": train_triplets_sha256,
                "val_triplets_sha256": val_triplets_sha256,
            })
        for key, current in identity_fields.items():
            if saved_config.get(key) != current:
                raise RuntimeError(f"Resume identity mismatch for {key}")
        saved_sizes = (checkpoint.get("train_pairs", saved_config["train_pairs"]), checkpoint.get("val_pairs", saved_config["val_pairs"]))
        if (len(train_data), len(val_data)) != saved_sizes:
            raise RuntimeError("Resume data-size mismatch")
        underlying(model).load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        completed_epoch = checkpoint["epoch"]
        best_val, best_epoch = checkpoint["best_val"], checkpoint["best_epoch"]
        global_step = checkpoint["global_step"]
        rng.bit_generator.state = checkpoint["batch_rng"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
    gpu_rows: list[dict] = []
    config = {
        "model": "DeepDTAGen held-out affinity scorer",
        "data_dir": str(args.data_dir),
        "fit_csv_sha256": train_data.csv_sha256,
        "validation_csv_sha256": val_data.csv_sha256,
        "tokenizer_sha256": train_data.tokenizer_sha256,
        "train_drugs_sha256": values_sha256(row["compound_iso_smiles"] for row in train_data.rows),
        "train_targets_sha256": values_sha256(row["target_sequence"] for row in train_data.rows),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "target_ranking_weight": args.target_ranking_weight,
        "target_ranking_margin": args.target_ranking_margin,
        "triplet_batch_size": args.triplet_batch_size,
        "train_triplets": len(train_triplets),
        "val_triplets": len(val_triplets),
        "train_triplets_sha256": train_triplets_sha256,
        "val_triplets_sha256": val_triplets_sha256,
        "checkpoint_every": args.checkpoint_every,
        "seed": args.seed,
        "train_pairs": len(train_data),
        "val_pairs": len(val_data),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    if checkpoint is None:
        (args.run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    logger.session(event="start", resumed_from_epoch=completed_epoch, target_epoch=args.epochs, device="cuda:0,cuda:1")
    print(json.dumps(config, indent=2), flush=True)

    def checkpoint_state() -> dict:
        return {
            "epoch": completed_epoch,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "global_step": global_step,
            "batch_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "config": config,
            "train_pairs": len(train_data),
            "val_pairs": len(val_data),
        }

    pair_batch_size = args.batch_size - 2 * args.triplet_batch_size
    steps_per_epoch = (len(train_data) + args.batch_size - 1) // args.batch_size
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            order = rng.permutation(len(train_data))
            triplet_order = rng.permutation(len(train_triplets)) if train_triplets else np.array([], dtype=int)
            epoch_loss = 0.0
            count = 0
            epoch_started = time.perf_counter()
            for step in range(1, steps_per_epoch + 1):
                pair_start = (step - 1) * pair_batch_size
                pair_selection = order[pair_start : pair_start + pair_batch_size]
                if args.triplet_batch_size > 0:
                    triplet_start = ((step - 1) * args.triplet_batch_size) % len(train_triplets)
                    selected_triplets = [train_triplets[int(triplet_order[(triplet_start + offset) % len(train_triplets)])] for offset in range(args.triplet_batch_size)]
                    positive_indices = np.asarray([pair[0] for pair in selected_triplets], dtype=int)
                    negative_indices = np.asarray([pair[1] for pair in selected_triplets], dtype=int)
                    selection = np.concatenate([pair_selection, positive_indices, negative_indices])
                else:
                    selection = order[(step - 1) * args.batch_size : step * args.batch_size]
                selected = train_data.subset(selection)
                x, edge_index, batch, _, target, affinity, _ = selected.batch(np.arange(len(selection)), device="cuda")
                DeepDTAGenAffinity._forward_devices.clear()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = model(x, edge_index, batch, target).float().squeeze(1)
                    mse_loss = loss_fn(prediction, affinity)
                    loss = mse_loss
                    if args.triplet_batch_size > 0:
                        offset = len(pair_selection)
                        positive_prediction = prediction[offset : offset + args.triplet_batch_size]
                        negative_prediction = prediction[offset + args.triplet_batch_size :]
                        ranking_loss = nn.functional.softplus(-(positive_prediction - negative_prediction) / args.target_ranking_margin).mean()
                        loss = mse_loss + args.target_ranking_weight * ranking_loss
                    elif args.target_ranking_weight > 0 and len(selection) > 1:
                        DeepDTAGenAffinity._forward_devices.clear()
                        negative_prediction = model(x, edge_index, batch, torch.roll(target, shifts=1, dims=0)).float().squeeze(1)
                        ranking_loss = target_ranking_loss(prediction, negative_prediction, affinity, args.target_ranking_margin)
                        loss = mse_loss + args.target_ranking_weight * ranking_loss
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"Non-finite affinity loss at epoch {epoch} step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize()
                devices = sorted(set(DeepDTAGenAffinity._forward_devices))
                if devices != [0, 1]:
                    raise RuntimeError(f"Training step used GPUs {devices}")
                bs = len(selection)
                epoch_loss += loss.item() * bs
                count += bs
                global_step += 1
                logger.step(
                    epoch=epoch, step=step, global_step=global_step, loss=round(loss.item(), 6),
                    lr=optimizer.param_groups[0]["lr"], grad_scale=round(scaler.get_scale(), 2),
                    grad_norm=round(float(grad_norm.item()), 5), samples=bs,
                    forward_devices=devices, elapsed_s=round(time.perf_counter() - started_at, 2),
                )
                if global_step % 25 == 0:
                    rows = query_gpu_stats()
                    gpu_rows.extend(rows)
                    log_gpu_stats(logger, rows, time.perf_counter() - started_at)
            val_metrics, val_devices = evaluate(
                model,
                val_data,
                torch.device("cuda"),
                args.batch_size,
                args.target_ranking_weight,
                val_triplets if args.triplet_batch_size > 0 else None,
            )
            scheduler.step(val_metrics["mse"])
            completed_epoch = epoch
            is_best = val_metrics["mse"] < best_val - args.min_delta
            if is_best:
                best_val, best_epoch = val_metrics["mse"], epoch
                save_checkpoint(args.run_dir / "best.pt", model, optimizer, scheduler, scaler, **checkpoint_state())
            epoch_seconds = time.perf_counter() - epoch_started
            logger.epoch(
                epoch=epoch, train_loss=round(epoch_loss / count, 6), val_loss=round(val_metrics["mse"], 6),
                val_rmse=round(val_metrics["rmse"], 6), val_ci=round(val_metrics["ci"], 6),
                val_target_pairwise_accuracy=round(val_metrics["target_pairwise_accuracy"], 6) if "target_pairwise_accuracy" in val_metrics else None,
                val_target_triplet_accuracy=round(val_metrics["target_triplet_accuracy"], 6) if "target_triplet_accuracy" in val_metrics else None,
                val_target_triplets=val_metrics.get("target_triplets"),
                epoch_s=round(epoch_seconds, 2), lr_after_scheduler=optimizer.param_groups[0]["lr"],
                is_best=is_best, best_val_so_far=round(best_val, 6) if is_best else None,
                val_forward_devices=val_devices,
            )
            specificity_text = ""
            if "target_triplet_accuracy" in val_metrics:
                specificity_text = f" triplet {val_metrics['target_triplet_accuracy']:.4f}"
            elif "target_pairwise_accuracy" in val_metrics:
                specificity_text = f" pair {val_metrics['target_pairwise_accuracy']:.4f}"
            print(f"epoch {epoch:2d}/{args.epochs} train {epoch_loss/count:.4f} val {val_metrics['mse']:.4f} rmse {val_metrics['rmse']:.4f} ci {val_metrics['ci']:.4f}{specificity_text} {epoch_seconds:.1f}s{' *best*' if is_best else ''}", flush=True)
            if epoch % args.checkpoint_every == 0:
                save_checkpoint(args.run_dir / "latest.pt", model, optimizer, scheduler, scaler, **checkpoint_state())
            if epoch - best_epoch >= args.patience:
                print(f"early stopping after {args.patience} non-improving epochs", flush=True)
                break
        save_checkpoint(args.run_dir / "latest.pt", model, optimizer, scheduler, scaler, **checkpoint_state())
        metrics = {
            **config,
            "best_epoch": best_epoch,
            "last_epoch": completed_epoch,
            "best_val_loss": best_val,
            "resumed_from_epoch": checkpoint["epoch"] if checkpoint is not None else 0,
            "elapsed_s": time.perf_counter() - started_at,
            "gpu_samples": gpu_rows,
        }
        (args.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        logger.session(event="complete", **metrics)
        print(json.dumps(metrics, indent=2), flush=True)
    except BaseException as exc:
        (args.run_dir / "error.json").write_text(json.dumps({"error": str(exc), "ts": datetime.now(UTC).isoformat()}, indent=2) + "\n")
        logger.session(event="error", error=str(exc), last_epoch=completed_epoch)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
