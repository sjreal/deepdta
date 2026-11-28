"""Unconditional DeepDTAGen pretraining on a curated SMILES corpus."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED
from torch import nn

from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer
from deepdta.generation_metrics import canonical_set
from deepdta.pretrain_data import SMILESDataset
from train_davis import RunLogger
from train_graphdta import log_gpu_stats, query_gpu_stats

UTC = timezone.utc  # noqa: UP017 - Python 3.10 compatibility
LOGS = Path("logs")


class UnconditionalModule(nn.Module):
    def __init__(self, model: DeepDTAGenGenerative) -> None:
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, batch, num_nodes, target_seq):
        return self.model.forward_unconditional(x, edge_index, batch, num_nodes, target_seq)


class GraphSequenceDataParallel(nn.DataParallel):
    """Partition whole graphs across GPUs and split token sequences with them."""

    def forward(self, x, edge_index, batch, num_nodes, target_seq):
        if not self.device_ids:
            return self.module(x, edge_index, batch, num_nodes, target_seq)
        num_graphs = target_seq.size(0)
        if num_graphs < len(self.device_ids):
            return self.module(x, edge_index, batch, num_nodes, target_seq)
        graph_chunks = torch.tensor_split(torch.arange(num_graphs, device=x.device), len(self.device_ids))
        scattered = []
        for gpu, graph_ids in zip(self.device_ids, graph_chunks):
            node_mask = (batch.unsqueeze(1) == graph_ids.unsqueeze(0)).any(dim=1)
            node_indices = node_mask.nonzero(as_tuple=False).squeeze(1)
            node_map = torch.full((x.size(0),), -1, dtype=torch.long, device=x.device)
            node_map[node_indices] = torch.arange(node_indices.numel(), device=x.device)
            graph_map = torch.full((num_graphs,), -1, dtype=torch.long, device=x.device)
            graph_map[graph_ids] = torch.arange(graph_ids.numel(), device=x.device)
            edge_mask = graph_map[batch[edge_index[0]]] >= 0
            scattered.append(
                (
                    x[node_indices].to(gpu),
                    node_map[edge_index[:, edge_mask]].to(gpu),
                    graph_map[batch[node_indices]].to(gpu),
                    num_nodes[graph_ids].to(gpu),
                    target_seq[graph_ids].to(gpu),
                )
            )
        inputs = tuple(scattered)
        kwargs = tuple({} for _ in self.device_ids)
        replicas = self.replicate(self.module, self.device_ids[: len(inputs)])
        outputs = self.parallel_apply(replicas, inputs, kwargs)
        lm_sum = self.gather([out[0] for out in outputs], self.output_device).sum()
        lm_count = self.gather([out[1] for out in outputs], self.output_device).sum()
        kl_sum = self.gather([out[2] for out in outputs], self.output_device).sum()
        kl_count = self.gather([out[3] for out in outputs], self.output_device).sum()
        return lm_sum, lm_count, kl_sum, kl_count


def base_model(model: nn.Module) -> DeepDTAGenGenerative:
    if isinstance(model, GraphSequenceDataParallel):
        return model.module.model
    if isinstance(model, UnconditionalModule):
        return model.model
    return model


def save_checkpoint(path: Path, model, opt, scheduler, scaler, **state) -> None:
    payload = {
        "model": base_model(model).state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        **state,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, dataset: SMILESDataset, device: torch.device, batch_size: int, beta: float, use_amp: bool):
    model.eval()
    total_lm_sum = total_lm_count = total_kl_sum = total_kl_count = 0.0
    devices_seen: set[int] = set()
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        x, edge_index, batch, num_nodes, target_seq = dataset.batch(indices, device=device)
        DeepDTAGenGenerative._forward_devices.clear()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            lm_sum, lm_count, kl_sum, kl_count = model(x, edge_index, batch, num_nodes, target_seq)
        devices_seen.update(DeepDTAGenGenerative._forward_devices)
        total_lm_sum += lm_sum.item()
        total_lm_count += lm_count.item()
        total_kl_sum += kl_sum.item()
        total_kl_count += kl_count.item()
    if device.type == "cuda" and sorted(devices_seen) != [0, 1]:
        raise RuntimeError(f"Validation did not use both GPUs: {sorted(devices_seen)}")
    lm_loss = total_lm_sum / total_lm_count
    kl_loss = total_kl_sum / total_kl_count
    return lm_loss, kl_loss, lm_loss + beta * kl_loss


@torch.no_grad()
def generation_metrics(model: DeepDTAGenGenerative, tokenizer, train_smiles: set[str], device: torch.device, num_samples: int, output_path: Path) -> dict:
    tokens = model.generate_unconditional(num_samples, device=device, random_sample=True, max_len=120)
    texts = tokenizer.get_text(tokens)
    train_set = canonical_set(train_smiles)
    canonical = []
    valid = []
    qeds = []
    qed_values = []
    for text in texts:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            valid.append(False)
            canonical.append(text)
            qed_values.append(float("nan"))
        else:
            valid.append(True)
            canonical.append(Chem.MolToSmiles(mol, isomericSmiles=True))
            qed = QED.qed(mol)
            qeds.append(qed)
            qed_values.append(qed)
    unique = set(canonical)
    valid_unique = {smiles for smiles, is_valid in zip(canonical, valid) if is_valid}
    metrics = {
        "samples": len(texts),
        "valid": sum(valid),
        "validity": sum(valid) / len(texts),
        "unique": len(unique),
        "uniqueness": len(unique) / len(texts),
        "valid_unique": len(valid_unique),
        "valid_uniqueness": len(valid_unique) / sum(valid) if sum(valid) else 0.0,
        "novelty": sum(smiles not in train_set for smiles in valid_unique) / len(valid_unique) if valid_unique else 0.0,
        "mean_qed": float(np.mean(qeds)) if qeds else float("nan"),
    }
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "valid", "qed"])
        for smiles, is_valid, qed in zip(canonical, valid, qed_values):
            writer.writerow([smiles, is_valid, qed])
    return metrics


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
    parser.add_argument("--data-dir", type=Path, default=Path("data/chembl50k"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--generation-samples", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-eval", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    if device.type == "cuda" and torch.cuda.device_count() != 2:
        raise RuntimeError("Pretraining on CUDA requires exactly two GPUs")

    if args.run_dir:
        run_dir = args.run_dir
        fresh = not (run_dir / "latest.pt").exists()
    elif args.resume:
        candidates = [path for path in LOGS.glob("*deepdtagen-pretrain*") if (path / "latest.pt").exists()]
        if not candidates:
            raise FileNotFoundError("No resumable pretraining run found")
        run_dir, fresh = max(candidates), False
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_dir, fresh = LOGS / f"{stamp}-deepdtagen-pretrain-chembl50k", True

    ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False) if not fresh else None
    if ckpt:
        args.limit = ckpt["config"].get("limit", args.limit)
        for key in ("batch_size", "lr", "weight_decay", "beta", "patience", "min_delta", "seed"):
            saved = ckpt["config"].get(key, getattr(args, key))
            if getattr(args, key) != saved:
                setattr(args, key, saved)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = load_tokenizer(args.data_dir / "tokenizer.pkl")
    cache_dir = args.cache_dir or (args.data_dir / "graph_cache")
    cache_suffix = str(args.limit) if args.limit is not None else "full"
    train_data = SMILESDataset(args.data_dir / "train.csv", tokenizer, cache_dir / f"train-{cache_suffix}.pt", limit=args.limit)
    val_data = SMILESDataset(args.data_dir / "val.csv", tokenizer, cache_dir / f"val-{cache_suffix}.pt", limit=args.limit)
    if ckpt:
        expected = {
            "limit": args.limit,
            "train_csv_sha256": train_data.csv_sha256,
            "val_csv_sha256": val_data.csv_sha256,
            "tokenizer_sha256": train_data.tokenizer_sha256,
        }
        for key, value in expected.items():
            if ckpt["config"].get(key) != value:
                raise RuntimeError(f"Resume identity mismatch for {key}")
        if (len(train_data), len(val_data)) != (ckpt["train_pairs"], ckpt["val_pairs"]):
            raise RuntimeError("Resume dataset size mismatch")

    core = DeepDTAGenGenerative(tokenizer)
    module = UnconditionalModule(core)
    if device.type == "cuda":
        model = GraphSequenceDataParallel(module.cuda(0), device_ids=[0, 1], output_device=0)
    else:
        model = module.to(device)
    trainable = [
        *core.encoder.parameters(),
        *core.dencoder.parameters(),
        *core.decoder.parameters(),
        *core.word_pred.parameters(),
        *core.word_embed.parameters(),
        core.zz_seg_encoding,
    ]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(args.seed)

    start_epoch, best_val, best_epoch = 1, float("inf"), 0
    global_step = 0
    if ckpt:
        base_model(model).load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val, best_epoch = ckpt["best_val"], ckpt["best_epoch"]
        global_step = ckpt["global_step"]
        rng.bit_generator.state = ckpt["batch_rng"]
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng"]])
        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])

    logger = RunLogger(run_dir, fresh=fresh)
    gpu_rows = []
    started_at = time.perf_counter()
    completed_epoch = start_epoch - 1
    config = {
        "model": "DeepDTAGen unconditional graph VAE + Transformer",
        "data_dir": str(args.data_dir),
        "cache_dir": str(cache_dir),
        "limit": args.limit,
        "train_csv_sha256": train_data.csv_sha256,
        "val_csv_sha256": val_data.csv_sha256,
        "tokenizer_sha256": train_data.tokenizer_sha256,
        "device": str(device),
        "data_parallel": [0, 1] if device.type == "cuda" else None,
        "amp": use_amp,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "beta": args.beta,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "seed": args.seed,
        "vocab_size": len(tokenizer),
        "parameters": sum(p.numel() for p in core.parameters()),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "train_pairs": len(train_data),
        "val_pairs": len(val_data),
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
        numerical_failure = False
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            order = rng.permutation(len(train_data))
            epoch_lm_sum = epoch_lm_count = epoch_kl_sum = epoch_kl_count = 0.0
            count = 0
            epoch_started = time.perf_counter()
            for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
                sel = order[start : start + args.batch_size]
                selected = train_data.subset(sel)
                x, edge_index, batch, num_nodes, target_seq = selected.batch(np.arange(len(sel)), device=device)
                DeepDTAGenGenerative._forward_devices.clear()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    lm_sum, lm_count, kl_sum, kl_count = model(x, edge_index, batch, num_nodes, target_seq)
                    lm_loss = lm_sum / lm_count
                    kl_loss = kl_sum / kl_count
                    loss = lm_loss.float() + args.beta * kl_loss.float()
                devices = sorted(set(DeepDTAGenGenerative._forward_devices))
                if device.type == "cuda" and devices != [0, 1]:
                    raise RuntimeError(f"Pretraining batch did not use both GPUs: {devices}")
                if not torch.isfinite(loss).item():
                    global_step += 1
                    logger.step(
                        epoch=epoch, step=step, global_step=global_step,
                        lm_loss=round(lm_loss.item(), 6), kl_loss=round(kl_loss.item(), 6),
                        loss=round(loss.item(), 6), lr=opt.param_groups[0]["lr"],
                        grad_scale=round(scaler.get_scale(), 2), grad_norm=float("nan"),
                        samples=len(sel), forward_devices=devices, elapsed_s=round(time.perf_counter() - started_at, 2),
                        numerical_failure=True,
                    )
                    numerical_failure = True
                    print(f"non-finite loss at epoch {epoch} step {step}; preserving last completed checkpoint", flush=True)
                    break
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if device.type == "mps":
                    torch.mps.synchronize()
                elif device.type == "cuda":
                    torch.cuda.synchronize()
                bs = len(sel)
                epoch_lm_sum += lm_sum.item()
                epoch_lm_count += lm_count.item()
                epoch_kl_sum += kl_sum.item()
                epoch_kl_count += kl_count.item()
                count += bs
                global_step += 1
                logger.step(
                    epoch=epoch, step=step, global_step=global_step,
                    lm_loss=round(lm_loss.item(), 6), kl_loss=round(kl_loss.item(), 6),
                    loss=round(loss.item(), 6), lr=opt.param_groups[0]["lr"],
                    grad_scale=round(scaler.get_scale(), 2), grad_norm=round(float(grad_norm.item()), 5),
                    samples=bs, forward_devices=devices, elapsed_s=round(time.perf_counter() - started_at, 2),
                )
                if device.type == "cuda" and global_step % 25 == 0:
                    rows = query_gpu_stats()
                    gpu_rows.extend(rows)
                    log_gpu_stats(logger, rows, time.perf_counter() - started_at)

            if numerical_failure:
                logger.epoch(event="numerical_stop", epoch=epoch, step=step, last_completed_epoch=epoch - 1)
                break
            val_lm, val_kl, val_loss = evaluate(model, val_data, device, args.batch_size, args.beta, use_amp)
            scheduler.step(val_loss)
            completed_epoch = epoch
            is_best = val_loss < best_val - args.min_delta
            if is_best:
                best_val, best_epoch = val_loss, epoch
                save_checkpoint(run_dir / "best.pt", model, opt, scheduler, scaler, **checkpoint_state())
            epoch_s = time.perf_counter() - epoch_started
            epoch_lm = epoch_lm_sum / epoch_lm_count
            epoch_kl = epoch_kl_sum / epoch_kl_count
            epoch_loss = epoch_lm + args.beta * epoch_kl
            logger.epoch(
                epoch=epoch, train_loss=round(epoch_loss, 6),
                train_lm=round(epoch_lm, 6), train_kl=round(epoch_kl, 6),
                val_loss=round(val_loss, 6), val_lm=round(val_lm, 6), val_kl=round(val_kl, 6),
                epoch_s=round(epoch_s, 2), lr_after_scheduler=opt.param_groups[0]["lr"],
                is_best=is_best, best_val_so_far=round(best_val, 6) if is_best else None,
            )
            if device.type == "cuda":
                rows = query_gpu_stats()
                gpu_rows.extend(rows)
                log_gpu_stats(logger, rows, time.perf_counter() - started_at)
            print(
                f"epoch {epoch:2d}/{args.epochs} train {epoch_loss:.4f} val {val_loss:.4f} "
                f"lm {val_lm:.4f} kl {val_kl:.4f} {epoch_s:.1f}s{' *best*' if is_best else ''}",
                flush=True,
            )
            if epoch % args.checkpoint_every == 0:
                save_checkpoint(run_dir / "latest.pt", model, opt, scheduler, scaler, **checkpoint_state())
            if epoch - best_epoch >= args.patience:
                print(f"early stopping after {args.patience} non-improving epochs", flush=True)
                break

        if not numerical_failure:
            save_checkpoint(run_dir / "latest.pt", model, opt, scheduler, scaler, **checkpoint_state())
        segment = {
            "last_epoch": completed_epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "target_epoch": args.epochs,
            "elapsed_s": time.perf_counter() - started_at,
            "train_pairs": len(train_data),
            "val_pairs": len(val_data),
            "numerical_failure": numerical_failure,
        }
        (run_dir / "segment_metrics.json").write_text(json.dumps(segment, indent=2) + "\n")
        if not args.final_eval:
            logger.session(event="segment_complete", **segment)
            print(json.dumps(segment, indent=2), flush=True)
            return

        best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        base_model(model).load_state_dict(best_ckpt["model"])
        metrics = generation_metrics(
            base_model(model), tokenizer, set(train_data.smiles), device,
            args.generation_samples, run_dir / "generated_samples.csv",
        )
        metrics.update(segment)
        metrics["gpu_samples"] = gpu_rows
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        logger.session(event="complete", **metrics)
        print(json.dumps(metrics, indent=2), flush=True)
    except BaseException as exc:
        (run_dir / "error.json").write_text(json.dumps({"error": str(exc), "ts": datetime.now(UTC).isoformat()}, indent=2) + "\n")
        logger.session(event="error", error=str(exc), last_epoch=completed_epoch)
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
