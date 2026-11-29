"""Target-conditioned DeepDTAGen fine-tuning on KIBA."""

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

from deepdta.cache_identity import values_sha256
from deepdta.conditional_data import DeepDTAGenPairDataset
from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer
from deepdta.generation_metrics import canonical_set
from deepdta.metrics import concordance_index, rmse
from train_davis import RunLogger
from train_graphdta import log_gpu_stats, query_gpu_stats

UTC = timezone.utc  # noqa: UP017 - Python 3.10 compatibility
LOGS = Path("logs")


class ConditionalModule(nn.Module):
    def __init__(self, model: DeepDTAGenGenerative) -> None:
        super().__init__()
        self.model = model

    def forward(self, x, edge_index, batch, num_nodes, target, affinity, target_seq):
        return self.model(x, edge_index, batch, num_nodes, target, affinity, target_seq)


class ConditionalDataParallel(nn.DataParallel):
    """Partition whole graphs and split all graph-level tensors across GPUs."""

    def forward(self, x, edge_index, batch, num_nodes, target, affinity, target_seq):
        if not self.device_ids:
            return self.module(x, edge_index, batch, num_nodes, target, affinity, target_seq)
        num_graphs = target.size(0)
        if num_graphs < len(self.device_ids):
            return self.module(x, edge_index, batch, num_nodes, target, affinity, target_seq)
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
                    target[graph_ids].to(gpu),
                    affinity[graph_ids].to(gpu),
                    target_seq[graph_ids].to(gpu),
                )
            )
        inputs = tuple(scattered)
        kwargs = tuple({} for _ in self.device_ids)
        replicas = self.replicate(self.module, self.device_ids[: len(inputs)])
        outputs = self.parallel_apply(replicas, inputs, kwargs)
        prediction = self.gather([out[0] for out in outputs], self.output_device)
        lm_sum = self.gather([out[2] for out in outputs], self.output_device).sum()
        lm_count = self.gather([out[3] for out in outputs], self.output_device).sum()
        kl_sum = self.gather([out[4] for out in outputs], self.output_device).sum()
        kl_count = self.gather([out[5] for out in outputs], self.output_device).sum()
        return prediction, None, lm_sum, lm_count, kl_sum, kl_count


def base_model(model: nn.Module) -> DeepDTAGenGenerative:
    if isinstance(model, ConditionalDataParallel):
        return model.module.model
    if isinstance(model, ConditionalModule):
        return model.model
    return model


def unfreeze_parameters(core: DeepDTAGenGenerative, mode: str) -> None:
    for parameter in core.parameters():
        parameter.requires_grad_(False)
    if mode == "all":
        for parameter in core.parameters():
            parameter.requires_grad_(True)
        return
    if mode != "latent_decoder":
        raise ValueError(f"Unknown unfreeze mode: {mode}")
    modules = (core.cnn, core.fc, core.dencoder, core.decoder, core.word_pred, core.encoder.mean, core.encoder.var, core.encoder.cond)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    core.zz_seg_encoding.requires_grad_(True)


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


def resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def checkpoint_selection_score(val_loss: float, generation: dict | None, metric: str, novelty_weight: float) -> float:
    if metric == "mse":
        return val_loss
    if metric != "affinity_novelty" or generation is None:
        raise ValueError("Affinity/novelty selection requires generation metrics")
    return val_loss - novelty_weight * generation["novelty"]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residual = y_pred - y_true
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mse": float(np.mean(residual**2)),
        "rmse": rmse(y_true, y_pred),
        "ci": concordance_index(y_true, y_pred),
        "r2": float(1.0 - np.sum(residual**2) / sst) if sst else float("nan"),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


@torch.no_grad()
def evaluate(model, dataset: DeepDTAGenPairDataset, device: torch.device, batch_size: int, beta: float, use_amp: bool):
    model.eval()
    predictions, targets = [], []
    total_mse = total_lm_sum = total_lm_count = total_kl_sum = total_kl_count = 0.0
    count = 0
    devices_seen: set[int] = set()
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        x, edge_index, batch, num_nodes, target, affinity, target_seq = dataset.batch(indices, device=device)
        DeepDTAGenGenerative._forward_devices.clear()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            prediction, _, lm_sum, lm_count, kl_sum, kl_count = model(x, edge_index, batch, num_nodes, target, affinity, target_seq)
            mse_loss = nn.functional.mse_loss(prediction.squeeze(1), affinity)
        devices_seen.update(DeepDTAGenGenerative._forward_devices)
        bs = len(indices)
        total_mse += mse_loss.item() * bs
        total_lm_sum += lm_sum.item()
        total_lm_count += lm_count.item()
        total_kl_sum += kl_sum.item()
        total_kl_count += kl_count.item()
        count += bs
        predictions.append(prediction.squeeze(1).float().cpu().numpy())
        targets.append(affinity.float().cpu().numpy())
    if device.type == "cuda" and sorted(devices_seen) != [0, 1]:
        raise RuntimeError(f"Evaluation did not use both GPUs: {sorted(devices_seen)}")
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    metrics = regression_metrics(y_true, y_pred)
    metrics.update({"lm": total_lm_sum / total_lm_count, "kl": total_kl_sum / total_kl_count, "pairs": count})
    return metrics, y_pred, y_true, sorted(devices_seen)


@torch.no_grad()
def conditional_generation_metrics(model, tokenizer, dataset, train_smiles, device, output_path, num_samples=64, desired_affinity=11.5):
    indices = np.arange(min(num_samples, len(dataset)))
    x, edge_index, batch, num_nodes, target, _, _ = dataset.batch(indices, device=device)
    affinity = torch.full((len(indices),), desired_affinity, dtype=torch.float32, device=device)
    tokens = model.generate(x, edge_index, batch, num_nodes, target, affinity, random_sample=True, max_len=120)
    texts = tokenizer.get_text(tokens)
    train_set = canonical_set(train_smiles)
    rows = []
    for text in texts:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            rows.append({"smiles": text, "valid": False, "qed": float("nan"), "novel": False})
        else:
            smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            rows.append({"smiles": smiles, "valid": True, "qed": QED.qed(mol), "novel": smiles not in train_set})
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["smiles", "valid", "qed", "novel"])
        writer.writeheader()
        writer.writerows(rows)
    unique = {row["smiles"] for row in rows}
    valid_unique = {row["smiles"] for row in rows if row["valid"]}
    valid_count = sum(row["valid"] for row in rows)
    qeds = [row["qed"] for row in rows if row["valid"]]
    return {
        "samples": len(rows),
        "valid": valid_count,
        "validity": valid_count / len(rows),
        "unique": len(unique),
        "uniqueness": len(unique) / len(rows),
        "valid_unique": len(valid_unique),
        "valid_uniqueness": len(valid_unique) / valid_count if valid_count else 0.0,
        "novelty": sum(smiles not in train_set for smiles in valid_unique) / len(valid_unique) if valid_unique else 0.0,
        "mean_qed": float(np.mean(qeds)) if qeds else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/kiba_pilot"))
    parser.add_argument("--train-csv", type=Path, default=Path("train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("val.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("test.csv"))
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--affinity-checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--affinity-weight", type=float, default=1.0)
    parser.add_argument("--lm-weight", type=float, default=1.0)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--unfreeze-mode", choices=["all", "latent_decoder"], default="all")
    parser.add_argument("--selection-metric", choices=["mse", "affinity_novelty"], default="mse")
    parser.add_argument("--novelty-weight", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.002)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--generation-samples", type=int, default=64)
    parser.add_argument("--generation-every", type=int, default=5)
    parser.add_argument("--generation-affinity", type=float, default=11.5)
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
        raise RuntimeError("Conditional training on CUDA requires exactly two GPUs")
    if args.run_dir:
        run_dir = args.run_dir
        fresh = not (run_dir / "latest.pt").exists()
    elif args.resume:
        candidates = [path for path in LOGS.glob("*deepdtagen-kiba*") if (path / "latest.pt").exists()]
        if not candidates:
            raise FileNotFoundError("No resumable KIBA run found")
        run_dir, fresh = max(candidates), False
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_dir, fresh = LOGS / f"{stamp}-deepdtagen-kiba", True

    ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False) if not fresh else None
    if ckpt:
        args.limit = ckpt["config"].get("limit", args.limit)
        saved_affinity_checkpoint = ckpt["config"].get("affinity_checkpoint")
        args.affinity_checkpoint = Path(saved_affinity_checkpoint) if saved_affinity_checkpoint else None
        for key in ("train_csv", "val_csv", "test_csv"):
            saved = ckpt["config"].get(key)
            if saved is not None:
                setattr(args, key, Path(saved))
    tokenizer_path = args.tokenizer or args.checkpoint.parent / "tokenizer.pkl"
    tokenizer = load_tokenizer(tokenizer_path)
    cache_dir = args.cache_dir or (args.data_dir / "graph_cache")
    if args.final_eval and args.skip_test:
        raise ValueError("--final-eval requires a test split")
    cache_suffix = str(args.limit) if args.limit is not None else "full"
    train_data = DeepDTAGenPairDataset(args.data_dir / args.train_csv, tokenizer, cache_dir / f"train-{cache_suffix}.pt", limit=args.limit)
    val_data = DeepDTAGenPairDataset(args.data_dir / args.val_csv, tokenizer, cache_dir / f"val-{cache_suffix}.pt", limit=args.limit)
    test_data = None if args.skip_test else DeepDTAGenPairDataset(args.data_dir / args.test_csv, tokenizer, cache_dir / f"test-{cache_suffix}.pt", limit=args.limit)

    if ckpt:
        for key in ("batch_size", "lr", "weight_decay", "beta", "affinity_weight", "lm_weight", "freeze_epochs", "unfreeze_mode", "selection_metric", "novelty_weight", "patience", "min_delta", "generation_samples", "generation_every", "generation_affinity", "seed"):
            saved = ckpt["config"].get(key, getattr(args, key))
            if getattr(args, key) != saved:
                setattr(args, key, saved)
        expected = {
            "limit": args.limit,
            "train_csv_sha256": train_data.csv_sha256,
            "val_csv_sha256": val_data.csv_sha256,
            "tokenizer_sha256": train_data.tokenizer_sha256,
        }
        for key, value in expected.items():
            if ckpt["config"].get(key) != value:
                raise RuntimeError(f"Resume identity mismatch for {key}")
        saved_test_hash = ckpt["config"].get("test_csv_sha256")
        current_test_hash = test_data.csv_sha256 if test_data is not None else None
        if saved_test_hash is not None and saved_test_hash != current_test_hash:
            raise RuntimeError("Resume identity mismatch for test_csv_sha256")
        if (len(train_data), len(val_data)) != (ckpt["train_pairs"], ckpt["val_pairs"]):
            raise RuntimeError("Resume dataset size mismatch")
        if saved_test_hash is not None and test_data is not None and len(test_data) != ckpt.get("test_pairs"):
            raise RuntimeError("Resume test dataset size mismatch")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    core = DeepDTAGenGenerative(tokenizer, transformer_dropout=0.0 if device.type == "mps" else 0.1)
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    core.load_state_dict(initial.get("model", initial), strict=True)
    if args.affinity_checkpoint is not None:
        affinity_state = torch.load(args.affinity_checkpoint, map_location="cpu", weights_only=False)
        affinity_state = affinity_state.get("model", affinity_state)
        core.cnn.load_state_dict({key.removeprefix("cnn."): value for key, value in affinity_state.items() if key.startswith("cnn.")}, strict=True)
        core.fc.load_state_dict({key.removeprefix("fc."): value for key, value in affinity_state.items() if key.startswith("fc.")}, strict=True)
        print(f"Initialized protein CNN and affinity head from {args.affinity_checkpoint}", flush=True)
    if args.freeze_epochs > 0:
        for module in (core.encoder, core.cnn, core.dencoder, core.decoder, core.word_pred, core.word_embed):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    elif args.unfreeze_mode != "all":
        unfreeze_parameters(core, args.unfreeze_mode)
    module = ConditionalModule(core)
    if device.type == "cuda":
        model = ConditionalDataParallel(module.cuda(0), device_ids=[0, 1], output_device=0)
    else:
        model = module.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(args.seed)

    start_epoch, best_val, best_epoch = 1, float("inf"), 0
    best_score = float("inf")
    global_step = 0
    if ckpt:
        base_model(model).load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val, best_epoch = ckpt["best_val"], ckpt["best_epoch"]
        best_score = ckpt.get("best_score", best_val)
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
        "model": "DeepDTAGen conditional KIBA fine-tune",
        "data_dir": str(args.data_dir),
        "train_csv": str(args.train_csv),
        "val_csv": str(args.val_csv),
        "test_csv": None if args.skip_test else str(args.test_csv),
        "limit": args.limit,
        "train_csv_sha256": train_data.csv_sha256,
        "val_csv_sha256": val_data.csv_sha256,
        "test_csv_sha256": test_data.csv_sha256 if test_data is not None else None,
        "tokenizer_sha256": train_data.tokenizer_sha256,
        "train_drugs_sha256": values_sha256(row["compound_iso_smiles"] for row in train_data.rows),
        "train_targets_sha256": values_sha256(row["target_sequence"] for row in train_data.rows),
        "checkpoint": str(args.checkpoint),
        "affinity_checkpoint": str(args.affinity_checkpoint) if args.affinity_checkpoint is not None else None,
        "device": str(device),
        "data_parallel": [0, 1] if device.type == "cuda" else None,
        "amp": use_amp,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "beta": args.beta,
        "affinity_weight": args.affinity_weight,
        "lm_weight": args.lm_weight,
        "freeze_epochs": args.freeze_epochs,
        "unfreeze_mode": args.unfreeze_mode,
        "selection_metric": args.selection_metric,
        "novelty_weight": args.novelty_weight,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "generation_samples": args.generation_samples,
        "generation_every": args.generation_every,
        "generation_affinity": args.generation_affinity,
        "seed": args.seed,
        "vocab_size": len(tokenizer),
        "parameters": sum(p.numel() for p in core.parameters()),
        "trainable_parameters": sum(p.numel() for p in core.parameters() if p.requires_grad),
        "train_pairs": len(train_data),
        "val_pairs": len(val_data),
        "test_pairs": len(test_data) if test_data is not None else 0,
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
            "best_score": best_score,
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
            "test_pairs": len(test_data) if test_data is not None else 0,
        }

    train_smiles = {row["compound_iso_smiles"] for row in train_data.rows}
    if args.freeze_epochs and start_epoch > args.freeze_epochs:
        unfreeze_parameters(core, args.unfreeze_mode)

    previous_segment_path = run_dir / "segment_metrics.json"
    previous_segment = json.loads(previous_segment_path.read_text()) if previous_segment_path.exists() else {}

    try:
        last_generation = previous_segment.get("last_generation")
        numerical_failure = False
        for epoch in range(start_epoch, args.epochs + 1):
            if args.freeze_epochs and epoch == args.freeze_epochs + 1:
                unfreeze_parameters(core, args.unfreeze_mode)
                print(f"Unfroze {args.unfreeze_mode} parameters", flush=True)
            model.train()
            order = rng.permutation(len(train_data))
            epoch_mse = epoch_lm_sum = epoch_lm_count = epoch_kl_sum = epoch_kl_count = 0.0
            count = 0
            epoch_started = time.perf_counter()
            for step, start in enumerate(range(0, len(order), args.batch_size), start=1):
                sel = order[start : start + args.batch_size]
                selected = train_data.subset(sel)
                x, edge_index, batch, num_nodes, target, affinity, target_seq = selected.batch(np.arange(len(sel)), device=device)
                DeepDTAGenGenerative._forward_devices.clear()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    prediction, _, lm_sum, lm_count, kl_sum, kl_count = model(x, edge_index, batch, num_nodes, target, affinity, target_seq)
                    lm_loss = lm_sum / lm_count
                    kl_loss = kl_sum / kl_count
                    mse_loss = nn.functional.mse_loss(prediction.squeeze(1), affinity)
                    loss = args.affinity_weight * mse_loss + args.lm_weight * lm_loss + args.beta * kl_loss
                devices = sorted(set(DeepDTAGenGenerative._forward_devices))
                if device.type == "cuda" and devices != [0, 1]:
                    raise RuntimeError(f"Conditional batch did not use both GPUs: {devices}")
                if not torch.isfinite(loss).item():
                    global_step += 1
                    logger.step(
                        epoch=epoch, step=step, global_step=global_step,
                        mse=round(mse_loss.item(), 6), lm=round(lm_loss.item(), 6), kl=round(kl_loss.item(), 6),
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
                epoch_mse += mse_loss.item() * bs
                epoch_lm_sum += lm_sum.item()
                epoch_lm_count += lm_count.item()
                epoch_kl_sum += kl_sum.item()
                epoch_kl_count += kl_count.item()
                count += bs
                global_step += 1
                logger.step(
                    epoch=epoch, step=step, global_step=global_step,
                    mse=round(mse_loss.item(), 6), lm=round(lm_loss.item(), 6), kl=round(kl_loss.item(), 6),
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
            val_metrics, _, _, val_devices = evaluate(model, val_data, device, args.batch_size, args.beta, use_amp)
            val_loss = val_metrics["mse"]
            scheduler.step(val_loss)
            completed_epoch = epoch
            generation = None
            if args.selection_metric == "affinity_novelty":
                generation = conditional_generation_metrics(
                    base_model(model), tokenizer, val_data, train_smiles, device,
                    run_dir / f"generated_conditional_epoch_{epoch}.csv", args.generation_samples, args.generation_affinity,
                )
                last_generation = generation
                logger.epoch(event="conditional_generation", epoch=epoch, **generation)
            selection_score = checkpoint_selection_score(val_loss, generation, args.selection_metric, args.novelty_weight)
            is_best = selection_score < best_score - args.min_delta
            if is_best:
                best_val, best_score, best_epoch = val_loss, selection_score, epoch
                save_checkpoint(run_dir / "best.pt", model, opt, scheduler, scaler, **checkpoint_state())
            epoch_s = time.perf_counter() - epoch_started
            epoch_lm = epoch_lm_sum / epoch_lm_count
            epoch_kl = epoch_kl_sum / epoch_kl_count
            epoch_mse /= count
            epoch_total = args.affinity_weight * epoch_mse + args.lm_weight * epoch_lm + args.beta * epoch_kl
            logger.epoch(
                epoch=epoch, train_loss=round(epoch_total, 6),
                train_mse=round(epoch_mse, 6), train_lm=round(epoch_lm, 6), train_kl=round(epoch_kl, 6),
                val_loss=round(val_loss, 6), val_rmse=round(val_metrics["rmse"], 6), val_ci=round(val_metrics["ci"], 6),
                val_lm=round(val_metrics["lm"], 6), val_kl=round(val_metrics["kl"], 6),
                selection_metric=args.selection_metric, selection_score=round(selection_score, 6),
                epoch_s=round(epoch_s, 2), lr_after_scheduler=opt.param_groups[0]["lr"],
                is_best=is_best, best_val_so_far=round(best_val, 6) if is_best else None,
                val_forward_devices=val_devices,
            )
            novelty_text = f" novelty {generation['novelty']:.4f}" if generation is not None else ""
            print(
                f"epoch {epoch:2d}/{args.epochs} mse {val_loss:.4f} rmse {val_metrics['rmse']:.4f} "
                f"ci {val_metrics['ci']:.4f} lm {val_metrics['lm']:.4f}{novelty_text} {epoch_s:.1f}s{' *best*' if is_best else ''}",
                flush=True,
            )
            if epoch % args.checkpoint_every == 0:
                save_checkpoint(run_dir / "latest.pt", model, opt, scheduler, scaler, **checkpoint_state())
            if generation is None and args.generation_every and epoch % args.generation_every == 0:
                last_generation = conditional_generation_metrics(
                    base_model(model), tokenizer, val_data, train_smiles, device,
                    run_dir / f"generated_conditional_epoch_{epoch}.csv", args.generation_samples, args.generation_affinity,
                )
                logger.epoch(event="conditional_generation", epoch=epoch, **last_generation)
                print(f"generation: {json.dumps(last_generation)}", flush=True)
            if epoch - best_epoch >= args.patience:
                print(f"early stopping after {args.patience} non-improving epochs", flush=True)
                break

        if not numerical_failure:
            save_checkpoint(run_dir / "latest.pt", model, opt, scheduler, scaler, **checkpoint_state())
        segment = {
            "last_epoch": completed_epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "best_selection_score": best_score,
            "selection_metric": args.selection_metric,
            "target_epoch": args.epochs,
            "elapsed_s": time.perf_counter() - started_at,
            "train_pairs": len(train_data),
            "val_pairs": len(val_data),
            "last_generation": last_generation,
            "numerical_failure": numerical_failure,
        }
        (run_dir / "segment_metrics.json").write_text(json.dumps(segment, indent=2) + "\n")
        if not args.final_eval:
            logger.session(event="segment_complete", **segment)
            print(json.dumps(segment, indent=2), flush=True)
            return

        best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        base_model(model).load_state_dict(best_ckpt["model"])
        test_metrics, y_pred, y_true, test_devices = evaluate(model, test_data, device, args.batch_size, args.beta, use_amp)
        with (run_dir / "predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["compound_iso_smiles", "target_sequence", "affinity_true", "affinity_pred"])
            for row, true, pred in zip(test_data.rows, y_true, y_pred):
                writer.writerow([row["compound_iso_smiles"], row["target_sequence"], f"{true:.8f}", f"{pred:.8f}"])
        generation = conditional_generation_metrics(
            base_model(model), tokenizer, val_data, train_smiles, device,
            run_dir / "generated_conditional.csv", args.generation_samples, args.generation_affinity,
        )
        metrics = {**test_metrics, **segment, "test_csv_sha256": test_data.csv_sha256, "test_forward_devices": test_devices, "generation": generation, "gpu_samples": gpu_rows}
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
