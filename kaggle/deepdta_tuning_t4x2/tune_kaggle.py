#!/usr/bin/env python3
"""Learning-rate range test and ASHA tuning for DeepDTA on Kaggle GPU T4 x2.

The kernel first measures a stable learning-rate range, then runs 12 ASHA-style
trials through 12, 30, and 70 epoch rungs. Model selection uses validation loss
only; the official test fold is evaluated once for the selected checkpoint.
"""

from __future__ import annotations

import csv
import json
import math
import os
import pickle
import platform
import random
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from torch import nn

OUTPUT = Path(os.environ.get("DEEPDTA_OUTPUT", "/kaggle/working"))
LOGS = OUTPUT / "logs"
SEED = 42
MAX_SEQ_LEN = 1000
MAX_SMI_LEN = 100
EPOCHS = int(os.environ.get("DEEPDTA_EPOCHS", "100"))
PATIENCE = 10
CHECKPOINT_EVERY = 5
BATCH_CANDIDATES = (256, 512, 1024)
GPU_SAMPLE_SECONDS = 0.5

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_PROTEIN_TO_IDX = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
PROTEIN_VOCAB_SIZE = len(AMINO_ACIDS) + 1
SMILES_ALPHABET = "#%()+-./0123456789=@ABCDEFGHIKLMNOPRSTVXYZ\\[]abcdeghilnorst"
_SMILES_TO_IDX = {c: i + 2 for i, c in enumerate(SMILES_ALPHABET)}
SMILES_VOCAB_SIZE = len(SMILES_ALPHABET) + 2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def protein_tokens(sequences: list[str], max_len: int) -> torch.Tensor:
    rows = []
    for seq in sequences:
        ids = [_PROTEIN_TO_IDX.get(aa, 0) for aa in seq[:max_len]]
        ids += [0] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


def smiles_tokens(smiles_list: list[str], max_len: int) -> torch.Tensor:
    rows = []
    for smi in smiles_list:
        ids = [_SMILES_TO_IDX.get(c, 1) for c in smi[:max_len]]
        ids += [0] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


class DeepDTA(nn.Module):
    """Faithful PyTorch port of the original DeepDTA architecture."""

    # DataParallel runs replicas in threads. A class-level list lets the main
    # thread verify which CUDA devices actually executed forward passes.
    _forward_devices: ClassVar[list[int]] = []

    def __init__(
        self,
        protein_vocab_size: int = 21,
        smiles_vocab_size: int = 65,
        embed_dim: int = 128,
        num_filters: int = 32,
        protein_kernel_size: int = 8,
        smiles_kernel_size: int = 4,
        fc_hidden: tuple[int, int, int] = (1024, 1024, 512),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.protein_embedding = nn.Embedding(protein_vocab_size, embed_dim)
        self.protein_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, protein_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters * 2, protein_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters * 2, num_filters * 3, protein_kernel_size),
            nn.ReLU(),
        )
        self.smiles_embedding = nn.Embedding(smiles_vocab_size, embed_dim)
        self.smiles_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, smiles_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters * 2, smiles_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters * 2, num_filters * 3, smiles_kernel_size),
            nn.ReLU(),
        )
        concat_dim = num_filters * 3 * 2
        self.fc = nn.Sequential(
            nn.Linear(concat_dim, fc_hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden[0], fc_hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden[1], fc_hidden[2]),
            nn.ReLU(),
            nn.Linear(fc_hidden[2], 1),
        )

    def forward(self, protein: torch.Tensor, smiles: torch.Tensor) -> torch.Tensor:
        if protein.is_cuda:
            DeepDTA._forward_devices.append(torch.cuda.current_device())
        p = self.protein_embedding(protein).permute(0, 2, 1)
        p = self.protein_cnn(p).max(dim=2).values
        s = self.smiles_embedding(smiles).permute(0, 2, 1)
        s = self.smiles_cnn(s).max(dim=2).values
        return self.fc(torch.cat([s, p], dim=1))


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray, chunk: int = 512) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    num = den = 0.0
    for start in range(0, len(y_true), chunk):
        end = min(start + chunk, len(y_true))
        t_i, p_i = y_true[start:end, None], y_pred[start:end, None]
        t_j, p_j = y_true[None, :], y_pred[None, :]
        differ = t_i != t_j
        concordant = (t_i - t_j) * (p_i - p_j) > 0
        num += concordant[differ].sum() + 0.5 * ((p_i == p_j) & differ).sum()
        den += differ.sum()
    return float(num / den) if den else float("nan")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def locate_davis() -> Path:
    configured = os.environ.get("DAVIS_DIR")
    candidates = []
    if configured:
        candidates.append(Path(configured))
    candidates.extend(
        [
            Path("/kaggle/input/deepdta-davis"),
            Path("/kaggle/input/deepdta-davis-data"),
            Path("data/davis"),
        ]
    )
    candidates.extend(sorted(Path("/kaggle/input").glob("*davis*")))
    required = ["proteins.txt", "ligands_can.txt", "Y", "folds/train_fold_setting1.txt", "folds/test_fold_setting1.txt"]
    for path in candidates:
        if all((path / name).exists() for name in required):
            return path
    # Dataset mount names can vary by source/version. Find the data by content
    # rather than assuming the slug is also the top-level directory name.
    for root in (Path("/kaggle/input"), Path("/kaggle/src"), Path.cwd()):
        if root.exists():
            for proteins_file in sorted(root.rglob("proteins.txt")):
                path = proteins_file.parent
                if all((path / name).exists() for name in required):
                    return path
    input_root = Path("/kaggle/input")
    visible = [str(p) for p in sorted(input_root.rglob("*"))[:100]] if input_root.exists() else []
    raise FileNotFoundError(
        "Davis data not found. Checked: " + ", ".join(map(str, candidates))
        + "; visible input paths: " + repr(visible)
    )


def load_davis(data_dir: Path, fraction: float = 1.0, val_fraction: float = 0.10, seed: int = SEED) -> dict:
    proteins = json.loads((data_dir / "proteins.txt").read_text())
    ligands = json.loads((data_dir / "ligands_can.txt").read_text())
    Y = pickle.loads((data_dir / "Y").read_bytes(), encoding="latin1")
    Y = np.asarray(Y, dtype=np.float64)
    Y = 9.0 - np.log10(Y)

    protein_names = list(proteins.keys())
    drug_ids = list(ligands.keys())
    drugs = smiles_tokens([ligands[i] for i in drug_ids], MAX_SMI_LEN)
    prots = protein_tokens([proteins[p] for p in protein_names], MAX_SEQ_LEN)
    row_inds, col_inds = np.where(~np.isnan(Y))
    train_folds = json.loads((data_dir / "folds" / "train_fold_setting1.txt").read_text())
    test_inds = json.loads((data_dir / "folds" / "test_fold_setting1.txt").read_text())
    pool_inds = np.array([i for fold in train_folds for i in fold])

    rng = np.random.default_rng(seed)
    n_sampled = int(len(pool_inds) * fraction)
    sampled = rng.choice(pool_inds, size=n_sampled, replace=False)
    n_val = int(n_sampled * val_fraction)
    val_sel = rng.choice(n_sampled, size=n_val, replace=False)
    train_sel = np.setdiff1d(np.arange(n_sampled), val_sel)

    def pairs(inds: np.ndarray):
        return row_inds[inds], col_inds[inds]

    return {
        "Y": Y,
        "drugs": drugs,
        "prots": prots,
        "protein_names": protein_names,
        "drug_ids": drug_ids,
        "train": pairs(sampled[train_sel]),
        "val": pairs(sampled[val_sel]),
        "test": pairs(np.asarray(test_inds)),
    }


def batches(n: int, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


class RunLogger:
    def __init__(self, run_dir: Path, fresh: bool) -> None:
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        mode = "w" if fresh else "a"
        self._steps = (self.dir / "train.jsonl").open(mode, buffering=1)
        self._epochs = (self.dir / "epochs.jsonl").open(mode, buffering=1)
        self._sessions = (self.dir / "sessions.jsonl").open(mode, buffering=1)
        self._gpus = (self.dir / "gpu.jsonl").open(mode, buffering=1)
        self._gpu_lock = threading.Lock()

    @staticmethod
    def _write(handle, record: dict) -> None:
        handle.write(json.dumps(record) + "\n")

    def step(self, **record) -> None:
        self._write(self._steps, {"ts": utc_now(), **record})

    def epoch(self, **record) -> None:
        self._write(self._epochs, {"ts": utc_now(), **record})

    def session(self, **record) -> None:
        self._write(self._sessions, {"ts": utc_now(), **record})

    def gpu(self, **record) -> None:
        with self._gpu_lock:
            self._write(self._gpus, {"ts": utc_now(), **record})

    @staticmethod
    def json_file(name: str, obj: dict) -> None:
        Path(name).write_text(json.dumps(obj, indent=2) + "\n")

    def close(self) -> None:
        for handle in (self._steps, self._epochs, self._sessions, self._gpus):
            handle.close()


def query_nvidia_smi() -> list[dict]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "nvidia-smi failed")
    rows = []
    for line in proc.stdout.strip().splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        rows.append(
            {
                "index": int(fields[0]),
                "utilization_pct": int(float(fields[1])),
                "memory_used_mib": int(float(fields[2])),
                "power_w": float(fields[3]),
            }
        )
    return rows


class GpuMonitor(threading.Thread):
    """Sample both GPUs in the background without synchronizing training."""

    def __init__(self, logger: RunLogger, started_at: float) -> None:
        super().__init__(daemon=True)
        self.logger = logger
        self.started_at = started_at
        self._stop = threading.Event()
        self.samples = 0
        self.errors = 0
        self.max_util = {0: 0, 1: 0}
        self.max_memory = {0: 0, 1: 0}
        self.max_power = {0: 0.0, 1: 0.0}

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                rows = query_nvidia_smi()
                self.logger.gpu(elapsed_s=round(time.perf_counter() - self.started_at, 3), devices=rows)
                self.samples += 1
                for row in rows:
                    i = row["index"]
                    self.max_util[i] = max(self.max_util.get(i, 0), row["utilization_pct"])
                    self.max_memory[i] = max(self.max_memory.get(i, 0), row["memory_used_mib"])
                    self.max_power[i] = max(self.max_power.get(i, 0.0), row["power_w"])
            except Exception:
                self.errors += 1
            self._stop.wait(GPU_SAMPLE_SECONDS)

    def stop(self) -> dict:
        self._stop.set()
        self.join(timeout=8)
        return {
            "samples": self.samples,
            "query_errors": self.errors,
            "max_utilization_pct": self.max_util,
            "max_memory_used_mib": self.max_memory,
            "max_power_w": self.max_power,
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preflight() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to train without the requested GPUs.")
    count = torch.cuda.device_count()
    if count != 2:
        raise RuntimeError(f"Expected exactly 2 GPUs, but Kaggle exposed {count}. Refusing to train.")
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    if not all("T4" in name.upper() for name in names):
        raise RuntimeError(f"Expected two NVIDIA T4s, got {names}. Refusing to train on substitute hardware.")
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    info = {
        "cuda_version": torch.version.cuda,
        "device_count": count,
        "devices": [
            {
                "index": i,
                "name": names[i],
                "capability": list(torch.cuda.get_device_capability(i)),
                "total_memory_mib": round(torch.cuda.get_device_properties(i).total_memory / 2**20, 1),
            }
            for i in range(count)
        ],
    }
    print(json.dumps(info, indent=2), flush=True)
    return info


def underlying(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def make_parallel_model(dropout: float = 0.1) -> nn.DataParallel:
    model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE, dropout=dropout).cuda(0)
    return nn.DataParallel(model, device_ids=[0, 1], output_device=0)


def verify_dual_gpu(data: dict) -> dict:
    """Require evidence that both DataParallel replicas execute and allocate."""
    seed_everything(SEED)
    for i in range(2):
        torch.cuda.reset_peak_memory_stats(i)
    torch.cuda.empty_cache()
    baseline = [torch.cuda.memory_allocated(i) for i in range(2)]
    model = make_parallel_model()
    p = data["prots"][:8].cuda(0)
    s = data["drugs"][:8].cuda(0)
    y = torch.from_numpy(data["Y"][np.arange(8), np.arange(8)]).float().cuda(0)
    # The diagonal is only for this synthetic verification pass.
    DeepDTA._forward_devices.clear()
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(p, s).float().squeeze(1)
        loss = nn.functional.mse_loss(out, y)
    loss.backward()
    torch.cuda.synchronize()
    seen = sorted(set(DeepDTA._forward_devices))
    peak_alloc = [torch.cuda.max_memory_allocated(i) for i in range(2)]
    peak_reserved = [torch.cuda.max_memory_reserved(i) for i in range(2)]
    evidence = {
        "data_parallel_device_ids": list(model.device_ids),
        "forward_devices": seen,
        "forward_calls_per_device": {str(i): DeepDTA._forward_devices.count(i) for i in range(2)},
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_reserved,
        "verified": seen == [0, 1] and peak_alloc[1] > baseline[1],
    }
    del model, p, s, y, out, loss
    torch.cuda.empty_cache()
    if not evidence["verified"]:
        raise RuntimeError("Dual-GPU verification failed: " + json.dumps(evidence))
    print("DUAL-GPU VERIFIED: " + json.dumps(evidence), flush=True)
    return evidence


def benchmark_batch_size(data: dict, n_train: int) -> tuple[int, list[dict]]:
    """Time 256/512/1024 on both T4s and keep the best projected epoch time."""
    seed_everything(SEED)
    model = make_parallel_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    prots = data["prots"].cuda(0)
    drugs = data["drugs"].cuda(0)
    Y = torch.from_numpy(data["Y"]).float().cuda(0)
    d_idx, p_idx = data["train"]
    records = []
    for bs in BATCH_CANDIDATES:
        try:
            for i in range(2):
                torch.cuda.reset_peak_memory_stats(i)
            times = []
            for rep in range(4):  # one warm-up, three timed optimizer steps
                start = (rep * bs) % n_train
                sel = np.arange(start, min(start + bs, n_train))
                if len(sel) < bs:
                    sel = np.resize(sel, bs)
                p = prots[p_idx[sel]].cuda(0)
                s = drugs[d_idx[sel]].cuda(0)
                y = Y[d_idx[sel], p_idx[sel]]
                DeepDTA._forward_devices.clear()
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(p, s).float().squeeze(1)
                    loss = nn.functional.mse_loss(out, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                if rep:
                    times.append(time.perf_counter() - t0)
            median_s = float(np.median(times))
            records.append(
                {
                    "batch_size": bs,
                    "samples_per_gpu": bs // 2,
                    "median_step_s": round(median_s, 6),
                    "projected_train_epoch_s": round(median_s * math.ceil(n_train / bs), 3),
                    "peak_allocated_mib": [round(torch.cuda.max_memory_allocated(i) / 2**20, 1) for i in range(2)],
                }
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            records.append({"batch_size": bs, "out_of_memory": True})
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    valid = [row for row in records if "projected_train_epoch_s" in row]
    if not valid:
        raise RuntimeError("No batch size fit in GPU memory.")
    selected = min(valid, key=lambda row: (row["projected_train_epoch_s"], -row["batch_size"]))["batch_size"]
    print("BATCH BENCHMARK: " + json.dumps(records), flush=True)
    print(f"SELECTED BATCH SIZE: {selected}", flush=True)
    del model, opt, scaler, prots, drugs, Y
    torch.cuda.empty_cache()
    return selected, records


def resolve_run(resume: bool) -> tuple[Path, bool, dict | None]:
    if resume:
        candidates = [d for d in LOGS.glob("*deepdta-*") if (d / "latest.pt").exists()]
        if not candidates:
            raise FileNotFoundError(f"No resumable run under {LOGS}")
        run_dir = sorted(candidates)[-1]
        ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
        return run_dir, False, ckpt
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return LOGS / f"{stamp}-deepdta-davis100pct", True, None


def save_checkpoint(path: Path, model, opt, scaler, **state) -> None:
    payload = {
        "model": underlying(model).state_dict(),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict(),
        **state,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, data: dict, idx, batch_size: int) -> tuple[float, float, float, int, np.ndarray, np.ndarray, list[int]]:
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total_loss = 0.0
    preds, trues = [], []
    d_idx, p_idx = idx
    prots, drugs = data["prots_gpu"], data["drugs_gpu"]
    Y_gpu = data["Y_gpu"]
    devices_seen: set[int] = set()
    for start in range(0, len(d_idx), batch_size):
        sl = slice(start, start + batch_size)
        p = prots[p_idx[sl]]
        s = drugs[d_idx[sl]]
        y = Y_gpu[d_idx[sl], p_idx[sl]]
        DeepDTA._forward_devices.clear()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(p, s).float().squeeze(1)
        total_loss += loss_fn(out, y).item()
        devices_seen.update(DeepDTA._forward_devices)
        preds.append(out.cpu().numpy())
        trues.append(data["Y"][d_idx[sl], p_idx[sl]])
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    return total_loss / len(y_true), rmse(y_true, y_pred), concordance_index(y_true, y_pred), len(y_true), y_pred, y_true, sorted(devices_seen)


def write_predictions(path: Path, data: dict, idx, y_pred: np.ndarray) -> None:
    d_idx, p_idx = idx
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["drug_id", "protein_id", "pKd_true", "pKd_pred"])
        for d, p, pred in zip(d_idx, p_idx, y_pred):
            writer.writerow([data["drug_ids"][d], data["protein_names"][p], f"{data['Y'][d, p]:.6f}", f"{pred:.6f}"])


def _legacy_single_run_main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        gpu_info = preflight()
    except Exception as exc:
        (OUTPUT / "preflight_error.json").write_text(json.dumps({"error": str(exc), "ts": utc_now()}, indent=2) + "\n")
        raise

    input_root = Path("/kaggle/input")
    print(
        "Kaggle input entries: "
        + repr([str(p) for p in sorted(input_root.iterdir())] if input_root.exists() else "<missing>"),
        flush=True,
    )
    data_dir = locate_davis()
    print(f"Davis data: {data_dir}", flush=True)
    data = load_davis(data_dir)
    n_train, n_val = len(data["train"][0]), len(data["val"][0])
    n_test = len(data["test"][0])
    print(f"train/val/test pairs: {n_train} / {n_val} / {n_test}", flush=True)

    resume = os.environ.get("DEEPDTA_RESUME", "0") == "1"
    run_dir, fresh, ckpt = resolve_run(resume)
    logger = RunLogger(run_dir, fresh=fresh)
    monitor = None
    completed_epoch = 0
    model = opt = scaler = None
    started_at = time.perf_counter()

    try:
        verification = verify_dual_gpu(data)
        logger.json_file(str(run_dir / "dual_gpu_verification.json"), verification)
        if ckpt is not None:
            batch_size = int(ckpt["args"]["batch_size"])
            benchmark = ckpt.get("batch_benchmark", [])
            print(f"Resuming with saved batch size {batch_size}", flush=True)
        else:
            batch_size, benchmark = benchmark_batch_size(data, n_train)

        seed_everything(SEED)
        model = make_parallel_model()
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        loss_fn = nn.MSELoss()
        rng = np.random.default_rng(SEED)
        data["prots_gpu"] = data["prots"].cuda(0)
        data["drugs_gpu"] = data["drugs"].cuda(0)
        data["Y_gpu"] = torch.from_numpy(data["Y"]).float().cuda(0)

        start_epoch, best_val, best_epoch = 1, float("inf"), 0
        samples_seen = global_step = 0
        if ckpt is not None:
            underlying(model).load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            completed_epoch = int(ckpt["epoch"])
            start_epoch = completed_epoch + 1
            best_val, best_epoch = float(ckpt["best_val"]), int(ckpt["best_epoch"])
            samples_seen, global_step = int(ckpt["samples_seen"]), int(ckpt["global_step"])
            rng.bit_generator.state = ckpt["batch_rng"]
            torch.set_rng_state(ckpt["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng"]])
            random.setstate(ckpt["python_rng"])
            np.random.set_state(ckpt["numpy_rng"])

        config = {
            "run_name": run_dir.name,
            "started_utc": utc_now(),
            "resumed": resume,
            "data_dir": str(data_dir),
            "device": "cuda:0,cuda:1",
            "parallelism": "torch.nn.DataParallel",
            "device_ids": [0, 1],
            "amp_dtype": "float16",
            "fraction": 1.0,
            "val_fraction": 0.10,
            "epochs": EPOCHS,
            "batch_size": batch_size,
            "lr": 1e-3,
            "patience": PATIENCE,
            "checkpoint_every": CHECKPOINT_EVERY,
            "seed": SEED,
            "max_seq_len": MAX_SEQ_LEN,
            "max_smi_len": MAX_SMI_LEN,
            "parameters": n_params,
            "train_pairs": n_train,
            "val_pairs": n_val,
            "test_pairs": n_test,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
            "gpus": gpu_info,
            "batch_benchmark": benchmark,
        }
        if fresh:
            (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

        logger.session(event="start", resumed_from_epoch=completed_epoch, target_epoch=EPOCHS, batch_size=batch_size)
        print(f"run dir: {run_dir}", flush=True)
        print(f"parameters: {n_params:,}", flush=True)
        print(f"batches/epoch: {math.ceil(n_train / batch_size)}; samples/GPU: {batch_size // 2}", flush=True)
        monitor = GpuMonitor(logger, started_at)
        monitor.start()

        def checkpoint_state() -> dict:
            return {
                "epoch": completed_epoch,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "samples_seen": samples_seen,
                "global_step": global_step,
                "batch_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "args": config,
                "train_pairs": n_train,
                "val_pairs": n_val,
                "batch_benchmark": benchmark,
            }

        epoch = completed_epoch
        for epoch in range(start_epoch, EPOCHS + 1):
            model.train()
            epoch_loss, n_seen = 0.0, 0
            epoch_started = time.perf_counter()
            for step, sel in enumerate(batches(n_train, batch_size, rng), start=1):
                d_sel, p_sel = data["train"][0][sel], data["train"][1][sel]
                p = data["prots_gpu"][p_sel]
                s = data["drugs_gpu"][d_sel]
                y = data["Y_gpu"][d_sel, p_sel]
                DeepDTA._forward_devices.clear()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(p, s).float().squeeze(1)
                    loss = loss_fn(out, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                step_s = time.perf_counter() - t0
                forward_devices = sorted(set(DeepDTA._forward_devices))
                if step == 1:
                    if forward_devices != [0, 1]:
                        raise RuntimeError(f"Training batch did not use both GPUs: {forward_devices}")
                    first_batch = {
                        "epoch": epoch,
                        "step": step,
                        "batch_size": len(sel),
                        "forward_devices": forward_devices,
                        "forward_calls_per_device": {str(i): DeepDTA._forward_devices.count(i) for i in range(2)},
                        "allocated_mib": [round(torch.cuda.memory_allocated(i) / 2**20, 1) for i in range(2)],
                    }
                    (run_dir / "first_batch_gpu_evidence.json").write_text(json.dumps(first_batch, indent=2) + "\n")
                    print("FIRST TRAINING BATCH: " + json.dumps(first_batch), flush=True)

                bs = len(sel)
                epoch_loss += loss.item() * bs
                n_seen += bs
                samples_seen += bs
                global_step += 1
                logger.step(
                    epoch=epoch,
                    step=step,
                    global_step=global_step,
                    loss=round(loss.item(), 6),
                    lr=opt.param_groups[0]["lr"],
                    grad_scale=round(scaler.get_scale(), 2),
                    step_ms=round(step_s * 1000, 2),
                    samples=bs,
                    samples_per_gpu=math.ceil(bs / 2),
                    forward_devices=forward_devices,
                    samples_seen=samples_seen,
                    elapsed_s=round(time.perf_counter() - started_at, 2),
                )

            train_loss = epoch_loss / n_seen
            val_loss, val_rmse, val_ci, _, _, _, val_devices = evaluate(model, data, data["val"], batch_size)
            if val_devices != [0, 1]:
                raise RuntimeError(f"Validation did not use both GPUs: {val_devices}")
            epoch_s = time.perf_counter() - epoch_started
            completed_epoch = epoch
            is_best = val_loss < best_val
            if is_best:
                best_val, best_epoch = val_loss, epoch
                save_checkpoint(run_dir / "best.pt", model, opt, scaler, **checkpoint_state())
            logger.epoch(
                epoch=epoch,
                train_loss=round(train_loss, 6),
                val_loss=round(val_loss, 6),
                val_rmse=round(val_rmse, 6),
                val_ci=round(val_ci, 6),
                epoch_s=round(epoch_s, 2),
                val_forward_devices=val_devices,
                is_best=is_best,
                best_val_so_far=round(best_val, 6) if is_best else None,
            )
            remaining = EPOCHS - epoch
            eta_min = epoch_s * remaining / 60
            print(
                f"epoch {epoch:3d}/{EPOCHS} train {train_loss:.4f} val {val_loss:.4f} "
                f"rmse {val_rmse:.4f} ci {val_ci:.4f} {epoch_s:.2f}s ETA {eta_min:.1f}m"
                f"{' *best*' if is_best else ''}",
                flush=True,
            )
            if epoch % CHECKPOINT_EVERY == 0:
                save_checkpoint(run_dir / "latest.pt", model, opt, scaler, **checkpoint_state())
            if epoch - best_epoch >= PATIENCE:
                print(f"early stopping: no improvement for {PATIENCE} epochs", flush=True)
                break

        save_checkpoint(run_dir / "latest.pt", model, opt, scaler, **checkpoint_state())
        logger.session(event="train_end", last_epoch=completed_epoch, best_epoch=best_epoch, best_val=best_val)
        monitor_stats = monitor.stop()
        monitor = None

        best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        underlying(model).load_state_dict(best_ckpt["model"])
        test_loss, test_rmse, test_ci, n_test, y_pred, y_true, test_devices = evaluate(model, data, data["test"], batch_size)
        if test_devices != [0, 1]:
            raise RuntimeError(f"Test evaluation did not use both GPUs: {test_devices}")
        write_predictions(run_dir / "predictions.csv", data, data["test"], y_pred)
        session_s = time.perf_counter() - started_at
        gpu_summary = {
            "dual_gpu_verified": verification["verified"],
            "data_parallel_device_ids": verification["data_parallel_device_ids"],
            "verification_forward_devices": verification["forward_devices"],
            "validation_forward_devices": val_devices,
            "test_forward_devices": test_devices,
            "monitor": monitor_stats,
            "selected_batch_size": batch_size,
            "samples_per_gpu": batch_size // 2,
        }
        logger.json_file(str(run_dir / "gpu_summary.json"), gpu_summary)
        metrics = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "last_epoch": completed_epoch,
            "test_pairs": n_test,
            "test_loss": test_loss,
            "test_rmse_pKd": test_rmse,
            "test_ci": test_ci,
            "session_s": session_s,
            "batch_size": batch_size,
            "amp": "float16",
            "gpus": gpu_info,
        }
        logger.json_file(str(run_dir / "metrics.json"), metrics)
        summary = (
            f"run dir: {run_dir}\n"
            f"last epoch: {completed_epoch} / {EPOCHS}\n"
            f"best epoch: {best_epoch} (val_loss {best_val:.6f})\n"
            f"session time: {session_s:.1f}s ({session_s / 60:.2f} min)\n"
            f"train/val/test: {n_train} / {n_val} / {n_test}\n"
            f"batch size: {batch_size} ({batch_size // 2} per T4)\n"
            f"GPUs used in train/val/test: [0, 1] / {val_devices} / {test_devices}\n"
            f"GPU 0 max utilization: {monitor_stats['max_utilization_pct'].get(0)}%\n"
            f"GPU 1 max utilization: {monitor_stats['max_utilization_pct'].get(1)}%\n"
            f"--- test fold (best.pt) ---\n"
            f"test loss: {test_loss:.6f}\n"
            f"test RMSE: {test_rmse:.6f}\n"
            f"test CI: {test_ci:.6f}\n"
        )
        (run_dir / "summary.txt").write_text(summary)
        logger.session(event="complete", last_epoch=completed_epoch, session_s=round(session_s, 2), test_ci=test_ci, test_rmse=test_rmse)
        print("\n" + summary, flush=True)
    except BaseException as exc:
        if model is not None and opt is not None and scaler is not None and completed_epoch > 0:
            try:
                save_checkpoint(run_dir / "latest.pt", model, opt, scaler, **checkpoint_state())
            except Exception:
                pass
        (run_dir / "error.json").write_text(
            json.dumps({"error": str(exc), "traceback": traceback.format_exc(), "ts": utc_now()}, indent=2) + "\n"
        )
        logger.session(event="error", error=str(exc), last_epoch=completed_epoch)
        raise
    finally:
        if monitor is not None:
            monitor.stop()
        logger.close()


TUNING_ROOT = OUTPUT / "tuning"
MIN_DELTA = 0.002
EARLY_STOP_PATIENCE = 8
RUNG_EPOCHS = (12, 30, 70)
PROMOTION_COUNTS = (4, 2)
LR_TEST_STEPS = 120
LR_TEST_BATCH = 256
BOOTSTRAP_SAMPLES = 1000


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def make_lr_candidates(anchor: float) -> list[float]:
    anchor = min(max(float(anchor), 1e-5), 1e-3)
    values = [anchor / 3.0, anchor, min(1e-3, anchor * 3.0), anchor / 10.0, 1e-4, 3e-4]
    candidates = sorted({round(v, 8) for v in values if 1e-5 <= v <= 1e-3})
    if len(candidates) < 3:
        raise RuntimeError(f"Could not derive three LR candidates from anchor {anchor}: {candidates}")
    # Keep the anchor and its lower/upper neighbours rather than unrelated extras.
    if anchor in candidates:
        chosen = [anchor]
        lower = [v for v in candidates if v < anchor]
        upper = [v for v in candidates if v > anchor]
        if lower:
            chosen.append(max(lower))
        if upper:
            chosen.append(min(upper))
        for value in sorted(candidates, reverse=True):
            if len(chosen) >= 3:
                break
            if value not in chosen:
                chosen.append(value)
        candidates = sorted(set(chosen))
    else:
        candidates = candidates[:3]
    if len(candidates) != 3:
        raise RuntimeError(f"Could not derive exactly three LR candidates from {anchor}: {candidates}")
    return candidates


def plot_lr_range(records: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["lr"] for r in records]
    ys = [r["smoothed_loss"] for r in records]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, ys, marker=".", markersize=3)
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Smoothed training loss")
    ax.set_title("DeepDTA learning-rate range test")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_lr_range_test(data: dict, logger: RunLogger) -> dict:
    """Exponential LR sweep on the training split only."""
    run_dir = TUNING_ROOT / "lr_range_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    model = make_parallel_model(dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.0)
    d_idx, p_idx = data["train"]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(d_idx))
    cursor = 0
    records: list[dict] = []
    smoothed = None
    best_raw = float("inf")
    stop_reason = "completed"
    started = time.perf_counter()
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    try:
        for step in range(LR_TEST_STEPS):
            if cursor + LR_TEST_BATCH > len(order):
                order = rng.permutation(len(order))
                cursor = 0
            sel = order[cursor : cursor + LR_TEST_BATCH]
            cursor += LR_TEST_BATCH
            lr = 1e-5 * (1e-2 / 1e-5) ** (step / (LR_TEST_STEPS - 1))
            for group in opt.param_groups:
                group["lr"] = lr

            p = data["prots_gpu"][p_idx[sel]]
            s = data["drugs_gpu"][d_idx[sel]]
            y = data["Y_gpu"][d_idx[sel], p_idx[sel]]
            DeepDTA._forward_devices.clear()
            model.train()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(p, s).float().squeeze(1)
            loss = nn.functional.mse_loss(out, y)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            step_s = time.perf_counter() - t0
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                stop_reason = "non_finite_loss"
            smoothed = loss_value if smoothed is None else 0.95 * smoothed + 0.05 * loss_value
            best_raw = min(best_raw, loss_value)
            devices = sorted(set(DeepDTA._forward_devices))
            if devices != [0, 1]:
                raise RuntimeError(f"LR test step did not use both GPUs: {devices}")
            record = {
                "step": step + 1,
                "lr": lr,
                "loss": loss_value,
                "smoothed_loss": float(smoothed),
                "grad_norm": float(grad_norm.item()),
                "step_ms": round(step_s * 1000, 2),
                "forward_devices": devices,
            }
            records.append(record)
            logger.step(phase="lr_range_test", **record)
            if stop_reason == "non_finite_loss" or (step >= 10 and loss_value > best_raw * 3.0):
                stop_reason = "non_finite_loss" if stop_reason == "non_finite_loss" else "loss_spike"
                break

        if len(records) < 20:
            raise RuntimeError(f"LR range test stopped too early: {len(records)} steps")
        min_idx = min(range(len(records)), key=lambda i: records[i]["smoothed_loss"])
        anchor = records[min_idx]["lr"]
        candidates = make_lr_candidates(anchor)
        summary = {
            "steps": len(records),
            "stop_reason": stop_reason,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "batch_size": LR_TEST_BATCH,
            "precision": "float32",
            "start_lr": 1e-5,
            "end_lr_requested": 1e-2,
            "minimum_smoothed_loss": records[min_idx]["smoothed_loss"],
            "minimum_smoothed_step": records[min_idx]["step"],
            "anchor_lr": anchor,
            "candidate_lrs": candidates,
            "both_gpus_every_step": all(r["forward_devices"] == [0, 1] for r in records),
        }
        with (run_dir / "lr_range_test.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        write_json(run_dir / "summary.json", summary)
        plot_lr_range(records, run_dir / "lr_range_test.png")
        logger.session(event="lr_range_complete", **summary)
        print("LR RANGE TEST: " + json.dumps(summary), flush=True)
        return summary
    finally:
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        del model, opt
        torch.cuda.empty_cache()


def build_trial_configs(lr_candidates: list[float]) -> list[dict]:
    if len(lr_candidates) != 3:
        raise RuntimeError(f"Expected exactly 3 LR candidates, got {lr_candidates}")
    rng = np.random.default_rng(SEED)
    lrs = list(lr_candidates) * 4
    batches = [128, 256, 512] * 4
    rng.shuffle(lrs)
    rng.shuffle(batches)
    configs = []
    for i, (lr, batch_size) in enumerate(zip(lrs, batches), start=1):
        configs.append(
            {
                "trial_id": f"trial_{i:03d}",
                "lr": float(lr),
                "batch_size": int(batch_size),
                "weight_decay": float(rng.choice([0.0, 1e-5, 1e-4])),
                "dropout": 0.1,
                "optimizer": "AdamW",
                "schedule": "ReduceLROnPlateau",
                "schedule_factor": 0.5,
                "schedule_patience": 3,
                "min_lr": 1e-5,
                "min_delta": MIN_DELTA,
                "early_stop_patience": EARLY_STOP_PATIENCE,
                "rung_epochs": list(RUNG_EPOCHS),
                "seed": SEED,
            }
        )
    return configs


def run_trial_segment(data: dict, cfg: dict, target_epoch: int, global_best: dict) -> dict:
    """Train or resume one trial to a rung boundary."""
    trial_dir = TUNING_ROOT / "trials" / cfg["trial_id"]
    trial_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = trial_dir / "latest.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.exists() else None
    logger = RunLogger(trial_dir, fresh=ckpt is None)

    try:
        if ckpt is not None:
            for key in ("lr", "batch_size", "weight_decay", "dropout", "seed"):
                if ckpt["args"].get(key) != cfg[key]:
                    raise RuntimeError(f"Resume config mismatch for {cfg['trial_id']}: {key}")
        seed_everything(cfg["seed"])
        model = make_parallel_model(dropout=cfg["dropout"])
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=cfg["schedule_factor"], patience=cfg["schedule_patience"],
            min_lr=cfg["min_lr"], threshold=0.0,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        rng = np.random.default_rng(cfg["seed"])
        completed_epoch = 0
        best_val, best_epoch = float("inf"), 0
        best_rmse = best_ci = None
        steps_seen = both_gpu_steps = 0

        if ckpt is not None:
            underlying(model).load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            completed_epoch = int(ckpt["epoch"])
            best_val, best_epoch = float(ckpt["best_val"]), int(ckpt["best_epoch"])
            best_rmse, best_ci = ckpt.get("best_rmse"), ckpt.get("best_ci")
            steps_seen, both_gpu_steps = int(ckpt["steps_seen"]), int(ckpt["both_gpu_steps"])
            rng.bit_generator.state = ckpt["batch_rng"]
            torch.set_rng_state(ckpt["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng"]])
            random.setstate(ckpt["python_rng"])
            np.random.set_state(ckpt["numpy_rng"])
        else:
            write_json(trial_dir / "config.json", cfg)

        if completed_epoch >= target_epoch:
            record = json.loads((trial_dir / "metrics.json").read_text())
            logger.session(event="rung_already_complete", target_epoch=target_epoch)
            return record

        def checkpoint_state() -> dict:
            return {
                "epoch": completed_epoch,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "best_rmse": best_rmse,
                "best_ci": best_ci,
                "steps_seen": steps_seen,
                "both_gpu_steps": both_gpu_steps,
                "batch_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "scheduler": scheduler.state_dict(),
                "args": cfg,
                "train_pairs": len(data["train"][0]),
                "val_pairs": len(data["val"][0]),
            }

        n_train = len(data["train"][0])
        d_idx, p_idx = data["train"]
        loss_fn = nn.MSELoss()
        stop_reason = "rung_complete"
        logger.session(event="rung_start", target_epoch=target_epoch, resumed_from_epoch=completed_epoch)
        print(
            f"{cfg['trial_id']} -> epoch {target_epoch}: lr={cfg['lr']:.2g}, "
            f"batch={cfg['batch_size']}, wd={cfg['weight_decay']:.2g}",
            flush=True,
        )

        try:
            for epoch in range(completed_epoch + 1, target_epoch + 1):
                model.train()
                epoch_loss, n_seen = 0.0, 0
                epoch_started = time.perf_counter()
                for step, sel in enumerate(batches(n_train, cfg["batch_size"], rng), start=1):
                    d_sel, p_sel = d_idx[sel], p_idx[sel]
                    p = data["prots_gpu"][p_sel]
                    s = data["drugs_gpu"][d_sel]
                    y = data["Y_gpu"][d_sel, p_sel]
                    DeepDTA._forward_devices.clear()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        out = model(p, s).float().squeeze(1)
                        loss = loss_fn(out, y)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    torch.cuda.synchronize()
                    step_s = time.perf_counter() - t0
                    devices = sorted(set(DeepDTA._forward_devices))
                    if devices != [0, 1]:
                        raise RuntimeError(f"{cfg['trial_id']} epoch {epoch} step {step} used {devices}")
                    bs = len(sel)
                    epoch_loss += loss.item() * bs
                    n_seen += bs
                    steps_seen += 1
                    both_gpu_steps += 1
                    logger.step(
                        phase="asha_trial", epoch=epoch, step=step, loss=round(loss.item(), 6),
                        lr=opt.param_groups[0]["lr"], grad_scale=round(scaler.get_scale(), 2),
                        grad_norm=round(float(grad_norm.item()), 5), step_ms=round(step_s * 1000, 2),
                        samples=bs, forward_devices=devices,
                    )

                train_loss = epoch_loss / n_seen
                val_loss, val_rmse, val_ci, _, _, _, val_devices = evaluate(
                    model, data, data["val"], cfg["batch_size"]
                )
                if val_devices != [0, 1]:
                    raise RuntimeError(f"Validation used {val_devices}")
                scheduler.step(val_loss)
                completed_epoch = epoch
                is_best = val_loss < best_val - MIN_DELTA
                if is_best:
                    best_val, best_epoch = val_loss, epoch
                    best_rmse, best_ci = val_rmse, val_ci
                    if val_loss < global_best["val_loss"] - MIN_DELTA:
                        save_checkpoint(TUNING_ROOT / "overall_best.pt", model, opt, scaler, **checkpoint_state())
                        global_best.clear()
                        global_best.update(
                            {
                                "trial_id": cfg["trial_id"],
                                "config": cfg,
                                "epoch": epoch,
                                "val_loss": val_loss,
                                "val_rmse": val_rmse,
                                "val_ci": val_ci,
                                "updated_utc": utc_now(),
                            }
                        )
                        write_json(TUNING_ROOT / "global_best.json", global_best)

                epoch_s = time.perf_counter() - epoch_started
                logger.epoch(
                    epoch=epoch, train_loss=round(train_loss, 6), val_loss=round(val_loss, 6),
                    val_rmse=round(val_rmse, 6), val_ci=round(val_ci, 6), epoch_s=round(epoch_s, 2),
                    lr_after_scheduler=opt.param_groups[0]["lr"], is_best=is_best,
                    best_val_so_far=round(best_val, 6) if is_best else None,
                    val_forward_devices=val_devices,
                )
                print(
                    f"{cfg['trial_id']} epoch {epoch:2d}/{target_epoch} train {train_loss:.4f} "
                    f"val {val_loss:.4f} rmse {val_rmse:.4f} ci {val_ci:.4f} "
                    f"lr {opt.param_groups[0]['lr']:.2g} {epoch_s:.1f}s{' *best*' if is_best else ''}",
                    flush=True,
                )
                if epoch % 5 == 0:
                    save_checkpoint(ckpt_path, model, opt, scaler, **checkpoint_state())
                if epoch - best_epoch >= EARLY_STOP_PATIENCE:
                    stop_reason = "early_stopping"
                    print(f"{cfg['trial_id']}: early stopping after {EARLY_STOP_PATIENCE} non-improving epochs", flush=True)
                    break

            save_checkpoint(ckpt_path, model, opt, scaler, **checkpoint_state())
            record = {
                "trial_id": cfg["trial_id"],
                "config": cfg,
                "last_epoch": completed_epoch,
                "target_epoch": target_epoch,
                "reached_target": completed_epoch >= target_epoch,
                "stop_reason": stop_reason,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "best_val_rmse": best_rmse,
                "best_val_ci": best_ci,
                "steps_seen": steps_seen,
                "both_gpu_steps": both_gpu_steps,
                "both_gpus_every_step": steps_seen == both_gpu_steps,
            }
            write_json(trial_dir / "metrics.json", record)
            logger.session(event="rung_end", **record)
            return record
        except BaseException as exc:
            save_checkpoint(ckpt_path, model, opt, scaler, **checkpoint_state())
            logger.session(event="rung_error", error=str(exc), last_epoch=completed_epoch)
            raise
    finally:
        logger.close()
        torch.cuda.empty_cache()


def write_tuning_results(state: dict) -> None:
    fields = [
        "trial_id", "lr", "batch_size", "weight_decay", "last_epoch", "best_epoch",
        "best_val_loss", "best_val_rmse", "best_val_ci", "stop_reason", "both_gpus_every_step",
    ]
    with (TUNING_ROOT / "tuning_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cfg in state["configs"]:
            record = state["records"].get(cfg["trial_id"])
            if record is None:
                continue
            row = {
                "trial_id": record["trial_id"],
                "lr": record["config"]["lr"],
                "batch_size": record["config"]["batch_size"],
                "weight_decay": record["config"]["weight_decay"],
                "last_epoch": record["last_epoch"],
                "best_epoch": record["best_epoch"],
                "best_val_loss": record["best_val_loss"],
                "best_val_rmse": record["best_val_rmse"],
                "best_val_ci": record["best_val_ci"],
                "stop_reason": record["stop_reason"],
                "both_gpus_every_step": record["both_gpus_every_step"],
            }
            writer.writerow(row)


def save_tuning_state(state: dict) -> None:
    write_json(TUNING_ROOT / "tuning_state.json", state)
    write_tuning_results(state)


def run_asha(data: dict, state: dict, global_best: dict) -> list[str]:
    configs = {cfg["trial_id"]: cfg for cfg in state["configs"]}
    for rung_idx, target_epoch in enumerate(RUNG_EPOCHS):
        if rung_idx < state["current_rung"]:
            continue
        active = list(configs) if rung_idx == 0 else state["promotions"][str(rung_idx - 1)]
        print(f"ASHA rung {rung_idx + 1}: {len(active)} trials to {target_epoch} epochs", flush=True)
        for trial_id in active:
            record = run_trial_segment(data, configs[trial_id], target_epoch, global_best)
            state["records"][trial_id] = record
            save_tuning_state(state)
        ranked = sorted(active, key=lambda tid: state["records"][tid]["best_val_loss"])
        if rung_idx < len(PROMOTION_COUNTS):
            promoted = ranked[: PROMOTION_COUNTS[rung_idx]]
            state["promotions"][str(rung_idx)] = promoted
            promoted_set = set(promoted)
            for trial_id in active:
                if trial_id not in promoted_set:
                    (TUNING_ROOT / "trials" / trial_id / "latest.pt").unlink(missing_ok=True)
            print(f"Promoted from rung {rung_idx + 1}: {promoted}", flush=True)
        state["current_rung"] = rung_idx + 1
        save_tuning_state(state)
    return sorted(state["records"], key=lambda tid: state["records"][tid]["best_val_loss"])


def plot_asha(state: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [state["records"][cfg["trial_id"]] for cfg in state["configs"] if cfg["trial_id"] in state["records"]]
    if not records:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(len(records))
    ys = [r["best_val_loss"] for r in records]
    colors = [r["last_epoch"] for r in records]
    scatter = ax.scatter(xs, ys, c=colors, cmap="viridis", s=65)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["trial_id"].replace("trial_", "") for r in records], rotation=45, ha="right")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best validation loss")
    ax.set_title("ASHA tuning: validation loss and epochs reached")
    ax.grid(True, alpha=0.25)
    fig.colorbar(scatter, ax=ax, label="Epochs reached")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def concordance_index_fast(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """O(n log n) concordance index, including prediction/true ties."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    order = np.argsort(y_pred, kind="mergesort")
    yt = y_true[order]
    yp = y_pred[order]
    _, true_rank = np.unique(yt, return_inverse=True)
    m = int(true_rank.max()) + 1
    bit = [0] * (m + 1)

    def add(i: int) -> None:
        while i <= m:
            bit[i] += 1
            i += i & -i

    def prefix(i: int) -> int:
        total = 0
        while i > 0:
            total += bit[i]
            i -= i & -i
        return total

    num = 0.0
    den = 0.0
    total_prev = 0
    i = 0
    n = len(yt)
    while i < n:
        j = i + 1
        while j < n and yp[j] == yp[i]:
            j += 1
        group = true_rank[i:j]
        counts = np.unique(group, return_counts=True)[1]
        within = len(group) * (len(group) - 1) // 2 - int(np.sum(counts * (counts - 1) // 2))
        num += 0.5 * within
        den += within
        for rank in group:
            r = int(rank) + 1
            less = prefix(r - 1)
            equal = prefix(r) - less
            greater = total_prev - less - equal
            num += less
            den += less + greater
        for rank in group:
            add(int(rank) + 1)
        total_prev += len(group)
        i = j
    return float(num / den) if den else float("nan")


def final_evaluation(data: dict, global_best: dict) -> dict:
    if not global_best or global_best.get("val_loss", float("inf")) == float("inf"):
        raise RuntimeError("No valid global-best checkpoint was produced.")
    cfg = global_best["config"]
    model = make_parallel_model(dropout=cfg["dropout"])
    ckpt = torch.load(TUNING_ROOT / "overall_best.pt", map_location="cpu", weights_only=False)
    underlying(model).load_state_dict(ckpt["model"])
    test_loss, test_rmse, test_ci, n_test, y_pred, y_true, devices = evaluate(
        model, data, data["test"], cfg["batch_size"]
    )
    if devices != [0, 1]:
        raise RuntimeError(f"Final test evaluation used {devices}")
    fast_ci = concordance_index_fast(y_true, y_pred)
    if abs(fast_ci - test_ci) > 1e-8:
        raise RuntimeError(f"CI implementation mismatch: {fast_ci} vs {test_ci}")

    final_dir = TUNING_ROOT / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(final_dir / "predictions.csv", data, data["test"], y_pred)

    rng = np.random.default_rng(SEED + 1000)
    boot = []
    for i in range(BOOTSTRAP_SAMPLES):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        boot.append(concordance_index_fast(y_true[idx], y_pred[idx]))
        if (i + 1) % 200 == 0:
            print(f"Bootstrap CI: {i + 1}/{BOOTSTRAP_SAMPLES}", flush=True)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    censored = np.isclose(y_true, 5.0, atol=1e-6)
    binder = ~censored
    censored_rmse = float(np.sqrt(np.mean((y_true[censored] - y_pred[censored]) ** 2)))
    censored_mae = float(np.mean(np.abs(y_true[censored] - y_pred[censored])))
    censored_bias = float(np.mean(y_pred[censored] - y_true[censored]))
    binder_rmse = float(np.sqrt(np.mean((y_true[binder] - y_pred[binder]) ** 2)))
    binder_ci = concordance_index(y_true[binder], y_pred[binder])
    metrics = {
        "selected_trial": global_best["trial_id"],
        "selected_config": cfg,
        "selection_epoch": global_best["epoch"],
        "best_val_loss": global_best["val_loss"],
        "best_val_rmse": global_best["val_rmse"],
        "best_val_ci": global_best["val_ci"],
        "test_pairs": n_test,
        "test_loss": test_loss,
        "test_rmse_pKd": test_rmse,
        "test_ci": test_ci,
        "test_ci_bootstrap_95": [float(ci_low), float(ci_high)],
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "test_forward_devices": devices,
        "censored": {
            "pairs": int(censored.sum()),
            "rmse": censored_rmse,
            "mae": censored_mae,
            "bias_pred_minus_true": censored_bias,
        },
        "binders": {
            "pairs": int(binder.sum()),
            "rmse": binder_rmse,
            "ci": binder_ci,
        },
    }
    write_json(final_dir / "metrics.json", metrics)
    summary = (
        f"selected trial: {global_best['trial_id']}\n"
        f"config: lr={cfg['lr']}, batch={cfg['batch_size']}, wd={cfg['weight_decay']}\n"
        f"best epoch: {global_best['epoch']} (val_loss {global_best['val_loss']:.6f})\n"
        f"test CI: {test_ci:.6f} (95% bootstrap {ci_low:.6f}–{ci_high:.6f})\n"
        f"test RMSE: {test_rmse:.6f}\n"
        f"censored/binder pairs: {int(censored.sum())}/{int(binder.sum())}\n"
        f"GPUs used for test: {devices}\n"
    )
    (final_dir / "summary.txt").write_text(summary)
    print("\nFINAL EVALUATION\n" + summary, flush=True)
    del model, ckpt
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TUNING_ROOT.mkdir(parents=True, exist_ok=True)
    resume = os.environ.get("DEEPDTA_TUNING_RESUME", "0") == "1"
    root_logger = RunLogger(TUNING_ROOT, fresh=not resume)
    monitor = None
    started_at = time.perf_counter()
    try:
        gpu_info = preflight()
        input_root = Path("/kaggle/input")
        print(
            "Kaggle input entries: "
            + repr([str(p) for p in sorted(input_root.iterdir())] if input_root.exists() else "<missing>"),
            flush=True,
        )
        data_dir = locate_davis()
        print(f"Davis data: {data_dir}", flush=True)
        data = load_davis(data_dir)
        data["prots_gpu"] = data["prots"].cuda(0)
        data["drugs_gpu"] = data["drugs"].cuda(0)
        data["Y_gpu"] = torch.from_numpy(data["Y"]).float().cuda(0)
        print(
            f"train/val/test pairs: {len(data['train'][0])} / {len(data['val'][0])} / {len(data['test'][0])}",
            flush=True,
        )

        verification = verify_dual_gpu(data)
        write_json(TUNING_ROOT / "dual_gpu_verification.json", verification)
        monitor = GpuMonitor(root_logger, started_at)
        monitor.start()

        lr_summary_path = TUNING_ROOT / "lr_range_test" / "summary.json"
        if resume and lr_summary_path.exists():
            lr_summary = json.loads(lr_summary_path.read_text())
            print("Resuming with saved LR range test", flush=True)
        else:
            lr_logger = RunLogger(TUNING_ROOT / "lr_range_test", fresh=True)
            try:
                lr_summary = run_lr_range_test(data, lr_logger)
            finally:
                lr_logger.close()

        state_path = TUNING_ROOT / "tuning_state.json"
        if resume and state_path.exists():
            state = json.loads(state_path.read_text())
        else:
            configs = build_trial_configs(lr_summary["candidate_lrs"])
            state = {"configs": configs, "records": {}, "promotions": {}, "current_rung": 0}
            write_json(TUNING_ROOT / "trial_configs.json", configs)
            save_tuning_state(state)

        global_best_path = TUNING_ROOT / "global_best.json"
        if global_best_path.exists():
            global_best = json.loads(global_best_path.read_text())
        else:
            global_best = {"val_loss": float("inf")}
            write_json(global_best_path, global_best)

        root_logger.session(event="tuning_start", resumed=resume, lr_candidates=lr_summary["candidate_lrs"])
        ranking = run_asha(data, state, global_best)
        plot_asha(state, TUNING_ROOT / "asha_progress.png")
        final_metrics = final_evaluation(data, global_best)

        monitor_stats = monitor.stop()
        monitor = None
        gpu_summary = {
            "dual_gpu_verified": verification["verified"],
            "verification_forward_devices": verification["forward_devices"],
            "monitor": monitor_stats,
            "lr_test_both_gpus_every_step": lr_summary["both_gpus_every_step"],
            "trials_with_both_gpus_every_step": sum(
                1 for r in state["records"].values() if r["both_gpus_every_step"]
            ),
            "trials_recorded": len(state["records"]),
            "final_test_devices": final_metrics["test_forward_devices"],
            "validation_ranking": ranking,
        }
        write_json(TUNING_ROOT / "gpu_summary.json", gpu_summary)
        elapsed = time.perf_counter() - started_at
        root_logger.session(
            event="tuning_complete", elapsed_s=round(elapsed, 2), selected_trial=final_metrics["selected_trial"],
            test_ci=final_metrics["test_ci"], test_rmse=final_metrics["test_rmse_pKd"],
        )
        print(f"TUNING COMPLETE in {elapsed / 60:.2f} min", flush=True)
    except BaseException as exc:
        write_json(TUNING_ROOT / "error.json", {"error": str(exc), "traceback": traceback.format_exc(), "ts": utc_now()})
        root_logger.session(event="tuning_error", error=str(exc))
        raise
    finally:
        if monitor is not None:
            monitor.stop()
        root_logger.close()


if __name__ == "__main__":
    main()
