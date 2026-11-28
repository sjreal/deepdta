#!/usr/bin/env python3
"""Train the original DeepDTA architecture on Davis using Kaggle GPU T4 x2.

The kernel is self-contained: Kaggle supplies PyTorch/NumPy and the private
``deepdta-davis`` dataset supplies the data. No credentials are read or written.

Safety checks:
  * exactly two CUDA devices must be visible, and both must be NVIDIA T4s;
  * nn.DataParallel must place forward replicas on devices 0 and 1;
  * both GPUs must allocate replica memory during the verification backward.

Outputs are written under /kaggle/working/logs/<timestamp>-deepdta-davis100pct.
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


def make_parallel_model() -> nn.DataParallel:
    model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE).cuda(0)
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


def main() -> None:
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


if __name__ == "__main__":
    main()
