"""Train DeepDTA on Davis with resumable checkpoints and per-iteration logging.

Supports stopping and restarting at any point:

  * ``latest.pt`` is written every ``--checkpoint-every`` epochs and holds the
    full training state (model, optimizer, epoch, best-so-far, RNG states).
  * ``best.pt`` is rewritten every time validation loss improves.
  * ``--resume`` picks up from ``latest.pt`` and continues in the same run
    directory, appending to the same logs.

Every training step and every epoch is appended (and flushed) to timestamped
JSONL, so logs survive an interrupt:

    logs/<UTC timestamp>-<run name>/
        config.json     hyperparameters + environment (written once)
        sessions.jsonl  one record per invocation (start/end, resumed from)
        train.jsonl     one record per training step
        epochs.jsonl    one record per epoch (train + validation metrics)
        summary.txt     updated at the end of each session
        latest.pt       resumable checkpoint
        best.pt         best validation-loss checkpoint

Usage:
    uv run train_davis.py --fraction 1.0 --stop-after 10      # 10 epochs, then exit
    uv run train_davis.py --resume --stop-after 10            # 10 more epochs
    uv run train_davis.py --resume                            # run to completion
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from deepdta import DeepDTA
from deepdta.encoding import (
    PROTEIN_VOCAB_SIZE,
    SMILES_VOCAB_SIZE,
    protein_tokens,
    smiles_tokens,
)
from deepdta.metrics import concordance_index, rmse

DATA = Path("data/davis")
LOGS = Path("logs")

MAX_SEQ_LEN = 1000
MAX_SMI_LEN = 100


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
class RunLogger:
    """Timestamped run directory with appended, flushed JSONL logs."""

    def __init__(self, run_dir: Path, fresh: bool) -> None:
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._steps = (self.dir / "train.jsonl").open("a")
        self._epochs = (self.dir / "epochs.jsonl").open("a")
        self._sessions = (self.dir / "sessions.jsonl").open("a")
        self.fresh = fresh

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    @staticmethod
    def _write(handle, record: dict) -> None:
        handle.write(json.dumps(record) + "\n")
        handle.flush()

    def step(self, **record) -> None:
        self._write(self._steps, {"ts": self._now(), **record})

    def epoch(self, **record) -> None:
        self._write(self._epochs, {"ts": self._now(), **record})

    def session(self, **record) -> None:
        self._write(self._sessions, {"ts": self._now(), **record})

    def config(self, obj: dict) -> None:
        (self.dir / "config.json").write_text(json.dumps(obj, indent=2))

    def summary(self, text: str) -> None:
        (self.dir / "summary.txt").write_text(text)

    def close(self) -> None:
        for handle in (self._steps, self._epochs, self._sessions):
            handle.close()


def find_latest_run(root: Path = LOGS) -> Path:
    """Most recent run directory that contains a resumable checkpoint."""
    candidates = [d for d in root.glob("*deepdta-*") if (d / "latest.pt").exists()]
    if not candidates:
        raise FileNotFoundError(f"no run with latest.pt found under {root}/")
    return sorted(candidates)[-1]  # names start with a UTC timestamp


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_davis(fraction: float, val_fraction: float, seed: int, data_dir: str | Path = DATA) -> dict:
    """Encode the dataset and build (drug_idx, protein_idx) index pairs."""
    data_dir = Path(data_dir)
    proteins = json.loads((data_dir / "proteins.txt").read_text())
    ligands = json.loads((data_dir / "ligands_can.txt").read_text())
    Y = pickle.loads((data_dir / "Y").read_bytes(), encoding="latin1")
    # Y stores raw Kd in nM; DeepDTA trains on pKd = -log10(Kd / 1e9).
    Y = 9.0 - np.log10(Y)  # NaN (unmeasured pairs) is preserved

    protein_names = list(proteins.keys())
    drug_ids = list(ligands.keys())

    drugs = smiles_tokens([ligands[i] for i in drug_ids], MAX_SMI_LEN)          # (68, 100)
    prots = protein_tokens([proteins[p] for p in protein_names], MAX_SEQ_LEN)   # (442, 1000)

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

    def pairs(inds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


@torch.no_grad()
def evaluate(model, data: dict, idx, device, batch_size: int = 256):
    """Return (loss, rmse, ci, n) for a set of pairs."""
    d_idx, p_idx = idx
    y_all = data["Y"]
    model.eval()
    loss_fn = torch.nn.MSELoss(reduction="sum")
    total_loss = 0.0
    preds, trues = [], []
    for start in range(0, len(d_idx), batch_size):
        sl = slice(start, start + batch_size)
        p = data["prots"][p_idx[sl]].to(device)
        s = data["drugs"][d_idx[sl]].to(device)
        y = torch.from_numpy(y_all[d_idx[sl], p_idx[sl]]).float().to(device)
        out = model(p, s).squeeze(1)
        total_loss += loss_fn(out, y).item()
        preds.append(out.cpu().numpy())
        trues.append(y.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    return total_loss / len(y_true), rmse(y_true, y_pred), concordance_index(y_true, y_pred), len(y_true)


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def save_checkpoint(path: Path, model, opt, **state) -> None:
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), **state}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of Davis to train on")
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--epochs", type=int, default=100, help="total epochs for the run")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--checkpoint-every", type=int, default=10, help="epochs between resumable checkpoints")
    ap.add_argument("--stop-after", type=int, default=None, help="exit after this many epochs in this session")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint")
    ap.add_argument("--run-dir", type=Path, default=None, help="explicit run directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))

    # --- Resolve the run directory ------------------------------------- #
    if args.run_dir is not None:
        run_dir, fresh = args.run_dir, not (args.run_dir / "latest.pt").exists()
    elif args.resume:
        run_dir, fresh = find_latest_run(), False
    else:
        name = f"deepdta-davis{int(args.fraction * 100)}pct"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_dir, fresh = LOGS / f"{stamp}-{name}", True

    log = RunLogger(run_dir, fresh=fresh)

    if not fresh and not (run_dir / "latest.pt").exists():
        raise FileNotFoundError(f"{run_dir}/latest.pt not found; cannot resume")

    ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False) if not fresh else None

    # Resuming must reproduce the original data pipeline and schedule, so saved
    # hyperparameters win over CLI defaults.
    restored: list[str] = []
    if ckpt is not None:
        for key, saved in ckpt.get("args", {}).items():
            if key in ("fraction", "val_fraction", "seed", "batch_size", "lr",
                       "epochs", "patience", "checkpoint_every"):
                if getattr(args, key) != saved:
                    restored.append(f"{key}={saved} (was {getattr(args, key)})")
                    setattr(args, key, saved)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_davis(args.fraction, args.val_fraction, args.seed)
    n_train, n_val = len(data["train"][0]), len(data["val"][0])
    n_test = len(data["test"][0])

    if ckpt is not None:
        exp_tr, exp_val = ckpt.get("train_pairs"), ckpt.get("val_pairs")
        if exp_tr is not None and (n_train != exp_tr or n_val != exp_val):
            raise RuntimeError(
                f"resume data mismatch: checkpoint has train/val {exp_tr}/{exp_val}, "
                f"but the restored config produced {n_train}/{n_val}"
            )

    model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    start_epoch, best_val, best_epoch = 1, float("inf"), 0
    samples_seen = global_step = 0
    rng = np.random.default_rng(args.seed)

    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_val, best_epoch = ckpt["best_val"], ckpt["best_epoch"]
        samples_seen, global_step = ckpt["samples_seen"], ckpt["global_step"]
        rng.bit_generator.state = ckpt["rng"]

    if fresh:
        log.config({
            "run_name": run_dir.name,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": str(device),
            "fraction": args.fraction,
            "val_fraction": args.val_fraction,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "patience": args.patience,
            "checkpoint_every": args.checkpoint_every,
            "seed": args.seed,
            "max_seq_len": MAX_SEQ_LEN,
            "max_smi_len": MAX_SMI_LEN,
            "parameters": n_params,
            "train_pairs": n_train,
            "val_pairs": n_val,
            "test_pairs": n_test,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
        })

    log.session(
        event="start",
        resumed_from_epoch=start_epoch - 1,
        target_epoch=args.epochs,
        stop_after=args.stop_after,
        device=str(device),
    )

    print(f"run dir              : {run_dir}")
    print(f"mode                 : {'RESUME from epoch ' + str(start_epoch - 1) if ckpt else 'fresh'}")
    if restored:
        print(f"restored from ckpt   : {'; '.join(restored)}")
    print(f"device               : {device}")
    print(f"parameters           : {n_params:,}")
    print(f"train/val/test pairs : {n_train} / {n_val} / {n_test}")
    print(f"batches per epoch    : {int(np.ceil(n_train / args.batch_size))}")
    print(f"best so far          : epoch {best_epoch} (val_loss {best_val:.6f})")
    print()

    end_epoch = args.epochs
    if args.stop_after is not None:
        end_epoch = min(args.epochs, start_epoch - 1 + args.stop_after)

    t_start = time.perf_counter()
    epoch = start_epoch - 1

    def ckpt_state() -> dict:
        return dict(
            epoch=epoch, best_val=best_val, best_epoch=best_epoch,
            samples_seen=samples_seen, global_step=global_step,
            rng=rng.bit_generator.state, args=vars(args),
            train_pairs=n_train, val_pairs=n_val,
        )

    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        epoch_loss, n_seen = 0.0, 0
        t_epoch = time.perf_counter()

        for step, sel in enumerate(batches(n_train, args.batch_size, rng), start=1):
            d_sel, p_sel = data["train"][0][sel], data["train"][1][sel]
            p = data["prots"][p_sel].to(device)
            s = data["drugs"][d_sel].to(device)
            y = torch.from_numpy(data["Y"][d_sel, p_sel]).float().to(device)

            if device.type == "mps":
                torch.mps.synchronize()
            t_step = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            out = model(p, s).squeeze(1)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()

            if device.type == "mps":
                torch.mps.synchronize()
            step_s = time.perf_counter() - t_step

            bs = len(sel)
            epoch_loss += loss.item() * bs
            n_seen += bs
            samples_seen += bs
            global_step += 1

            log.step(
                epoch=epoch, step=step, global_step=global_step,
                loss=round(loss.item(), 6), lr=opt.param_groups[0]["lr"],
                step_ms=round(step_s * 1000, 2), samples=bs,
                samples_seen=samples_seen, elapsed_s=round(time.perf_counter() - t_start, 2),
            )

        train_loss = epoch_loss / n_seen
        val_loss, val_rmse, val_ci, _ = evaluate(model, data, data["val"], device)
        epoch_s = time.perf_counter() - t_epoch

        is_best = val_loss < best_val
        if is_best:
            best_val, best_epoch = val_loss, epoch
            save_checkpoint(run_dir / "best.pt", model, opt, **ckpt_state())

        log.epoch(
            epoch=epoch, train_loss=round(train_loss, 6), val_loss=round(val_loss, 6),
            val_rmse=round(val_rmse, 6), val_ci=round(val_ci, 6), epoch_s=round(epoch_s, 2),
            is_best=is_best, best_val_so_far=round(best_val, 6) if is_best else None,
        )

        print(
            f"epoch {epoch:3d}/{args.epochs}  train_loss {train_loss:.4f}  "
            f"val_loss {val_loss:.4f}  val_rmse {val_rmse:.4f}  val_ci {val_ci:.4f}  "
            f"{epoch_s:5.1f}s{'  *best*' if is_best else ''}"
        )

        # Resumable checkpoint at the requested interval.
        if epoch % args.checkpoint_every == 0:
            save_checkpoint(run_dir / "latest.pt", model, opt, **ckpt_state())
            print(f"          -> saved {run_dir.name}/latest.pt (epoch {epoch})")

        if epoch - best_epoch >= args.patience:
            print(f"\nearly stopping: no improvement for {args.patience} epochs")
            break

    session_s = time.perf_counter() - t_start

    # Always leave a resumable checkpoint for the completed epoch.
    save_checkpoint(run_dir / "latest.pt", model, opt, **ckpt_state())

    log.session(event="end", last_epoch=epoch, session_s=round(session_s, 2),
                best_epoch=best_epoch, best_val=round(best_val, 6))

    # Report the best checkpoint on the official test fold.
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu")["model"])
    test_loss, test_rmse, test_ci, n_test = evaluate(model, data, data["test"], device)

    summary = (
        f"run dir        : {run_dir}\n"
        f"last epoch     : {epoch} / {args.epochs}\n"
        f"best epoch     : {best_epoch} (val_loss {best_val:.6f})\n"
        f"session time   : {session_s:.1f} s ({session_s / 60:.2f} min)\n"
        f"device         : {device}\n"
        f"train/val/test : {n_train} / {n_val} / {n_test}\n"
        f"--- test fold (best.pt) ---\n"
        f"test loss      : {test_loss:.6f}\n"
        f"test RMSE      : {test_rmse:.6f}\n"
        f"test CI        : {test_ci:.6f}\n"
    )
    log.summary(summary)
    log.close()

    print()
    print(summary)
    if epoch < args.epochs:
        print(f"resume with: uv run train_davis.py --resume")


if __name__ == "__main__":
    main()
