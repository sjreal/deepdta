"""Interleaved fp32 vs bf16 comparison to separate signal from MPS noise.

Alternates the two configs across several repetitions and reports the median,
so thermal drift / MPS state doesn't bias one config.
"""

from __future__ import annotations

import statistics
import time

import torch

from deepdta import DeepDTA
from deepdta.encoding import PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE

BATCH_SIZE = 256
SEQ_LEN = 1000
SMI_LEN = 100
WARMUP = 3
STEPS = 10
REPS = 3


def make_runner(device: torch.device, amp_dtype: torch.dtype | None):
    model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    g = torch.Generator().manual_seed(0)
    p = torch.randint(1, PROTEIN_VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN), generator=g).to(device)
    s = torch.randint(1, SMILES_VOCAB_SIZE, (BATCH_SIZE, SMI_LEN), generator=g).to(device)
    y = torch.randn(BATCH_SIZE, 1, generator=g).to(device)

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                out = model(p, s)
            loss = loss_fn(out.float(), y)
        else:
            loss = loss_fn(model(p, s), y)
        loss.backward()
        opt.step()

    def run() -> float:
        for _ in range(WARMUP):
            step()
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(STEPS):
            step()
        torch.mps.synchronize()
        return (time.perf_counter() - t0) / STEPS

    return run


def main() -> None:
    device = torch.device("mps")
    runners = {
        "fp32": make_runner(device, None),
        "bf16": make_runner(device, torch.bfloat16),
    }

    samples: dict[str, list[float]] = {k: [] for k in runners}
    for rep in range(REPS):
        for name, run in runners.items():
            dt = run()
            samples[name].append(dt)
            print(f"rep {rep + 1}  {name}: {dt * 1000:7.1f} ms/step")

    print()
    med = {k: statistics.median(v) for k, v in samples.items()}
    for name, m in med.items():
        print(f"median  {name}: {m * 1000:7.1f} ms/step")
    print(f"bf16 vs fp32: {med['fp32'] / med['bf16']:.2f}x  "
          f"({'faster' if med['bf16'] < med['fp32'] else 'slower'})")


if __name__ == "__main__":
    main()
