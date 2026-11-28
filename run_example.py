"""Run DeepDTA (PyTorch) on a single drug-target example on Apple Silicon.

Demonstrates:
  1. Model construction and parameter count/size.
  2. Encoding a single protein + SMILES pair.
  3. A timed forward pass (inference) on one example.
  4. A tiny training smoke test to confirm the loop works.

NOTE: no pretrained weights ship with DeepDTA, so the model is randomly
initialised here and the predicted affinity value is not meaningful.
"""

from __future__ import annotations

import time

import torch

from deepdta import DeepDTA
from deepdta.encoding import (
    PROTEIN_VOCAB_SIZE,
    SMILES_VOCAB_SIZE,
    protein_tokens,
    smiles_tokens,
)

MAX_SEQ_LEN = 1000  # paper default
MAX_SMI_LEN = 100   # paper default


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    device = pick_device()
    print(f"Device           : {device}")

    model = DeepDTA(
        protein_vocab_size=PROTEIN_VOCAB_SIZE,
        smiles_vocab_size=SMILES_VOCAB_SIZE,
    ).to(device)
    model.eval()

    n_params = count_parameters(model)
    print(f"Parameters       : {n_params:,}")
    print(f"Float32 weights  : ~{n_params * 4 / 1e6:.1f} MB")

    # ------------------------------------------------------------------ #
    # One example: imatinib (a real kinase inhibitor SMILES) paired with  #
    # a short peptide. Real molecules, but the model is untrained, so the #
    # predicted number is random.                                         #
    # ------------------------------------------------------------------ #
    protein_seq = "DRVYIHPF"  # angiotensin II (a real 8-residue peptide)
    smiles = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"  # imatinib

    p = protein_tokens([protein_seq], MAX_SEQ_LEN).to(device)  # (1, 1000)
    s = smiles_tokens([smiles], MAX_SMI_LEN).to(device)        # (1, 100)

    # Warm-up + timed inference.
    with torch.no_grad():
        y = model(p, s)
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            y = model(p, s)
        if device.type == "mps":
            torch.mps.synchronize()
        per_example = (time.perf_counter() - t0) / 100

    print()
    print(f"Protein          : {protein_seq} ({len(protein_seq)} aa)")
    print(f"SMILES           : {smiles}")
    print(f"Predicted affinity (untrained): {y.item():.4f}")
    print(f"Per-example inference time     : {per_example * 1000:.3f} ms")

    # ------------------------------------------------------------------ #
    # Training smoke test: fit on 32 random examples for 3 steps to show  #
    # the loss decreases and gradients flow.                              #
    # ------------------------------------------------------------------ #
    print()
    print("Training smoke test (random data, 3 steps)...")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    rng = torch.Generator().manual_seed(0)
    p_batch = torch.randint(1, PROTEIN_VOCAB_SIZE, (32, MAX_SEQ_LEN), generator=rng).to(device)
    s_batch = torch.randint(1, SMILES_VOCAB_SIZE, (32, MAX_SMI_LEN), generator=rng).to(device)
    y_true = torch.randn(32, 1, generator=rng).to(device)

    for step in range(3):
        opt.zero_grad()
        y_hat = model(p_batch, s_batch)
        loss = loss_fn(y_hat, y_true)
        loss.backward()
        opt.step()
        print(f"  step {step + 1}: loss = {loss.item():.4f}")


if __name__ == "__main__":
    main()
