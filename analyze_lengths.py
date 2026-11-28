"""Analyse protein and SMILES length distributions for the Davis dataset.

Quantifies how much sequence information is discarded at various
``max_seq_len`` / ``max_smi_len`` settings, which is what determines whether
trimming for speed costs model performance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path("data/davis")
SEQ_TRUNCATIONS = [1000, 750, 500, 400, 300, 250]
SMI_TRUNCATIONS = [100, 50]


def load() -> tuple[np.ndarray, np.ndarray]:
    proteins = json.loads((DATA / "proteins.txt").read_text())
    ligands = json.loads((DATA / "ligands_can.txt").read_text())
    return (
        np.array([len(s) for s in proteins.values()]),
        np.array([len(s) for s in ligands.values()]),
    )


def report(name: str, lens: np.ndarray, cuts: list[int]) -> None:
    print(f"=== {name} (n={len(lens)}) ===")
    print(
        f"  min={lens.min()}  median={int(np.median(lens))}  "
        f"mean={lens.mean():.0f}  max={lens.max()}"
    )
    pcts = [50, 75, 90, 95, 99, 100]
    print("  percentiles: " + "  ".join(f"p{p}={int(np.percentile(lens, p))}" for p in pcts))
    print()
    print(f"  {'cutoff':>8}  {'truncated':>10}  {'%seqs':>7}  {'%residues lost':>15}")
    total = lens.sum()
    for cut in cuts:
        n_trunc = int((lens > cut).sum())
        pct_seq = 100 * n_trunc / len(lens)
        lost = 100 * (total - np.minimum(lens, cut).sum()) / total
        print(f"  {cut:>8}  {n_trunc:>10}  {pct_seq:>6.1f}%  {lost:>14.1f}%")
    print()


def main() -> None:
    seq_lens, smi_lens = load()
    report("Protein sequences", seq_lens, SEQ_TRUNCATIONS)
    report("SMILES strings", smi_lens, SMI_TRUNCATIONS)


if __name__ == "__main__":
    main()
