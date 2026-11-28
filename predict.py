"""Score a single drug-target pair with the pretrained DeepDTA model.

With no arguments, runs the built-in example: dasatinib (PubChem CID 3062316)
against the ABL1(M351T) kinase mutant, which has a measured Kd in the Davis
dataset.

With arguments, scores your own pair:

    uv run predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --sequence "MKTAYIAKQR..."
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import statistics
import time
from pathlib import Path

import numpy as np

from deepdta.pretrained import DeepDTAPredictor, pKd_to_nM

DATA = Path("data/davis")

# Built-in example: dasatinib + ABL1(M351T), the strongest binder in Davis.
EXAMPLE_DRUG = "3062316"
EXAMPLE_PROTEIN = "ABL1(M351T)"


def load_davis():
    proteins = json.loads((DATA / "proteins.txt").read_text())
    ligands = json.loads((DATA / "ligands_can.txt").read_text())
    Y = pickle.loads((DATA / "Y").read_bytes(), encoding="latin1")
    return proteins, ligands, Y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", help="drug SMILES string")
    parser.add_argument("--sequence", help="protein amino-acid sequence")
    parser.add_argument("--device", default=None, help="mps or cpu (default: auto)")
    args = parser.parse_args()

    proteins, ligands, Y = load_davis()

    if args.smiles and args.sequence:
        smiles, sequence, label, actual = args.smiles, args.sequence, "(user input)", None
    else:
        smiles = ligands[EXAMPLE_DRUG]
        sequence = proteins[EXAMPLE_PROTEIN]
        label = f"PubChem CID {EXAMPLE_DRUG}  +  {EXAMPLE_PROTEIN}"
        row = list(ligands.keys()).index(EXAMPLE_DRUG)
        col = list(proteins.keys()).index(EXAMPLE_PROTEIN)
        kd_nm = Y[row, col]
        actual = None if math.isnan(kd_nm) else 9.0 - math.log10(kd_nm)

    print("=" * 64)
    print(f"drug-target pair : {label}")
    print(f"protein length   : {len(sequence)} aa")
    print(f"SMILES length    : {len(smiles)} chars")

    model = DeepDTAPredictor(device=args.device)
    print(f"device           : {model.device}")

    # The first forward pass compiles MPS kernels; warm up before timing.
    model.predict(smiles, sequence)

    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        pkd = model.predict(smiles, sequence)
        times.append(time.perf_counter() - t0)

    print()
    print(f"PREDICTED  pKd   : {pkd:.3f}      (Kd = {pKd_to_nM(pkd):.4f} nM)")
    if actual is not None:
        rows, cols = np.where(~np.isnan(Y))
        pkd_all = 9.0 - np.log10(Y[rows, cols])
        pct = 100.0 * (pkd_all < actual).mean()
        print(f"MEASURED   pKd   : {actual:.3f}      (Kd = {pKd_to_nM(actual):.4f} nM)")
        print(f"error            : {abs(pkd - actual):.3f} pKd units")
        print(f"dataset rank     : {pct:.0f}th percentile of {len(pkd_all):,} Davis pairs")
    print()
    print(f"latency per pair : {statistics.median(times) * 1000:.1f} ms "
          f"(warm, median of 10)")
    print("=" * 64)


if __name__ == "__main__":
    main()
