"""Generate molecules from an unconditionally pretrained DeepDTAGen checkpoint."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import QED

from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--num-molecules", type=int, default=100)
    parser.add_argument("--max-len", type=int, default=120)
    parser.add_argument("--random-sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=Path("unconditional_molecules.csv"))
    args = parser.parse_args()

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    tokenizer = load_tokenizer(args.tokenizer)
    model = DeepDTAGenGenerative(tokenizer)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    model.to(device)
    model.eval()
    torch.manual_seed(args.seed)
    with torch.no_grad():
        tokens = model.generate_unconditional(
            args.num_molecules,
            device=device,
            random_sample=args.random_sample,
            max_len=args.max_len,
        )
    texts = tokenizer.get_text(tokens)
    rows = []
    seen = set()
    for index, text in enumerate(texts):
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            continue
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        if smiles in seen:
            continue
        seen.add(smiles)
        rows.append({"smiles": smiles, "qed": QED.qed(mol), "sample_index": index})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["smiles", "qed", "sample_index"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} valid unique molecules to {args.output}")


if __name__ == "__main__":
    main()
