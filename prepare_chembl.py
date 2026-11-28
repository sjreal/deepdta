"""Build a curated, scaffold-diverse 50k molecule corpus from ChEMBL SMILES."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED

from deepdta.deepdtagen_generation import DeepDTAGenTokenizer

RDLogger.DisableLog("rdApp.*")


def largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    return max(frags, key=lambda fragment: fragment.GetNumHeavyAtoms())


def approximate_scaffold(mol: Chem.Mol) -> str:
    """Prune terminal non-ring atoms to obtain a deterministic scaffold key."""
    editable = Chem.RWMol(mol)
    while True:
        remove = [atom.GetIdx() for atom in editable.GetAtoms() if atom.GetDegree() == 1 and not atom.IsInRing()]
        if not remove:
            break
        for index in sorted(remove, reverse=True):
            editable.RemoveAtom(index)
    if editable.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(editable.GetMol(), isomericSmiles=False)


def read_smiles(path: Path):
    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row_index, row in enumerate(reader, start=2):
            if row and row[0].strip():
                yield row_index, row[0].strip()


def curate(path: Path, target_size: int, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    seen = set()
    groups: dict[str, list[dict]] = defaultdict(list)
    scanned = valid = 0
    for source_row, smiles in read_smiles(path):
        scanned += 1
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        mol = largest_fragment(mol)
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if canonical in seen or len(canonical) > 120:
            continue
        mw = Descriptors.MolWt(mol)
        qed = QED.qed(mol)
        if not (150.0 <= mw <= 600.0 and qed >= 0.30):
            continue
        seen.add(canonical)
        scaffold = approximate_scaffold(mol)
        if not scaffold:
            scaffold = "ACYCLIC"
        groups[scaffold].append({"smiles": canonical, "source_row": source_row, "scaffold": scaffold, "mw": mw, "qed": qed})
        valid += 1

    if valid < target_size:
        raise RuntimeError(f"Only {valid} valid unique molecules; need {target_size}")
    scaffold_order = list(groups)
    rng.shuffle(scaffold_order)
    for scaffold in scaffold_order:
        rng.shuffle(groups[scaffold])

    selected = []
    while len(selected) < target_size:
        added = False
        for scaffold in scaffold_order:
            if groups[scaffold]:
                selected.append(groups[scaffold].pop())
                added = True
                if len(selected) == target_size:
                    break
        if not added:
            break

    selected_groups: dict[str, list[dict]] = defaultdict(list)
    for record in selected:
        selected_groups[record["scaffold"]].append(record)
    ordered_scaffolds = list(selected_groups)
    rng.shuffle(ordered_scaffolds)
    n_train = int(target_size * 0.8)
    n_val = int(target_size * 0.1)
    splits = {"train": [], "val": [], "test": []}
    for scaffold in ordered_scaffolds:
        records = selected_groups[scaffold]
        if len(splits["train"]) < n_train:
            splits["train"].extend(records)
        elif len(splits["val"]) < n_val:
            splits["val"].extend(records)
        else:
            splits["test"].extend(records)
    for records in splits.values():
        rng.shuffle(records)

    stats = {
        "source": str(path),
        "scanned_rows": scanned,
        "valid_unique_candidates": valid,
        "selected": len(selected),
        "unique_scaffolds": len(selected_groups),
        "max_smiles_length": 120,
        "mw_range": [150.0, 600.0],
        "min_qed": 0.30,
        "split_sizes": {name: len(records) for name, records in splits.items()},
        "split_unique_scaffolds": {name: len({record["scaffold"] for record in records}) for name, records in splits.items()},
        "mean_mw": float(np.mean([record["mw"] for record in selected])),
        "mean_qed": float(np.mean([record["qed"] for record in selected])),
    }
    return splits, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/chembl/chembl_sparse.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("data/chembl50k"))
    parser.add_argument("--size", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits, stats = curate(args.input, args.size, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        with (args.output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["smiles", "source_row", "scaffold", "mw", "qed"])
            writer.writeheader()
            writer.writerows(records)
    tokenizer = DeepDTAGenTokenizer(DeepDTAGenTokenizer.gen_vocabs([record["smiles"] for record in splits["train"]]))
    with (args.output / "tokenizer.pkl").open("wb") as handle:
        pickle.dump(tokenizer, handle)
    stats["vocab_size"] = len(tokenizer)
    stats["seed"] = args.seed
    (args.output / "metadata.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
