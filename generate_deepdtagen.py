"""Generate target-aware molecules with the official DeepDTAGen checkpoint."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import QED

from deepdta.deepdtagen_data import encode_protein, smile_to_graph
from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer


def repeat_graph(smiles: str, count: int, device: torch.device):
    graph = smile_to_graph(smiles)
    xs, edges, batches, sizes = [], [], [], []
    offset = 0
    for index in range(count):
        xs.append(graph.x)
        edges.append(graph.edge_index + offset)
        batches.append(torch.full((graph.x.size(0),), index, dtype=torch.long))
        sizes.append(graph.x.size(0))
        offset += graph.x.size(0)
    return (
        torch.cat(xs).to(device),
        torch.cat(edges, dim=1).to(device),
        torch.cat(batches).to(device),
        torch.tensor(sizes, dtype=torch.long, device=device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["davis", "kiba", "bindingdb"], default="bindingdb")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--smiles", required=True, help="seed molecule")
    parser.add_argument("--protein", required=True, help="target amino-acid sequence")
    parser.add_argument("--affinity", type=float, default=6.0, help="conditioning affinity")
    parser.add_argument("--num-molecules", type=int, default=10)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--random-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", default="generated_molecules.csv")
    args = parser.parse_args()

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    checkpoint = Path(args.checkpoint or f"data/deepdtagen/reference/models/deepdtagen_model_{args.dataset}.pth")
    tokenizer_path = Path(args.tokenizer or f"references/DeepDTAGen/data/{args.dataset}_tokenizer.pkl")
    tokenizer = load_tokenizer(tokenizer_path)
    model = DeepDTAGenGenerative.from_official_checkpoint(tokenizer, checkpoint, device=device)

    x, edge_index, batch, num_nodes = repeat_graph(args.smiles, args.num_molecules, device)
    target = encode_protein(args.protein).unsqueeze(0).repeat(args.num_molecules, 1).to(device)
    affinity = torch.full((args.num_molecules,), args.affinity, dtype=torch.float32, device=device)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        tokens = model.generate(
            x,
            edge_index,
            batch,
            num_nodes,
            target,
            affinity,
            random_sample=args.random_sample,
            max_len=args.max_len,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    smiles_outputs = tokenizer.get_text(tokens)

    rows = []
    seen = set()
    for index, smiles in enumerate(smiles_outputs):
        mol = Chem.MolFromSmiles(smiles)
        valid = mol is not None
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True) if valid else smiles
        if canonical in seen:
            continue
        seen.add(canonical)
        rows.append(
            {
                "smiles": canonical,
                "valid": valid,
                "qed": QED.qed(mol) if valid else "",
                "conditioning_affinity": args.affinity,
                "sample_index": index,
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["smiles", "valid", "qed", "conditioning_affinity", "sample_index"])
        writer.writeheader()
        writer.writerows(rows)
    valid_count = sum(row["valid"] for row in rows)
    print(f"wrote {len(rows)} unique molecules to {output}; valid {valid_count}/{len(rows)}")
    for row in rows[:10]:
        print(row["smiles"], "valid=" + str(row["valid"]), "qed=" + (f"{row['qed']:.3f}" if row["qed"] != "" else "NA"))


if __name__ == "__main__":
    main()
