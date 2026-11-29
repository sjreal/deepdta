"""Unified DeepDTA / GraphDTA / DeepDTAGen command-line interface."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch import nn

from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_data import encode_protein, smile_to_graph
from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer
from deepdta.encoding import PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE, protein_tokens, smiles_tokens
from deepdta.generation_metrics import generation_metrics
from deepdta.graphdta import GINConvNet
from deepdta.graphdta_data import smile_to_graph as graphdta_smile_to_graph
from deepdta.model import DeepDTA


def resolve_device(value: str | None) -> torch.device:
    return torch.device(value or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))


def load_state(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state.get("model", state)


def target_sequence(dataset: str | None, target_id: str | None, sequence: str | None) -> str:
    if sequence:
        return sequence
    if not dataset or not target_id:
        raise ValueError("Provide --sequence or both --dataset and --target-id")
    path = Path("data") / dataset / "proteins.txt"
    mapping = json.loads(path.read_text())
    if target_id not in mapping:
        raise KeyError(f"Target {target_id!r} not found in {path}")
    return mapping[target_id]


def load_affinity_model(name: str, checkpoint: Path, device: torch.device) -> nn.Module:
    state = load_state(checkpoint)
    if name == "deepdta":
        model = DeepDTA(PROTEIN_VOCAB_SIZE, SMILES_VOCAB_SIZE)
        model.load_state_dict(state, strict=True)
    elif name == "graphdta":
        model = GINConvNet()
        model.load_state_dict(state, strict=True)
    else:
        model = DeepDTAGenAffinity()
        model.load_state_dict({key: value for key, value in state.items() if key.startswith(("encoder.", "cnn.", "fc."))}, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict_affinity(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device)
    sequence = target_sequence(args.dataset, args.target_id, args.sequence)
    model = load_affinity_model(args.model, args.checkpoint, device)
    if args.model == "deepdta":
        protein = protein_tokens([sequence], 1000).to(device)
        smiles = smiles_tokens([args.smiles], 100).to(device)
        prediction = model(protein, smiles)
    elif args.model == "graphdta":
        graph = graphdta_smile_to_graph(args.smiles)
        prediction = model(
            graph.x.to(device),
            graph.edge_index.to(device),
            torch.zeros(graph.x.size(0), dtype=torch.long, device=device),
            encode_protein(sequence).unsqueeze(0).to(device),
        )
    else:
        graph = smile_to_graph(args.smiles)
        prediction = model(
            graph.x.to(device),
            graph.edge_index.to(device),
            torch.zeros(graph.x.size(0), dtype=torch.long, device=device),
            encode_protein(sequence).unsqueeze(0).to(device),
        )
    result = {
        "model": args.model,
        "smiles": args.smiles,
        "target_id": args.target_id,
        "target_sequence": sequence,
        "affinity": float(prediction.item()),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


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


def read_reference(path: Path | None) -> list[str]:
    if path is None:
        return []
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    field = "compound_iso_smiles" if rows and "compound_iso_smiles" in rows[0] else "smiles"
    return [row[field] for row in rows]


@torch.no_grad()
def generate(args: argparse.Namespace) -> dict:
    device = resolve_device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model = DeepDTAGenGenerative(tokenizer, transformer_dropout=0.0 if device.type == "mps" else 0.1)
    model.load_state_dict(load_state(args.checkpoint), strict=True)
    model.to(device).eval()
    sequence = target_sequence(args.dataset, args.target_id, args.sequence) if args.conditioning == "conditional" or args.affinity_checkpoint else None
    if args.conditioning == "conditional" and not args.seed_smiles:
        raise ValueError("Conditional generation requires --seed-smiles")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    texts = []
    for start in range(0, args.num_samples, args.batch_size):
        count = min(args.batch_size, args.num_samples - start)
        if args.conditioning == "conditional":
            x, edge_index, batch, num_nodes = repeat_graph(args.seed_smiles, count, device)
            target = encode_protein(sequence).unsqueeze(0).repeat(count, 1).to(device)
            affinity = torch.full((count,), args.affinity, dtype=torch.float32, device=device)
            tokens = model.generate(
                x, edge_index, batch, num_nodes, target, affinity,
                random_sample=True, max_len=args.max_len,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            )
        else:
            tokens = model.generate_unconditional(
                count, device=device, random_sample=True, max_len=args.max_len,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            )
        texts.extend(tokenizer.get_text(tokens))

    reference = read_reference(args.novelty_reference)
    metrics, metric_rows = generation_metrics(texts, reference, reference, [args.seed_smiles] if args.seed_smiles else [])
    rows = []
    for text, metric_row in zip(texts, metric_rows):
        row = {"raw_smiles": text, **metric_row}
        if sequence:
            row["target_sequence"] = sequence
        if args.lipinski and metric_row["valid"] and not metric_row["lipinski"]:
            continue
        if metric_row["valid"] and args.min_qed is not None and metric_row["qed"] < args.min_qed:
            continue
        if metric_row["valid"] and args.max_sa is not None and metric_row["sa"] > args.max_sa:
            continue
        rows.append(row)

    if args.affinity_checkpoint:
        if not sequence:
            raise ValueError("Affinity reranking requires a target sequence or target ID")
        scorer = load_affinity_model("deepdtagen", args.affinity_checkpoint, device)
        valid_rows = [row for row in rows if row["valid"]]
        for start in range(0, len(valid_rows), args.batch_size):
            selected = valid_rows[start : start + args.batch_size]
            xs, edges, batches, targets = [], [], [], []
            offset = 0
            for graph_id, row in enumerate(selected):
                graph = smile_to_graph(row["smiles"])
                num_nodes = graph.x.size(0)
                xs.append(graph.x)
                edges.append(graph.edge_index + offset)
                batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
                targets.append(encode_protein(sequence))
                offset += num_nodes
            scores = scorer(
                torch.cat(xs).to(device),
                torch.cat(edges, dim=1).to(device),
                torch.cat(batches).to(device),
                torch.stack(targets).to(device),
            ).squeeze(1).float().cpu().tolist()
            for row, score in zip(selected, scores):
                row["rerank_affinity"] = float(score)
        rows.sort(key=lambda row: row.get("rerank_affinity", float("-inf")), reverse=True)

    output = Path(args.output or "generated_molecules.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["raw_smiles", "smiles", "valid", "qed", "sa", "lipinski", "nearest_tanimoto", "novel_train", "target_sequence", "rerank_affinity"]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    result = {
        **metrics,
        "conditioning": args.conditioning,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "filtered_outputs": len(rows),
        "output": str(output),
    }
    output.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
    print(json.dumps(result, indent=2, allow_nan=True))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    affinity = subparsers.add_parser("affinity", help="Predict affinity for one drug-target pair")
    affinity.add_argument("--model", choices=["deepdta", "graphdta", "deepdtagen"], required=True)
    affinity.add_argument("--checkpoint", type=Path, required=True)
    affinity.add_argument("--smiles", required=True)
    affinity.add_argument("--sequence", default=None)
    affinity.add_argument("--dataset", choices=["davis", "kiba"], default=None)
    affinity.add_argument("--target-id", default=None)
    affinity.add_argument("--device", default=None)
    affinity.add_argument("--output", type=Path, default=None)
    affinity.set_defaults(func=predict_affinity)

    generate_parser = subparsers.add_parser("generate", help="Generate molecules with DeepDTAGen")
    generate_parser.add_argument("--checkpoint", type=Path, required=True)
    generate_parser.add_argument("--tokenizer", type=Path, required=True)
    generate_parser.add_argument("--conditioning", choices=["conditional", "unconditional"], default="conditional")
    generate_parser.add_argument("--seed-smiles", default=None)
    generate_parser.add_argument("--sequence", default=None)
    generate_parser.add_argument("--dataset", choices=["davis", "kiba"], default=None)
    generate_parser.add_argument("--target-id", default=None)
    generate_parser.add_argument("--affinity", type=float, default=7.0)
    generate_parser.add_argument("--num-samples", type=int, default=100)
    generate_parser.add_argument("--batch-size", type=int, default=32)
    generate_parser.add_argument("--max-len", type=int, default=120)
    generate_parser.add_argument("--temperature", type=float, default=1.0)
    generate_parser.add_argument("--top-k", type=int, default=None)
    generate_parser.add_argument("--top-p", type=float, default=None)
    generate_parser.add_argument("--min-qed", type=float, default=None)
    generate_parser.add_argument("--max-sa", type=float, default=None)
    generate_parser.add_argument("--lipinski", action="store_true")
    generate_parser.add_argument("--novelty-reference", type=Path, default=None)
    generate_parser.add_argument("--affinity-checkpoint", type=Path, default=None)
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--device", default=None)
    generate_parser.add_argument("--output", type=Path, default=Path("generated_molecules.csv"))
    generate_parser.set_defaults(func=generate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
