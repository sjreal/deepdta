"""Validation-only decoding sweep for target-conditioned DeepDTAGen."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from deepdta.conditional_data import DeepDTAGenPairDataset
from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_data import encode_protein, smile_to_graph
from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer
from deepdta.generation_metrics import generation_metrics, write_generation_csv


def load_state(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state.get("model", state)


def read_smiles(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return [row["compound_iso_smiles"] for row in csv.DictReader(handle)]


def batch_inputs(dataset: DeepDTAGenPairDataset, pair_indices: list[int], seeds: list[str], device: torch.device):
    xs, edges, batches, sizes, targets = [], [], [], [], []
    offset = 0
    for graph_id, (pair_index, seed) in enumerate(zip(pair_indices, seeds)):
        graph = smile_to_graph(seed)
        num_nodes = graph.x.size(0)
        xs.append(graph.x)
        edges.append(graph.edge_index + offset)
        batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
        sizes.append(num_nodes)
        targets.append(dataset.proteins[pair_index])
        offset += num_nodes
    return (
        torch.cat(xs).to(device),
        torch.cat(edges, dim=1).to(device),
        torch.cat(batches).to(device),
        torch.tensor(sizes, dtype=torch.long, device=device),
        torch.stack(targets).to(device),
    )


@torch.no_grad()
def affinity_scores(rows: list[dict], scorer: DeepDTAGenAffinity, device: torch.device, batch_size: int) -> None:
    valid = [row for row in rows if row["valid"]]
    for start in range(0, len(valid), batch_size):
        selected = valid[start : start + batch_size]
        xs, edges, batches, targets = [], [], [], []
        offset = 0
        for graph_id, row in enumerate(selected):
            graph = smile_to_graph(row["smiles"])
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edges.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            targets.append(encode_protein(row["target_sequence"]))
            offset += num_nodes
        values = scorer(
            torch.cat(xs).to(device),
            torch.cat(edges, dim=1).to(device),
            torch.cat(batches).to(device),
            torch.stack(targets).to(device),
        ).squeeze(1).float().cpu().tolist()
        for row, value in zip(selected, values):
            row["heldout_affinity"] = float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["target_held_out", "drug_held_out"], required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--affinity-checkpoint", type=Path, default=None)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-pairs", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--desired-affinity", type=float, default=7.0)
    parser.add_argument("--max-len", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cuda"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer)
    dataset = DeepDTAGenPairDataset(args.split_dir / "validation.csv", tokenizer, args.cache_path)
    fit_smiles = read_smiles(args.split_dir / "fit.csv")
    rng = np.random.default_rng(args.seed)
    pair_indices = rng.choice(len(dataset), size=min(args.num_pairs, len(dataset)), replace=False).astype(int).tolist()
    seeds = [dataset.rows[index]["compound_iso_smiles"] for index in pair_indices]
    if args.mode == "drug_held_out":
        seeds = [fit_smiles[index % len(fit_smiles)] for index in pair_indices]
    model = DeepDTAGenGenerative(tokenizer, transformer_dropout=0.0 if device.type == "mps" else 0.1)
    model.load_state_dict(load_state(args.checkpoint), strict=True)
    model.to(device).eval()
    scorer = None
    if args.affinity_checkpoint:
        scorer = DeepDTAGenAffinity()
        scorer.load_state_dict(load_state(args.affinity_checkpoint), strict=True)
        scorer.to(device).eval()
    configs = [
        {"name": "temp_0.8", "temperature": 0.8, "top_k": None, "top_p": None},
        {"name": "temp_0.9_topk40", "temperature": 0.9, "top_k": 40, "top_p": None},
        {"name": "temp_1.0_topp95", "temperature": 1.0, "top_k": None, "top_p": 0.95},
        {"name": "temp_1.1_topk40_topp95", "temperature": 1.1, "top_k": 40, "top_p": 0.95},
    ]
    results = []
    for config in configs:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        texts = []
        for start in range(0, len(pair_indices), args.batch_size):
            selected_pairs = pair_indices[start : start + args.batch_size]
            selected_seeds = seeds[start : start + args.batch_size]
            x, edge_index, batch, num_nodes, target = batch_inputs(dataset, selected_pairs, selected_seeds, device)
            affinity = torch.full((len(selected_pairs),), args.desired_affinity, dtype=torch.float32, device=device)
            tokens = model.generate(
                x, edge_index, batch, num_nodes, target, affinity,
                random_sample=True, max_len=args.max_len,
                temperature=config["temperature"], top_k=config["top_k"], top_p=config["top_p"],
            )
            texts.extend(tokenizer.get_text(tokens))
        metrics, rows = generation_metrics(texts, fit_smiles, [dataset.rows[index]["compound_iso_smiles"] for index in pair_indices], seeds)
        for row, pair_index, seed in zip(rows, pair_indices, seeds):
            row["target_sequence"] = dataset.rows[pair_index]["target_sequence"]
            row["seed_smiles"] = seed
        if scorer is not None:
            affinity_scores(rows, scorer, device, args.batch_size)
            values = [row["heldout_affinity"] for row in rows if row["valid"]]
            metrics["heldout_affinity_mean"] = float(np.mean(values)) if values else float("nan")
        write_generation_csv(args.output_dir / f"{config['name']}.csv", rows)
        results.append({"config": config, "metrics": metrics})
        print(config["name"], json.dumps(metrics, allow_nan=True), flush=True)
    eligible = [
        result for result in results
        if result["metrics"]["validity"] >= 0.70
        and result["metrics"]["novelty"] >= 0.50
        and result["metrics"]["mean_qed"] >= 0.50
        and result["metrics"]["mean_sa"] <= 4.0
    ]
    if eligible:
        selected = max(eligible, key=lambda result: result["metrics"]["novelty"] + result["metrics"]["diversity"] + result["metrics"].get("heldout_affinity_mean", 0.0) * 0.01)
    else:
        selected = max(results, key=lambda result: result["metrics"]["validity"] + result["metrics"]["novelty"])
    output = {"mode": args.mode, "selected": selected, "results": results, "benchmark_used": False}
    (args.output_dir / "decoding_tuning.json").write_text(json.dumps(output, indent=2, allow_nan=True) + "\n")
    print("SELECTED", json.dumps(selected, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
