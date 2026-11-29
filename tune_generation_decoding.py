"""Validation-only decoding sweep for target-conditioned DeepDTAGen."""

from __future__ import annotations

import argparse
import csv
import json
import math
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


def decoding_gate(metrics: dict) -> bool:
    return (
        metrics["validity"] >= 0.70
        and metrics["novelty"] >= 0.50
        and metrics["mean_qed"] >= 0.50
        and metrics["mean_sa"] <= 4.0
    )


def decoding_objective(metrics: dict) -> float:
    # The shared "diversity" metric is mean pairwise Tanimoto similarity;
    # subtract it so lower molecular redundancy increases the objective.
    similarity = metrics.get("diversity", float("nan"))
    diversity_distance = 1.0 - similarity if math.isfinite(similarity) else 0.0
    affinity = metrics.get("heldout_affinity_mean", 0.0)
    affinity = affinity if math.isfinite(affinity) else 0.0
    return metrics["novelty"] + diversity_distance + affinity * 0.01


def select_decoding_result(results: list[dict]) -> tuple[dict, bool]:
    if not results:
        raise ValueError("At least one decoding result is required")
    eligible = [result for result in results if decoding_gate(result["metrics"])]
    if eligible:
        return max(eligible, key=lambda result: decoding_objective(result["metrics"])), True
    chemically_valid = [
        result for result in results
        if result["metrics"]["validity"] >= 0.70
        and result["metrics"]["mean_qed"] >= 0.50
        and result["metrics"]["mean_sa"] <= 4.0
    ]
    if chemically_valid:
        return max(chemically_valid, key=lambda result: decoding_objective(result["metrics"])), False
    return max(results, key=lambda result: result["metrics"]["validity"] + result["metrics"]["novelty"]), False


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
    parser.add_argument("--desired-affinity", type=float, action="append", default=None, help="repeat to sweep multiple conditioning values")
    parser.add_argument("--max-len", type=int, default=120)
    parser.add_argument("--seed-mode", choices=["seed", "latent"], default="seed")
    parser.add_argument("--latent-weight", type=float, default=1.0, help="1.0 is prior-only; lower values blend a seed latent")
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
    references = [dataset.rows[index]["compound_iso_smiles"] for index in pair_indices]
    graph_seeds = list(references)
    if args.mode == "drug_held_out":
        seed_rng = np.random.default_rng(args.seed + 1)
        graph_seeds = seed_rng.choice(fit_smiles, size=len(pair_indices), replace=True).tolist()
        references = list(graph_seeds)
    seeds = list(graph_seeds)
    if args.seed_mode == "latent":
        seeds = [""] * len(pair_indices)
    model = DeepDTAGenGenerative(tokenizer, transformer_dropout=0.0 if device.type == "mps" else 0.1)
    model.load_state_dict(load_state(args.checkpoint), strict=True)
    model.to(device).eval()
    scorer = None
    if args.affinity_checkpoint:
        scorer = DeepDTAGenAffinity()
        scorer.load_state_dict(load_state(args.affinity_checkpoint), strict=True)
        scorer.to(device).eval()
    decoding_configs = [
        {"name": "temp_0.8", "temperature": 0.8, "top_k": None, "top_p": None},
        {"name": "temp_0.9_topk40", "temperature": 0.9, "top_k": 40, "top_p": None},
        {"name": "temp_1.0_topp95", "temperature": 1.0, "top_k": None, "top_p": 0.95},
        {"name": "temp_1.1_topk40_topp95", "temperature": 1.1, "top_k": 40, "top_p": 0.95},
        {"name": "temp_1.3_topk60_topp95", "temperature": 1.3, "top_k": 60, "top_p": 0.95},
        {"name": "temp_1.5_topk60_topp90", "temperature": 1.5, "top_k": 60, "top_p": 0.90},
        {"name": "temp_1.7_topk80_topp90", "temperature": 1.7, "top_k": 80, "top_p": 0.90},
        {"name": "temp_2.0_topk100_topp85", "temperature": 2.0, "top_k": 100, "top_p": 0.85},
    ]
    affinity_values = args.desired_affinity or [7.0]
    configs = []
    for affinity in affinity_values:
        for decoding in decoding_configs:
            name = decoding["name"] if len(affinity_values) == 1 else f"aff{affinity:g}_{decoding['name']}"
            configs.append({**decoding, "name": name, "desired_affinity": affinity, "seed_mode": args.seed_mode, "latent_weight": args.latent_weight})
    results = []
    for config in configs:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        texts = []
        for start in range(0, len(pair_indices), args.batch_size):
            selected_pairs = pair_indices[start : start + args.batch_size]
            selected_seeds = seeds[start : start + args.batch_size]
            selected_graph_seeds = graph_seeds[start : start + args.batch_size]
            affinity = torch.full((len(selected_pairs),), config["desired_affinity"], dtype=torch.float32, device=device)
            if args.seed_mode == "latent":
                target = torch.stack([dataset.proteins[index] for index in selected_pairs]).to(device)
                seed_inputs = None
                if args.latent_weight < 1.0:
                    x, edge_index, batch, num_nodes, _ = batch_inputs(dataset, selected_pairs, selected_graph_seeds, device)
                    seed_inputs = (x, edge_index, batch, num_nodes)
                tokens = model.generate_conditioned_latent(
                    target, affinity,
                    random_sample=True, max_len=args.max_len,
                    temperature=config["temperature"], top_k=config["top_k"], top_p=config["top_p"],
                    seed_inputs=seed_inputs, latent_weight=args.latent_weight,
                )
            else:
                x, edge_index, batch, num_nodes, target = batch_inputs(dataset, selected_pairs, selected_seeds, device)
                tokens = model.generate(
                    x, edge_index, batch, num_nodes, target, affinity,
                    random_sample=True, max_len=args.max_len,
                    temperature=config["temperature"], top_k=config["top_k"], top_p=config["top_p"],
                )
            texts.extend(tokenizer.get_text(tokens))
        metrics, rows = generation_metrics(texts, fit_smiles, [dataset.rows[index]["compound_iso_smiles"] for index in pair_indices], references)
        for row, pair_index, seed, reference in zip(rows, pair_indices, seeds, references):
            row["target_sequence"] = dataset.rows[pair_index]["target_sequence"]
            row["seed_smiles"] = seed
            row["reference_smiles"] = reference
        if scorer is not None:
            affinity_scores(rows, scorer, device, args.batch_size)
            values = [row["heldout_affinity"] for row in rows if row["valid"]]
            metrics["heldout_affinity_mean"] = float(np.mean(values)) if values else float("nan")
        write_generation_csv(args.output_dir / f"{config['name']}.csv", rows)
        results.append({"config": config, "metrics": metrics})
        print(config["name"], json.dumps(metrics, allow_nan=True), flush=True)
    selected, gate_passed = select_decoding_result(results)
    output = {
        "mode": args.mode,
        "seed_mode": args.seed_mode,
        "latent_weight": args.latent_weight,
        "selected": selected,
        "gate_passed": gate_passed,
        "eligible_configs": sum(decoding_gate(result["metrics"]) for result in results),
        "results": results,
        "benchmark_used": False,
    }
    (args.output_dir / "decoding_tuning.json").write_text(json.dumps(output, indent=2, allow_nan=True) + "\n")
    print("SELECTED", json.dumps(selected, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
