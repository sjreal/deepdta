"""Benchmark conditional or unconditional DeepDTAGen on held-out KIBA groups."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from deepdta.cache_identity import values_sha256
from deepdta.conditional_data import DeepDTAGenPairDataset
from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_data import encode_protein, smile_to_graph
from deepdta.deepdtagen_generation import DeepDTAGenGenerative, load_tokenizer
from deepdta.generation_metrics import generation_metrics


def read_smiles(path: Path, field: str = "compound_iso_smiles") -> list[str]:
    with path.open(newline="") as handle:
        return [row[field] for row in csv.DictReader(handle)]


def resolve_device(value: str | None) -> torch.device:
    if value:
        return torch.device(value)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_generator(checkpoint: Path, tokenizer_path: Path, device: torch.device):
    tokenizer = load_tokenizer(tokenizer_path)
    model = DeepDTAGenGenerative(tokenizer, transformer_dropout=0.0 if device.type == "mps" else 0.1)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.to(device).eval(), state.get("config", {})


def load_affinity_scorer(checkpoint: Path | None, device: torch.device):
    if checkpoint is None:
        return DeepDTAGenAffinity().to(device).eval(), {}
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    raw = state.get("model", state)
    scorer = DeepDTAGenAffinity()
    scorer.load_state_dict({key: value for key, value in raw.items() if key.startswith(("encoder.", "cnn.", "fc."))}, strict=True)
    return scorer.to(device).eval(), state.get("config", {})


@torch.no_grad()
def score_generated(rows: list[dict], scorer: DeepDTAGenAffinity, device: torch.device, batch_size: int) -> None:
    valid_indices = [index for index, row in enumerate(rows) if row["valid"]]
    for start in range(0, len(valid_indices), batch_size):
        selected = valid_indices[start : start + batch_size]
        xs, edges, batches, targets = [], [], [], []
        offset = 0
        for graph_id, row_index in enumerate(selected):
            row = rows[row_index]
            graph = smile_to_graph(row["smiles"])
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edges.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            targets.append(encode_protein(row["target_sequence"]))
            offset += num_nodes
        prediction = scorer(
            torch.cat(xs).to(device),
            torch.cat(edges, dim=1).to(device),
            torch.cat(batches).to(device),
            torch.stack(targets).to(device),
        )
        for row_index, value in zip(selected, prediction.squeeze(1).float().cpu().tolist()):
            rows[row_index]["affinity_score"] = float(value)


def generation_batch(dataset: DeepDTAGenPairDataset, pair_indices: list[int], seed_smiles: list[str], device: torch.device):
    xs, edges, batches, sizes, targets = [], [], [], [], []
    offset = 0
    for graph_id, (pair_index, smiles) in enumerate(zip(pair_indices, seed_smiles)):
        graph = smile_to_graph(smiles)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["target_held_out", "drug_held_out"], required=True)
    parser.add_argument("--conditioning", choices=["conditional", "unconditional"], required=True)
    parser.add_argument("--split-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--affinity-checkpoint", type=Path, default=Path("data/deepdtagen/reference/models/deepdtagen_model_kiba.pth"))
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--num-pairs", type=int, default=256)
    parser.add_argument("--samples-per-pair", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--desired-affinity", type=float, default=7.0)
    parser.add_argument("--seed-mode", choices=["benchmark", "fit"], default="benchmark")
    parser.add_argument("--allow-unguarded", action="store_true")
    parser.add_argument("--affinity-scope", choices=["in_distribution_proxy", "held_out"], default="in_distribution_proxy")
    parser.add_argument("--max-len", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-affinity", action="store_true")
    args = parser.parse_args()

    if args.num_pairs < 1 or args.samples_per_pair < 1:
        raise ValueError("num-pairs and samples-per-pair must be positive")
    device = resolve_device(args.device)
    split_dir = args.split_dir or Path("data/kiba_generation_benchmarks") / args.mode
    output_dir = args.output_dir or Path("logs") / f"generation-{args.mode}-{args.conditioning}"
    output_dir.mkdir(parents=True, exist_ok=True)
    train_smiles = read_smiles(split_dir / "fit.csv")
    tokenizer = load_tokenizer(args.tokenizer)
    train_targets = read_smiles(split_dir / "fit.csv", "target_sequence")
    benchmark_smiles = read_smiles(split_dir / "benchmark.csv")
    cache_path = args.cache_path or output_dir / "benchmark_cache.pt"
    dataset = DeepDTAGenPairDataset(split_dir / "benchmark.csv", tokenizer, cache_path)
    rng = np.random.default_rng(args.seed)
    pair_indices = rng.choice(len(dataset), size=min(args.num_pairs, len(dataset)), replace=False)
    total_samples = len(pair_indices) * args.samples_per_pair

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model, generator_config = load_generator(args.checkpoint, args.tokenizer, device)
    expected_drugs = values_sha256(train_smiles)
    expected_targets = values_sha256(train_targets)
    if not args.allow_unguarded:
        if not generator_config.get("train_drugs_sha256"):
            raise ValueError("Generator checkpoint has no training-split identity; use --allow-unguarded only for explicitly unguarded baselines")
        if generator_config.get("train_drugs_sha256") != expected_drugs or generator_config.get("train_targets_sha256") != expected_targets:
            raise ValueError("Generator training groups do not match this benchmark fit split")
    generated = []
    pair_for_sample = []
    seed_for_sample = []
    if args.conditioning == "conditional":
        expanded = [int(index) for index in pair_indices for _ in range(args.samples_per_pair)]
        for start in range(0, len(expanded), args.batch_size):
            selected = expanded[start : start + args.batch_size]
            if args.seed_mode == "benchmark":
                seeds = [dataset.rows[pair_index]["compound_iso_smiles"] for pair_index in selected]
            else:
                seeds = [train_smiles[pair_index % len(train_smiles)] for pair_index in selected]
            x, edge_index, batch, num_nodes, target = generation_batch(dataset, selected, seeds, device)
            affinity = torch.full((len(selected),), args.desired_affinity, dtype=torch.float32, device=device)
            tokens = model.generate(x, edge_index, batch, num_nodes, target, affinity, random_sample=True, max_len=args.max_len, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
            generated.extend(tokenizer.get_text(tokens))
            pair_for_sample.extend(selected)
            seed_for_sample.extend(seeds)
    else:
        for start in range(0, total_samples, args.batch_size):
            count = min(args.batch_size, total_samples - start)
            tokens = model.generate_unconditional(count, device=device, random_sample=True, max_len=args.max_len, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
            generated.extend(tokenizer.get_text(tokens))
            pair_for_sample.extend([int(pair_indices[index % len(pair_indices)]) for index in range(start, start + count)])
            seed_for_sample.extend([""] * count)

    rows = []
    for text, pair_index, seed_smiles in zip(generated, pair_for_sample, seed_for_sample):
        pair = dataset.rows[pair_index]
        rows.append({
            "sample_index": len(rows),
            "raw_smiles": text,
            "smiles": text,
            "valid": False,
            "pair_index": pair_index,
            "seed_smiles": seed_smiles,
            "target_sequence": pair["target_sequence"],
            "desired_affinity": args.desired_affinity if args.conditioning == "conditional" else None,
            "affinity_score": None,
        })

    metrics, metric_rows = generation_metrics(generated, train_smiles, benchmark_smiles, benchmark_smiles)
    for row, metric_row in zip(rows, metric_rows):
        row.update({key: metric_row[key] for key in ("smiles", "valid", "qed", "sa", "lipinski", "nearest_tanimoto", "novel_train", "novel_benchmark", "novel_fit_plus_benchmark")})
    if not args.skip_affinity:
        scorer, scorer_config = load_affinity_scorer(args.affinity_checkpoint, device)
        if args.affinity_scope == "held_out" and (scorer_config.get("train_drugs_sha256") != expected_drugs or scorer_config.get("train_targets_sha256") != expected_targets):
            raise ValueError("Held-out affinity scoring requires a scorer trained and selected on the matching fit/validation split")
        score_generated(rows, scorer, device, args.batch_size)
        scores = [row["affinity_score"] for row in rows if row["valid"]]
        metrics.update({
            "affinity_scorer": str(args.affinity_checkpoint) if args.affinity_checkpoint else "randomly initialized (not recommended)",
            "affinity_score_scope": args.affinity_scope,
            "affinity_score_mean": float(np.mean(scores)) if scores else float("nan"),
            "affinity_score_median": float(np.median(scores)) if scores else float("nan"),
            "affinity_score_valid_count": len(scores),
        })

    metrics.update({
        "mode": args.mode,
        "conditioning": args.conditioning,
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "split_dir": str(split_dir),
        "num_pairs": len(pair_indices),
        "samples_per_pair": args.samples_per_pair,
        "total_samples": total_samples,
        "desired_affinity": args.desired_affinity,
        "seed_mode": args.seed_mode if args.conditioning == "conditional" else "none",
        "generator_training_split_guarded": not args.allow_unguarded,
        "affinity_score_scope": args.affinity_scope if not args.skip_affinity else "not_evaluated",
        "max_len": args.max_len,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
        "device": str(device),
    })
    fields = [
        "sample_index", "raw_smiles", "smiles", "valid", "qed", "sa", "lipinski", "nearest_tanimoto",
        "novel_train", "novel_benchmark", "novel_fit_plus_benchmark", "pair_index", "seed_smiles", "target_sequence",
        "desired_affinity", "affinity_score",
    ]
    csv_tmp = output_dir / "generated.csv.tmp"
    with csv_tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_tmp, output_dir / "generated.csv")
    metrics_tmp = output_dir / "metrics.json.tmp"
    metrics_tmp.write_text(json.dumps(metrics, indent=2, allow_nan=True) + "\n")
    os.replace(metrics_tmp, output_dir / "metrics.json")
    print(json.dumps(metrics, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
