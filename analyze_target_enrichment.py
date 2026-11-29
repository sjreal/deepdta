"""Measure target-specific enrichment on a held-out validation partition."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from deepdta.cache_identity import file_sha256, tokenizer_fingerprint, values_sha256
from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_data import encode_protein, smile_to_graph
from deepdta.deepdtagen_generation import load_tokenizer
from deepdta.generation_metrics import canonicalize


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def valid_unique_smiles(rows: list[dict]) -> list[str]:
    outputs = set()
    for row in rows:
        if str(row.get("valid", "True")).lower() != "true":
            continue
        canonical, mol = canonicalize(row["smiles"])
        if mol is not None:
            outputs.add(canonical)
    return sorted(outputs)


def verify_scorer_identity(state: dict, fit_dir: Path, tokenizer_path: Path) -> dict:
    config = state.get("config", {})
    fit_rows = read_rows(fit_dir / "fit.csv")
    validation_rows = read_rows(fit_dir / "validation.csv")
    tokenizer = load_tokenizer(tokenizer_path)
    expected = {
        "fit_csv_sha256": file_sha256(fit_dir / "fit.csv"),
        "validation_csv_sha256": file_sha256(fit_dir / "validation.csv"),
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "train_drugs_sha256": values_sha256(row["compound_iso_smiles"] for row in fit_rows),
        "train_targets_sha256": values_sha256(row["target_sequence"] for row in fit_rows),
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Scorer identity mismatch for {key}")
    return expected


@torch.no_grad()
def score_pairs(
    pairs: set[tuple[str, str]],
    model: DeepDTAGenAffinity,
    device: torch.device,
    batch_size: int,
) -> dict[tuple[str, str], float]:
    ordered = sorted(pairs)
    outputs: dict[tuple[str, str], float] = {}
    for start in range(0, len(ordered), batch_size):
        selected = ordered[start : start + batch_size]
        xs, edges, batches, targets = [], [], [], []
        offset = 0
        for graph_id, (smiles, sequence) in enumerate(selected):
            graph = smile_to_graph(smiles)
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edges.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            targets.append(encode_protein(sequence))
            offset += num_nodes
        prediction = model(
            torch.cat(xs).to(device),
            torch.cat(edges, dim=1).to(device),
            torch.cat(batches).to(device),
            torch.stack(targets).to(device),
        ).squeeze(1).float().cpu().tolist()
        for pair, value in zip(selected, prediction):
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite affinity score for {pair[0]}")
            outputs[pair] = float(value)
    return outputs


def conditioned_target_rank(own_score: float, other_scores: list[float]) -> int:
    return 1 + sum(score > own_score for score in other_scores)


def summarize_target_records(records: list[dict]) -> dict:
    if not records:
        raise ValueError("At least one target record is required")

    def mean_field(field: str) -> float:
        return float(np.mean([record[field] for record in records]))

    return {
        "targets": len(records),
        "mean_conditional_own_target": mean_field("conditional_own_mean"),
        "mean_conditional_other_targets": mean_field("conditional_other_mean"),
        "mean_conditional_specificity": mean_field("conditional_specificity"),
        "fraction_conditional_specificity_positive": float(np.mean([record["conditional_specificity"] > 0 for record in records])),
        "mean_conditional_target_rank": mean_field("conditional_target_rank"),
        "fraction_conditional_target_rank_one": float(np.mean([record["conditional_target_rank"] == 1 for record in records])),
        "mean_conditional_vs_unconditional": mean_field("conditional_vs_unconditional"),
        "mean_reference_specificity": mean_field("reference_specificity"),
        "mean_reference_target_rank": mean_field("reference_target_rank"),
        "mean_conditional_minus_reference": mean_field("conditional_minus_reference"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditional-csv", type=Path, required=True)
    parser.add_argument("--unconditional-csv", type=Path, default=None)
    parser.add_argument("--reference-csv", type=Path, required=True, help="held-out validation CSV with known drugs")
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw = state.get("model", state)
    identity = verify_scorer_identity(state, args.fit_dir, args.tokenizer)
    model = DeepDTAGenAffinity()
    model.load_state_dict({key: value for key, value in raw.items() if key.startswith(("encoder.", "cnn.", "fc."))}, strict=True)
    model.to(device).eval()

    conditional_rows = read_rows(args.conditional_csv)
    conditional: dict[str, list[str]] = defaultdict(list)
    for row in conditional_rows:
        if str(row.get("valid", "True")).lower() == "true":
            canonical, mol = canonicalize(row["smiles"])
            if mol is not None:
                conditional[row["target_sequence"]].append(canonical)
    conditional = {target: sorted(set(smiles)) for target, smiles in conditional.items()}
    if not conditional:
        raise ValueError("No valid conditional molecules found")

    reference: dict[str, list[str]] = defaultdict(list)
    for row in read_rows(args.reference_csv):
        reference[row["target_sequence"]].append(row["compound_iso_smiles"])
    reference = {target: sorted(set(smiles)) for target, smiles in reference.items()}
    unknown_targets = set(conditional) - set(reference)
    if unknown_targets:
        raise ValueError("Conditional targets are not all present in the held-out reference partition")
    if not set(conditional) <= set(reference):
        raise ValueError("Conditional/reference target mismatch")

    unconditional = valid_unique_smiles(read_rows(args.unconditional_csv)) if args.unconditional_csv else []
    targets = sorted(conditional)
    pairs: set[tuple[str, str]] = set()
    for target in targets:
        for smiles in conditional[target]:
            pairs.update((smiles, sequence) for sequence in targets)
        for smiles in reference[target]:
            pairs.update((smiles, sequence) for sequence in targets)
        if unconditional:
            pairs.update((smiles, target) for smiles in unconditional)
    scores = score_pairs(pairs, model, device, args.batch_size)

    records = []
    for target in targets:
        own_conditional = [scores[(smiles, target)] for smiles in conditional[target]]
        other_conditional = [
            scores[(smiles, sequence)]
            for smiles in conditional[target]
            for sequence in targets
            if sequence != target
        ]
        own_reference = [scores[(smiles, target)] for smiles in reference[target]]
        other_reference = [
            scores[(smiles, sequence)]
            for smiles in reference[target]
            for sequence in targets
            if sequence != target
        ]
        conditional_mean = float(np.mean(own_conditional))
        other_mean = float(np.mean(other_conditional)) if other_conditional else float("nan")
        reference_mean = float(np.mean(own_reference))
        reference_other = float(np.mean(other_reference)) if other_reference else float("nan")
        unconditional_mean = float(np.mean([scores[(smiles, target)] for smiles in unconditional])) if unconditional else float("nan")
        records.append({
            "target_index": targets.index(target),
            "target_sequence": target,
            "conditional_unique_valid": len(conditional[target]),
            "reference_unique_drugs": len(reference[target]),
            "unconditional_unique_valid": len(unconditional),
            "conditional_own_mean": conditional_mean,
            "conditional_other_mean": other_mean,
            "conditional_specificity": conditional_mean - other_mean,
            "conditional_target_rank": conditioned_target_rank(conditional_mean, [
                float(np.mean([scores[(smiles, sequence)] for smiles in conditional[target]]))
                for sequence in targets if sequence != target
            ]),
            "conditional_vs_unconditional": conditional_mean - unconditional_mean if unconditional else float("nan"),
            "reference_own_mean": reference_mean,
            "reference_other_mean": reference_other,
            "reference_specificity": reference_mean - reference_other,
            "reference_target_rank": conditioned_target_rank(reference_mean, [
                float(np.mean([scores[(smiles, sequence)] for smiles in reference[target]]))
                for sequence in targets if sequence != target
            ]),
            "conditional_minus_reference": conditional_mean - reference_mean,
        })

    summary = {
        "mode": "target_held_out",
        "checkpoint": str(args.checkpoint),
        "conditional_csv": str(args.conditional_csv),
        "unconditional_csv": str(args.unconditional_csv) if args.unconditional_csv else None,
        "reference_csv": str(args.reference_csv),
        "fit_dir": str(args.fit_dir),
        "scorer_identity_verified": True,
        "scorer_identity": identity,
        "benchmark_used": False,
        "scored_pairs": len(scores),
        **summarize_target_records(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=True), flush=True)


if __name__ == "__main__":
    main()
