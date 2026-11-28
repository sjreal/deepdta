"""Create group-disjoint KIBA target/drug generation benchmark splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["compound_iso_smiles", "target_smiles", "target_sequence", "affinity"])
        writer.writeheader()
        writer.writerows(rows)


def grouped_split(rows: list[dict], group_field: str, seed: int, benchmark_fraction: float = 0.20, validation_fraction: float = 0.05):
    groups = sorted({row[group_field] for row in rows})
    random.Random(seed).shuffle(groups)
    benchmark_count = round(len(groups) * benchmark_fraction)
    benchmark_groups = set(groups[:benchmark_count])
    remaining = groups[benchmark_count:]
    validation_count = round(len(groups) * validation_fraction)
    validation_groups = set(remaining[:validation_count])
    fit_groups = set(remaining[validation_count:])
    partitions = {"fit": [], "validation": [], "benchmark": []}
    for row in rows:
        group = row[group_field]
        partition = "benchmark" if group in benchmark_groups else "validation" if group in validation_groups else "fit"
        partitions[partition].append(row)
    if not fit_groups & {row[group_field] for row in partitions["fit"]}:
        raise RuntimeError("Empty fit split")
    for left, right in (("fit", "validation"), ("fit", "benchmark"), ("validation", "benchmark")):
        overlap = {row[group_field] for row in partitions[left]} & {row[group_field] for row in partitions[right]}
        if overlap:
            raise RuntimeError(f"Group overlap between {left} and {right}: {len(overlap)}")
    return partitions, {"fit_groups": len(fit_groups), "validation_groups": len(validation_groups), "benchmark_groups": len(benchmark_groups)}


def summarize(rows: list[dict], group_field: str) -> dict:
    affinities = [float(row["affinity"]) for row in rows]
    return {
        "pairs": len(rows),
        "unique_drugs": len({row["compound_iso_smiles"] for row in rows}),
        "unique_targets": len({row["target_sequence"] for row in rows}),
        "held_out_groups": len({row[group_field] for row in rows}),
        "affinity_min": min(affinities),
        "affinity_mean": sum(affinities) / len(affinities),
        "affinity_max": max(affinities),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("references/DeepDTAGen/data/kiba_train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/kiba_generation_benchmarks"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_rows(args.input)
    metadata = {
        "source": str(args.input),
        "source_pairs": len(rows),
        "seed": args.seed,
        "official_test_used": False,
        "note": "Official test remains untouched. Fit/validation/benchmark are group-disjoint within official training data.",
        "splits": {},
    }
    for mode, field in (("target_held_out", "target_sequence"), ("drug_held_out", "compound_iso_smiles")):
        partitions, group_counts = grouped_split(rows, field, args.seed)
        mode_dir = args.output_dir / mode
        for name, partition_rows in partitions.items():
            write_rows(mode_dir / f"{name}.csv", partition_rows)
        metadata["splits"][mode] = {
            "group_field": field,
            **group_counts,
            "partitions": {name: summarize(partition_rows, field) for name, partition_rows in partitions.items()},
        }
        counts = Counter(name for name, partition_rows in partitions.items() for _ in partition_rows)
        print(mode, dict(counts), group_counts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote benchmark splits to {args.output_dir}")


if __name__ == "__main__":
    main()
