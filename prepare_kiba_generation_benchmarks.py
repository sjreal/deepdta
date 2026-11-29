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


def grouped_split(
    rows: list[dict],
    group_field: str,
    seed: int,
    benchmark_fraction: float = 0.20,
    validation_fraction: float = 0.05,
    excluded_groups: set[str] | None = None,
):
    excluded_groups = excluded_groups or set()
    if not 0 <= benchmark_fraction < 1 or not 0 <= validation_fraction < 1 or benchmark_fraction + validation_fraction >= 1:
        raise ValueError("Split fractions must be non-negative and sum to less than one")
    groups = sorted({row[group_field] for row in rows} - excluded_groups)
    if not groups:
        raise RuntimeError("No eligible groups remain after exclusions")
    random.Random(seed).shuffle(groups)
    benchmark_count = round(len(groups) * benchmark_fraction)
    benchmark_groups = set(groups[:benchmark_count])
    remaining = groups[benchmark_count:]
    validation_count = round(len(groups) * validation_fraction)
    validation_groups = set(remaining[:validation_count])
    fit_groups = set(remaining[validation_count:])
    partitions = {"fit": [], "validation": [], "benchmark": []}
    eligible_rows = [row for row in rows if row[group_field] in groups]
    for row in eligible_rows:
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
    parser.add_argument("--benchmark-fraction", type=float, default=0.20)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--exclude-zero-affinity", action="store_true", help="drop KIBA zero sentinel labels")
    parser.add_argument(
        "--exclude-split-dir",
        type=Path,
        default=None,
        help="Exclude groups from this prior split's validation and benchmark partitions",
    )
    args = parser.parse_args()

    source_rows = read_rows(args.input)
    rows = [row for row in source_rows if not args.exclude_zero_affinity or float(row["affinity"]) > 0]
    metadata = {
        "source": str(args.input),
        "source_pairs": len(source_rows),
        "modeling_pairs": len(rows),
        "excluded_zero_labels": len(source_rows) - len(rows),
        "seed": args.seed,
        "benchmark_fraction": args.benchmark_fraction,
        "validation_fraction": args.validation_fraction,
        "exclude_split_dir": str(args.exclude_split_dir) if args.exclude_split_dir else None,
        "official_test_used": False,
        "note": "Official test remains untouched. Fit/validation/benchmark are group-disjoint within official training data.",
        "splits": {},
    }
    if args.exclude_split_dir:
        metadata["confirmation_requirement"] = (
            "Train final models and affinity scorers from scratch on this fit split; "
            "do not warm-start from a model trained on the prior fit partition."
        )
    for mode, field in (("target_held_out", "target_sequence"), ("drug_held_out", "compound_iso_smiles")):
        excluded_groups: set[str] = set()
        if args.exclude_split_dir:
            for partition in ("validation", "benchmark"):
                excluded_groups.update(row[field] for row in read_rows(args.exclude_split_dir / mode / f"{partition}.csv"))
        eligible_rows = [row for row in rows if row[field] not in excluded_groups]
        partitions, group_counts = grouped_split(
            eligible_rows,
            field,
            args.seed,
            benchmark_fraction=args.benchmark_fraction,
            validation_fraction=args.validation_fraction,
            excluded_groups=excluded_groups,
        )
        mode_dir = args.output_dir / mode
        for name, partition_rows in partitions.items():
            write_rows(mode_dir / f"{name}.csv", partition_rows)
        metadata["splits"][mode] = {
            "group_field": field,
            "excluded_prior_groups": len(excluded_groups),
            "eligible_source_pairs": len(eligible_rows),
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
