# KIBA generation confirmation protocol

## Why the seed-43 candidate was rejected

A new random seed does not create an untouched benchmark when the earlier
seed-42 fit/validation/benchmark partitions have already been consumed. The
candidate seed-43 benchmark overlapped prior groups as follows:

| Mode | Prior validation groups | Prior benchmark groups | Prior fit groups |
|---|---:|---:|---:|
| Target-held-out | 2 | 9 | 35 |
| Drug-held-out | 27 | 87 | 293 |

The seed-43 files are therefore exploratory only and must not be used for a
confirmation claim.

## Predeclared nested seed-44 split

The replacement split uses seed 44 and excludes every group present in the
seed-42 validation or benchmark partitions before drawing new fit, validation,
and benchmark groups. It also excludes the single KIBA zero sentinel.

| Mode | Partition | Pairs | Held-out groups |
|---|---|---:|---:|
| Target-held-out | Fit | 54,742 | 116 |
| Target-held-out | Validation | 4,281 | 10 |
| Target-held-out | Benchmark | 16,935 | 46 |
| Drug-held-out | Fit | 49,329 | 1,023 |
| Drug-held-out | Validation | 4,736 | 92 |
| Drug-held-out | Benchmark | 20,473 | 413 |

`data/kiba_generation_confirmation_nested/audit.json` records zero overlap with
prior validation/benchmark groups, zero fit/validation/benchmark group overlap,
zero remaining zero labels, and SHA-256 hashes for every partition.

## Required confirmation training

1. Select all hyperparameters and decoding settings on the seed-42 validation
   partitions and/or the nested validation partitions only.
2. Train the final conditional generator from the canonical corrected ChEMBL
   pretrained checkpoint on the nested fit partition. Do not warm-start from the
   seed-42 conditional candidate, because nested benchmark rows were present in
   the prior fit partition.
3. Train separate final affinity scorers from scratch on each nested fit
   partition and select them on the corresponding nested validation partition.
4. Freeze the selected generator, scorer, and decoding configuration before
   opening the nested benchmark partitions.
5. Evaluate each nested benchmark once and report all samples, including invalid
   outputs. Do not tune against benchmark results.

The official DeepDTAGen test fold remains untouched. No scale-up is permitted
until validation affinity, generation quality, and held-out target-enrichment
gates pass.

## Reproduction

```bash
uv run --no-project --python .venv-deepdtagen/bin/python \
  prepare_kiba_generation_benchmarks.py \
  --seed 44 \
  --benchmark-fraction 0.27 \
  --validation-fraction 0.06 \
  --exclude-split-dir data/kiba_generation_benchmarks \
  --exclude-zero-affinity \
  --output-dir data/kiba_generation_confirmation_nested
```
