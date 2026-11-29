# KIBA generation benchmark protocol

## Status

The group-held-out benchmark is complete. Target-held-out training early-stopped
at epoch 10 and selected epoch 2 (validation MSE 0.727179); drug-held-out
training completed 12 epochs and selected epoch 5 (validation MSE 0.663691).
Benchmark version 1 failed while loading the SA score asset, before any metrics
were saved. Version 2 reused the target checkpoint, trained the drug-held-out
model, and completed all four generation evaluations.

Conditional validity was 41.02% for target-held-out and 79.69% for drug-held-out,
versus 1.95% and 8.20% unconditional. Drug-held-out conditional novelty against
fit plus benchmark drugs was only 10.00%, indicating substantial reconstruction
of fit-visible chemistry. Full results, numerical audit, and limitations are in
`kaggle/GENERATION_BENCHMARK_RESULTS.md` and
`deepdtagen_generation_benchmark_results.ipynb`.

The earlier 45k KIBA pilot uses a random interaction split, so its validation
drugs and targets are not group-held-out. A model must be fine-tuned on one of
the group-disjoint fit splits before its held-out results are interpreted.

## Group-disjoint splits

`prepare_kiba_generation_benchmarks.py` reads the 98,733 official KIBA training
interactions and creates two independent protocols with seed 42:

| Protocol | Held-out group | Fit pairs | Validation pairs | Benchmark pairs |
|---|---|---:|---:|---:|
| Target-held-out | protein sequence | 75,959 | 3,602 | 19,172 |
| Drug-held-out | canonical input drug SMILES | 74,538 | 4,726 | 19,469 |

Group counts:

| Protocol | Fit groups | Validation groups | Benchmark groups |
|---|---:|---:|---:|
| Target-held-out | 172 targets | 11 targets | 46 targets |
| Drug-held-out | 1,528 drugs | 102 drugs | 407 drugs |

All three partitions are mutually disjoint in the held-out group field. The
official 19,653-pair KIBA test fold is not used to construct these generation
benchmarks and remains untouched.

Reproduce the splits:

```bash
uv run prepare_kiba_generation_benchmarks.py
```

Outputs are under `data/kiba_generation_benchmarks/<protocol>/`:

- `fit.csv`: model-fitting interactions.
- `validation.csv`: checkpoint selection only.
- `benchmark.csv`: one-time generation benchmark.
- `metadata.json`: counts, affinity summaries, and overlap checks.

## Conditioning protocol

Conditional generation uses:

- a molecular seed graph,
- the benchmark protein sequence,
- a prespecified desired affinity of 7.0,
- stochastic decoding with a fixed seed.

`--seed-mode benchmark` supplies the benchmark drug graph and is explicitly a
held-out-seed reconstruction/optimization task. `--seed-mode fit` supplies a
fit-set drug graph and must be used for drug-held-out experiments that should
not expose the benchmark drug to the generator. Neither mode is target-only de
novo generation, because both provide a molecular seed.

The measured benchmark affinity is never passed to the generator. This avoids
the affinity leakage present in the earlier reconstruction-style pilot
diagnostic.

Unconditional generation uses the same checkpoint and sample budget. Benchmark
targets are assigned round-robin only for frozen-model affinity scoring; they
are not supplied to the unconditional decoder.

## Metrics

`deepdta/generation_metrics.py` reports:

- validity over all samples;
- uniqueness over all canonical outputs, plus valid-only uniqueness;
- novelty against fit drugs and against fit plus benchmark drugs;
- mean pairwise Tanimoto diversity among unique valid molecules;
- mean/median QED among unique valid molecules;
- mean/median synthetic accessibility (SA), lower is easier to synthesize;
- Lipinski compliance fraction;
- mean/median nearest-neighbor Tanimoto to benchmark drugs.

QED, SA, diversity, Lipinski, and similarity summaries are computed over unique
valid molecules. Counts and validity always retain the full sample denominator.

The SA implementation is RDKit's `Contrib/SA_Score/sascorer.py` with its
`fpscores.pkl.gz` data, redistributed under the BSD notice included in that
source file. It implements Ertl and Schuffenhauer's 2009 synthetic accessibility
score.

## Frozen affinity scoring

By default, generated molecules are scored with the official frozen KIBA
DeepDTAGen affinity checkpoint, not with the generator's own affinity head.
Because that official checkpoint saw the source KIBA training interactions,
these scores are labeled an **in-distribution frozen-model proxy**, not a
held-out affinity estimate. Conditional molecules are scored against their
conditioning target. Unconditional molecules are scored against their assigned
benchmark target so both modes use the same target panel.

For held-out affinity scoring, train and select a separate scorer on the
matching fit/validation split, record its training-group hashes in the
checkpoint, and pass `--affinity-scope held_out`. The benchmark refuses held-out
scoring when those identities do not match. Use `--affinity-checkpoint` to
select the scorer or `--skip-affinity` for generation-only metrics.

### Validation target enrichment

`analyze_target_enrichment.py` verifies the scorer's fit/validation/tokenizer
hashes before scoring. For each held-out validation target it compares:

- molecules generated for that target scored on the target versus other targets;
- the same conditional molecules versus a shared unconditional set;
- known validation drugs on their own target versus other targets.

It reports macro target specificity, target rank, and the positive-target
fraction. This is a validation diagnostic, not a benchmark claim.

```bash
uv run --no-project --python .venv-deepdtagen/bin/python \
  analyze_target_enrichment.py \
  --conditional-csv <validation-generated.csv> \
  --unconditional-csv <validation-unconditional.csv> \
  --reference-csv data/kiba_generation_benchmarks/target_held_out/validation.csv \
  --fit-dir data/kiba_generation_benchmarks/target_held_out \
  --checkpoint <heldout-scorer-best.pt> \
  --tokenizer data/chembl50k/tokenizer.pkl \
  --output logs/target_enrichment/per_target.csv
```

## Commands

```bash
# Target-conditioned, target-held-out
uv run benchmark_generation.py \
  --mode target_held_out \
  --conditioning conditional \
  --checkpoint <fine-tuned-best.pt> \
  --tokenizer data/chembl50k/tokenizer.pkl \
  --num-pairs 256 \
  --output-dir logs/generation-target-held-out-conditional

# Unconditional baseline on the same protocol and seed
uv run benchmark_generation.py \
  --mode target_held_out \
  --conditioning unconditional \
  --checkpoint <fine-tuned-best.pt> \
  --tokenizer data/chembl50k/tokenizer.pkl \
  --num-pairs 256 \
  --output-dir logs/generation-target-held-out-unconditional

# Repeat with --mode drug_held_out --seed-mode fit for drug-held-out evaluation
```

Each run writes `metrics.json` and `generated.csv`. The benchmark refuses a
generator whose recorded fit drug/target hashes do not match the selected split.
`--allow-unguarded` is available only for explicitly labeled baselines such as
the unconditional pretraining checkpoint.

To train on a prepared split without consuming its benchmark partition:

```bash
uv run finetune_deepdtagen.py \
  --data-dir data/kiba_generation_benchmarks/target_held_out \
  --train-csv fit.csv \
  --val-csv validation.csv \
  --skip-test \
  --checkpoint <initialization.pt> \
  --tokenizer data/chembl50k/tokenizer.pkl
```

Final notebooks should use one chart per cell and must not tune decoding or
checkpoint choice on these benchmark outputs.
