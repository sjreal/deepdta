# Model card: DeepDTAGen KIBA group-held-out generation

## Intended use

Research checkpoints for target-held-out reconstruction and fit-seed-conditioned
drug-held-out molecule generation. These are not production drug-design models
and do not establish held-out affinity improvement.

## Checkpoints

| Protocol | Selected epoch | Validation MSE | Benchmark conditioning |
|---|---:|---:|---|
| Target-held-out | 2 | 0.727179 | Benchmark drug seed + held-out protein + desired affinity 7.0 |
| Drug-held-out | 5 | 0.663691 | Fit-set drug seed + fit-visible protein + desired affinity 7.0 |

Both models initialize from the legacy epoch-30 ChEMBL checkpoint and use the
87-token ChEMBL tokenizer. Training uses 2×T4, fp16, and graph-aware data
parallelism.

## Generation results

| Protocol | Conditioning | Validity | Uniqueness | Novelty vs fit + benchmark | Mean QED | Mean SA | Lipinski |
|---|---|---:|---:|---:|---:|---:|---:|
| Target-held-out | Conditional | 41.02% | 100.0% | 100.0% | 0.4153 | 3.930 | 55.24% |
| Target-held-out | Unconditional | 1.95% | 100.0% | 100.0% | 0.2685 | 3.101 | 20.00% |
| Drug-held-out | Conditional | 79.69% | 90.63% | 10.00% | 0.5794 | 2.708 | 87.78% |
| Drug-held-out | Unconditional | 8.20% | 100.0% | 100.0% | 0.4332 | 2.720 | 57.14% |

Each row uses 256 samples. Novelty is computed over unique valid molecules.

## Affinity proxy

The official frozen KIBA DeepDTAGen checkpoint scored conditional/unconditional
outputs at mean 11.514/11.436 for target-held-out and 11.731/11.892 for
drug-held-out. These are **in-distribution proxy scores**, because the scorer
saw the source KIBA training data. They do not demonstrate target enrichment or
held-out affinity improvement.

## Numerical audit

- Combined training steps: 25,850; all used both GPUs.
- Target-held-out: all 11,870 losses finite.
- Drug-held-out: 10,292/13,980 losses finite. LM/KL became NaN at epoch 9,
  after the selected best epoch 5.
- Both selected model state dicts were independently checked and contain zero
  non-finite tensors.
- Benchmark generation used only the selected finite checkpoints.

The latest code computes VAE KL/latent statistics in fp32 and stops on a
non-finite loss while preserving the last completed checkpoint.

## Limitations and appropriate use

- Target-held-out evaluation is reconstruction with a fit-visible drug seed,
  not target-only de novo design.
- Drug-held-out evaluation uses a fit-set seed and mostly recovers fit-visible
  chemistry; only 10% of unique valid outputs are novel against fit plus
  benchmark drugs.
- Unconditional novelty is not meaningful evidence of useful generation
  because validity is very low.
- Diversity is low, and SA scores indicate nontrivial synthetic complexity.
- A separately trained held-out affinity scorer is required for held-out
  affinity estimates.
- Generated molecules require RDKit validation, synthetic-accessibility review,
  and experimental or orthogonal computational follow-up.

## Artifacts and reproduction

See `kaggle/GENERATION_BENCHMARK_RESULTS.md`,
`kaggle/kiba_benchmark_output/kiba_generation_benchmark/`,
`docs/GENERATION_BENCHMARK.md`, `finetune_deepdtagen.py`, and
`benchmark_generation.py`.
