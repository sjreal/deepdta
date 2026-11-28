# DeepDTAGen group-held-out generation benchmark results

## Protocol

- Source: 98,733 official KIBA training interactions.
- Split seed: 42.
- Target-held-out: 75,959 fit / 3,602 validation / 19,172 benchmark pairs.
- Drug-held-out: 74,538 fit / 4,726 validation / 19,469 benchmark pairs.
- Model selection: validation MSE only, `min_delta=0.002`, patience 8.
- Benchmark partitions were not used during training or selection.
- Initialization: legacy epoch-30 ChEMBL unconditional checkpoint.
- Configuration: LR `1e-4`, batch 64, KL `0.01`, affinity/LM weights 1/1,
  weight decay `1e-5`, two frozen epochs, up to 12 epochs.
- Generation: 256 sampled benchmark pairs per mode and conditioning, seed 42,
  desired affinity 7.0, maximum length 120.
- Target-held-out conditional seeds: benchmark drugs, which are fit-visible.
- Drug-held-out conditional seeds: fit-set drugs; benchmark drugs are not
  supplied to the generator.
- Affinity scorer: official frozen KIBA DeepDTAGen checkpoint, labeled an
  **in-distribution proxy**, not a held-out affinity estimate.

## Training and selection

| Protocol | Completed epochs | Best epoch | Best validation MSE | Logged steps |
|---|---:|---:|---:|---:|
| Target-held-out | 10, early stop | 2 | 0.727179 | 11,870 |
| Drug-held-out | 12 | 5 | 0.663691 | 13,980 |

The target-held-out epoch-10 diagnostic reached 81.25% validity, but the
predeclared validation-MSE rule selected epoch 2. Benchmark generation uses
the selected affinity checkpoint, not the later diagnostic checkpoint.

## Generation quality

| Protocol | Conditioning | Valid | Validity | Uniqueness | Valid-only uniqueness | Novelty vs fit | Novelty vs fit + benchmark |
|---|---|---:|---:|---:|---:|---:|---:|
| Target-held-out | Conditional | 105/256 | **41.02%** | 100.0% | 100.0% | **100.0%** | **100.0%** |
| Target-held-out | Unconditional | 5/256 | 1.95% | 100.0% | 100.0% | 100.0% | 100.0% |
| Drug-held-out | Conditional | 204/256 | **79.69%** | 90.63% | 88.24% | 10.56% | 10.00% |
| Drug-held-out | Unconditional | 21/256 | 8.20% | 100.0% | 100.0% | 100.0% | 100.0% |

## Molecular properties

| Protocol | Conditioning | Diversity | Mean QED | Mean SA | Lipinski | Nearest benchmark Tanimoto | Affinity proxy |
|---|---|---:|---:|---:|---:|---:|---:|
| Target-held-out | Conditional | 0.1340 | 0.4153 | 3.930 | 55.24% | 0.2642 | 11.514 |
| Target-held-out | Unconditional | 0.2031 | 0.2685 | 3.101 | 20.00% | 0.2446 | 11.436 |
| Drug-held-out | Conditional | 0.1271 | 0.5794 | 2.708 | 87.78% | 0.4676 | 11.731 |
| Drug-held-out | Unconditional | 0.1892 | 0.4332 | 2.720 | 57.14% | 0.2705 | 11.892 |

Diversity, QED, SA, Lipinski, and similarity summaries use unique valid
molecules. The unconditional target-held-out property estimates are based on
only five valid molecules and are therefore high variance.

## Interpretation

Conditioning substantially improves validity and drug-likeness over the
unconditional baseline in both protocols. Target-held-out conditional outputs
are all novel relative to fit and benchmark drugs, but validity is moderate at
41%. Drug-held-out conditional generation is valid (79.69%) and Lipinski
compliant (87.78%), but only 10% novel against fit plus benchmark drugs: it
mostly reproduces fit-visible chemistry rather than discovering new scaffolds.

Unconditional novelty is not evidence of useful generation because only 5 and
21 of 256 samples were valid. Diversity is low in all four settings. SA scores
around 2.7–3.9 indicate nontrivial synthetic complexity.

The affinity proxy is saturated around 11.4–11.9 for both conditional and
unconditional outputs and does not demonstrate target enrichment. The official
scorer saw the source KIBA training data, so these values must not be reported
as held-out affinity performance.

## Numerical audit

- Combined logged training steps: **25,850**.
- Steps that used both GPUs: **25,850**.
- Finite-loss steps: **22,162**.
- GPU samples: 2,066; maximum utilization 91% on both GPUs.
- Target-held-out: all 11,870 losses finite.
- Drug-held-out: LM/KL losses became NaN at epoch 9, step 973, after the
  validation-selected best epoch 5. Affinity MSE remained finite.
- Both selected `best.pt` model state dicts contain zero non-finite tensors.
- All benchmark generation and affinity scoring used those finite selected
  checkpoints.

The latest trainer computes VAE KL/latent statistics in fp32 and stops cleanly
on a non-finite loss while preserving the last completed checkpoint. The
reported benchmark checkpoints predate this guard and were independently
verified finite.

## Artifacts

`kaggle/kiba_benchmark_output/kiba_generation_benchmark/`

- `complete.json`: consolidated training, generation, and GPU audit.
- `target_held_out/model/`: selected checkpoint and training logs.
- `drug_held_out/model/`: selected checkpoint and training logs.
- `<mode>/conditional/`: generated CSV and metrics.
- `<mode>/unconditional/`: generated CSV and metrics.

`deepdtagen_generation_benchmark_results.ipynb` contains the corresponding
one-chart-per-cell figures.

## Limitations

- The target-held-out conditional task is held-out-target reconstruction with a
  fit-visible drug seed, not target-only de novo design.
- The drug-held-out conditional task uses a fit-set seed and mostly recovers
  fit-visible chemistry.
- The official DeepDTAGen generator was not benchmarked here because its
  released tokenizer/checkpoint protocol is not directly comparable to the
  ChEMBL-tokenizer fine-tuned model.
- A separately trained held-out affinity scorer is still required for
  held-out affinity estimates.
