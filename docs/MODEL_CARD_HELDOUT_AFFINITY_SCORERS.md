# Model card: held-out KIBA affinity scorers

## Intended use

Two DeepDTAGen affinity-only scorers were trained from scratch for diagnostic
scoring of generated molecules under the seed-42 target-held-out and
drug-held-out protocols. They are not official DeepDTAGen weights and are not
suitable for target-specific de novo claims in their current form.

## Data and selection

- Target-held-out: 75,959 fit pairs, 3,602 validation pairs.
- Drug-held-out: 73,876 fit pairs, 5,194 validation pairs.
- Split identity is recorded with CSV, tokenizer, fit-drug, and fit-target
  SHA-256 hashes.
- Checkpoints are selected by validation MSE only.
- No benchmark or official-test partition is used during training or selection.

## Validation results

| Protocol | Best epoch | MSE | RMSE | CI | Constant MSE |
|---|---:|---:|---:|---:|---:|
| Target-held-out | 29 | 0.595818 | 0.771893 | 0.648786 | 0.750398 |
| Drug-held-out | 11 | 0.571206 | 0.755782 | 0.697431 | 0.747476 |

All 33,055 training steps used both Kaggle T4s with finite losses. Selected
checkpoint tensors were checked for non-finite values.

## Limitations

The scorers improve global affinity regression but do not show target-specific
enrichment. On the target-held-out validation panel, generated and known drugs
both had mean conditioned-target rank 5.5/10, and own-minus-other target score
differences were effectively zero. The unconditional generation baseline also
had only 8/256 valid molecules, limiting conditional/unconditional comparisons.

Do not describe these scores as evidence of target-specific binding, selectivity,
or de novo binder discovery. A target-ranking scorer repair improved regression
but still failed specificity (41.5% target-held-out pairwise accuracy; target
rank 5.5/10). The verified same-drug triplet repair reached 84.1% triplet
accuracy but still failed global target enrichment.

## Artifacts

- Local canonical outputs: `kaggle/heldout_affinity_output/heldout_affinity_scorers/`
- Portable model dataset: `siddharthjainreal/deepdta-heldout-affinity-scorers`
- Full diagnostics: `kaggle/HELDOUT_AFFINITY_RESULTS.md`
