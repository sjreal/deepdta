# Validation-only DeepDTAGen decoding results

## Setup

- Generator: corrected ChEMBL initialization plus official KIBA affinity-head
  initialization, validation-selected epoch 11.
- Split: seed-42 target-held-out and drug-held-out validation partitions only.
- Samples: 256 per configuration and mode.
- Seed molecules: validation drug for target-held-out; fit-visible drug for
  drug-held-out.
- Desired affinity: 7.0.
- No test, benchmark, or official-test partition used.
- No affinity scorer was available for this sweep; no proxy score is presented.

## Target-held-out validation

| Decoding | Validity | Unique valid | Novelty vs fit | Mean QED | Mean SA | Mean nearest seed Tanimoto |
|---|---:|---:|---:|---:|---:|---:|
| T=0.8 | 81.64% | 194 | 3.61% | 0.564 | 2.663 | 0.970 |
| T=0.9, top-k 40 | 82.42% | 194 | 2.58% | 0.564 | 2.674 | 0.968 |
| T=1.0, top-p 0.95 | 82.03% | 191 | 2.09% | 0.561 | 2.678 | 0.976 |
| T=1.1, top-k 40, top-p 0.95 | 82.81% | 193 | 3.63% | 0.561 | 2.678 | 0.969 |

## Drug-held-out validation

| Decoding | Validity | Unique valid | Novelty vs fit | Mean QED | Mean SA | Mean nearest seed Tanimoto |
|---|---:|---:|---:|---:|---:|---:|
| T=0.8 | 84.38% | 186 | 5.91% | 0.576 | 2.621 | 0.967 |
| T=0.9, top-k 40 | 83.98% | 186 | 6.99% | 0.577 | 2.619 | 0.962 |
| T=1.0, top-p 0.95 | 83.98% | 184 | 4.35% | 0.571 | 2.621 | 0.978 |
| T=1.1, top-k 40, top-p 0.95 | 84.38% | 185 | 6.49% | 0.574 | 2.619 | 0.962 |

## Gate decision

The predeclared generation gate requires validity at least 70%, novelty versus
fit at least 50%, mean QED at least 0.50, and mean SA at most 4.0. **No
configuration passed.** Validity and drug-likeness pass, but novelty is only
2.09–6.99%. Median nearest-seed Tanimoto is 1.0 in every configuration, showing
that the model predominantly reconstructs seed chemistry rather than producing
de novo molecules.

The selected rows are fallbacks for diagnostics only:

- Target-held-out: T=1.1, top-k 40, top-p 0.95.
- Drug-held-out: T=0.9, top-k 40.

Selection uses novelty plus one minus mean pairwise Tanimoto similarity. This
corrects the earlier script's accidental treatment of higher similarity as
higher diversity. Original selection JSON files are preserved beside the
recomputed files.

## Aggressive target-held-out sweep

The same seed-based path was tested with temperatures up to 2.0 and desired
affinity values 7.0 and 11.5. The two affinity settings produced byte-identical
CSVs for every decoding configuration, showing that the current decoder is
effectively insensitive to the affinity condition at this sample budget.

| Decoding | Validity | Unique valid | Novelty vs fit | Mean nearest seed Tanimoto |
|---|---:|---:|---:|---:|
| T=0.8 | 81.64% | 194 | 3.61% | 0.970 |
| T=0.9, top-k 40 | 82.42% | 194 | 2.58% | 0.968 |
| T=1.0, top-p 0.95 | 82.03% | 191 | 2.09% | 0.976 |
| T=1.1, top-k 40, top-p 0.95 | 82.81% | 193 | 3.63% | 0.969 |
| T=1.3, top-k 60, top-p 0.95 | 80.86% | 191 | 2.09% | 0.969 |
| T=1.5, top-k 60, top-p 0.90 | 81.25% | 191 | 1.57% | 0.969 |
| T=1.7, top-k 80, top-p 0.90 | 80.47% | 188 | 4.26% | 0.969 |
| T=2.0, top-k 100, top-p 0.85 | 81.64% | 194 | 4.12% | 0.961 |

No configuration passed. Higher sampling temperature did not overcome the
seed-reconstruction behavior.

## Target-conditioned latent-prior sweep

The latent-prior path removes the seed graph and samples the VAE prior while
retaining target and affinity conditioning. It produces 100% novelty among the
few valid molecules, but validity collapses to 2.34–4.69%.

| Decoding | Validity | Unique valid | Novelty vs fit | Mean QED | Mean SA |
|---|---:|---:|---:|---:|---:|
| T=0.8 | 3.91% | 10 | 100% | 0.431 | 3.614 |
| T=0.9, top-k 40 | 3.91% | 10 | 100% | 0.348 | 3.909 |
| T=1.0, top-p 0.95 | 3.52% | 9 | 100% | 0.422 | 3.680 |
| T=1.1, top-k 40, top-p 0.95 | 4.69% | 12 | 100% | 0.455 | 3.505 |
| T=1.3, top-k 60, top-p 0.95 | 3.13% | 8 | 100% | 0.531 | 3.597 |
| T=1.5, top-k 60, top-p 0.90 | 2.73% | 7 | 100% | 0.423 | 3.215 |
| T=1.7, top-k 80, top-p 0.90 | 2.34% | 5 | 100% | 0.481 | 3.684 |
| T=2.0, top-k 100, top-p 0.85 | 2.34% | 5 | 100% | 0.371 | 3.883 |

Affinity values 7.0 and 11.5 again produced byte-identical CSVs. No configuration
passed the validity or drug-likeness gate. The diagnostic fallback is T=1.1,
top-k 40, top-p 0.95 with 12/256 valid molecules; it is not an approved model.

## Seed/prior latent interpolation

The seed latent was blended with a prior sample at weights 0.25, 0.50, and
0.75. All outputs remained novel, but validity stayed far below the gate.

| Prior weight | Best decoding | Validity | Unique valid | Novelty vs fit | Mean QED |
|---:|---|---:|---:|---:|---:|
| 0.25 | T=0.9, top-k 40 | 3.91% | 10 | 100% | 0.277 |
| 0.50 | T=0.8 | 4.30% | 11 | 100% | 0.253 |
| 0.75 | T=1.0, top-p 0.95 | 7.03% | 18 | 100% | 0.368 |

No interpolation configuration passed. Removing the seed node sequence avoids
reconstruction but does not restore chemical validity.

## Next repair

The two failure modes are now clear:

- Seed-conditioned generation reconstructs known chemistry with high validity.
- Pure latent-prior generation is novel but chemically invalid.

A selective dual-T4 training repair is queued with higher KL regularization,
optional lower LM weight, frozen graph feature extraction, and checkpoint
selection by validation MSE minus validation novelty. Confirmation and scale-up
remain blocked.

## Artifacts

`kaggle/decoding_validation_output/`

- `target_held_out/`: four original full sample CSVs and selection JSON files.
- `drug_held_out/`: four original full sample CSVs and selection JSON files.
- `target_held_out_aggressive/`: sixteen full sample CSVs and selection JSON.
- `target_held_out_latent/`: sixteen full sample CSVs and original/recomputed selection JSON.
- `target_held_out_blend25/`, `target_held_out_blend50/`, and `target_held_out_blend75/`: eight full sample CSVs and selection JSON per weight.
