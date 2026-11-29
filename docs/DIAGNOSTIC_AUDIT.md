# Diagnostic audit before model repair

## GraphDTA KIBA label-scale error

The first KIBA six-fold run applied the Davis transform `9 - log10(Kd)` to KIBA
labels that were already on the pKd scale. This compressed the label distribution:

| Quantity | Incorrect transformed labels | Correct raw KIBA labels |
|---|---:|---:|
| Mean | 7.9321 | 11.7200 |
| Standard deviation | 0.0306 | 0.8363 |
| Minimum | 7.7645 | 1.1000 |
| Maximum | 8.9586 | 17.2002 |

The transformed run's out-of-fold MSE of 0.005118 was therefore misleading. A
constant-mean predictor achieved MSE 0.000935 and RMSE 0.030578, substantially
better than the model. An oracle target-mean diagnostic reached CI 0.686, showing
that useful target-level signal exists in the raw labels.

The corrected six-fold run uses `--no-log-transform`, excludes the single zero
sentinel, and preserves the original benchmark artifacts for audit. It achieved
out-of-fold MSE 0.262854, RMSE 0.512693, and CI 0.811770, substantially
outperforming the constant baseline.

## DeepDTA seed stability

The selected DeepDTA configuration does not show prediction collapse:

| Seed | Prediction std | Pearson r | Test CI |
|---|---:|---:|---:|
| 42 | 0.7962 | 0.8266 | 0.8809 |
| 123 | 0.7875 | 0.8213 | 0.8791 |
| 456 | 0.7615 | 0.8174 | 0.8815 |

No DeepDTA architecture change is indicated by this audit.

## DeepDTAGen affinity and generation limitations

The corrected conditional pilot improved generation validity but affinity remained
below the official reference. The previous frozen affinity proxy was also
saturated around 11.4–11.9 for both conditional and unconditional outputs, so it
did not establish target enrichment.

Two validation-only conditional runs are complete:

1. Corrected ChEMBL initialization with the existing training recipe.
2. Corrected ChEMBL initialization plus official KIBA protein-CNN/affinity-head
   weights.

Official affinity initialization improved validation MSE/CI to 0.647869/0.687625,
but subsequent decoding sweeps achieved only 1.57–6.99% novelty versus fit
and median seed Tanimoto 1.0. Temperatures up to 2.0 did not help, and affinity
values 7.0/11.5 produced byte-identical seed-based outputs. The generation gate
therefore fails despite high validity. Target-conditioned latent-prior generation
reached 100% novelty among valid outputs but only 2.34–4.69% validity, confirming
a validity/novelty trade-off rather than a solved conditioning path. Seed/prior
interpolation reached only 3.91–7.03% validity. The selective training repair
then found a beta-0.05 epoch with 71.09% validity and 63.74% novelty, but flawed
checkpoint selection discarded its weights. The final 256-sample rerun preserved epoch 3 as the closest checkpoint (67.19% validity, 70.41% novelty), but no epoch passed every gate. Work stopped after the two requested final runs; confirmation and scale-up remain blocked.

The separate held-out scorers beat constant baselines but did not learn
target-specific enrichment: known validation drugs and generated molecules both
had mean target rank 5.5/10, with own-minus-other score differences near zero.
The target-enrichment gate therefore fails despite useful global affinity
ranking. A validation-only scorer repair with an auxiliary pairwise target-ranking
loss improved regression but still failed specificity (41.5% target-held-out
pairwise accuracy; target rank 5.5/10). The verified same-drug multi-target
triplet repair reached 84.1% triplet accuracy but still failed global target
enrichment (target rank 5.5/10). See `kaggle/HELDOUT_AFFINITY_RESULTS.md`.

Separate held-out affinity scorers are being prepared for the target-held-out and
drug-held-out fit partitions. These scorers are trained from scratch without
access to benchmark partitions.

## Repair gates

- GraphDTA: corrected raw-pKd six-fold CI must materially improve over chance and
  the constant baseline.
- DeepDTAGen: validation affinity must improve over the pilot without destroying
  generation validity.
- Generation: a separately trained held-out scorer must show target-specific
  enrichment before de novo claims or scale-up.
