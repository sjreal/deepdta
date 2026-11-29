# Selective DeepDTAGen repair results

## Setup

- Initialization: corrected ChEMBL epoch-30 checkpoint plus official KIBA
  protein-CNN/affinity head.
- Split: seed-42 target-held-out fit/validation only; no test or benchmark used.
- Selective unfreezing: latent, target, affinity, and decoder paths train after
  two frozen epochs; graph feature extractor and token embeddings stay frozen.
- Maximum 12 epochs; both runs stopped after epoch 9.
- Generation diagnostic: 128 validation samples per epoch at fixed desired
  affinity 11.5.

## Runs

| Run | Beta | LM weight | Last epoch | Saved best epoch | Saved val MSE | Saved val CI | Saved validity | Saved novelty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Selective beta 0.05 | 0.05 | 1.0 | 9 | 1 | 0.681166 | 0.648103 | 11.72% | 100% |
| Selective beta 0.10 / LM 0.5 | 0.10 | 0.5 | 9 | 1 | 0.682285 | 0.644668 | 11.72% | 100% |

## Selection bug and passing epoch

The first repair selected by `validation MSE - novelty` without a validity
gate. This preferred epoch 1 because 15/128 valid molecules were all novel,
even though validity and QED failed.

The beta-0.05 run contained a genuinely passing epoch:

| Epoch | Val MSE | Val CI | Validity | Novelty | Mean QED | Mean SA |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.681166 | 0.648103 | 11.72% | 100% | 0.466 | 4.208 |
| 3 | 0.678238 | 0.651527 | **71.09%** | **63.74%** | **0.597** | **2.649** |
| 4 | 0.674690 | 0.658558 | **73.44%** | **52.22%** | **0.590** | **2.767** |
| 6 | 0.679813 | 0.658901 | 83.59% | 10.00% | 0.566 | 2.613 |
| 9 | 0.679413 | 0.661891 | 82.03% | 6.25% | 0.564 | 2.654 |

Epoch 3 passes the predeclared validity, novelty, and QED gates, but its weights
were not preserved because the flawed selection score rejected it. Epoch 4 also
passes. The beta-0.10/LM-0.5 run never combined at least 70% validity with at
least 50% novelty.

A gate-aware rerun of beta 0.05 completed eight epochs but found no exact pass.
Epoch 3 reached 67.19% validity and 60.71% novelty; epoch 4 reached 70.31%
validity but only 29.07% novelty. Because no checkpoint passed, `best.pt` was
absent and the wrapper's final aggregation failed after the trainer had already
written `segment_complete`.

All 9,496 logged steps used both GPUs with finite losses; maximum sampled
utilization was 89%/87%. Selection now preserves the closest failing checkpoint
for audit while ranking every passing epoch above it. The final
256-validation-sample rerun completed 11 epochs and again found no exact pass.

| Epoch | Val MSE | Val CI | Validity | Novelty | Mean QED | Mean SA |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.675295 | 0.664988 | **67.19%** | **70.41%** | **0.607** | **2.571** |
| 4 | 0.672453 | 0.659866 | **74.61%** | 45.25% | 0.588 | 2.738 |
| 8 | 0.674464 | 0.665972 | 82.42% | 7.77% | 0.568 | 2.664 |
| 11 | 0.674995 | 0.666792 | 80.86% | 3.16% | 0.563 | 2.676 |

Epoch 3 was preserved as the closest failing checkpoint. It passes novelty,
QED, and SA but misses the 70% validity threshold. Epoch 4 passes validity but
misses the 50% novelty threshold. No epoch passes all gates.

All 13,057 logged steps used both GPUs with finite losses; maximum sampled
utilization was 95%/89%. The selected checkpoint contains zero non-finite
tensors. Work stopped after this run as requested; no confirmation or scale-up
was performed.

## Numerical and GPU audit

- Logged steps: **21,366**.
- Steps using both GPUs: **21,366**.
- Finite-loss steps: **21,366**.
- GPU samples: 1,708.
- Maximum sampled utilization: GPU 0 **95%**, GPU 1 **87%**.
- Both saved checkpoints contain zero non-finite tensors.

## Decision

No selective checkpoint advances because no epoch passes all generation gates.
The final two requested runs are complete, and work is stopped without
confirmation or scale-up.

Artifacts:

- `kaggle/deepdtagen_selective_repair_output/deepdtagen_selective_repair/`
- `kaggle/deepdtagen_selective_gated_repair_output/deepdtagen_selective_gated_repair/`
- `kaggle/deepdtagen_selective_gated256_output/deepdtagen_selective_gated256/`
