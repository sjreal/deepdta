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
for audit while ranking every passing epoch above it. A 256-validation-sample
rerun is queued to reduce gate noise.

## Numerical and GPU audit

- Logged steps: **21,366**.
- Steps using both GPUs: **21,366**.
- Finite-loss steps: **21,366**.
- GPU samples: 1,708.
- Maximum sampled utilization: GPU 0 **95%**, GPU 1 **87%**.
- Both saved checkpoints contain zero non-finite tensors.

## Decision

The original selective checkpoints do not advance because their saved epochs
fail generation quality. The passing epoch-3 diagnostic justifies one gated
rerun, not confirmation or scale-up.

Artifacts: `kaggle/deepdtagen_selective_repair_output/deepdtagen_selective_repair/`.
