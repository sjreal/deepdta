# Corrected DeepDTAGen conditional validation results

## Setup

- Initialization: fresh corrected ChEMBL epoch-30 checkpoint.
- Split: target-held-out fit/validation only; no test or benchmark partition used.
- Fit/validation pairs: 75,959 / 3,602.
- Maximum epochs: 12.
- Selection: validation MSE only.
- Configuration: LR `1e-4`, batch 64, KL `0.01`, affinity/LM weights 1/1,
  weight decay `1e-5`, two frozen epochs.

## Compared runs

| Run | Best epoch | Last epoch | Best val MSE | Val RMSE | Val CI | Generation validity | Novelty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corrected baseline | 2 | 10 | 0.728505 | 0.853525 | 0.585960 | 104/128 (81.25%) | 11.22% |
| Official affinity init | 11 | 11 | **0.647869** | **0.804903** | **0.687625** | 102/128 (79.69%) | 8.42% |

Official KIBA protein-CNN and affinity-head initialization substantially improved
validation affinity and ranking. Generation validity remained high, but novelty
stayed low, indicating continued reconstruction of fit-visible chemistry.

## Numerical audit

- Combined logged steps: 25,186.
- Steps using both GPUs: 25,186.
- Finite-loss steps: 25,185.
- The official-initialization run encountered a non-finite loss at epoch 12,
  step 259, after the selected best epoch 11.
- The trainer stopped safely and preserved the last completed checkpoint.
- Both selected `best.pt` state dicts were independently checked and contain
  zero non-finite tensors.
- Maximum sampled GPU utilization: 94% / 89%.

The official-initialization epoch-11 checkpoint is the current candidate for
validation-only decoding and reranking experiments. No benchmark claim is made
from these validation results.

## Artifacts

`kaggle/conditional_corrected_output/deepdtagen_conditional_corrected/`

- `corrected_baseline/`
- `official_affinity_init/`
- `complete.json`

Kernel: `deepdtagen-conditional-corrected-t4x2`.
