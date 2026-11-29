# GraphDTA KIBA raw-pKd six-fold results

## Protocol correction

The first diagnostic run incorrectly applied the Davis `9 - log10(Kd)` transform
to KIBA labels that were already pKd values. This compressed label standard
deviation from 0.8363 to 0.0306 and made a constant predictor outperform the
model. The corrected run uses raw KIBA pKd labels and excludes the single zero
sentinel.

- Deterministic six-fold pair-level split, seed 42.
- Each fold: 90% of remaining pairs for training, 10% validation, held-out fold
  for testing.
- Configuration: LR `1e-4`, batch 128, weight decay `1e-4`, dropout 0.1.
- Maximum 40 epochs; all folds reached the cap.
- Selection: validation MSE only.
- Hardware: Kaggle 2×T4 with fp16 and graph-aware data parallelism.

## Per-fold results

| Fold | Best epoch | Best val MSE | Test MSE | Test RMSE | Test CI |
|---|---:|---:|---:|---:|---:|
| 1 | 38 | 0.273907 | 0.250454 | 0.500453 | 0.814155 |
| 2 | 40 | 0.264731 | 0.265817 | 0.515575 | 0.814084 |
| 3 | 37 | 0.264435 | 0.270902 | 0.520482 | 0.810918 |
| 4 | 39 | 0.252890 | 0.252762 | 0.502755 | 0.815368 |
| 5 | 36 | 0.256082 | 0.272137 | 0.521667 | 0.810783 |
| 6 | 37 | 0.260840 | 0.265054 | 0.514833 | 0.812642 |

## Out-of-fold aggregate

| Metric | GraphDTA | Constant mean |
|---|---:|---:|
| Pairs | 118,253 | 118,253 |
| MSE | **0.262854** | 0.699318 |
| RMSE | **0.512693** | 0.836252 |
| CI | **0.811770** | 0.500000 |

The corrected model substantially outperforms the constant baseline and repairs
the misleading near-chance result from the transformed-label diagnostic. It
remains below the paper reference but is now a valid KIBA six-fold result.

## GPU and numerical audit

- Logged steps: **166,320**.
- Steps using both GPUs: **166,320**.
- Finite-loss steps: **166,320**.
- GPU samples: 13,776.
- Maximum sampled utilization: GPU 0 **40%**, GPU 1 **34%**.
- Every fold's final test evaluation reported both GPUs.

## Aggregation note

The remote kernel completed all six folds but failed its final coverage check
because the aggregation script counted the raw zero sentinel before filtering.
The local loader and aggregate correctly use 118,253 positive-finite pairs. No
fold was retrained or re-evaluated.

## Artifacts

`kaggle/graphdta_kiba_raw_output/graphdta_kiba_sixfold_raw/`

- `fold_1/` through `fold_6/`: checkpoints, logs, metrics, predictions.
- `oof_predictions.csv`: combined out-of-fold predictions.
- `local_complete.json`: corrected aggregate and GPU audit.

Kernel: `graphdta-kiba-sixfold-t4x2` version 2.
