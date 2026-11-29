# GraphDTA KIBA six-fold results

> **Superseded diagnostic run:** this run incorrectly applied the Davis log
> transform to KIBA labels that were already pKd values. Its low MSE is not
> comparable to standard KIBA results. See `docs/DIAGNOSTIC_AUDIT.md` and the
> corrected raw-pKd rerun for valid comparisons.

## Protocol

- Dataset: 118,253 finite KIBA affinity pairs after `9 - log10(Kd)`.
- One raw zero label becomes non-finite after transformation and is excluded.
- Deterministic six-fold pair-level split, seed 42.
- Each fold: 90% of the remaining pairs for training, 10% for validation,
  held-out fold for testing.
- Configuration transferred from the Davis-selected GraphDTA model:
  LR `1e-4`, batch 128, weight decay `1e-4`, dropout 0.1.
- Maximum 40 epochs; early stopping `min_delta=0.002`, patience 8.
- Checkpoint selection: validation MSE only.
- Hardware: Kaggle 2×T4 with fp16 and graph-aware data parallelism.

## Per-fold results

| Fold | Best epoch | Last epoch | Best val MSE | Test MSE | Test RMSE | Test CI |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 18 | 0.003874 | 0.003744 | 0.061188 | 0.574307 |
| 2 | 4 | 12 | 0.010324 | 0.010154 | 0.100767 | 0.514227 |
| 3 | 14 | 22 | 0.002444 | 0.002357 | 0.048552 | 0.544851 |
| 4 | 10 | 18 | 0.003339 | 0.003377 | 0.058109 | 0.532144 |
| 5 | 5 | 13 | 0.006889 | 0.007142 | 0.084510 | 0.520094 |
| 6 | 8 | 16 | 0.003926 | 0.003934 | 0.062725 | 0.537708 |

## Out-of-fold aggregate

| Metric | Result |
|---|---:|
| Pairs | 118,253 |
| MSE | 0.005118 |
| RMSE | 0.071541 |
| CI | **0.532867** |

The aggregate CI is close to chance despite low MSE. This indicates that the
model largely learns the KIBA affinity distribution without strong pair-level
ranking. The result does not meet the paper-level GraphDTA expectation and
should not be presented as a successful KIBA benchmark.

## GPU and numerical audit

- Logged steps: **68,607**.
- Steps using both GPUs: **68,607**.
- Finite-loss steps: **68,607**.
- GPU samples: 5,678.
- Maximum sampled utilization: GPU 0 **41%**, GPU 1 **34%**.
- Every fold's final test evaluation reported both GPUs.

## Aggregation note

The remote kernel completed all six folds but failed its final coverage check
because it counted the raw zero label before log transformation. The local
loader and aggregation correctly use 118,253 transformed-finite pairs. No fold
was retrained or re-evaluated; aggregate metrics were computed from the saved
out-of-fold predictions.

## Artifacts

`kaggle/graphdta_kiba_output/graphdta_kiba_sixfold/`

- `fold_1/` through `fold_6/`: checkpoints, logs, metrics, predictions.
- `oof_predictions.csv`: combined out-of-fold predictions.
- `local_complete.json`: corrected aggregate and GPU audit.

Kernel: `graphdta-kiba-sixfold-t4x2`.
