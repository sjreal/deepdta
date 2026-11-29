# DeepDTA selected-configuration seed confirmation

## Configuration

- Optimizer: AdamW
- Learning rate: `1e-4`
- Batch size: 128
- Weight decay: `1e-5`
- Dropout: 0.1
- Scheduler: ReduceLROnPlateau
- Early stopping: `min_delta=0.002`, patience 8
- Maximum epochs: 70
- Hardware: Kaggle 2×T4 with fp16 and DataParallel

Each seed controls the Davis train/validation split and model initialization.
Checkpoints are selected on validation MSE; the official 5,010-pair test fold is
evaluated once per seed.

## Results

| Seed | Best epoch | Last epoch | Best val MSE | Test MSE | Test RMSE | Test CI | Bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|
| 42 | 56 | 64 | 0.248447 | 0.257050 | 0.507001 | 0.880921 | [0.872573, 0.888621] |
| 123 | 50 | 58 | 0.256878 | 0.266160 | 0.515907 | 0.879140 | [0.870569, 0.887610] |
| 456 | 61 | 69 | 0.263553 | 0.267723 | 0.517420 | 0.881460 | [0.873174, 0.888891] |

## Aggregate

| Metric | Mean | Sample standard deviation |
|---|---:|---:|
| Best validation MSE | 0.256293 | 0.007570 |
| Test CI | **0.880507** | **0.001214** |
| Test RMSE | **0.513443** | **0.005630** |

The selected configuration is stable across seeds. Test CI is consistent with
the earlier ASHA winner (0.874788) and the M1 baseline (0.880099), while RMSE is
improved relative to the ASHA winner (0.520707).

## GPU and numerical audit

- Logged steps: **33,807**.
- Steps using both GPUs: **33,807**.
- Finite-loss steps: **33,807**.
- GPU samples: 3,084.
- Maximum sampled utilization: GPU 0 **56%**, GPU 1 **55%**.
- Every seed's final test evaluation reported both GPUs.

An earlier version completed seed-42 training but failed while exporting
predictions because Davis identifiers were absent from the loader dictionary.
No metrics were saved or used from that invalidated run. Version 4 fixed the
loader and reran all three seeds cleanly from scratch.

## Artifacts

`kaggle/deepdta_seed_output/deepdta_seed_confirm/`

- `seed_42/`, `seed_123/`, `seed_456/`: checkpoints, logs, metrics, predictions.
- `complete.json`: aggregate metrics and GPU audit.

Kernel: `deepdta-seed-confirmation-t4x2` version 4.
