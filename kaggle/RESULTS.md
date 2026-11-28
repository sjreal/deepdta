# Kaggle T4x2 result

Run: `20261127-110922-deepdta-davis100pct` (kernel version 2)

## Training

| Item | Result |
|---|---:|
| Hardware | 2 x NVIDIA Tesla T4 |
| Framework | PyTorch 2.11.0 + CUDA 13.0 |
| Precision | fp16 autocast + gradient scaling |
| Parallelism | `DataParallel([0, 1])` |
| Batch size | 1024 total, 512 per T4 |
| Epochs completed | 100 |
| Training time | 16.94 min |
| Best epoch | 99 |
| Best validation loss | 0.354042 |

## Official test fold

| Metric | Result |
|---|---:|
| Pairs | 5,010 |
| Concordance index | **0.848807** |
| RMSE | **0.605764 pKd** |
| MSE/test loss | 0.366950 |

## Dual-GPU audit

- All **2,300 / 2,300** training batches recorded forward execution on both GPUs.
- Validation and test evaluation also used both GPUs.
- GPU 0 mean utilization: **94.2%**; peak: **99%**.
- GPU 1 mean utilization: **89.7%**; peak: **99%**.
- Peak memory use: 1,801 MiB on GPU 0 and 1,921 MiB on GPU 1.
- No non-finite losses, CUDA OOM, or runtime errors were recorded.

## Comparison with the M1 run

| Run | Batch | Epochs | Optimizer steps | Test CI | Test RMSE |
|---|---:|---:|---:|---:|---:|
| M1 baseline | 128 | 71 | 12,567 | 0.880099 | 0.491420 |
| Kaggle T4x2 | 1024 | 100 | 2,300 | 0.848807 | 0.605764 |

The Kaggle run was **4.58x faster per epoch**, but it is not an accuracy-controlled
comparison. The larger batch produced about 5.5x fewer optimizer updates, and
fp16/DataParallel also changed numerical and dropout RNG behavior. A follow-up
run with batch 256 or 512 would be the appropriate accuracy comparison.

## Files

All artifacts are under:

```text
kaggle/output/logs/20261127-110922-deepdta-davis100pct/
```

The directory contains `best.pt`, `latest.pt`, `predictions.csv`, per-step and
per-epoch JSONL logs, GPU telemetry, metrics, and dual-GPU verification evidence.
