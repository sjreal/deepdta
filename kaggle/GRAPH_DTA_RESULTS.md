# GraphDTA ASHA result

Kaggle kernel: `graphdta-asha-t4x2`  
Hardware: 2 x NVIDIA Tesla T4  
Total tuning time: **10.01 minutes**

## Search

| Rung | Trials | Total epochs |
|---|---:|---:|
| 1 | 8 | 8 |
| 2 | Top 3 | 20 |
| 3 | Top 1 | 40 |

Promoted after rung 1: `trial_001`, `trial_007`, `trial_004`  
Promoted after rung 2: `trial_001`

Early stopping used validation-loss improvement `> 0.002` and patience 8. The winner reached the 40-epoch rung cap with its best checkpoint at epoch 34.

## Selected configuration

| Parameter | Value |
|---|---:|
| Trial | `trial_001` |
| Learning rate | `1e-4` |
| Batch size | 128 |
| Weight decay | `1e-4` |
| Dropout | `0.1` |
| Best epoch | 34 |
| Best validation loss | 0.285312 |

## Official Davis test fold

| Metric | Result |
|---|---:|
| Pairs | 5,010 |
| Concordance index | **0.865084** |
| RMSE | **0.539503 pKd** |
| MSE/test loss | 0.291064 |

## GPU audit

- All **14,904 / 14,904** training steps executed on both GPUs.
- Validation and final test evaluation used both GPUs.
- No non-finite losses were recorded.
- Sampled peak utilization was 30% / 29%; sampling occurred at epoch boundaries, so it understates short compute bursts.

## Comparison

| Model/run | Test CI | Test RMSE |
|---|---:|---:|
| M1 DeepDTA | 0.880099 | 0.491420 |
| Kaggle ASHA DeepDTA | 0.874788 | 0.520707 |
| Official DeepDTAGen | 0.901393 | 0.442996 |
| **GraphDTA ASHA** | **0.865084** | **0.539503** |
| GraphDTA paper reference | 0.893 | 0.229 MSE |

The current GraphDTA port follows the official repository's protein layout and uses the paper-compatible 78-dimensional atom encoding. Its result is below the paper reference, so the next GraphDTA experiment should test the corrected protein-CNN layout and a longer finalist run.

## Artifacts

```text
kaggle/graphdta_output/graphdta_tuning/
├── overall_best.pt
├── global_best.json
├── trial_configs.json
├── tuning_results.csv
├── tuning_state.json
├── gpu_summary.json
├── trials/
└── final/
```
