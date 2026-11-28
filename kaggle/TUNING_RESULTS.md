# DeepDTA learning-rate test and ASHA tuning

Kaggle kernel: `deepdta-lr-test-and-asha-t4x2`  
Hardware: 2 x NVIDIA Tesla T4  
Total tuning time: **70.01 minutes**

## Learning-rate range test

- Batch size: 256
- Precision: float32
- Both GPUs used on every step
- Stopped after 46 steps because loss spiked
- Anchor LR: `1.3629e-4`
- Candidate LRs: `1.363e-5`, `4.543e-5`, `1.0e-4`

## ASHA schedule

| Rung | Trials | Total epochs |
|---|---:|---:|
| 1 | 12 | 12 |
| 2 | Top 4 | 30 |
| 3 | Top 2 | 70 |

Promoted after rung 1: `trial_005`, `trial_012`, `trial_011`, `trial_009`  
Promoted after rung 2: `trial_005`, `trial_012`

Early stopping used validation-loss improvement `> 0.002` and patience 8.

## Selected configuration

| Parameter | Value |
|---|---:|
| Trial | `trial_005` |
| Learning rate | `1e-4` |
| Batch size | 128 |
| Weight decay | `1e-5` |
| Dropout | `0.1` |
| Optimizer | AdamW |
| Scheduler | ReduceLROnPlateau |
| Best epoch | 50 |
| Stopped at epoch | 58 |
| Best validation loss | 0.254027 |
| Best validation RMSE | 0.504011 |
| Best validation CI | 0.871225 |

The other finalist, `trial_012`, stopped at epoch 63 with best epoch 55 and validation loss 0.259316.

## Official test fold

| Metric | Result |
|---|---:|
| Pairs | 5,010 |
| Concordance index | **0.874788** |
| Bootstrap 95% CI | **[0.866040, 0.883322]** |
| RMSE | **0.520707 pKd** |
| Censored-pair RMSE | 0.274461 |
| Binder RMSE | 0.843511 |
| Binder CI | 0.729449 |

## Comparison

| Run | Batch | Epochs | Test CI | Test RMSE |
|---|---:|---:|---:|---:|
| M1 baseline | 128 | 71 | 0.880099 | 0.491420 |
| Kaggle speed run | 1024 | 100 | 0.848807 | 0.605764 |
| Kaggle ASHA winner | 128 | 58 | 0.874788 | 0.520707 |

ASHA improved substantially over the batch-1024 speed run. Its CI is close to the M1 baseline, and the M1 CI lies inside the ASHA bootstrap interval, but its RMSE remains higher.

## GPU and logging audit

- All **38,469 / 38,469** ASHA training steps used both GPUs.
- LR range test used both GPUs on every step.
- Validation and final test evaluation used both GPUs.
- GPU 0 mean/peak utilization: **59.2% / 100%**
- GPU 1 mean/peak utilization: **58.0% / 100%**
- All step losses and final predictions were finite.
- Every trial has config, per-step, per-epoch, session, and metrics logs.

## Artifacts

```text
kaggle/tuning_output/tuning/
├── lr_range_test/
├── trial_configs.json
├── tuning_results.csv
├── tuning_state.json
├── global_best.json
├── overall_best.pt
├── gpu.jsonl
├── gpu_summary.json
├── asha_progress.png
├── trials/
└── final/
```
