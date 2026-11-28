# DeepDTAGen target-conditioned KIBA pilot results

## Setup

- Initialization: legacy epoch-30 ChEMBL unconditional checkpoint.
- Tokenizer: 87-token ChEMBL vocabulary; 98.903% KIBA token coverage.
- Split: 45,000 train / 5,000 validation / 19,653 official test interactions.
- Split seed: 42; random interaction split, not group-held-out.
- Selection: validation MSE only, `min_delta=0.002`, patience 8.
- Official test: evaluated once after ASHA and full-data selection.
- Hardware: Kaggle 2×T4, fp16, graph-aware data parallelism.

## ASHA search

Six configurations were evaluated on 25k training interactions through 1/2/5-epoch rungs, promoting two then one.

| Trial | LR | Batch | KL | Affinity wt | LM wt | Weight decay | Freeze | Final rung | Best val MSE | Generation validity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 1e-4 | 64 | 0.01 | 1 | 1 | 1e-5 | 2 | 5 | **0.615261** | 75.78% |
| 002 | 3e-4 | 64 | 0.1 | 1 | 0.5 | 0 | 2 | 1 | 1.225051 | — |
| 003 | 1e-4 | 128 | 0.1 | 1 | 1 | 1e-5 | 2 | 1 | 0.762646 | — |
| 004 | 3e-5 | 128 | 0.001 | 1 | 0.5 | 1e-4 | 2 | 1 | 3.546316 | — |
| 005 | 1e-4 | 64 | 0.01 | 2 | 1 | 1e-5 | 5 | 2 | 0.655234 | — |
| 006 | 3e-4 | 128 | 0.1 | 1 | 1 | 0 | 5 | 1 | 0.793727 | — |

Winner: **trial 001**. An earlier kernel version was discarded after a dual-GPU loss-reduction bug was found; all results here are from the corrected run.

## Full 45k fine-tune

- Completed epochs: 8; best epoch: 6.
- Best validation MSE: **0.577705**.
- Best validation RMSE: 0.760069.
- Validation CI at the selected epoch: 0.665397.
- Final epoch validation MSE: 0.632217; validation CI: 0.676013.
- LR remained `1e-4`; ReduceLROnPlateau had not yet reduced it.

## One-time official test evaluation

| Metric | Pilot result | Official DeepDTAGen reference |
|---|---:|---:|
| MSE | 0.591896 | 0.146799 |
| RMSE | 0.769348 | 0.383143 |
| CI | 0.671000 | 0.886025 |
| R² | 0.128643 | — |
| Pearson | 0.359198 | — |

The pilot substantially improves over its untrained affinity head but remains well below the official reference. No hyperparameter or checkpoint choice was changed after viewing these test results.

## Conditional generation diagnostic

The best checkpoint generated 128 validation samples using each validation pair's drug graph, protein, and measured affinity. This is a reconstruction-style diagnostic, not target-only de novo generation.

| Metric | Epoch-5 diagnostic | Best-checkpoint final diagnostic |
|---|---:|---:|
| Samples | 128 | 128 |
| Valid | 92 | 96 |
| Validity | 71.88% | **75.00%** |
| Unique canonical outputs | 123 | 124 |
| Uniqueness | 96.09% | 96.88% |
| Unique valid molecules | 87 | 92 |
| Valid-only uniqueness | 94.57% | 95.83% |
| Novelty vs training | 31.03% | **16.30%** |
| Mean QED among valid | 0.5553 | 0.5625 |

Validity improved sharply over unconditional pretraining, but the best affinity checkpoint produced fewer novel molecules than the epoch-5 diagnostic. Novelty is computed over unique valid canonical molecules.

## GPU and numerical audit

- Logged steps: **9,348**.
- Steps that executed on both GPUs: **9,348**.
- Finite-loss steps: **9,348**.
- GPU utilization samples: 740.
- Maximum sampled utilization: GPU 0 **96%**, GPU 1 **97%**.
- Final test evaluation reported both GPU device IDs.
- Initial fp16 gradient scaling encountered and recovered from large initial gradients.

## Interpretation and next step

The corrected conditional objective produces high-validity sampled SMILES and uses both GPUs as required. Affinity prediction is the limiting factor. Because this pilot used a random interaction split and its official test has already been consumed, it is not valid for target-held-out or drug-held-out generation claims.

The next phase trains separate models on the predeclared group-disjoint fit splits, selects on their validation partitions, and evaluates the untouched benchmark partitions once. See `docs/GENERATION_BENCHMARK.md`.

## Artifacts

`kaggle/kiba_output/kiba_conditional_tuning/`

- `tuning_results.csv`, `trial_configs.json`, `tuning_state.json`
- `trials/`: per-trial logs and retained promoted checkpoints
- `final_finetune/`: full logs, resumable/best checkpoints, predictions, generation CSV, metrics
- `final/`: copied final artifacts
- `complete.json`: winner and GPU audit

`deepdtagen_kiba_results.ipynb` contains the corresponding one-chart-per-cell figures.
