# DeepDTAGen ChEMBL pretraining results

## Corpus

- Source: 244,245 ChEMBL-derived molecules
- Valid unique candidates: 196,878
- Selected: 50,000
- Scaffold-disjoint splits: 40,000 train / 5,000 validation / 5,000 test
- Vocabulary: 87 tokens
- Mean molecular weight: 410.23
- Mean QED: 0.572

## ASHA search

Six configurations were evaluated on a 25k training subset through 1/2/5-epoch rungs.

| Trial | LR | Batch | KL weight | Weight decay | Best val loss |
|---|---:|---:|---:|---:|---:|
| 001 | 1e-5 | 64 | 0.001 | 1e-4 | 1.612642 |
| 002 | 3e-5 | 128 | 0.01 | 0 | 1.533651 |
| 003 | 1e-4 | 256 | 0.1 | 0 | 1.258020 |
| 004 | 1e-5 | 128 | 0.01 | 1e-4 | 1.757069 |
| 005 | 3e-5 | 256 | 0.001 | 1e-5 | 1.696992 |
| 006 | 1e-4 | 64 | 0.1 | 0 | **0.758731** |

Winner: trial 006.

## Initial full 40k run

- Epochs: 8
- Best validation loss: 0.525422
- Validation reconstruction loss: 0.513549
- Validation KL: 0.118731
- Generated samples: 128
- Valid SMILES: 3 (2.34%)
- Unique SMILES: 128 (100%)
- Novel SMILES: 128 (100%)
- Mean QED among valid molecules: 0.4743

Validation loss was still decreasing at epoch 8, so the run was undertrained. A resumed 30-epoch run was launched from the full checkpoint.

## Resumed epoch 9–30 run

- Resumed from: epoch-8 `latest.pt`
- Completed: epoch 30 (best epoch 30)
- Best validation loss: **0.203913**
- Validation reconstruction loss: 0.188759
- Validation KL: 0.151542
- Generated samples: 256
- Valid SMILES: 5 (1.95%)
- Unique SMILES: 256 (100%)
- Novel SMILES: 256 (100%)
- Mean QED among valid molecules: 0.2863
- Logged extension steps: 13,750, all on both GPUs with finite losses
- GPU utilization samples: 572 per GPU; means 64.5% / 55.5%, maxima 78% / 75%

The extension substantially improved reconstruction, but standalone sampled-SMILES validity did not improve over the initial run. The epoch-30 weights are therefore retained as the conditional fine-tuning initialization, not presented as a strong unconditional generator.

## GPU audit

- Initial ASHA/full run: all 8,032 logged training steps executed on both GPUs, with finite losses.
- Extension: all 13,750 logged training steps executed on both GPUs, with finite losses.
- Combined logged training steps: 21,782.
- Both GPUs held model memory throughout training.
- Epoch-boundary utilization sampling underestimated short compute bursts; the extension run samples every 25 steps.

## Artifacts

`kaggle/pretrain_output/chembl_pretrain_tuning/`

`kaggle/pretrain_extend_output/pretrain_extend/`

The compact epoch-30 model/tokenizer is staged in `data/deepdtagen_pretrain30_model/` and uploaded as the private `deepdta-pretrain30-model` Kaggle dataset.

## Reduction correction caveat

A later review found that the original dual-GPU wrapper averaged per-GPU LM/KL
means by graph count rather than reducing global token/element sums. The code
now returns sums/counts and performs global reductions, with local smoke tests
passing. The archived epoch-30 checkpoint and the metrics above predate that
correction and are labeled **legacy pretraining artifacts**. A full corrected
pretraining rerun has not been performed.
