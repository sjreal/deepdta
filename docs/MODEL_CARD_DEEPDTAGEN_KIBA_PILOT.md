# Model card: DeepDTAGen KIBA conditional pilot

## Intended use

Research checkpoint for evaluating target-conditioned molecular reconstruction
and for initialization of group-held-out KIBA experiments. It is not a
production binding-affinity or drug-design model.

## Initialization and data

- Initialization: legacy epoch-30 ChEMBL unconditional checkpoint.
- Vocabulary: 87 tokens; 98.903% KIBA target-SMILES token coverage.
- Pilot data: 45,000 train / 5,000 validation / 19,653 official test pairs.
- Pilot split: random interactions with seed 42; drugs and targets overlap
  across partitions.

## Training

- ASHA: six configurations on 25k pairs through 1/2/5-epoch rungs.
- Winner: LR `1e-4`, batch 64, KL weight `0.01`, affinity/LM weights 1/1,
  weight decay `1e-5`, two frozen epochs.
- Full run: eight epochs on 45k pairs; best epoch 6.
- Objective: MSE + token-mean SMILES cross-entropy + `0.01 *` graph-mean KL.
- Hardware: 2×T4 with fp16 and graph-aware data parallelism.

## Results

| Metric | Validation | Official test |
|---|---:|---:|
| MSE | 0.577705 | 0.591896 |
| RMSE | 0.760069 | 0.769348 |
| CI | 0.665397 | 0.671000 |
| R² | — | 0.128643 |
| Pearson | — | 0.359198 |

Official DeepDTAGen reference on KIBA: MSE 0.146799, RMSE 0.383143, CI 0.886025.
The pilot affinity result is substantially below that reference.

## Generation diagnostic

Using validation drug graphs, proteins, and measured affinities:

- 96/128 valid SMILES (75.00%).
- 124 unique canonical outputs (96.88% uniqueness).
- 92 unique valid molecules (95.83% valid-only uniqueness).
- 16.30% novelty against training drugs.
- Mean QED among valid molecules: 0.5625.

This is reconstruction-style conditioning, not target-only de novo generation.
Novelty is computed over unique valid canonical molecules.

## Audit

- 9,348 logged training steps.
- All 9,348 steps used both GPUs and had finite losses.
- Maximum sampled utilization: 96% / 97%.
- Official test evaluated once, after validation-only selection.

## Limitations and risks

- The initial ChEMBL checkpoint is a legacy artifact that predates the global
  loss-reduction correction.
- The pilot random split does not support target-held-out or drug-held-out
  generalization claims.
- Affinity prediction is below the official reference.
- The generation diagnostic uses measured affinity and the benchmark drug as
  inputs, so it must not be described as de novo target-only generation.
- Generated molecules require RDKit validation, synthetic-accessibility review,
  and experimental or orthogonal computational follow-up.

## Artifacts and reproduction

See `kaggle/KIBA_CONDITIONAL_RESULTS.md`,
`kaggle/kiba_output/kiba_conditional_tuning/final_finetune/`,
`finetune_deepdtagen.py`, and
`kaggle/deepdtagen_kiba_asha_t4x2/tune_kiba.py`.
