# Model card: DeepDTAGen ChEMBL30

## Intended use

Reconstruction-pretrained initialization for target-conditioned DeepDTAGen
fine-tuning and an unconditional molecular-generation baseline. It is a research
artifact, not a production drug-design or affinity-assessment tool.

## Model

- Architecture: RDKit graph encoder + variational latent + 8-layer native
  Transformer encoder/decoder.
- Parameters: 34,651,671 total; 31,486,134 trained during unconditional
  pretraining.
- Hidden size: 376; feed-forward size: 1,024; 8 attention heads; 8 layers.
- Vocabulary: 87 tokens from the curated ChEMBL subset.
- Maximum decoded length: 120 tokens in reported experiments.

## Training data

- 244,245 source ChEMBL-derived molecules.
- 196,878 valid unique candidates after curation.
- 50,000 scaffold-diverse selected molecules.
- 40,000 train / 5,000 validation / 5,000 test, scaffold-disjoint.
- Filters: largest fragment, sanitization, canonicalization, deduplication,
  maximum SMILES length 120, MW 150–600, QED ≥ 0.30.

## Training procedure

- ASHA: six configurations on 25k molecules, 1/2/5-epoch rungs, promote 2 then 1.
- Winner: LR `1e-4`, batch 64, KL weight `0.1`, weight decay 0.
- Full run: eight epochs, resumed from the full checkpoint through epoch 30.
- Objective: SMILES cross-entropy + `0.1 *` padding-masked KL.
- Hardware: Kaggle 2×T4 with graph-aware data parallelism and fp16.
- Selection: validation loss only, `min_delta=0.002`, patience 8.

## Results

| Checkpoint | Best validation loss | Valid sampled SMILES | Uniqueness | Novelty | Mean QED (valid) |
|---|---:|---:|---:|---:|---:|
| Epoch 8 | 0.525422 | 3/128 (2.34%) | 1.000 | 1.000 | 0.4743 |
| Epoch 30 | 0.203913 | 5/256 (1.95%) | 1.000 | 1.000 | 0.2863 |

The longer run improved reconstruction but not standalone generation validity.
The epoch-30 model should therefore not be described as a high-validity
generator. Its main value is as a pretrained initialization for conditional
fine-tuning.

All 21,782 logged initial-plus-extension training steps used both T4s and had
finite losses.

## Artifacts

- `data/deepdtagen_pretrain30_model/model.pt`: model-only state dict.
- `data/deepdtagen_pretrain30_model/tokenizer.pkl`: tokenizer.
- `data/deepdtagen_pretrain30_model/config.json`: pretraining configuration.
- `kaggle/pretrain_extend_output/pretrain_extend/latest.pt`: full resumable state.
- `kaggle/pretrain_extend_output/pretrain_extend/best.pt`: best validation state.
- `kaggle/PRETRAIN_RESULTS.md`: detailed results and GPU audit.

## Limitations and risks

- This checkpoint predates the dual-GPU loss-reduction correction and is a
  **legacy pretraining artifact**. The corrected trainer has passed local smoke
  tests, but a full corrected rerun has not been performed.
- Low sampled-SMILES validity and small valid-sample counts make generation
  metrics high variance.
- Novelty is measured against the 40k training SMILES only.
- The approximate scaffold splitter is not identical to RDKit Murcko
  scaffolding and is documented as an approximation.
- The model has not been evaluated for toxicity, synthesizability endpoints,
  clinical relevance, or target specificity.
- Generated molecules require RDKit validation, synthetic-accessibility review,
  and experimental or orthogonal computational follow-up.

## Reproduction

See `docs/CHEMBL_PRETRAIN_PHASE.md`, `prepare_chembl.py`,
`pretrain_deepdtagen.py`, and the Kaggle drivers under
`kaggle/deepdtagen_pretrain_t4x2/` and `kaggle/deepdtagen_pretrain_extend_t4x2/`.
