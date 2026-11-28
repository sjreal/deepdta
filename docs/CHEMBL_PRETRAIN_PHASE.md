# ChEMBL unconditional pretraining phase

## Corpus

Source: DeepChem `chembl_sparse.csv.gz`, containing 244,246 ChEMBL-derived molecules.

Curation pipeline:

1. Stream the SMILES column.
2. RDKit sanitization and largest-fragment selection.
3. Canonical isomeric SMILES.
4. Deduplication.
5. Maximum SMILES length 120.
6. Molecular weight 150–600.
7. QED ≥ 0.30.
8. Approximate ring/linker scaffold extraction.
9. Round-robin scaffold-diverse selection of 50,000 molecules.
10. Scaffold-disjoint 80/10/10 train/validation/test split.

The scaffold extractor prunes terminal non-ring atoms using RDKit's editable graph. This avoids a platform-specific Murcko C++ failure while preserving ring/linker diversity.

## Model

`DeepDTAGenGenerative.forward_unconditional` trains:

- RDKit graph encoder
- variational latent space
- native Transformer encoder
- autoregressive Transformer decoder
- SMILES reconstruction loss
- padding-masked, element-normalized KL loss

Protein and affinity inputs are zeroed. Reserved tokenizer symbols are blocked from unconditional decoding.

## Trainer

`pretrain_deepdtagen.py` provides:

- MPS/CUDA/CPU support
- graph-aware dual-T4 DataParallel
- fp16 + gradient scaling on CUDA
- per-step device verification
- gradient clipping
- ReduceLROnPlateau
- strict early stopping (`min_delta=0.002`, patience 8)
- resumable `latest.pt` and best-only `best.pt`
- per-step/per-epoch/session/GPU JSONL logs
- validity, uniqueness, novelty, and QED generation metrics

## ASHA plan

`kaggle/deepdtagen_pretrain_t4x2/tune_pretrain.py`:

- 6 configurations
- 25k-molecule tuning subset
- Rungs: 1 → 2 → 5 epochs
- Promote 2, then 1
- Final 8-epoch run on the full 50k training split
- Search LR, batch size, KL weight, and weight decay

## Completed runs

The 25k ASHA search selected LR `1e-4`, batch 64, KL weight `0.1`, and zero weight decay. The full 40k run was first trained for 8 epochs and then resumed through epoch 30.

| Run | Best validation loss | Valid sampled SMILES | Uniqueness | Novelty | Mean QED (valid) |
|---|---:|---:|---:|---:|---:|
| Epoch 8 | 0.525422 | 3/128 (2.34%) | 1.000 | 1.000 | 0.4743 |
| Epoch 30 | 0.203913 | 5/256 (1.95%) | 1.000 | 1.000 | 0.2863 |

Longer training improved reconstruction but not standalone generation validity. The epoch-30 checkpoint is used to initialize target-conditioned KIBA fine-tuning; it is not claimed to be a strong unconditional generator. All 21,782 logged initial-plus-extension steps used both T4s and had finite losses.

### Reduction correction and canonical rerun

A later code review found that the original dual-GPU wrapper averaged per-GPU
LM/KL means by graph count instead of reducing global token/element sums. The
trainer now returns sums and counts and reduces them globally, computes VAE
statistics in fp32, and stops safely on non-finite loss.

A fresh corrected 30-epoch run is complete:

| Run | Best validation loss | Valid sampled SMILES | Numerical failures |
|---|---:|---:|---:|
| Corrected epoch 30 | 0.219895 | 2/256 (0.78%) | 0 |

All 18,750 logged steps used both GPUs and had finite losses. This is the
canonical corrected pretraining artifact. The earlier epoch-30 checkpoint is
preserved and labeled **legacy**. See `kaggle/PRETRAIN_CORRECTED_RESULTS.md`.

See `kaggle/PRETRAIN_RESULTS.md` for trial-level and GPU details. `deepdtagen_pretrain_results.ipynb` contains the corresponding one-chart-per-cell figures with embedded outputs.

## Local smoke tests

- Unconditional forward/backward passed on MPS.
- KL padding bug fixed; smoke KL is approximately 0.04 instead of millions.
- Resume from `latest.pt` passed.
- Final generation metrics and CSV writing passed.
- Official target-conditioned generation remains valid after the shared decoder refactor.
- Corrected global LM/KL sum-count reductions passed forward/backward smoke tests.
- Versioned CSV/tokenizer caches, atomic writes, and identity-checked resume passed.
- VAE KL/latent statistics now run in fp32 under autocast, and non-finite losses
  stop training while preserving the last completed checkpoint.
