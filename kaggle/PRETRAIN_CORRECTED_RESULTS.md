# DeepDTAGen corrected ChEMBL pretraining results

## Run

- Fresh training from scratch; no legacy checkpoint initialization.
- Corrections: global token/element loss reductions, fp32 VAE statistics,
  non-finite-loss protection, identity-checked caches, atomic checkpoints.
- Data: 40,000 ChEMBL training molecules / 5,000 validation molecules.
- Tokenizer: 87 tokens.
- Epochs: 30; best epoch: 30.
- Configuration: LR `1e-4`, batch 64, KL weight `0.1`, weight decay 0, seed 42.
- Hardware: Kaggle 2×T4 with fp16 and graph-aware data parallelism.

## Results

| Metric | Corrected run | Legacy epoch-30 run |
|---|---:|---:|
| Best validation loss | 0.219895 | 0.203913 |
| Valid sampled SMILES | 2/256 | 5/256 |
| Validity | 0.78% | 1.95% |
| Uniqueness | 100% | 100% |
| Novelty | 100% | 100% |
| Mean QED among valid | 0.3699 | 0.2863 |

The corrected run is fully reproducible and numerically clean. Its validation
loss is slightly higher than the legacy run, and standalone generation validity
remains low. It is the canonical corrected pretraining artifact for future
experiments; the legacy checkpoint remains preserved for comparison.

## GPU and numerical audit

- Logged steps: **18,750**.
- Steps using both GPUs: **18,750**.
- Finite-loss steps: **18,750**.
- Numerical failure: false.
- GPU samples: 1,560.
- Maximum sampled utilization: GPU 0 **79%**, GPU 1 **70%**.
- Every checkpoint config records CSV/tokenizer hashes and split sizes.

## Artifacts

`kaggle/pretrain_corrected_output/pretrain_corrected/`

- `best.pt`, `latest.pt`
- `config.json`, `metrics.json`, `complete.json`
- `train.jsonl`, `epochs.jsonl`, `gpu.jsonl`, `sessions.jsonl`
- `generated_samples.csv`

Kernel: `deepdtagen-corrected-pretrain-t4x2`.
