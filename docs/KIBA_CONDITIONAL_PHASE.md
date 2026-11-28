# Target-conditioned DeepDTAGen KIBA phase

## Initialization and data

- Initialization: epoch-30 ChEMBL graph-VAE + Transformer checkpoint.
- Tokenizer: the 87-token ChEMBL vocabulary.
- Token coverage: 98.903% of KIBA target-SMILES tokens; unseen tokens map to `<unk>`.
- Pilot source: official DeepDTAGen KIBA CSV files.
- Pilot split: 45,000 train / 5,000 validation / 19,653 official test pairs.
- Split seed: 42.

The pilot validation split is a random interaction split, so drugs and targets
can overlap with training. It is suitable for checking optimization and
conditional reconstruction, but not for estimating target-held-out or
drug-held-out generation generalization.

## Model and objective

`deepdta/deepdtagen_generation.py` implements the native full DeepDTAGen model:

- RDKit graph encoder and variational latent representation.
- Gated-CNN protein encoder.
- Protein condition added to the graph latent.
- Native Transformer encoder/decoder.
- Affinity prediction head.
- Conditional SMILES teacher-forcing loss.

`finetune_deepdtagen.py` optimizes:

```text
affinity_weight * MSE + lm_weight * token_mean_cross_entropy + beta * graph_mean_KL
```

LM sums and valid-token counts are reduced globally across GPU chunks. KL is
returned as a sum and graph count, then reduced as a per-graph mean. The
objective is therefore invariant to GPU partitioning and batch size. Padding
and unknown target tokens are excluded from LM counts; reserved tokens are
blocked consistently during teacher forcing and decoding.

The protein/graph/decoder modules can be frozen initially while the new protein
CNN and affinity head learn, then all parameters are unfrozen. Reserved
tokenizer symbols are blocked during conditional teacher forcing and decoding.

## Reduced-budget ASHA

`kaggle/deepdtagen_kiba_asha_t4x2/tune_kiba.py` performs:

1. Six configurations on 25,000 training interactions.
2. Rungs at 1, 2, and 5 epochs.
3. Promote two configurations, then one.
4. Train the winning hyperparameters from the ChEMBL checkpoint on all 45,000
   training interactions for up to eight epochs.
5. Select checkpoints using validation MSE only (`min_delta=0.002`, patience 8).
6. Evaluate the official test fold once, after selection.

Search dimensions are learning rate, batch size, KL weight, affinity/LM loss
weights, weight decay, and freeze duration. This intentionally reduces the
original 5/12/25-epoch and 10+10-epoch plan to fit the available GPU budget.

## Logging and checkpoint policy

- `latest.pt`: full resumable state, written at verified epoch boundaries before
  optional generation and at session end. Exceptions never overwrite it with a
  partially completed epoch or with best-model weights paired to another
  optimizer state.
- `best.pt`: overwritten only after significant validation improvement.
- `train.jsonl`: every step, loss components, gradient norm, and devices used.
- `epochs.jsonl`: every epoch and conditional-generation diagnostic.
- `gpu.jsonl`: periodic dual-T4 utilization samples.
- `sessions.jsonl`: start, resume, segment completion, error, and final events.
- `predictions.csv`: one-time official-test predictions.
- `generated_conditional*.csv`: sampled SMILES and RDKit validity/QED/novelty.

Every CUDA training and validation batch must report both GPU device IDs.

Caches and checkpoints record CSV SHA-256 hashes, tokenizer fingerprints,
row limits, split sizes, and training drug/target group hashes. Resume refuses
mismatched data instead of silently reusing a same-length stale cache.

## Initialization caveat

The archived epoch-30 ChEMBL checkpoint was trained before the dual-GPU loss
reduction correction. It is retained as a fixed, documented initialization
artifact. The corrected unconditional trainer passes local smoke tests, but a
full corrected pretraining rerun has not been performed. Conditional runs must
state that they initialize from this legacy epoch-30 checkpoint.

## Completed pilot

The corrected ASHA run selected trial 001 (LR `1e-4`, batch 64, KL weight
`0.01`, affinity/LM weights 1/1, weight decay `1e-5`, two frozen epochs). The
full 45k run reached validation MSE 0.577705 at epoch 6. Its one-time official
test result was CI 0.671000 / MSE 0.591896, below the official DeepDTAGen
reference. Conditional generation reached 96/128 valid SMILES with 16.30%
novelty at the selected checkpoint.

These are random-interaction pilot results, not group-held-out generation
results. The official test fold has been consumed and is not used for further
selection. Full details are in `kaggle/KIBA_CONDITIONAL_RESULTS.md` and
`deepdtagen_kiba_results.ipynb`.

## Generation diagnostic caveat

The current pilot diagnostic conditions on a validation pair's drug graph,
protein, and measured affinity. It measures conditional reconstruction-style
generation and uses affinity information that would not be available for a
pure target-only de novo request. The later target-held-out/drug-held-out
benchmark must state its conditioning protocol explicitly and use a prespecified
desired-affinity value rather than a held-out measured affinity.

## Planned benchmark

After the pilot:

- Construct target-held-out and drug-held-out KIBA 80:20 splits.
- Compare unconditional, target-conditioned, and official DeepDTAGen outputs
  where compatible.
- Report validity, uniqueness, novelty, diversity, QED, SA, Lipinski compliance,
  Tanimoto similarity, and frozen-model affinity scores.
- Compute novelty against training only and against training plus benchmark
  molecules.
- Do not tune on the benchmark test split.

## Local verification completed

- Static compilation and fatal-error Ruff checks passed.
- MPS conditional forward/backward passed.
- Freeze followed by full unfreezing passed.
- Weighted affinity/LM/KL objective passed.
- Conditional generation CSV and metrics passed.
- Resume after the freeze boundary passed without retraining completed epochs.
- Unknown-token mapping and reserved-token blocking were corrected before the
  Kaggle run.
- Token-loss sum/count reduction matched full-batch and chunked calculations.
- Stale same-length caches were rejected by CSV/tokenizer identity checks.
- Custom fit/validation CSV names and `--skip-test` passed on MPS.
- Corrected unconditional forward/backward and final generation metrics passed.
- Atomic cache writes, pretraining cache identity, and pretraining resume passed.
- Deferred final evaluation safely transitioned a `--skip-test` checkpoint to a
  recorded test split.
- VAE KL/latent fp32 stabilization and non-finite-loss checkpoint preservation
  passed local smoke tests.
