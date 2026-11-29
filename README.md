# DeepDTA (PyTorch, Apple Silicon)

A PyTorch port of [DeepDTA](https://github.com/hkmztrk/DeepDTA) (Öztürk et al.,
2018, *Bioinformatics*), rewritten so it runs natively on Apple Silicon (M1/MPS).
The original code targets TensorFlow 1.x + Keras 2.x, which has no arm64 macOS
support.

## Requirements

- macOS on Apple Silicon
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync
```

## Run a single example

```bash
uv run run_example.py
```

Builds the model, encodes one protein/SMILES pair, and times a forward pass.

> **Note:** DeepDTA ships **no pretrained weights**. The model here is randomly
> initialised, so predicted values are not meaningful until it is trained. To
> use pretrained weights instead, see the next section.

## Run the pretrained model

```bash
uv run run_pretrained_deepdta.py
```

DeepPurpose publishes a pretrained DTI checkpoint named `CNN_CNN_DAVIS`
(`model_DeepDTA_DAVIS`), hosted on
[Harvard Dataverse](https://dataverse.harvard.edu/api/access/datafile/4159673)
(~9.2 MB zip, 9.9 MB `model.pt`, 2.31M parameters).

This script reimplements DeepPurpose's `DBTA` + CNN encoder, loads those weights,
and evaluates on the official DeepDTA Davis test fold:

| Metric | Result |
|---|---|
| Concordance index (CI) | **0.9141** |
| Pearson r | 0.8946 |
| RMSE | 0.4082 |
| Median absolute error | 0.106 pKd |
| Pairs within 1.0 pKd | 96.5% |
| Throughput (batched, MPS) | 0.86 ms/pair |
| Latency (single pair, MPS) | 3.5 ms |

Measured on 5,010 held-out pairs, in 4.3 s total on an M1.

### Score your own pairs

```bash
uv run predict.py
uv run predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --sequence "MKTAYIAKQR..."
```

Returns predicted affinity on the pKd scale (`pKd = 9 - log10(Kd_nM)`; higher =
stronger binding). Note the model regresses toward the mean on extreme values:
the Davis pair with the highest measured affinity (dasatinib + ABL1 M351T,
pKd 10.80) is predicted at 9.09.

### It is not the original architecture

`CNN_CNN_DAVIS` is DeepPurpose's own CNN variant, not a port of the original
TensorFlow code. Differences:

| | Original DeepDTA | DeepPurpose `CNN_CNN_DAVIS` |
|---|---|---|
| Input | learned embedding (dim 128) | one-hot chars (63 SMILES, 26 AA) |
| Drug kernels | 4, 4, 4 | 4, 6, 8 |
| Protein kernels | 8, 8, 8 | 4, 8, 12 |
| Branch head | global max pool -> concat | max pool -> Linear(96->256) -> concat |
| Predictor input | 192 | 512 |
| Precision | float32 | float64 conv, float32 FC |

Because the layer structure differs, **these weights cannot be loaded into the
original DeepDTA port** in `deepdta/model.py`. They require the architecture in
`run_pretrained_deepdta.py`.

### Caveats

- MPS has no float64 support, so the conv layers run in float32 there. This was
  verified to change predictions by at most 2.9e-6 versus float64 on CPU.
- DeepPurpose trained on its own Davis split, which may overlap the official test
  fold, so 0.9141 is likely optimistic. The original paper reports CI ~0.878.

## Train on Davis (resumable)

```bash
# full Davis, 10 epochs then exit
uv run train_davis.py --fraction 1.0 --stop-after 10

# resume the latest run for 10 more epochs
uv run train_davis.py --resume --stop-after 10

# resume and run to completion
uv run train_davis.py --resume
```

Trains the original DeepDTA architecture (`deepdta/model.py`) on a random
subsample of the official Davis **training** folds and evaluates on the official
**test** fold. Targets are converted to the pKd scale (`pKd = 9 - log10(Kd_nM)`).

### Checkpoints

| File | Written | Contents |
|---|---|---|
| `latest.pt` | every `--checkpoint-every` epochs (default 10), and at session end | model, optimizer, epoch, best-so-far, numpy RNG state, args, dataset sizes |
| `best.pt` | every time validation loss improves | same, at the best epoch seen |

`--resume` picks the most recent run directory containing `latest.pt` and
continues in place, appending to that run's logs.

Two safeguards matter here:

- **Hyperparameters are restored from the checkpoint, not the CLI.** Resuming
  with defaults would otherwise silently retrain on a different dataset.
- **The trainer verifies the train/val pair counts** against those recorded in
  the checkpoint, and raises if they disagree.

### Logs

Every training step and every epoch is appended to flushed JSONL, so logs are
complete even if the run is interrupted:

```
logs/<UTC timestamp>-deepdta-davis100pct/
    config.json     hyperparameters, environment, parameter count (written once)
    sessions.jsonl  one record per invocation (start/end, resumed-from epoch)
    train.jsonl     one record per training step
    epochs.jsonl    one record per epoch (train + validation metrics)
    summary.txt     updated at the end of each session
    latest.pt       resumable checkpoint
    best.pt         best validation-loss checkpoint
```

Per-step record:

```json
{"ts": "2026-09-29T11:10:19.123+00:00", "epoch": 1, "step": 1, "global_step": 1,
 "loss": 21.3575, "lr": 0.001, "step_ms": 298.4, "samples": 128,
 "samples_seen": 128, "elapsed_s": 0.31}
```

Per-epoch record adds `train_loss`, `val_loss`, `val_rmse`, `val_ci`,
`epoch_s`, and `is_best`.

## Train on Kaggle GPU T4 x2

A self-contained CUDA kernel is available in `kaggle/deepdta_davis_t4x2/`.
It requests two T4s, uses fp16 + `DataParallel([0, 1])`, verifies that both GPUs
execute each training batch, and saves the same resumable/best checkpoint scheme.

```bash
kaggle kernels push -p kaggle/deepdta_davis_t4x2 \
  --accelerator NvidiaTeslaT4 -t 43200
```

See `kaggle/README.md` for private dataset setup, output layout, and resume
instructions. The completed run is summarized in `kaggle/RESULTS.md`. The kernel
refuses to train unless two T4s are actually allocated.

### Learning-rate test and ASHA tuning

The tuning kernel in `kaggle/deepdta_tuning_t4x2/` ran an LR range test followed
by 12 ASHA trials through 12/30/70-epoch rungs. The selected configuration was:

- LR `1e-4`, batch 128, weight decay `1e-5`, AdamW, dropout `0.1`
- Best epoch 50; early-stopped at epoch 58
- Test CI **0.8748** (bootstrap 95% CI 0.8660–0.8833)
- Test RMSE **0.5207 pKd**
- Both GPUs used on all 38,469 ASHA training steps

See `kaggle/TUNING_RESULTS.md` and `deepdta_tuning_results.ipynb` for details and
one-chart-per-cell figures.

The selected configuration was also confirmed with seeds 42, 123, and 456:
test CI **0.8805 ± 0.0012**, test RMSE **0.5134 ± 0.0056 pKd**, with all 33,807
steps using both GPUs and finite losses. See
`kaggle/DEEPDTA_SEED_CONFIRMATION_RESULTS.md`.

## GraphDTA

A native PyTorch GIN implementation and resumable trainer are available in
`deepdta/graphdta.py`, `deepdta/graphdta_data.py`, and `train_graphdta.py`.
The Kaggle ASHA run selected LR `1e-4`, batch 128, weight decay `1e-4`, and
dropout `0.1`, reaching test CI **0.8651** and RMSE **0.5395** on Davis.

See `kaggle/GRAPH_DTA_RESULTS.md` for trial details and GPU verification.
A deterministic KIBA six-fold evaluation exposed a label-scale bug: KIBA values
were already pKd but were transformed again, compressing label variance and making
a constant baseline outperform the model. That diagnostic run is preserved but
superseded. The corrected raw-pKd run achieves out-of-fold MSE **0.2629**, RMSE
**0.5127**, and CI **0.8118** over 118,253 pairs, versus constant-baseline CI 0.5
and MSE 0.6993. See `docs/DIAGNOSTIC_AUDIT.md` and
`kaggle/GRAPH_DTA_KIBA_RAW_RESULTS.md`.

## DeepDTAGen reference affinity model

The official DeepDTAGen checkpoints are supported through an affinity-only native
PyTorch implementation. It preserves the released graph encoder, gated protein
CNN, and predictor weights without requiring FairEra for inference.

```bash
uv sync --extra deepdtagen
uv run evaluate_deepdtagen.py \
  --dataset davis \
  --checkpoint data/deepdtagen/reference/models/deepdtagen_model_davis.pth \
  --device mps \
  --output logs/deepdtagen-reference-davis
```

Reproduced official test-fold results:

| Dataset | CI | MSE | RMSE |
|---|---:|---:|---:|
| Davis | 0.9014 | 0.1962 | 0.4430 |
| KIBA | 0.8860 | 0.1468 | 0.3831 |

See `docs/DEEPDTAGEN_PHASE0.md` for compatibility checks and details.

## DeepDTAGen molecule generation

The full native PyTorch generator is available in
`deepdta/deepdtagen_generation.py`. It loads the official checkpoint, supports
MPS/CUDA/CPU, and reproduces the official FairEra output token-for-token for the
same latent seed.

```bash
uv run generate_deepdtagen.py \
  --dataset bindingdb \
  --smiles "O=C(c1nc(NS(=O)(=O)c2cc(Br)cc(Cl)c2O)cn1C1CCCC1)N1CCC(C2CCCN2)CC1" \
  --protein "MATEEKKPETEAARAQPTPSSSATQSKPTPVKPNYALK..." \
  --num-molecules 20 \
  --device mps \
  --output generated_molecules.csv
```

See `docs/DEEPDTAGEN_GENERATION.md` for details.

## ChEMBL unconditional pretraining

`prepare_chembl.py` builds a curated 50k scaffold-diverse corpus with
40k/5k/5k train/validation/test splits. `pretrain_deepdtagen.py` trains the
unconditional graph-VAE + Transformer baseline with resumable checkpoints,
early stopping, dual-T4 support, and generation-quality metrics.

```bash
uv run pretrain_deepdtagen.py \
  --data-dir data/chembl50k \
  --epochs 8 \
  --device mps \
  --final-eval
```

See `docs/CHEMBL_PRETRAIN_PHASE.md` for details and
`docs/MODEL_CARD_DEEPDTAGEN_CHEMBL30.md` for the checkpoint card. Initial ASHA
and full-run results are summarized in `kaggle/PRETRAIN_RESULTS.md`. The selected run was
resumed from epoch 8 through epoch 30, reducing validation loss from 0.5254 to
0.2039. Sampled-SMILES validity remained low (5/256), so the checkpoint is used
as a reconstruction-pretrained initialization rather than a strong standalone
generator. It is labeled a legacy artifact because it predates the corrected
global dual-GPU loss reduction. A fresh corrected 30-epoch rerun is now complete:
validation loss **0.219895**, **18,750/18,750** finite dual-GPU steps, and no
numerical failures. See `kaggle/PRETRAIN_CORRECTED_RESULTS.md`.

## Target-conditioned KIBA fine-tuning

`finetune_deepdtagen.py` initializes from the epoch-30 ChEMBL model and jointly
optimizes affinity MSE, SMILES reconstruction, and KL loss. It supports an
encoder/decoder freeze period, graph-aware dual-T4 batching, validation-only
selection, resumable checkpoints, and conditional generation diagnostics.

The reduced-budget Kaggle ASHA run in
`kaggle/deepdtagen_kiba_asha_t4x2/` evaluates six configurations on 25k KIBA
pairs through 1/2/5-epoch rungs, promotes two then one, and fine-tunes the winner
on all 45k training pairs for up to eight epochs. The official 19,653-pair test
fold is evaluated once, after selection. See `docs/KIBA_CONDITIONAL_PHASE.md`.

The completed corrected pilot selected LR `1e-4`, batch 64, KL `0.01`, and two
frozen epochs. It reached validation MSE **0.5777** and one-time test CI
**0.6710** / MSE **0.5919**, below the official affinity reference. Conditional
generation reached **96/128 valid** with **16.3% novelty**. Full results are in
`kaggle/KIBA_CONDITIONAL_RESULTS.md` and `deepdtagen_kiba_results.ipynb`.
The checkpoint card is `docs/MODEL_CARD_DEEPDTAGEN_KIBA_PILOT.md`.

A validation-only repair run using the fresh corrected ChEMBL checkpoint found
that official KIBA affinity-head initialization improves target-held-out
validation MSE to **0.6479** and CI to **0.6876**, versus 0.7285 / 0.5860 for the
corrected baseline. Generation validity remained 79.7%, but novelty was 8.4%.
The selected epoch-11 checkpoint is finite; a later non-finite step triggered the
safe stop. See `kaggle/CONDITIONAL_CORRECTED_RESULTS.md`.

A validation-only decoding sweep on that checkpoint reached 81.6–84.4% validity
but only 2.09–6.99% novelty versus fit, with median seed Tanimoto 1.0. No setting
passed the 50% novelty gate; the model still reconstructs seed chemistry.
Temperatures up to 2.0 did not improve novelty, and affinity values 7.0/11.5
produced byte-identical seed-based outputs. Latent-prior generation reached
100% novelty among valid outputs but only 2.34–4.69% validity. The selective
dual-T4 repair found a passing beta-0.05 epoch (71.1% validity, 63.7% novelty),
but flawed checkpoint selection discarded its weights. The first gate-aware
rerun found no exact pass. The final 256-sample run selected epoch 3 with 67.19%
validity and 70.41% novelty, still below the validity gate. Work stopped after
the two requested final runs; no confirmation or scale-up was performed. See
`kaggle/DECODING_VALIDATION_RESULTS.md`, `kaggle/SELECTIVE_REPAIR_RESULTS.md`, and
`kaggle/REPAIR_FINAL_STATUS.md`.

Separate held-out affinity scorers achieved validation MSE 0.5958/0.5712 for
target/drug-held-out protocols, but validation target rank remained at chance
(5.5/10) with effectively zero own-versus-other target score difference. The
target-enrichment gate therefore also fails. See
`kaggle/HELDOUT_AFFINITY_RESULTS.md`. A dual-T4 scorer repair with an auxiliary
target-ranking loss improved regression but still failed specificity (pairwise
accuracy 41.5% target-held-out; target rank 5.5/10). The verified same-drug
triplet repair reached 84.1% triplet accuracy but still failed global target
enrichment (target rank 5.5/10).

`prepare_kiba_generation_benchmarks.py` creates group-disjoint target-held-out
and drug-held-out fit/validation/benchmark splits. `benchmark_generation.py`
reports validity, uniqueness, novelty, diversity, QED, SA, Lipinski compliance,
Tanimoto similarity, and frozen-KIBA-model affinity scores labeled as an
in-distribution proxy unless a separately trained held-out scorer is supplied. The full
protocol is in `docs/GENERATION_BENCHMARK.md`. The completed benchmark selected
validation MSE 0.7272 for target-held-out and 0.6637 for drug-held-out.
Conditional validity was **41.0%** and **79.7%**, versus **1.95%** and **8.20%**
unconditional. Drug-held-out conditional novelty against fit plus benchmark
drugs was only **10.0%**, indicating substantial reconstruction of fit-visible
chemistry. Full results and the numerical audit are in
`kaggle/GENERATION_BENCHMARK_RESULTS.md` and
`deepdtagen_generation_benchmark_results.ipynb`. The held-out checkpoint card is
`docs/MODEL_CARD_DEEPDTAGEN_HELDOUT.md`.

The consumed seed-42 benchmark is not available for further tuning. A seed-43
candidate was rejected after overlap auditing. The predeclared nested seed-44
split excludes all prior validation/benchmark groups and the zero sentinel;
final generators and scorers must train from scratch on its fit partitions
before its benchmark is evaluated once. See `docs/KIBA_CONFIRMATION_PROTOCOL.md`.

## Unified CLI

`deepdta_cli.py` exposes affinity prediction for DeepDTA, GraphDTA, and
DeepDTAGen plus conditional/unconditional generation with temperature, top-k,
top-p, QED/SA/Lipinski filters, novelty references, and optional affinity
reranking. See `docs/CLI.md` for examples.

## Figures

One chart per image — no multi-panel figures. Two ways to get them:

```bash
uv run jupyter lab deepdta_results.ipynb   # notebook: one chart per cell, outputs pre-embedded
uv run jupyter lab deepdta_tuning_results.ipynb # LR test + ASHA tuning, one chart per cell
uv run jupyter lab deepdtagen_pretrain_results.ipynb # ChEMBL pretraining, one chart per cell
uv run jupyter lab deepdtagen_kiba_results.ipynb # KIBA conditional pilot, one chart per cell
uv run jupyter lab deepdtagen_generation_benchmark_results.ipynb # held-out generation, one chart per cell
uv run plot_results.py                     # script: one PNG per chart in figures/
```

Both call the same helpers in `deepdta/plots.py`, so they stay in sync.
`deepdta_results.ipynb` is generated by `make_notebook.py` and ships with its
outputs already executed.

| Figure | Shows |
|---|---|
| `loss.png` | train/val loss (log) with resume points, best epoch, early stop |
| `val_ci.png` | validation CI vs the paper's ≈ 0.878 |
| `val_rmse.png` | validation RMSE in pKd |
| `epoch_time.png` | seconds per epoch on MPS |
| `step_loss.png` | all 12,567 per-step losses plus a 177-step rolling mean |
| `session_progress.png` | best val_loss after each of the 8 resume sessions |
| `pred_vs_measured.png` | test-fold predicted vs measured pKd (hexbin density) |
| `residuals.png` | test-fold residual histogram with CI/RMSE |
| `test_ci_bars.png` | test CI, 10% vs full Davis |
| `val_ci_curves.png` | validation CI curves for both runs |

## Benchmark training throughput

```bash
uv run benchmark_train.py
```

Reports seconds per training step and extrapolated epoch times for the Davis
and KIBA training sets, comparing fp32 vs bf16 mixed precision across three
sequence lengths.

```bash
uv run benchmark_bf16_check.py
```

Interleaved fp32-vs-bf16 comparison, to separate real differences from MPS
timing noise.

### Findings on M1

| Change | Effect |
|---|---|
| bf16 mixed precision (MPS) | **0.84x — slower** (embedding/memory bound, cast overhead not repaid) |
| `max_seq_len` 1000 → 500 | **1.55x faster** |
| `max_seq_len` 1000 → 250 | **2.70x faster** |

### Accuracy caveat: these speedups cost real information

The `max_seq_len` speedups above come from **truncating protein sequences**, and
on Davis that discards real data:

| `max_seq_len` | Proteins truncated | Residues lost |
|---|---|---|
| 1000 (paper default) | 26.0% | 9.7% |
| 500 | 73.5% | 39.6% |
| 250 | 99.8% | 68.3% |

Davis kinases run from 244 to 2549 aa (median 707, mean 789). Because
`seq[:max_len]` cuts from the C-terminus, truncation can delete the
drug-binding domain outright for long kinases — EGFR (1210 aa), MET (1390 aa),
MTOR (2549 aa).

**SMILES length is a non-issue:** the longest Davis SMILES is 92 characters, so
the default `max_smi_len=100` truncates nothing.

**Preferred alternative:** keep `max_seq_len=1000` and use length-bucketed
batching (group similar-length sequences into batches). Mean effective length is
712 aa against 1000 aa of fixed padding, giving **~1.40x speedup with no
residues lost** — a better trade than truncating to 500 (1.55x, 39.6% lost).

Run `uv run analyze_lengths.py` to reproduce these figures.

## Layout

| Path | Purpose |
|---|---|
| `deepdta/model.py` | DeepDTA architecture (faithful port of `build_combined_categorical`) |
| `deepdta/encoding.py` | Protein and SMILES character-level tokenizers |
| `run_example.py` | Single-example inference + training smoke test (no weights) |
| `run_pretrained_deepdta.py` | Pretrained DeepPurpose `CNN_CNN_DAVIS` + test-fold evaluation |
| `predict.py` | Score a single drug-target pair (example or `--smiles`/`--sequence`) |
| `deepdta/pretrained.py` | Pretrained model wrapper: `DeepDTAPredictor.predict()` |
| `train_davis.py` | Train on Davis with resumable checkpoints and per-step logging |
| `plot_results.py` | Generate one PNG per chart from the run logs |
| `deepdta/plots.py` | Shared single-chart plotting helpers |
| `deepdta_results.ipynb` | Notebook with one chart per cell (outputs pre-embedded) |
| `make_notebook.py` | Regenerates the notebook from `deepdta/plots.py` |
| `deepdta/metrics.py` | Concordance index and RMSE |
| `deepdta/deepdtagen_generation.py` | Native full DeepDTAGen affinity/generation model |
| `pretrain_deepdtagen.py` | ChEMBL unconditional pretraining |
| `finetune_deepdtagen.py` | Target-conditioned KIBA multi-objective fine-tuning |
| `prepare_kiba_generation_benchmarks.py` | Group-disjoint generation benchmark splits |
| `benchmark_generation.py` | Conditional/unconditional held-out generation evaluation |
| `tune_generation_decoding.py` | Validation-only decoding and affinity-conditioning sweep |
| `train_heldout_affinity.py` | Resumable held-out affinity scorer training |
| `analyze_target_enrichment.py` | Guarded validation target-specific enrichment analysis |
| `make_pretrain_notebook.py` | One-chart-per-cell ChEMBL pretraining notebook |
| `make_kiba_notebook.py` | One-chart-per-cell KIBA conditional pilot notebook |
| `make_generation_benchmark_notebook.py` | One-chart-per-cell held-out generation notebook |
| `deepdta/generation_metrics.py` | Validity, novelty, diversity, QED, SA, and similarity metrics |
| `benchmark_train.py` | Training throughput benchmark (fp32/bf16 × seq length) |
| `benchmark_bf16_check.py` | Interleaved fp32-vs-bf16 verification |
| `analyze_lengths.py` | Protein/SMILES length stats and truncation cost (Davis) |
| `data/davis/` | Downloaded Davis sequences and SMILES |
| `logs/` | Timestamped training run logs |

## Architecture

```
protein  -> Embedding(21, 128)  -> Conv1D(32,8) -> Conv1D(64,8) -> Conv1D(96,8) -> GlobalMaxPool
smiles   -> Embedding(65, 128)  -> Conv1D(32,4) -> Conv1D(64,4) -> Conv1D(96,4) -> GlobalMaxPool
concat(192) -> Dense(1024) -> Dropout(0.1) -> Dense(1024) -> Dropout(0.1) -> Dense(512) -> Dense(1)
```

~1.93M parameters, ~7.7 MB float32 weights.

## Using the real Davis / KIBA data

The tokenizers map raw sequences to integer tokens, so the original datasets can
be plugged in directly. You need, per dataset:

- a list of drug SMILES strings
- a list of protein amino-acid sequences
- an affinity matrix `Y` (with `nan` for unknown pairs)
- train/test fold indices

See the original repo's [`data/README.md`](https://github.com/hkmztrk/DeepDTA/blob/master/data/README.md)
for the file formats and download links.
