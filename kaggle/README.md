# Kaggle dual-T4 training

This directory contains a self-contained Kaggle kernel for training the original
DeepDTA architecture on the full Davis training folds.

## What it does

- Requests Kaggle's `NvidiaTeslaT4` accelerator (GPU T4 x2).
- Refuses to run unless exactly two CUDA T4 devices are visible.
- Uses `torch.nn.DataParallel(device_ids=[0, 1])` and fp16 autocast.
- Verifies that both GPU replicas execute the verification and first training
  batches, with forward-device and memory-allocation evidence.
- Benchmarks batch sizes 256, 512, and 1024 on both GPUs, then selects the best.
- Writes per-step, per-epoch, session, and GPU-utilization JSONL logs.
- Keeps a resumable `latest.pt` and rewrites `best.pt` only on improvement.
- Evaluates `best.pt` on the official 5,010-pair Davis test fold.

No Kaggle credentials are included in the kernel or uploaded to Kaggle.

## Local submission

The Kaggle CLI is installed with `uv`:

```bash
uv tool install --with six kaggle
export PATH="$HOME/.local/bin:$PATH"
```

Load `KAGGLE_USERNAME` and `KAGGLE_KEY` from `~/.zshrc`, then create/update the
private dataset and push the private kernel:

```bash
kaggle datasets create -p kaggle/davis_dataset --dir-mode zip
# If the dataset already exists:
kaggle datasets version -p kaggle/davis_dataset \
  -m "Update Davis data" --dir-mode zip

kaggle kernels push -p kaggle/deepdta_davis_t4x2 \
  --accelerator NvidiaTeslaT4 -t 43200

kaggle kernels status <username>/deepdta-davis-t4x2
kaggle kernels output <username>/deepdta-davis-t4x2 \
  -p kaggle/output --page-size 200
```

`--dir-mode zip` is required for the `folds/` directory. Kaggle extracts the
uploaded archive into the dataset mount.

## Output layout

```text
logs/<timestamp>-deepdta-davis100pct/
├── config.json
├── dual_gpu_verification.json
├── first_batch_gpu_evidence.json
├── sessions.jsonl
├── train.jsonl
├── epochs.jsonl
├── gpu.jsonl
├── gpu_summary.json
├── metrics.json
├── predictions.csv
├── summary.txt
├── best.pt
└── latest.pt
```

`gpu_summary.json` records the maximum observed utilization and memory use for
both GPUs. `train.jsonl` records the CUDA devices used by every training batch.

## Resume

Set `DEEPDTA_RESUME=1` before running a kernel version whose working output
contains `latest.pt`. The kernel restores model, optimizer, scaler, batch order,
Python/NumPy/PyTorch/CUDA RNG states, and the selected batch size.

## Learning-rate test and ASHA tuning

The tuning kernel is in `kaggle/deepdta_tuning_t4x2/`. It:

1. Runs an exponential learning-rate range test on the training split.
2. Derives three LR candidates from the stable region.
3. Evaluates 12 configurations through ASHA-style rungs of 12, 30, and 70 epochs.
4. Promotes 4 trials after the first rung and 2 after the second.
5. Uses validation-loss improvement greater than `0.002` and patience 8 for
   early stopping.
6. Selects by validation loss only, then evaluates the winner once on the test
   fold with bootstrap CI and censored/binder breakdowns.

```bash
kaggle kernels push -p kaggle/deepdta_tuning_t4x2 \
  --accelerator NvidiaTeslaT4 -t 43200
```

Outputs are written under `/kaggle/working/tuning/` and downloaded locally to
`kaggle/tuning_output/`. The completed run is summarized in `kaggle/TUNING_RESULTS.md`
and visualized in `deepdta_tuning_results.ipynb`.

## DeepDTAGen ChEMBL pretraining

`kaggle/deepdtagen_pretrain_t4x2/` runs six unconditional configurations on a
25k ChEMBL subset through 1/2/5-epoch rungs, promotes two then one, and trains
the winner on the 40k training split. The completed run was resumed through
epoch 30 by `kaggle/deepdtagen_pretrain_extend_t4x2/`.

Private datasets:

- `deepdta-chembl50k`: curated corpus, tokenizer, and scaffold-disjoint splits.
- `deepdta-pretrain-checkpoint`: resumable epoch-8 checkpoint.
- `deepdta-pretrain30-model`: compact epoch-30 model, tokenizer, and config.

Outputs are downloaded to `kaggle/pretrain_output/` and
`kaggle/pretrain_extend_output/`. See `kaggle/PRETRAIN_RESULTS.md`.

A fresh corrected 30-epoch run is available in
`kaggle/deepdtagen_pretrain_corrected_t4x2/`, with outputs in
`kaggle/pretrain_corrected_output/` and results in
`kaggle/PRETRAIN_CORRECTED_RESULTS.md`. It used global loss reductions and fp32
VAE statistics; all 18,750 steps used both GPUs with finite losses.

## DeepDTAGen conditional KIBA ASHA

`kaggle/deepdtagen_kiba_asha_t4x2/` initializes from the epoch-30 ChEMBL model
and evaluates six conditional configurations on 25k KIBA interactions through
1/2/5-epoch rungs. It promotes two then one and fine-tunes the winner on all
45k pilot training interactions for up to eight epochs. Model selection uses
validation MSE only; the official 19,653-pair test fold is evaluated once.

Private datasets:

- `deepdta-kiba-pilot`: 45k train / 5k validation / 19,653 official test.
- `deepdta-pretrain30-model`: epoch-30 initialization.
- `deepdta-code`: training and evaluation source.

```bash
kaggle kernels push -p kaggle/deepdtagen_kiba_asha_t4x2
kaggle kernels status <username>/deepdtagen-kiba-conditional-asha-t4x2
kaggle kernels output <username>/deepdtagen-kiba-conditional-asha-t4x2 \
  -p kaggle/kiba_output --page-size 200
```

All graph/token caches are written under `/kaggle/tmp`, never the read-only
input mount. Every CUDA training and validation batch must report both GPUs.
LM and KL are reduced from global sums/counts, and the initial ASHA version was
discarded and restarted after a reduction bug was found. See
`docs/KIBA_CONDITIONAL_PHASE.md` for the reduced-budget protocol,
`kaggle/KIBA_CONDITIONAL_RESULTS.md` for the completed pilot, and
`docs/GENERATION_BENCHMARK.md` for the later group-held-out benchmark.

## DeepDTA seed confirmation

`kaggle/deepdta_seed_confirm_t4x2/` reruns the selected configuration with seeds
42, 123, and 456. Mean test CI was 0.880507 (SD 0.001214) and mean test RMSE was
0.513443 pKd (SD 0.005630). All 33,807 logged steps used both GPUs with finite
losses. Outputs are in `kaggle/deepdta_seed_output/`; details are in
`kaggle/DEEPDTA_SEED_CONFIRMATION_RESULTS.md`.

## GraphDTA KIBA six-fold

`kaggle/graphdta_kiba_sixfold_t4x2/` trains six deterministic KIBA folds with
the Davis-selected configuration. The first diagnostic run incorrectly applied
the Davis log transform to already-pKd KIBA labels and is superseded. Version 2
uses raw pKd labels and excludes the zero sentinel, achieving out-of-fold MSE
0.262854, RMSE 0.512693, and CI 0.811770 over 118,253 pairs. All 166,320 steps
used both GPUs with finite losses. See `kaggle/GRAPH_DTA_KIBA_RAW_RESULTS.md`.

## Group-held-out generation benchmark

`kaggle/deepdtagen_kiba_benchmark_t4x2/` trains separate target-held-out and
drug-held-out models on the predeclared fit partitions for up to 12 epochs,
selects on validation MSE, and then evaluates conditional and unconditional
generation once on each untouched benchmark partition. It uses fit-set seeds
for drug-held-out conditional generation and labels official-checkpoint
affinity scores as an in-distribution proxy.

Private datasets:

- `deepdta-kiba-generation-splits`: group-disjoint fit/validation/benchmark CSVs.
- `deepdta-kiba-affinity-scorer`: official frozen KIBA affinity checkpoint.
- `deepdta-kiba-target-heldout-checkpoint`: completed validation-selected
  target-held-out checkpoint and logs, reused after the SA packaging fix.

Outputs are downloaded to `kaggle/kiba_benchmark_output/`. Final results are in
`kaggle/GENERATION_BENCHMARK_RESULTS.md` and
`deepdtagen_generation_benchmark_results.ipynb`.
