# GraphDTA Phase 2 — implementation status

## Implementation

- `deepdta/graphdta.py`: native PyTorch GINConvNet with five GIN blocks, batch normalization, global addition pooling, protein CNN, and dense affinity head.
- `deepdta/graphdta_data.py`: RDKit atom features, bidirectional graphs, Davis/KIBA loading, cached pair datasets, and batching.
- `train_graphdta.py`: resumable trainer with JSONL logs, strict early stopping, best/latest checkpoints, AMP, dual-T4 DataParallel, and final-only test evaluation.
- `GraphDTADataParallel`: partitions whole graphs across GPUs and remaps node indices locally, rather than incorrectly slicing the concatenated edge list.

The native GIN implementation avoids compiled `torch-scatter`/`torch-sparse` extensions.

## Feature-dimension note

The current official repository helper adds unknown indicators that produce 81 features while the model defaults to 78. This implementation uses the paper-compatible 78-dimensional encoding: 44 atom symbols + 11 degrees + 11 hydrogen counts + 11 implicit valences + aromaticity.

## Local smoke tests

- 78-dimensional graph features verified.
- MPS forward pass produces finite affinity predictions.
- One-epoch 1% Davis run completed training, validation, checkpointing, and test evaluation.
- Resume from `latest.pt` completed a second epoch without restarting.
- Segment mode writes `segment_metrics.json` without evaluating the test fold.
- `--final-eval` evaluates the best checkpoint only when requested.

## Kaggle six-fold KIBA evaluation

Status: complete. Six deterministic folds were trained and selected on validation
MSE. The corrected out-of-fold aggregate covers 118,253 transformed-finite pairs:
MSE 0.005118, RMSE 0.071541, CI 0.532867. All 68,607 logged steps used both GPUs
and had finite losses. The near-chance CI indicates weak pair-level ranking
despite low MSE, so this is not a successful paper-level KIBA result. See
`kaggle/GRAPH_DTA_KIBA_SIXFOLD_RESULTS.md`.

## Kaggle tuning

Kernel: `graphdta-asha-t4x2`

- 8 configurations
- Rungs: 8, 20, 40 epochs
- Promote 3, then 1
- Early stopping: `min_delta=0.002`, patience 8
- Both GPUs verified on every training and validation batch
- Official Davis test fold evaluated only for the selected winner

Outputs will be downloaded to `kaggle/graphdta_output/`. The completed run is
summarized in `kaggle/GRAPH_DTA_RESULTS.md`.

The Kaggle kernel enables internet only to install RDKit, which is not included in
Kaggle's Python 3.13 image. All training data and code remain private inputs.
