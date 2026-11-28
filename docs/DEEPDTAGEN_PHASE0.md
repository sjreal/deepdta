# DeepDTAGen Phase 0 — official reference reproduction

## Assets

- Reference code: `references/DeepDTAGen/`
- Official CSVs/tokenizers: `references/DeepDTAGen/data/`
- Official checkpoints: `data/deepdtagen/reference/models/`
- Figshare article: `10.6084/m9.figshare.28760288.v1`
- Model archive MD5 verified: `585812e232f4938dcdf4bd1c9dfd6e4f`

## Implementation

`deepdta/deepdtagen.py` implements the affinity-only path with native PyTorch:

- minimal PyG-compatible `GCNConv`
- official graph encoder parameter names
- official gated protein CNN
- official fully connected affinity head
- strict loading of the 46 `encoder.*`, `cnn.*`, and `fc.*` tensors

`deepdta/deepdtagen_data.py` implements:

- official 94-dimensional RDKit atom features
- bidirectional molecular graphs
- official 1000-position protein encoding
- cached unique graphs/proteins
- CSV loading and batching

FairEra and the Transformer decoder are not required for affinity inference.

## Compatibility check

Official BindingDB demo:

- Expected: `6.255425453186035`
- Reproduced: `6.255424499511719`
- Absolute difference: `9.54e-7`

CPU versus MPS predictions on the first 256 KIBA pairs:

- Maximum absolute difference: `1.91e-6`
- Mean absolute difference: `4.54e-7`

## Full test-fold results

| Dataset | Metric | Paper | Reproduced |
|---|---|---:|---:|
| Davis | CI | 0.890 | **0.901393** |
| Davis | MSE | 0.214 | **0.196246** |
| Davis | RMSE | — | **0.442996** |
| Davis | r² | 0.705 | **0.755156** |
| Davis | AUPR | 0.772 | **0.774436** |
| KIBA | CI | 0.897 | **0.886025** |
| KIBA | MSE | 0.146 | **0.146799** |
| KIBA | RMSE | — | **0.383143** |
| KIBA | r² | 0.765 | **0.783891** |
| KIBA | AUPR | 0.843 | **0.843395** |

The Davis split matches the project's existing official test fold exactly by sorted affinity values. KIBA MSE/AUPR reproduce the paper closely; its CI is 0.011 lower. MPS numerical drift is below `2e-6`, so it does not explain the CI difference.

## Runtime

- Davis: 5,010 pairs in 8.55 seconds on M1 MPS
- KIBA: 19,653 pairs in 21.29 seconds on M1 MPS

## Reproduce

```bash
uv sync --extra deepdtagen
uv run evaluate_deepdtagen.py \
  --dataset davis \
  --checkpoint data/deepdtagen/reference/models/deepdtagen_model_davis.pth \
  --device mps \
  --output logs/deepdtagen-reference-davis
```

## Next

Phase 0 is accepted for affinity inference. The next implementation step is GraphDTA, followed by the DeepDTAGen generation components.
