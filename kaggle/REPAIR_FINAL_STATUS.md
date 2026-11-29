# Final repair status — work stopped

## Outcome

The two final requested runs are complete. No new experiments, confirmation
benchmarks, or scale-up runs were started afterward.

| Gate | Result | Status |
|---|---|---|
| GraphDTA raw-pKd KIBA six-fold | CI 0.811770, MSE 0.262854 vs constant MSE 0.699318 | Passed |
| DeepDTAGen validation affinity | MSE 0.647869, CI 0.687625 after official affinity initialization | Improved, limited |
| Generation quality | Final closest checkpoint: 67.19% validity, 70.41% novelty, QED 0.607, SA 2.571 | **Failed validity threshold** |
| Held-out target enrichment | Final triplet scorer: target rank 5.5/10, own-minus-other -0.000774 | **Failed** |

## Final two runs

### 256-sample gated generator repair

- Selected fallback: epoch 3.
- Validity: **67.19%** (required >=70%).
- Novelty: **70.41%**.
- Mean QED: **0.607**.
- Mean SA: **2.571**.
- Validation MSE/CI: **0.675295 / 0.664988**.
- No epoch passed every gate.
- 13,057/13,057 steps used both T4s with finite losses.
- Maximum sampled utilization: 95%/89%.
- Selected checkpoint tensors are finite.

### Verified same-drug target-triplet scorer repair

- Target-held-out triplet accuracy: **84.09%**.
- Drug-held-out triplet accuracy: **77.17%**.
- Target-held-out validation MSE/CI: **0.614089 / 0.639639**.
- Drug-held-out validation MSE/CI: **0.741067 / 0.680604**.
- Global target enrichment remained at chance: target rank **5.5/10**.
- 38,236/38,236 steps used both T4s with finite losses.
- Both selected checkpoints are finite.

## Decision

Confirmation and scale-up remain blocked. The repository preserves all logs,
checkpoints, split-identity guards, model cards, and failure analyses. No
benchmark partition was consumed by these repair runs.

## Key artifacts

- `kaggle/SELECTIVE_REPAIR_RESULTS.md`
- `kaggle/HELDOUT_AFFINITY_RESULTS.md`
- `kaggle/DECODING_VALIDATION_RESULTS.md`
- `kaggle/GRAPH_DTA_KIBA_RAW_RESULTS.md`
- `docs/KIBA_CONFIRMATION_PROTOCOL.md`
- `docs/MODEL_CARD_HELDOUT_AFFINITY_SCORERS.md`
