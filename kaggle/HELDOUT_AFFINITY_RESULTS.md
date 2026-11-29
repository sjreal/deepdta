# Held-out affinity scorer and target-enrichment results

## Scorer training

Separate DeepDTAGen affinity scorers were trained from scratch on each seed-42
generation protocol's fit partition and selected on its validation partition.
No benchmark or test partition was used.

| Mode | Fit pairs | Validation pairs | Best epoch | Last epoch | Val MSE | Val RMSE | Val CI | Constant MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Target-held-out | 75,959 | 3,602 | 29 | 37 | **0.595818** | 0.771893 | 0.648786 | 0.750398 |
| Drug-held-out | 73,876 | 5,194 | 11 | 19 | **0.571206** | 0.755782 | 0.697431 | 0.747476 |

Both scorers materially outperform a constant-mean predictor. All 33,055 logged
steps used both T4s and had finite losses. Maximum sampled utilization was 47%
on GPU 0 and 44% on GPU 1. Both selected checkpoints contain zero non-finite
tensors.

Artifacts: `kaggle/heldout_affinity_output/heldout_affinity_scorers/`.

## Existing benchmark CSVs: diagnostic only

The consumed seed-42 benchmark CSVs were scored with the matching held-out
scorer. These results are post-hoc diagnostics and were not used for selection.

| Mode | Conditioning | Valid scored | Mean held-out affinity | Median |
|---|---|---:|---:|---:|
| Target-held-out | Conditional | 105 | 11.618849 | 11.556018 |
| Target-held-out | Unconditional | 5 | 11.560103 | 11.557830 |
| Drug-held-out | Conditional | 204 | 11.758135 | 11.764154 |
| Drug-held-out | Unconditional | 21 | 11.635163 | 11.641990 |

The unconditional sets have very few valid molecules, so these means do not
establish target enrichment.

Artifacts: `kaggle/heldout_scored_existing/`.

## Validation-only target enrichment

The selected target-held-out validation decoder setting (T=1.1, top-k 40,
top-p 0.95) was compared with a freshly generated 256-sample unconditional
validation set. Ten held-out validation targets were represented. The analysis
scored 14,670 molecule/target pairs and verified scorer split identity.

| Metric | Result |
|---|---:|
| Conditional own-target mean | 11.773222 |
| Conditional other-target mean | 11.773217 |
| Conditional own-minus-other | **0.000006** |
| Positive-specificity target fraction | 50% |
| Mean conditioned-target rank | **5.5 / 10** |
| Rank-1 target fraction | **10%** |
| Known-drug own-minus-other | 0.000252 |
| Known-drug mean target rank | 5.5 / 10 |
| Conditional minus unconditional | -0.653617 |
| Conditional minus known drugs | -0.041113 |

The held-out scorer shows useful global affinity ranking, but neither generated
nor known drugs show target-specific enrichment: target rank is at chance and
own-minus-other score differences are effectively zero. The unconditional set
contained only 8/256 valid molecules, which limits the conditional/unconditional
comparison.

**The target-enrichment gate fails.** These scorers can support global affinity
diagnostics but cannot yet support target-specific de novo claims.

Artifacts: `kaggle/target_enrichment_validation/per_target.csv` and
`per_target.summary.json`.

## Target-ranking scorer repair

A second from-scratch scorer experiment added a 0.1-weight pairwise
target-ranking loss with a 0.5 margin. Regression improved, but target
specificity did not.

| Mode | Baseline val MSE | Ranking val MSE | Baseline CI | Ranking CI | Ranking pairwise accuracy |
|---|---:|---:|---:|---:|---:|
| Target-held-out | 0.595818 | **0.591754** | 0.648786 | **0.658490** | **0.415047** |
| Drug-held-out | 0.571206 | **0.540460** | 0.697431 | **0.709588** | **0.490690** |

All 41,833 steps used both T4s with finite losses, and both checkpoints are
finite. The target-held-out validation enrichment rerun still produced:

- conditional own-minus-other score difference: **-0.000011**;
- mean conditioned-target rank: **5.5/10**;
- rank-1 target fraction: **10%**;
- known-drug own-minus-other score difference: **0.000031**.

The auxiliary loss therefore failed the specificity gate. A future scorer
repair should use verified same-drug multi-target triplets rather than random
cross-target negatives.

Artifacts: `kaggle/heldout_target_ranking_output/heldout_target_ranking_scorers/`
and `kaggle/target_enrichment_validation/target_ranking_per_target.csv`.

## Verified same-drug target-triplet repair

The final scorer repair used verified triplets: for each drug, a measured
high-affinity target was paired with a measured lower-affinity target. Random
cross-target negatives were not used.

| Mode | Train triplets | Validation triplets | Best epoch | Val MSE | Val CI | Triplet accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Target-held-out | 1,853 | 924 | 23 | 0.614089 | 0.639639 | **84.09%** |
| Drug-held-out | 1,403 | 92 | 26 | 0.741067 | 0.680604 | **77.17%** |

All 38,236 steps used both T4s with finite losses, and both checkpoints are
finite. Triplet ordering improved substantially, but global regression worsened,
especially for drug-held-out MSE.

The target-held-out validation enrichment rerun still showed:

- conditional own-minus-other score difference: **-0.000774**;
- mean conditioned-target rank: **5.5/10**;
- rank-1 target fraction: **10%**;
- known-drug own-minus-other score difference: **-0.000352**.

The triplet objective learned extreme high/low pair ordering but not global
target specificity. **The target-enrichment gate still fails.**

Artifacts: `kaggle/heldout_target_triplet_output/heldout_target_triplet_scorers/`
and `kaggle/target_enrichment_validation/target_triplet_per_target.csv`.
