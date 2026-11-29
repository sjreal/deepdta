# DeepDTA / GraphDTA / DeepDTAGen implementation plan

## Objective

Extend the project into a reproducible three-model platform:

1. Finalize the tuned DeepDTA affinity baseline.
2. Implement GraphDTA affinity prediction.
3. Port DeepDTAGen affinity prediction and target-conditioned molecule generation.
4. Provide an unconditional generation baseline.
5. Pretrain the generator on a curated molecular corpus before Davis/KIBA fine-tuning.

## Fixed decisions

- Davis remains the primary affinity comparison dataset.
- KIBA is the secondary affinity benchmark and primary generation dataset.
- BindingDB and docking are deferred.
- Target-conditioned generation is primary; unconditional generation is the baseline.
- Use official DeepDTAGen code and pretrained weights first.
- Use validation-only model selection and evaluate test checkpoints once.
- Use ASHA under the reduced GPU budget; do not use BOHB for the pilot.
- Use strict early stopping: `min_delta=0.002`, patience 8.

## Datasets

| Purpose | Dataset | Planned size/split |
|---|---|---|
| Primary affinity | Davis | 22,542 train / 2,504 validation / 5,010 test |
| Secondary affinity | KIBA | GraphDTA six-fold protocol |
| Generator pretraining | ChEMBL | 50k curated molecules |
| Pretraining tuning | ChEMBL | 25k subset |
| Generation fine-tuning pilot | KIBA | 50k interactions or 80-100 targets |
| Generation benchmark | KIBA | Target-held-out and drug-held-out 80:20 |
| Optional expansion | BindingDB | Deferred |

## Shared infrastructure

- `uv` Python environments.
- RDKit molecular validation and graph featurization.
- Fixed configuration files and seeds.
- Per-step, per-epoch, session, and GPU JSONL logs.
- Portable `best.pt` and resumable `latest.pt`.
- Dual-T4 verification before training.
- Common affinity and generation metrics.
- One chart per notebook cell.

## Phase 0 - Official DeepDTAGen reproduction

- Clone `github.com/CSUBioGroup/DeepDTAGen`.
- Retrieve Figshare article `28760288` assets.
- Run official Davis and KIBA checkpoints.
- Document graph features, MTS, Gated-CNN, VAE, Transformer decoder, and FetterGrad.
- Acceptance: metrics approach the paper (Davis CI about 0.890/MSE 0.214; KIBA CI about 0.897/MSE 0.146).
- Tuning: LR range test only.
- Estimate: 1-2 engineering days; 0.5-1 GPU hour.

## Phase 1 - Finalize DeepDTA

Status: complete. The selected configuration was confirmed with seeds 42, 123, and 456. Mean test CI was 0.880507 (SD 0.001214) and mean test RMSE was 0.513443 pKd (SD 0.005630). All 33,807 logged steps used both GPUs with finite losses. See `kaggle/DEEPDTA_SEED_CONFIRMATION_RESULTS.md`.

- Confirm selected configuration with seeds 42, 123, and 456.
- Selected config: LR `1e-4`, batch 128, weight decay `1e-5`, AdamW, dropout 0.1.
- Optionally test binder-weighted MSE with a small ASHA search.
- Save canonical checkpoint and model card.
- Estimate: 1-2 engineering days; 1-2 GPU hours.

## Phase 2 - GraphDTA

Status: Davis ASHA and corrected KIBA six-fold evaluation are complete. The first KIBA diagnostic incorrectly double-transformed already-pKd labels and is superseded. The corrected raw-pKd run achieved out-of-fold MSE 0.262854, RMSE 0.512693, and CI 0.811770 over 118,253 pairs, with 166,320/166,320 finite dual-GPU steps. See `kaggle/GRAPH_DTA_KIBA_RAW_RESULTS.md`.

- Build and cache RDKit graphs for Davis and KIBA.
- Implement GIN drug encoder, CNN protein encoder, attention fusion, and affinity head.
- Train on Davis and KIBA.
- ASHA: 8 configurations, rungs 8/20/40 epochs, promote 3 then 1.
- Search GIN layers, hidden size, dropout, LR, batch size, and weight decay.
- Estimate: 3-5 engineering days; 2-4 GPU hours.

## Phase 3 - DeepDTAGen affinity port

Implement the paper architecture:

- ASCII protein encoding and Gated-CNN.
- RDKit graph encoder with comprehensive atom features.
- Variational latent representation and PMVO/AMVO outputs.
- Affinity prediction head.
- MTS representation and Transformer decoder.
- Multitask losses and FetterGrad gradient alignment.

ASHA: 6 configurations, rungs 8/20/35 epochs, promote 2 then 1. Start from official/paper hyperparameters and search only LR, batch size, dropout, affinity-loss weight, and FetterGrad strength.

Estimate: 5-8 engineering days; 1-3 GPU hours.

## Phase 4 - ChEMBL pretraining

Status: 50k corpus, ASHA, legacy epoch-30 run, and a fresh corrected 30-epoch rerun are complete. The corrected run reduced validation loss to 0.219895 with 18,750/18,750 finite dual-GPU steps and no numerical failures. Standalone validity remained 2/256. See `kaggle/PRETRAIN_CORRECTED_RESULTS.md`.

- Curate 50k valid, diverse, drug-like molecules.
- Use 25k for tuning.
- Filter salts, duplicates, disconnected structures, and extreme compositions.
- Maximum SMILES length 120 for the pilot.
- Pretrain graph encoder, VAE latent space, and Transformer decoder without target/affinity conditioning.
- Use randomized SMILES augmentation.
- ASHA: 6 configurations on 25k, rungs 1/2/5 epochs; train the winner on 50k for 8 epochs.
- Search LR, batch size, latent dimension, KL weight, and dropout.
- Estimate: 2-3 engineering days; 0.5-2 GPU hours.

## Phase 5 - Target-conditioned fine-tuning

Status: corrected reduced-budget pilot completed. Six configurations were tested through 1/2/5-epoch rungs, followed by an 8-epoch full 45k run. The selected model reached validation MSE 0.577705 and one-time test CI 0.671000 / MSE 0.591896. Conditional diagnostic validity was 75%. See `kaggle/KIBA_CONDITIONAL_RESULTS.md`.

A validation-only repair run from the fresh corrected ChEMBL checkpoint showed that official KIBA affinity-head initialization improves target-held-out validation MSE/CI to 0.647869/0.687625, with 79.69% generation validity but 8.42% novelty. See `kaggle/CONDITIONAL_CORRECTED_RESULTS.md`.

The subsequent 256-sample validation decoding sweeps reached 80.5–84.4% validity but only 1.57–6.99% novelty versus fit; median nearest-seed Tanimoto was 1.0 throughout. Temperatures up to 2.0 did not help, and affinity values 7.0/11.5 produced byte-identical seed-based outputs. No configuration passed the 50% novelty gate, so confirmation and scale-up remain blocked. The target-conditioned latent-prior sweep reached 100% novelty among valid outputs but only 2.34–4.69% validity, so it also failed. Seed/prior latent interpolation weights 0.25/0.50/0.75 reached only 3.91–7.03% validity and failed. Separate held-out scorers achieved validation MSE 0.595818/0.571206, but validation target rank was at chance (5.5/10) with effectively zero target specificity. The dual-T4 selective-unfreezing repair completed with 21,366 finite dual-GPU steps. Its beta-0.05 epoch 3 passed generation gates (71.09% validity, 63.74% novelty, QED 0.597), but the initial MSE-minus-novelty selector discarded that checkpoint in favor of a low-validity epoch. The final 256-sample rerun preserved epoch 3 as the closest checkpoint (67.19% validity, 70.41% novelty, QED 0.607, SA 2.571), but no epoch passed every gate. Work stopped after the two requested final runs; confirmation and scale-up remain blocked. See `kaggle/REPAIR_FINAL_STATUS.md`. A second scorer experiment added an auxiliary pairwise target-ranking loss; it improved regression but still failed specificity. The verified same-drug multi-target triplet scorer repair reached 84.1% target-held-out triplet accuracy but still failed global target enrichment (target rank 5.5/10). See `kaggle/DECODING_VALIDATION_RESULTS.md` and `kaggle/HELDOUT_AFFINITY_RESULTS.md`.

Original plan:
- Initialize from ChEMBL pretraining.
- Add Gated-CNN target encoder, affinity predictor, target cross-attention, and FetterGrad.
- Fine-tune on 50k KIBA interactions or 80-100 diverse targets.
- Freeze graph/target encoders for 10 epochs, then unfreeze the winner for 10 more.
- ASHA: 6 configurations, rungs 5/12/25 epochs, promote 2 then 1.
- Search LR, batch size, generation/affinity/KL weights, target dropout, and FetterGrad strength.
- Generate validation samples every 5 epochs.
- Estimate: 4-6 engineering days; 2-5 GPU hours.

## Phase 6 - Generation benchmark

Status: the original seed-42 benchmark is complete and consumed. Separate target-held-out and drug-held-out models were selected on disjoint validation partitions and evaluated once. Conditional validity was 41.02% and 79.69%, versus 1.95% and 8.20% unconditional. Drug-held-out conditional novelty was 10.00%, indicating substantial fit-chemistry reconstruction. See `kaggle/GENERATION_BENCHMARK_RESULTS.md`.

A seed-43 candidate confirmation split was rejected because its benchmark groups overlapped the consumed seed-42 partitions. A nested seed-44 split now excludes all prior validation/benchmark groups and the zero sentinel. Final generators and scorers must train from scratch on its fit partitions before the benchmark is evaluated once. See `docs/KIBA_CONFIRMATION_PROTOCOL.md`.

- Target-held-out and drug-held-out KIBA 80:20 splits.
- Compare unconditional, target-conditioned, and official DeepDTAGen where compatible.
- Report validity, uniqueness, novelty, diversity, QED, SA, Lipinski compliance, Tanimoto similarity, and frozen-model affinity scores.
- Report novelty against training only and against training plus benchmark molecules.
- No test-set tuning.
- Estimate: 2-3 engineering days; 1-2 GPU hours.

## Phase 7 - CLI, notebooks, documentation

Status: affinity and generation scripts, full metric CSVs, executed
one-chart-per-cell notebooks, model cards, reproduction documentation, and a
unified CLI are complete. The CLI supports target sequence/ID, conditional and
unconditional generation, temperature/top-k/top-p, QED/SA/Lipinski filters,
novelty references, and optional affinity reranking. See `docs/CLI.md`.

- Affinity CLI for DeepDTA, GraphDTA, and DeepDTAGen.
- Generation CLI with target sequence/ID, conditioning mode, sample count, temperature, filters, and reranking.
- Generated CSV with validity, novelty, QED, SA, and affinity scores.
- Separate tuning/generation charts in notebook cells.
- Model cards and reproduction instructions.
- Estimate: 2-3 engineering days; 0.5-1 GPU hour.

## Totals

- Engineering: 20-32 working days.
- Kaggle GPU: 9-20 hours.
- Full-time elapsed: 5-7 weeks with buffer.
- Part-time elapsed: 8-12 weeks.

## Scale-up rules

Only expand after a successful pilot:

- Poor validity: increase corpus size or pretraining epochs.
- No target enrichment: fix conditioning before adding data.
- Poor novelty: increase corpus/scaffold diversity or adjust decoding.
- Poor affinity: unfreeze more layers or use more KIBA interactions.
- Promising results: expand ChEMBL to 250k, use all KIBA interactions, run all six folds, consider BindingDB/docking, and replace ASHA with BOHB.
