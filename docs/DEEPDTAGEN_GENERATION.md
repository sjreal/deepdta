# DeepDTAGen target-conditioned generation

## Implementation

`deepdta/deepdtagen_generation.py` provides a native PyTorch implementation of the full DeepDTAGen multitask model:

- official RDKit graph encoder and variational latent space
- official gated protein CNN
- native Transformer encoder/decoder with FairEra checkpoint mapping
- official positional encoding and tokenizer
- target/affinity-conditioned autoregressive generation
- greedy and stochastic decoding

The official FairEra checkpoint is mapped into PyTorch modules, including the PyTorch 2.14 decoder norm ordering.

## Compatibility verification

Using the documented BindingDB demo input and latent seed 0:

- Official FairEra output and native output match **token-for-token**
- Generated SMILES: `O=C(c1ccc(C(=O)N2CCC(O)CC2)cc1)N1CCC(N2CCCC2)CC1`
- RDKit validity: **True**
- MPS inference: supported

The official demo's single expected string is stochastic because the VAE latent is sampled before decoding. Same-seed comparison against the official implementation is the correct compatibility test.

## CLI

```bash
uv run generate_deepdtagen.py \
  --dataset bindingdb \
  --smiles "O=C(c1nc(NS(=O)(=O)c2cc(Br)cc(Cl)c2O)cn1C1CCCC1)N1CCC(C2CCCN2)CC1" \
  --protein "MATEEKKPETEAARAQPTPSSSATQSKPTPVKPNYALK..." \
  --affinity 6.0 \
  --num-molecules 100 \
  --max-len 128 \
  --device mps \
  --output generated_molecules.csv
```

Output columns:

- SMILES
- RDKit validity
- QED
- conditioning affinity
- sample index

The CLI deduplicates canonical/isomeric SMILES.

## Pretraining and fine-tuning status

The unconditional ChEMBL phase completed ASHA plus a resumed epoch-30 run. It
reduced validation loss from 0.5254 to 0.2039, but sampled-SMILES validity
remained low (5/256), so it is treated as reconstruction pretraining rather than
a strong standalone generator.

Target-conditioned KIBA fine-tuning is implemented in `finetune_deepdtagen.py`.
The corrected six-configuration ASHA pilot and full 45k fine-tune are complete;
see `docs/KIBA_CONDITIONAL_PHASE.md` and `kaggle/KIBA_CONDITIONAL_RESULTS.md`.

Group-disjoint target-held-out and drug-held-out benchmarks are also complete.
Conditional validity was 41.02% and 79.69%, versus 1.95% and 8.20%
unconditional. Drug-held-out conditional novelty was only 10.00%, so the model
mostly reconstructs fit-visible chemistry. See `docs/GENERATION_BENCHMARK.md`
and `kaggle/GENERATION_BENCHMARK_RESULTS.md`.

## Current limitation

Greedy decoding can collapse to a small number of unique molecules, consistent with the paper's low uniqueness ratio. The pilot uses stochastic decoding and reports validity, uniqueness, novelty, QED, SA, Lipinski compliance, diversity, Tanimoto similarity, and frozen-model affinity scores.
