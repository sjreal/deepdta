# Unified CLI

`deepdta_cli.py` provides affinity prediction and molecule generation through one
entry point.

## Affinity prediction

```bash
uv run deepdta_cli.py affinity \
  --model deepdtagen \
  --checkpoint data/deepdtagen/reference/models/deepdtagen_model_kiba.pth \
  --smiles "CCO" \
  --dataset kiba \
  --target-id <protein-id> \
  --device mps
```

Use `--sequence` instead of `--dataset`/`--target-id` when the amino-acid sequence
is already available. Supported models are `deepdta`, `graphdta`, and
`deepdtagen`.

## Conditional generation

```bash
uv run deepdta_cli.py generate \
  --checkpoint <deepdtagen-best.pt> \
  --tokenizer data/chembl50k/tokenizer.pkl \
  --conditioning conditional \
  --seed-smiles "CCO" \
  --sequence "ACDEFGHIKLMNPQRSTVWY" \
  --affinity 7.0 \
  --num-samples 100 \
  --temperature 0.9 \
  --top-k 40 \
  --top-p 0.95 \
  --min-qed 0.5 \
  --max-sa 4.0 \
  --lipinski \
  --novelty-reference data/kiba_generation_benchmarks/target_held_out/fit.csv \
  --affinity-checkpoint <held-out-affinity-best.pt> \
  --output logs/generated.csv
```

The affinity reranker uses the supplied target sequence and sorts valid filtered
molecules by predicted affinity.

## Unconditional generation

```bash
uv run deepdta_cli.py generate \
  --checkpoint <deepdtagen-best.pt> \
  --tokenizer data/chembl50k/tokenizer.pkl \
  --conditioning unconditional \
  --num-samples 100 \
  --temperature 1.0 \
  --top-p 0.95 \
  --output logs/unconditional.csv
```

## Outputs

- Generated CSV: raw/canonical SMILES, validity, QED, SA, Lipinski, novelty, and
  optional rerank affinity.
- `<output>.metrics.json`: aggregate generation metrics and decoding settings.
- Affinity JSON: model, inputs, checkpoint, device, and predicted affinity.

Decoding controls are also available in `generate_deepdtagen.py` and
`benchmark_generation.py`.
