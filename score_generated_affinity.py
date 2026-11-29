"""Score an existing generated-molecule CSV with a frozen affinity checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from analyze_target_enrichment import verify_scorer_identity
from deepdta.deepdtagen import DeepDTAGenAffinity
from deepdta.deepdtagen_data import encode_protein, smile_to_graph


@torch.no_grad()
def score_rows(rows: list[dict], model: DeepDTAGenAffinity, device: torch.device, batch_size: int) -> None:
    valid_indices = [index for index, row in enumerate(rows) if row.get("valid", "True").lower() == "true"]
    for start in range(0, len(valid_indices), batch_size):
        selected = valid_indices[start : start + batch_size]
        xs, edges, batches, targets = [], [], [], []
        offset = 0
        for graph_id, row_index in enumerate(selected):
            row = rows[row_index]
            graph = smile_to_graph(row["smiles"])
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edges.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            targets.append(encode_protein(row["target_sequence"]))
            offset += num_nodes
        prediction = model(
            torch.cat(xs).to(device),
            torch.cat(edges, dim=1).to(device),
            torch.cat(batches).to(device),
            torch.stack(targets).to(device),
        ).squeeze(1).float().cpu().tolist()
        for row_index, value in zip(selected, prediction):
            rows[row_index]["heldout_affinity_score"] = float(value)


def summarize(rows: list[dict]) -> dict:
    scores = np.array([row["heldout_affinity_score"] for row in rows if row.get("heldout_affinity_score") is not None])
    return {
        "rows": len(rows),
        "scored": len(scores),
        "mean": float(np.mean(scores)) if len(scores) else float("nan"),
        "median": float(np.median(scores)) if len(scores) else float("nan"),
        "std": float(np.std(scores)) if len(scores) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fit-dir", type=Path, default=None, help="required for checkpoints carrying held-out split identity")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    with args.input.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "heldout_affinity_score" not in fields:
        fields.append("heldout_affinity_score")
    for row in rows:
        row["heldout_affinity_score"] = None
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw = state.get("model", state)
    identity = None
    if state.get("config", {}).get("fit_csv_sha256"):
        if args.fit_dir is None or args.tokenizer is None:
            raise ValueError("--fit-dir and --tokenizer are required for a held-out scorer checkpoint")
        identity = verify_scorer_identity(state, args.fit_dir, args.tokenizer)
    model = DeepDTAGenAffinity()
    model.load_state_dict({key: value for key, value in raw.items() if key.startswith(("encoder.", "cnn.", "fc."))}, strict=True)
    model.to(device).eval()
    score_rows(rows, model, device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary["checkpoint"] = str(args.checkpoint)
    summary["input"] = str(args.input)
    summary["scorer_identity_verified"] = identity is not None
    summary["scorer_identity"] = identity
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
