from __future__ import annotations

import csv
import math
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from analyze_target_enrichment import conditioned_target_rank, summarize_target_records
from deepdta.cache_identity import (
    atomic_torch_save,
    file_sha256,
    tokenizer_fingerprint,
    values_sha256,
)
from deepdta.conditional_data import DeepDTAGenPairDataset
from deepdta.deepdtagen_data import smile_to_graph
from deepdta.deepdtagen_generation import DeepDTAGenGenerative, DeepDTAGenTokenizer
from deepdta.generation_metrics import canonicalize, generation_metrics
from deepdta.graphdta_data import load_graphdta_data
from deepdta.metrics import concordance_index
from deepdta.pretrain_data import SMILESDataset
from prepare_kiba_generation_benchmarks import grouped_split
from train_davis import load_davis
from train_deepdta_seeds import concordance_index_fast
from finetune_deepdtagen import checkpoint_selection_score, generation_gate, unfreeze_parameters
from train_heldout_affinity import build_target_triplets, save_checkpoint, target_ranking_loss
from tune_generation_decoding import decoding_gate, decoding_objective, select_decoding_result


class TokenizerAndLossTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokenizer = DeepDTAGenTokenizer(["C", "N", "O", "c", "n", "o", "1", "2", "(", ")", "=", "#", "[nH]"])
        self.model = DeepDTAGenGenerative(self.tokenizer)

    def test_unknown_token_uses_unk(self) -> None:
        tokens = self.tokenizer.parse("C[Xe]")
        self.assertEqual(tokens[2], self.tokenizer.s2i["<unk>"])

    def test_selective_unfreeze_keeps_graph_extractor_frozen(self) -> None:
        unfreeze_parameters(self.model, "latent_decoder")
        self.assertFalse(self.model.encoder.GraphConv1.lin.weight.requires_grad)
        self.assertFalse(self.model.encoder.Drug_FCs[0].weight.requires_grad)
        self.assertFalse(self.model.word_embed.weight.requires_grad)
        self.assertTrue(self.model.encoder.mean[0].weight.requires_grad)
        self.assertTrue(self.model.encoder.cond.weight.requires_grad)
        self.assertTrue(self.model.cnn.Protein_FC.weight.requires_grad)
        self.assertTrue(self.model.fc.FC_layers[0].weight.requires_grad)
        self.assertTrue(self.model.decoder.layers[0].self_attn.in_proj_weight.requires_grad)
        self.assertTrue(self.model.word_pred[0].weight.requires_grad)

    def test_conditioned_latent_generation_preserves_batch(self) -> None:
        target = torch.zeros(2, 1000, dtype=torch.long)
        affinity = torch.full((2,), 11.5)
        tokens = self.model.generate_conditioned_latent(target, affinity, random_sample=False, max_len=5)
        self.assertEqual(tuple(tokens.shape), (2, 4))
        self.assertTrue(torch.isfinite(tokens.float()).all())
        self.assertTrue(bool(((tokens >= 0) & (tokens < len(self.tokenizer))).all()))

    def test_seed_prior_latent_blend_preserves_batch(self) -> None:
        graph = smile_to_graph("CCO")
        x = torch.cat([graph.x, graph.x])
        edge_index = torch.cat([graph.edge_index, graph.edge_index + graph.x.size(0)], dim=1)
        batch = torch.tensor([0] * graph.x.size(0) + [1] * graph.x.size(0))
        num_nodes = torch.tensor([graph.x.size(0), graph.x.size(0)])
        target = torch.zeros(2, 1000, dtype=torch.long)
        affinity = torch.full((2,), 11.5)
        tokens = self.model.generate_conditioned_latent(
            target, affinity,
            random_sample=False,
            max_len=5,
            seed_inputs=(x, edge_index, batch, num_nodes),
            latent_weight=0.5,
        )
        self.assertEqual(tuple(tokens.shape), (2, 4))

    def test_language_model_stats_are_chunk_invariant(self) -> None:
        torch.manual_seed(7)
        logits = torch.randn(4, 6, len(self.tokenizer), requires_grad=True)
        targets = torch.tensor(
            [
                [0, 32, 33, 1, 2, 2],
                [0, 32, 1, 2, 2, 2],
                [0, 32, 5, 33, 1, 2],
                [0, 32, 33, 34, 1, 2],
            ]
        )
        full = self.model._language_model_stats(logits, targets)
        parts = [self.model._language_model_stats(logits[index : index + 2], targets[index : index + 2]) for index in (0, 2)]
        for full_value, chunk_values in zip(full, zip(*parts)):
            self.assertTrue(torch.allclose(full_value, sum(chunk_values), atol=1e-6))
        expected_count = ((targets[:, 1:] != self.tokenizer.s2i["<pad>"]) & (targets[:, 1:] != self.tokenizer.s2i["<unk>"])).sum()
        self.assertEqual(int(full[1]), int(expected_count))
        self.assertTrue(torch.isfinite(full[0]))


class CacheIdentityTests(unittest.TestCase):
    def test_atomic_save_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "cache.pt"
            atomic_torch_save({"value": torch.tensor([1.0])}, path)
            self.assertTrue(path.exists())
            self.assertFalse(path.with_suffix(".pt.tmp").exists())
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["value"].item(), 1.0)
            self.assertEqual(len(file_sha256(path)), 64)
            self.assertEqual(len(values_sha256(["a", "b", "a"])), 64)

    def test_heldout_checkpoint_is_atomic_and_unwraps_data_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            model = torch.nn.DataParallel(torch.nn.Linear(2, 1))
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            save_checkpoint(path, model, optimizer, scheduler, scaler, epoch=3, config={"seed": 42})
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(set(payload), {"model", "optimizer", "scheduler", "scaler", "epoch", "config"})
            self.assertTrue(all(not key.startswith("module.") for key in payload["model"]))
            self.assertEqual(payload["epoch"], 3)
            self.assertFalse(path.with_suffix(".pt.tmp").exists())

    def test_conditional_cache_rejects_same_length_csv_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "pairs.csv"
            cache_path = root / "cache.pt"
            fields = ["compound_iso_smiles", "target_smiles", "target_sequence", "affinity"]
            rows = [
                {"compound_iso_smiles": "CCO", "target_smiles": "CCO", "target_sequence": "ACD", "affinity": "6.0"},
                {"compound_iso_smiles": "CCN", "target_smiles": "CCN", "target_sequence": "ACD", "affinity": "7.0"},
            ]
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            tokenizer = DeepDTAGenTokenizer(["C", "N", "O", "1", "(", ")", "="])
            DeepDTAGenPairDataset(csv_path, tokenizer, cache_path)
            rows[0]["affinity"] = "9.0"
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Stale or incompatible cache"):
                DeepDTAGenPairDataset(csv_path, tokenizer, cache_path)

    def test_pretraining_cache_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "smiles.csv"
            cache_path = root / "cache.pt"
            csv_path.write_text("smiles\nCCO\nCCN\n")
            tokenizer = DeepDTAGenTokenizer(["C", "N", "O"])
            dataset = SMILESDataset(csv_path, tokenizer, cache_path)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.tokenizer_sha256, tokenizer_fingerprint(tokenizer))
            csv_path.write_text("smiles\nCCN\nCCO\n")
            with self.assertRaisesRegex(ValueError, "Stale or incompatible cache"):
                SMILESDataset(csv_path, tokenizer, cache_path)


class AffinityProtocolTests(unittest.TestCase):
    def test_fast_concordance_matches_reference(self) -> None:
        rng = np.random.default_rng(11)
        y_true = rng.integers(0, 5, size=100).astype(float)
        y_pred = rng.integers(0, 6, size=100).astype(float)
        self.assertAlmostEqual(concordance_index_fast(y_true, y_pred), concordance_index(y_true, y_pred), places=12)

    @unittest.skipUnless(Path("data/davis/Y").exists(), "Davis data not staged")
    def test_davis_loader_honors_data_dir(self) -> None:
        data = load_davis(1.0, 0.10, 42, Path("data/davis"))
        self.assertEqual(len(data["train"][0]), 22542)
        self.assertEqual(len(data["val"][0]), 2504)
        self.assertEqual(len(data["test"][0]), 5010)
        self.assertEqual(len(data["drug_ids"]), len(data["drugs"]))
        self.assertEqual(len(data["protein_names"]), len(data["prots"]))

    @unittest.skipUnless(Path("data/kiba/Y").exists(), "KIBA data not staged")
    def test_kiba_rejects_davis_log_transform(self) -> None:
        with self.assertRaisesRegex(ValueError, "already pKd"):
            load_graphdta_data("data/kiba", log_transform=True)

    @unittest.skipUnless(Path("data/kiba/Y").exists(), "KIBA data not staged")
    def test_kiba_sixfold_partitions_are_disjoint_and_complete(self) -> None:
        seen = set()
        total = 0
        for fold_index in range(6):
            data = load_graphdta_data("data/kiba", seed=42, log_transform=False, fold_index=fold_index, num_folds=6)
            test_pairs = set(zip(data["test"][0].tolist(), data["test"][1].tolist()))
            self.assertFalse(seen & test_pairs)
            seen |= test_pairs
            total += len(test_pairs)
            train_pairs = set(zip(data["train"][0].tolist(), data["train"][1].tolist()))
            val_pairs = set(zip(data["val"][0].tolist(), data["val"][1].tolist()))
            self.assertFalse(train_pairs & val_pairs)
            self.assertFalse(test_pairs & train_pairs)
            self.assertFalse(test_pairs & val_pairs)
        self.assertEqual(total, len(seen))
        Y = pickle.loads(Path("data/kiba/Y").read_bytes(), encoding="latin1")
        raw = np.asarray(Y, dtype=np.float64)
        self.assertEqual(total, int(np.sum(np.isfinite(raw) & (raw > 0))))


class BenchmarkSplitTests(unittest.TestCase):
    def test_nested_split_excludes_consumed_groups(self) -> None:
        rows = [{"group": group, "value": str(index)} for index, group in enumerate("ABCDEFGH")]
        partitions, counts = grouped_split(
            rows,
            "group",
            seed=44,
            benchmark_fraction=0.25,
            validation_fraction=0.25,
            excluded_groups={"A", "B"},
        )
        grouped = {name: {row["group"] for row in values} for name, values in partitions.items()}
        self.assertFalse(grouped["fit"] & {"A", "B"})
        self.assertFalse(grouped["validation"] & {"A", "B"})
        self.assertFalse(grouped["benchmark"] & {"A", "B"})
        self.assertFalse(grouped["fit"] & grouped["validation"])
        self.assertFalse(grouped["fit"] & grouped["benchmark"])
        self.assertFalse(grouped["validation"] & grouped["benchmark"])
        self.assertEqual(set.union(*grouped.values()), set("CDEFGH"))
        self.assertEqual(sum(counts[name] for name in ("fit_groups", "validation_groups", "benchmark_groups")), 6)


class TargetTripletTests(unittest.TestCase):
    def test_builds_verified_same_drug_high_low_pairs(self) -> None:
        rows = [
            {"compound_iso_smiles": "CCO", "target_sequence": "A", "affinity": 8.0},
            {"compound_iso_smiles": "CCO", "target_sequence": "B", "affinity": 5.0},
            {"compound_iso_smiles": "CCO", "target_sequence": "C", "affinity": 6.0},
            {"compound_iso_smiles": "CCN", "target_sequence": "A", "affinity": 7.0},
            {"compound_iso_smiles": "CCO", "target_sequence": "A", "affinity": 9.0},
        ]
        self.assertEqual(build_target_triplets(rows), [(4, 1)])
        self.assertGreater(rows[4]["affinity"], rows[1]["affinity"])
        self.assertEqual(rows[4]["compound_iso_smiles"], rows[1]["compound_iso_smiles"])


class TargetRankingLossTests(unittest.TestCase):
    def test_correct_target_order_has_lower_loss(self) -> None:
        affinity = torch.tensor([12.0, 8.0])
        correct = target_ranking_loss(torch.tensor([2.0, 1.0]), torch.tensor([0.0, 3.0]), affinity, 0.5)
        reversed_order = target_ranking_loss(torch.tensor([0.0, 3.0]), torch.tensor([2.0, 1.0]), affinity, 0.5)
        self.assertLess(correct.item(), reversed_order.item())
        self.assertTrue(torch.isfinite(correct))


class CheckpointSelectionTests(unittest.TestCase):
    @staticmethod
    def generation(novelty: float, validity: float = 0.71) -> dict:
        return {"novelty": novelty, "validity": validity, "mean_qed": 0.597, "mean_sa": 2.6}

    def test_mse_only_selection_is_unchanged(self) -> None:
        self.assertEqual(checkpoint_selection_score(0.6, None, "mse", 1.0), 0.6)

    def test_affinity_novelty_rewards_only_gate_passing_generation(self) -> None:
        passing = self.generation(0.6374)
        self.assertTrue(generation_gate(passing))
        score = checkpoint_selection_score(0.6782, passing, "affinity_novelty", 1.0)
        self.assertAlmostEqual(score, 0.0408)
        invalid = self.generation(1.0, validity=0.117)
        self.assertFalse(generation_gate(invalid))
        failed_score = checkpoint_selection_score(0.6812, invalid, "affinity_novelty", 1.0)
        self.assertTrue(math.isfinite(failed_score))
        self.assertGreater(failed_score, score)
        self.assertLess(score, checkpoint_selection_score(0.6747, self.generation(0.5222), "affinity_novelty", 1.0))


class DecodingSelectionTests(unittest.TestCase):
    @staticmethod
    def metrics(novelty: float, similarity: float) -> dict:
        return {
            "validity": 0.8,
            "novelty": novelty,
            "diversity": similarity,
            "mean_qed": 0.6,
            "mean_sa": 2.5,
        }

    def test_lower_pairwise_similarity_increases_objective(self) -> None:
        self.assertGreater(decoding_objective(self.metrics(0.2, 0.1)), decoding_objective(self.metrics(0.2, 0.9)))

    def test_all_invalid_fallback_prefers_validity(self) -> None:
        results = [
            {"config": {"name": "low"}, "metrics": {**self.metrics(1.0, 0.1), "validity": 0.02}},
            {"config": {"name": "higher"}, "metrics": {**self.metrics(1.0, 0.2), "validity": 0.05}},
        ]
        selected, passed = select_decoding_result(results)
        self.assertEqual(selected["config"]["name"], "higher")
        self.assertFalse(passed)

    def test_fallback_does_not_claim_gate_success(self) -> None:
        results = [
            {"config": {"name": "reconstruction"}, "metrics": self.metrics(0.05, 0.1)},
            {"config": {"name": "invalid"}, "metrics": {**self.metrics(0.8, 0.1), "validity": 0.2}},
        ]
        selected, passed = select_decoding_result(results)
        self.assertEqual(selected["config"]["name"], "reconstruction")
        self.assertFalse(passed)
        self.assertFalse(decoding_gate(selected["metrics"]))


class TargetEnrichmentTests(unittest.TestCase):
    def test_conditioned_target_rank(self) -> None:
        self.assertEqual(conditioned_target_rank(5.0, [4.0, 3.0]), 1)
        self.assertEqual(conditioned_target_rank(4.0, [5.0, 3.0]), 2)

    def test_macro_summary_uses_target_specificity(self) -> None:
        records = [
            {
                "conditional_own_mean": 8.0,
                "conditional_other_mean": 7.0,
                "conditional_specificity": 1.0,
                "conditional_target_rank": 1,
                "conditional_vs_unconditional": 0.5,
                "reference_specificity": 2.0,
                "reference_target_rank": 1,
                "conditional_minus_reference": -1.0,
            },
            {
                "conditional_own_mean": 7.0,
                "conditional_other_mean": 7.5,
                "conditional_specificity": -0.5,
                "conditional_target_rank": 3,
                "conditional_vs_unconditional": -0.5,
                "reference_specificity": 1.0,
                "reference_target_rank": 2,
                "conditional_minus_reference": -2.0,
            },
        ]
        summary = summarize_target_records(records)
        self.assertEqual(summary["targets"], 2)
        self.assertAlmostEqual(summary["mean_conditional_specificity"], 0.25)
        self.assertAlmostEqual(summary["fraction_conditional_specificity_positive"], 0.5)
        self.assertAlmostEqual(summary["mean_conditional_target_rank"], 2.0)
        self.assertAlmostEqual(summary["fraction_conditional_target_rank_one"], 0.5)


class GenerationMetricTests(unittest.TestCase):
    def test_empty_smiles_is_invalid(self) -> None:
        text, mol = canonicalize("")
        self.assertEqual(text, "")
        self.assertIsNone(mol)

    def test_novelty_uses_fit_plus_benchmark_union(self) -> None:
        metrics, _ = generation_metrics(["CCO", "CCN", "bad"], ["CCO"], ["CCN"], ["CCO"])
        self.assertEqual(metrics["valid"], 2)
        self.assertEqual(metrics["novelty"], 0.5)
        self.assertEqual(metrics["novelty_against_benchmark"], 0.0)
        self.assertEqual(metrics["diversity_molecules"], 2)

    def test_all_invalid_has_zero_novelty_and_finite_validity(self) -> None:
        metrics, _ = generation_metrics(["", "bad"], ["CCO"], ["CCN"], ["CCO"])
        self.assertEqual(metrics["validity"], 0.0)
        self.assertEqual(metrics["novelty"], 0.0)
        self.assertEqual(metrics["valid_unique"], 0)


if __name__ == "__main__":
    unittest.main()
