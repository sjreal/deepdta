"""Shared molecular generation quality metrics."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, Descriptors, Lipinski, rdFingerprintGenerator

from deepdta import sascorer

RDLogger.DisableLog("rdApp.error")
_FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_SA_SCORES_READ = False


def canonicalize(text: str):
    mol = Chem.MolFromSmiles(text)
    if mol is None or mol.GetNumAtoms() == 0:
        return text, None
    return Chem.MolToSmiles(mol, isomericSmiles=True), mol


def canonical_set(smiles_values) -> set[str]:
    outputs = set()
    for value in set(smiles_values):
        canonical, _ = canonicalize(value)
        outputs.add(canonical)
    return outputs


def _sa_score(mol: Chem.Mol) -> float:
    global _SA_SCORES_READ
    if not _SA_SCORES_READ:
        configured = os.environ.get("DEEPDTA_SA_SCORES_PATH")
        candidates = [
            Path(configured) if configured else None,
            Path(__file__).with_name("data") / "fpscores.pkl.gz.bin",
            Path(__file__).with_name("data") / "fpscores.pkl.gz",
        ]
        score_path = next((path for path in candidates if path is not None and path.exists()), None)
        if score_path is None:
            raise FileNotFoundError("SA fragment-score data not found")
        sascorer.readFragmentScores(str(score_path))
        _SA_SCORES_READ = True
    return float(sascorer.calculateScore(mol))


def _mean_or_nan(values) -> float:
    return float(np.mean(values)) if values else float("nan")


def _median_or_nan(values) -> float:
    return float(np.median(values)) if values else float("nan")


def _diversity(fingerprints) -> float:
    if len(fingerprints) < 2:
        return float("nan")
    if len(fingerprints) > 512:
        selected = np.random.default_rng(0).choice(len(fingerprints), size=512, replace=False)
        fingerprints = [fingerprints[int(index)] for index in selected]
    values = [
        DataStructs.TanimotoSimilarity(fingerprints[left], fingerprints[right])
        for left in range(len(fingerprints))
        for right in range(left + 1, len(fingerprints))
    ]
    return _mean_or_nan(values)


def _nearest_similarity(fingerprint, references) -> float:
    if not references:
        return float("nan")
    return float(max(DataStructs.BulkTanimotoSimilarity(fingerprint, references)))


def generation_metrics(
    texts: list[str],
    training_smiles,
    benchmark_smiles=None,
    reference_smiles=None,
) -> tuple[dict, list[dict]]:
    """Compute validity, novelty, diversity, drug-likeness, and similarity.

    ``uniqueness`` retains the project's original definition: unique canonical
    outputs divided by all samples. ``valid_uniqueness`` is additionally reported
    as unique valid molecules divided by valid samples. Novelty is computed over
    unique valid molecules.
    """
    train_set = canonical_set(training_smiles)
    benchmark_set = canonical_set(benchmark_smiles or [])
    reference_mols = [canonicalize(value)[1] for value in (reference_smiles or [])]
    reference_fps = [_FINGERPRINT_GENERATOR.GetFingerprint(mol) for mol in reference_mols if mol is not None]

    rows = []
    valid_fps = []
    unique_valid = set()
    qeds, sa_scores, lipinski_flags, nearest = [], [], [], []
    for index, text in enumerate(texts):
        canonical, mol = canonicalize(text)
        row = {
            "sample_index": index,
            "smiles": canonical,
            "valid": mol is not None,
            "qed": None,
            "sa": None,
            "lipinski": None,
            "nearest_tanimoto": None,
            "novel_train": canonical not in train_set,
            "novel_benchmark": canonical not in benchmark_set if benchmark_set else None,
            "novel_fit_plus_benchmark": canonical not in (train_set | benchmark_set),
        }
        if mol is not None:
            qed = float(QED.qed(mol))
            sa = _sa_score(mol)
            lipinski = bool(
                Descriptors.MolWt(mol) <= 500
                and Descriptors.MolLogP(mol) <= 5
                and Lipinski.NumHDonors(mol) <= 5
                and Lipinski.NumHAcceptors(mol) <= 10
            )
            fingerprint = _FINGERPRINT_GENERATOR.GetFingerprint(mol)
            similarity = _nearest_similarity(fingerprint, reference_fps)
            row.update({"qed": qed, "sa": sa, "lipinski": lipinski, "nearest_tanimoto": similarity})
            if canonical not in unique_valid:
                unique_valid.add(canonical)
                valid_fps.append(fingerprint)
                qeds.append(qed)
                sa_scores.append(sa)
                lipinski_flags.append(lipinski)
                nearest.append(similarity)
        rows.append(row)

    total = len(rows)
    valid_count = sum(row["valid"] for row in rows)
    novel_train = sum(canonical not in train_set for canonical in unique_valid)
    novel_benchmark_only = sum(canonical not in benchmark_set for canonical in unique_valid)
    known_set = train_set | benchmark_set
    novel_known = sum(canonical not in known_set for canonical in unique_valid)
    metrics = {
        "samples": total,
        "valid": valid_count,
        "validity": valid_count / total if total else 0.0,
        "unique": len({row["smiles"] for row in rows}),
        "uniqueness": len({row["smiles"] for row in rows}) / total if total else 0.0,
        "valid_unique": len(unique_valid),
        "valid_uniqueness": len(unique_valid) / valid_count if valid_count else 0.0,
        "novel_train": novel_train,
        "novelty": novel_train / len(unique_valid) if unique_valid else 0.0,
        "novel_benchmark": novel_benchmark_only,
        "novelty_against_benchmark_only": novel_benchmark_only / len(unique_valid) if unique_valid else 0.0,
        "novel_fit_plus_benchmark": novel_known,
        "novelty_against_benchmark": novel_known / len(unique_valid) if unique_valid else 0.0,
        "diversity": _diversity(valid_fps),
        "diversity_molecules": min(len(valid_fps), 512),
        "mean_qed": _mean_or_nan(qeds),
        "median_qed": _median_or_nan(qeds),
        "mean_sa": _mean_or_nan(sa_scores),
        "median_sa": _median_or_nan(sa_scores),
        "lipinski_compliance": _mean_or_nan(lipinski_flags),
        "mean_nearest_tanimoto": _mean_or_nan(nearest),
        "median_nearest_tanimoto": _median_or_nan(nearest),
    }
    return metrics, rows


def write_generation_csv(path: str | Path, rows: list[dict]) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_index", "smiles", "valid", "qed", "sa", "lipinski", "nearest_tanimoto",
        "novel_train", "novel_benchmark", "novel_fit_plus_benchmark", "target_sequence", "seed_smiles", "reference_smiles", "heldout_affinity",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
