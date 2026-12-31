"""Reproducible 70/15/15 train/val/test split for the CLIMB evaluation corpus.

The split operates on (document_id, rule_id) pairs with ground truth labels,
uses a fixed random seed for reproducibility, and saves split indices as JSON.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Optional

_SPLIT_SEED = 42
_TRAIN_RATIO = 0.70
_VAL_RATIO = 0.15


def _climb_root() -> Path:
    root = os.environ.get("CLIMB_ROOT")
    if not root:
        raise EnvironmentError("CLIMB_ROOT not set")
    return Path(root)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _collect_labeled_pairs(root: Path) -> list[dict]:
    """Collect all (document_id, rule_id, true_label) pairs from CLIMB annotations."""
    pairs = []
    ann_root = root / "annotated_data"
    rule_root = root / "processed_rule"

    for language_dir in sorted(ann_root.iterdir()):
        if not language_dir.is_dir():
            continue
        language = language_dir.name
        for category_dir in sorted(language_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            category = category_dir.name

            # Load rules for this category
            rule_path = rule_root / language / category / f"{language}_{category}_regulation_rules.jsonl"
            rules = {}
            if rule_path.exists():
                for row in _read_jsonl(rule_path):
                    rules[row["rule_id"]] = row

            for ann_file in sorted(category_dir.glob("*_rule_batched_annotation.jsonl")):
                doc_id = ann_file.stem.replace("_rule_batched_annotation", "")
                for line in ann_file.read_text(encoding="utf-8").splitlines()[1:]:
                    line = line.strip()
                    if not line:
                        continue
                    ann = json.loads(line)
                    rule_id = ann.get("rule_id", "")
                    final_status = ann.get("final_determination", {}).get("compliance_status")
                    if final_status not in ("compliant", "non_compliant"):
                        continue
                    true_label = 1 if final_status == "compliant" else 0
                    pairs.append({
                        "document_id": doc_id,
                        "rule_id": rule_id,
                        "language": language,
                        "category": category,
                        "true_label": true_label,
                    })
    return pairs


def generate_split(
    dataset_root: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    seed: int = _SPLIT_SEED,
) -> Path:
    """Generate a reproducible 70/15/15 train/val/test split.

    Returns the path to the split JSON file.
    """
    root = dataset_root or _climb_root()
    output_dir = output_dir or (Path(os.environ.get("ACCL_OUTPUT_ROOT", str(Path(__file__).parent.parent.parent.parent / "outputs"))) / "splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = _collect_labeled_pairs(root)
    if not pairs:
        raise RuntimeError("No labeled pairs found in CLIMB dataset")

    # Assign whole documents to one partition. Pair-level splitting leaks the
    # same document across train/validation/test and is not a held-out test.
    documents: dict[str, list[dict]] = {}
    for pair in pairs:
        documents.setdefault(pair["document_id"], []).append(pair)
    strata: dict[tuple, list[str]] = {}
    for document_id, document_pairs in documents.items():
        first = document_pairs[0]
        key = (first["language"], first["category"])
        strata.setdefault(key, []).append(document_id)

    # On the indexed real cohort use the same frozen membership as the public
    # manifest. Independent per-stratum flooring produced 40, not 30, tests.
    manifest = Path(__file__).resolve().parents[3] / "data/manifests/heldout_split_70_15_15.json"
    revision = load_split(manifest) if manifest.is_file() else {}
    frozen = {doc: p for p in ("train", "val", "test")
              for doc in revision.get(p + "_documents", [])}
    use_revision = revision.get("version") == "revision1-real200-v1" and bool(documents.keys() & frozen.keys())
    if use_revision and (documents.keys() != frozen.keys() or seed != revision["seed"]):
        raise ValueError("The indexed real split requires all 200 document IDs and its frozen seed")
    rng = random.Random(seed)
    train_pairs = []
    val_pairs = []
    test_pairs = []

    train_documents, val_documents, test_documents = [], [], []
    for key, document_ids in sorted(strata.items()):
        rng.shuffle(document_ids)
        n = len(document_ids)
        n_train = int(n * _TRAIN_RATIO)
        n_val = int(n * _VAL_RATIO)
        if n >= 3:
            n_train = max(1, n_train)
            n_val = max(1, n_val)
            if n_train + n_val >= n:
                n_train = n - n_val - 1
        if use_revision:
            train_ids, val_ids, test_ids = (
                sorted(d for d in document_ids if frozen[d] == p)
                for p in ("train", "val", "test")
            )
        else:
            train_ids = document_ids[:n_train]
            val_ids = document_ids[n_train:n_train + n_val]
            test_ids = document_ids[n_train + n_val:]
        train_documents.extend(train_ids)
        val_documents.extend(val_ids)
        test_documents.extend(test_ids)
        for document_id in train_ids:
            train_pairs.extend(documents[document_id])
        for document_id in val_ids:
            val_pairs.extend(documents[document_id])
        for document_id in test_ids:
            test_pairs.extend(documents[document_id])

    split_data = {
        "seed": seed,
        "train_ratio": _TRAIN_RATIO,
        "val_ratio": _VAL_RATIO,
        "total_pairs": len(pairs),
        "split_unit": "document",
        "train_documents": sorted(train_documents),
        "val_documents": sorted(val_documents),
        "test_documents": sorted(test_documents),
        "train": [(p["document_id"], p["rule_id"]) for p in train_pairs],
        "val": [(p["document_id"], p["rule_id"]) for p in val_pairs],
        "test": [(p["document_id"], p["rule_id"]) for p in test_pairs],
        "train_labels": {f"{p['document_id']}_{p['rule_id']}": p["true_label"] for p in train_pairs},
        "val_labels": {f"{p['document_id']}_{p['rule_id']}": p["true_label"] for p in val_pairs},
        "test_labels": {f"{p['document_id']}_{p['rule_id']}": p["true_label"] for p in test_pairs},
    }

    if use_revision:
        split_data["version"] = revision["version"]
        split_data["historical_run_binding"] = False
    split_path = output_dir / "split_70_15_15.json"
    split_path.write_text(json.dumps(split_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Split generated: {len(train_pairs)} train / {len(val_pairs)} val / {len(test_pairs)} test")
    print(f"Saved to: {split_path}")
    return split_path


def load_split(split_path: Path) -> dict:
    """Load a previously generated split file."""
    return json.loads(split_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    generate_split()
