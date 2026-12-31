"""Base training utilities for method training.

Shared data loading, label extraction, and split utilities used by both
NeuralConflict and RAG-Compliance trainers.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[3]
_MANIFEST = _ROOT / "data" / "manifests" / "heldout_split_70_15_15.json"
_TRAIN_DIR = Path(os.environ.get("ACCL_TRAIN_DIR", _ROOT / "outputs" / "training"))
_configured_climb_root = os.environ.get("CLIMB_ROOT")
_CLIMB_ROOT = Path(_configured_climb_root) if _configured_climb_root else None


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _collect_labeled_samples(climb_root: Optional[Path] = None) -> list[dict]:
    """Collect (document_text, rule_text, label) samples from CLIMB annotations."""
    root = climb_root or _CLIMB_ROOT
    if root is None:
        raise EnvironmentError("CLIMB_ROOT is not set and no corpus root was provided")
    samples = []
    ann_root = root / "annotated_data"
    proc_root = root / "processed_data"
    rule_root = root / "processed_rule"

    for language_dir in sorted(ann_root.iterdir()):
        if not language_dir.is_dir():
            continue
        language = language_dir.name
        for category_dir in sorted(language_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            category = category_dir.name

            rule_path = rule_root / language / category / f"{language}_{category}_regulation_rules.jsonl"
            rules = {}
            if rule_path.exists():
                for row in _read_jsonl(rule_path):
                    rules[row["rule_id"]] = row

            for ann_file in sorted(category_dir.glob("*_rule_batched_annotation.jsonl")):
                doc_id = ann_file.stem.replace("_rule_batched_annotation", "")
                doc_path = proc_root / language / category / "doc" / f"{doc_id}.json"
                if not doc_path.exists():
                    doc_path = proc_root / language / category / "doc" / f"{doc_id}.jsonl"
                if not doc_path.exists():
                    continue
                doc = _read_json(doc_path)
                document_text = doc.get("content", doc.get("text", ""))

                for line in ann_file.read_text(encoding="utf-8").splitlines()[1:]:
                    line = line.strip()
                    if not line:
                        continue
                    ann = json.loads(line)
                    rule_id = ann.get("rule_id", "")
                    rule_row = rules.get(rule_id, {})
                    rule_text = rule_row.get("rule_content", ann.get("rule_content", ""))
                    if not rule_text:
                        continue
                    final_status = ann.get("final_determination", {}).get("compliance_status")
                    if final_status not in ("compliant", "non_compliant"):
                        continue
                    label = 1 if final_status == "compliant" else 0
                    samples.append({
                        "document_id": doc_id,
                        "rule_id": rule_id,
                        "document_text": document_text,
                        "rule_text": rule_text,
                        "label": label,
                        "language": language,
                        "category": category,
                    })
    return samples


def load_split_indices(split_path: Optional[Path] = None) -> dict:
    """Load the public real-only partition or an explicitly supplied allocation."""
    path = split_path or Path(os.environ.get("ACCL_SPLIT_PATH", _MANIFEST))
    return json.loads(path.read_text(encoding="utf-8-sig"))


def split_samples(samples: list[dict], split_data: dict) -> dict[str, list[dict]]:
    """Check against the frozen allocation, including when an override is supplied."""
    if "allocation" in split_data:
        from accl.revision import allocation
        docs = allocation(split_data["allocation"])
        partitions = {part: [] for part in ("train", "val", "test")}
        for sample in samples:
            partitions[docs[sample["document_id"]][2]].append(sample)
        return partitions
    reference = load_split_indices(_MANIFEST)
    parts = {"train": 140, "val": 30, "test": 30}
    owner = {}
    for part, size in parts.items():
        key = part + "_documents"
        docs = split_data.get(key, [])
        if (not isinstance(docs, list) or len(docs) != size
                or len(set(docs)) != size or set(docs) != set(reference[key])
                or set(docs).intersection(owner)):
            raise ValueError("Expected the frozen 140/30/30 document split; pair splits are unsafe")
        owner.update(dict.fromkeys(docs, part))
    partitions = {part: [] for part in parts}
    for sample in samples:
        doc = sample["document_id"]
        if doc not in owner:
            raise ValueError(f"Unregistered document in core training input: {doc}")
        partitions[owner[doc]].append(sample)
    return partitions


def save_model(model: object, name: str, train_dir: Optional[Path] = None) -> Path:
    """Save a trained model to disk using pickle."""
    td = (train_dir or _TRAIN_DIR) / "revision1-real200-v1"
    td.mkdir(parents=True, exist_ok=True)
    path = td / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path


def load_model(name: str, train_dir: Optional[Path] = None) -> object:
    """Load a trained model from disk."""
    td = (train_dir or _TRAIN_DIR) / "revision1-real200-v1"
    path = td / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)
