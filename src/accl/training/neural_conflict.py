"""NeuralConflict supervised training: MLP classifier with embedding cache.

Trained on 70% of CLIMB labeled data, validated on 15%, per the 70/15/15 split.
Caches document and rule embeddings to avoid re-encoding on re-runs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import os

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score

from accl.training.base import (
    _collect_labeled_samples,
    load_split_indices,
    split_samples,
    save_model,
    load_model,
)
from accl.training.cache import (
    load_embeddings,
    save_embeddings,
    cache_status,
)

_MODEL_PATH = os.environ.get(
    "ACCL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
_MODEL_NAME = "neural_conflict_classifier"
_CACHE_PREFIX = "nc"
_encoder: SentenceTransformer | None = None


def _get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(_MODEL_PATH)
    return _encoder


def _extract_features(samples: list[dict], split_name: str = "train", batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Extract [doc_emb; rule_emb] concat features using batch encoding with cache."""
    encoder = _get_encoder()
    n_total = len(samples)
    doc_embs = [None] * n_total
    rule_embs = [None] * n_total
    labels = [None] * n_total
    cache_hits = 0

    # Load from cache where available
    uncached_indices = []
    uncached_docs = []
    uncached_rules = []
    for i, s in enumerate(samples):
        cached = load_embeddings(_CACHE_PREFIX, s["document_id"], s["rule_id"])
        if cached is not None and "doc" in cached and "rule" in cached:
            doc_embs[i] = cached["doc"]
            rule_embs[i] = cached["rule"]
            labels[i] = s["label"]
            cache_hits += 1
        else:
            uncached_indices.append(i)
            uncached_docs.append(s["document_text"][:2000])
            uncached_rules.append(s["rule_text"])
            labels[i] = s["label"]

    # Phase 2: encode uncached entries in batches
    if uncached_indices:
        print(f"  [{split_name}] {cache_hits}/{n_total} cache hits, encoding {len(uncached_indices)} uncached...")
        new_doc_embs = encoder.encode(uncached_docs, normalize_embeddings=True,
                                      batch_size=batch_size, show_progress_bar=True)
        new_rule_embs = encoder.encode(uncached_rules, normalize_embeddings=True,
                                       batch_size=batch_size, show_progress_bar=True)
        for j, idx in enumerate(uncached_indices):
            doc_embs[idx] = new_doc_embs[j]
            rule_embs[idx] = new_rule_embs[j]
            # Save to cache
            s = samples[idx]
            save_embeddings(_CACHE_PREFIX, s["document_id"], s["rule_id"],
                           {"doc": new_doc_embs[j], "rule": new_rule_embs[j]})
    else:
        print(f"  [{split_name}] {cache_hits}/{n_total} cache hits (all cached)")

    X = np.concatenate([np.array(doc_embs), np.array(rule_embs)], axis=1).astype(np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y


def train(
    split_path: Optional[Path] = None,
    model_dir: Optional[Path] = None,
    hidden_layer_sizes: tuple = (256, 128, 64),
    max_iter: int = 200,
    seed: int = 42,
) -> MLPClassifier:
    """Train NeuralConflict classifier on the 70% training split."""
    print("[NeuralConflict] Collecting labeled samples...")
    samples = _collect_labeled_samples()
    print(f"  {len(samples)} total samples")
    split_data = load_split_indices(split_path)
    partitions = split_samples(samples, split_data)
    train_samples, val_samples = partitions["train"], partitions["val"]
    print(f"  {len(train_samples)} train, {len(val_samples)} val, {len(partitions['test'])} test")

    status = cache_status()
    print(f"  Cache: {status['file_count']} files, {status['size_gb']:.2f} GB / {status['max_gb']} GB max")

    print("[NeuralConflict] Extracting features...")
    X_train, y_train = _extract_features(train_samples, "train")
    X_val, y_val = _extract_features(val_samples, "val")
    print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

    print("[NeuralConflict] Training MLP classifier...")
    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes, activation="relu", solver="adam",
        max_iter=max_iter, random_state=seed, early_stopping=True,
        validation_fraction=0.1, verbose=True,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average="binary")
    print(f"[NeuralConflict] Validation accuracy: {acc:.4f}, F1: {f1:.4f}")
    model_path = save_model(clf, _MODEL_NAME, model_dir)
    print(f"[NeuralConflict] Model saved to {model_path}")
    return clf


def load_classifier(model_dir: Optional[Path] = None) -> MLPClassifier:
    return load_model(_MODEL_NAME, model_dir)


if __name__ == "__main__":
    train()
