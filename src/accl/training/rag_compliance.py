"""RAG-Compliance supervised training: MLP scorer with embedding cache.

Trained on 70% of CLIMB labeled data, validated on 15%, per the 70/15/15 split.
Caches chunk and rule embeddings to avoid re-encoding on re-runs.
"""
from __future__ import annotations

import re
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
_MODEL_NAME = "rag_compliance_scorer"
_CACHE_PREFIX = "rag"
_DOC_CACHE_PREFIX = "ragdoc"
_encoder: SentenceTransformer | None = None


def _get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(_MODEL_PATH)
    return _encoder


def _extract_retrieval_features(samples: list[dict], split_name: str = "train",
                                chunk_size: int = 3, batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Extract (chunk_emb, rule_emb) pairs using batch encoding with cache."""
    encoder = _get_encoder()

    # Batch-encode all rule texts
    rule_texts = [s["rule_text"] for s in samples]
    rule_embs_all = encoder.encode(rule_texts, normalize_embeddings=True,
                                   batch_size=batch_size, show_progress_bar=True)

    X, y = [], []
    cache_hits = 0
    doc_cache_hits = 0

    for i, s in enumerate(samples):
        rule_emb = rule_embs_all[i]

        # Try cache for chunk embeddings
        cached = load_embeddings(_CACHE_PREFIX, s["document_id"], s["rule_id"])
        if cached is not None and "chunks" in cached and "top_idx" in cached and "bottom_idx" in cached:
            chunk_embs = cached["chunks"]
            top_idx = list(cached["top_idx"])
            bottom_idx = list(cached["bottom_idx"])
            cache_hits += 1
        else:
            doc_key = f"{s['language']}_{s['category']}_{s['document_id']}"
            doc_cached = load_embeddings(_DOC_CACHE_PREFIX, doc_key, "chunks")
            if doc_cached is not None and "chunks" in doc_cached:
                chunk_embs = doc_cached["chunks"]
                doc_cache_hits += 1
            else:
                chunks = re.split(r"(?<=[.!?\n])\s*", s["document_text"])
                chunks = [c.strip() for c in chunks if len(c.strip()) > 20]
                if not chunks:
                    chunks = [s["document_text"]]
                if len(chunks) > 50:
                    chunks = chunks[:50]
                chunk_embs = encoder.encode(chunks, normalize_embeddings=True, batch_size=batch_size)
                save_embeddings(_DOC_CACHE_PREFIX, doc_key, "chunks", {"chunks": chunk_embs})

            scores = [(float(np.dot(rule_emb, chunk_embs[j])), j) for j in range(len(chunk_embs))]
            scores.sort(reverse=True)
            top_idx = [idx for _, idx in scores[:chunk_size]]
            bottom_idx = [idx for _, idx in scores[-min(chunk_size, len(scores)):]]
            # Save to cache
            save_embeddings(_CACHE_PREFIX, s["document_id"], s["rule_id"], {
                "chunks": chunk_embs,
                "top_idx": np.array(top_idx, dtype=np.int32),
                "bottom_idx": np.array(bottom_idx, dtype=np.int32),
            })

        if (i + 1) % 500 == 0:
            print(f"  [{split_name}] processed {i + 1}/{len(samples)} samples "
                  f"({cache_hits} pair hits, {doc_cache_hits} doc hits)")

        for idx in top_idx:
            X.append(np.concatenate([chunk_embs[idx], rule_emb]))
            y.append(s["label"])
        for idx in bottom_idx:
            X.append(np.concatenate([chunk_embs[idx], rule_emb]))
            y.append(0)

    if cache_hits > 0:
        print(f"  [{split_name}] {cache_hits}/{len(samples)} cache hits (chunk embeddings)")
    if doc_cache_hits > 0:
        print(f"  [{split_name}] {doc_cache_hits}/{len(samples) - cache_hits} doc cache hits")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def train(
    split_path: Optional[Path] = None,
    model_dir: Optional[Path] = None,
    hidden_layer_sizes: tuple = (256, 128, 64),
    max_iter: int = 200,
) -> MLPClassifier:
    """Train RAG-Compliance retrieval scorer on the 70% training split."""
    print("[RAG-Compliance] Collecting labeled samples...")
    samples = _collect_labeled_samples()
    print(f"  {len(samples)} total samples")
    split_data = load_split_indices(split_path)
    partitions = split_samples(samples, split_data)
    train_samples, val_samples = partitions["train"], partitions["val"]
    print(f"  {len(train_samples)} train, {len(val_samples)} val, {len(partitions['test'])} test")

    status = cache_status()
    print(f"  Cache: {status['file_count']} files, {status['size_gb']:.2f} GB / {status['max_gb']} GB max")

    print("[RAG-Compliance] Extracting retrieval features...")
    X_train, y_train = _extract_retrieval_features(train_samples, "train")
    X_val, y_val = _extract_retrieval_features(val_samples, "val")
    print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

    print("[RAG-Compliance] Training MLP scorer...")
    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes, activation="relu", solver="adam",
        max_iter=max_iter, random_state=42, early_stopping=True,
        validation_fraction=0.1, verbose=True,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average="binary")
    print(f"[RAG-Compliance] Validation accuracy: {acc:.4f}, F1: {f1:.4f}")
    model_path = save_model(clf, _MODEL_NAME, model_dir)
    print(f"[RAG-Compliance] Model saved to {model_path}")
    return clf


def load_scorer(model_dir: Optional[Path] = None) -> MLPClassifier:
    return load_model(_MODEL_NAME, model_dir)


if __name__ == "__main__":
    train()
