"""Embedding cache with disk quota enforcement and TTL-based cleanup.

Stores pre-computed embeddings under the project output directory by default.
Automatically cleans up old entries and enforces a disk usage limit.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

_CACHE_ROOT = Path(os.environ.get(
    "ACCL_CACHE_DIR",
    str(Path(__file__).resolve().parents[4] / "outputs" / "embedding_cache"),
)) / "revision1-real200-v1"

# Disk quota: 10 GB max, clean down to 5 GB when exceeded
_MAX_CACHE_GB = 10.0
_CLEAN_TARGET_GB = 5.0

# TTL: entries older than 7 days are eligible for cleanup
_CACHE_TTL_SECONDS = 7 * 24 * 3600
_SAVE_COUNT = 0
_QUOTA_CHECK_INTERVAL = 500


def _cache_dir() -> Path:
    _CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return _CACHE_ROOT


def _total_size_gb(directory: Path) -> float:
    total = 0
    for f in directory.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024 ** 3)


def _enforce_quota():
    """Delete oldest cache files if disk usage exceeds quota."""
    cd = _cache_dir()
    now = time.time()

    # Remove expired entries (older than TTL)
    for f in sorted(cd.rglob("*.npy"), key=lambda p: p.stat().st_mtime):
        age = now - f.stat().st_mtime
        if age > _CACHE_TTL_SECONDS:
            f.unlink(missing_ok=True)

    for f in sorted(cd.rglob("*.npz"), key=lambda p: p.stat().st_mtime):
        age = now - f.stat().st_mtime
        if age > _CACHE_TTL_SECONDS:
            f.unlink(missing_ok=True)

    # Phase 2: if still over quota, delete oldest until under target
    size_gb = _total_size_gb(cd)
    if size_gb > _MAX_CACHE_GB:
        all_files = sorted(
            [f for f in cd.rglob("*") if f.suffix in (".npy", ".npz")],
            key=lambda p: p.stat().st_mtime,
        )
        for f in all_files:
            if _total_size_gb(cd) <= _CLEAN_TARGET_GB:
                break
            f.unlink(missing_ok=True)


def get_cache_path(prefix: str, doc_id: str, rule_id: str) -> Path:
    """Return the cache file path for a given sample."""
    safe_name = f"{prefix}_{doc_id}_{rule_id}".replace("/", "_").replace("\\", "_")
    return _cache_dir() / f"{safe_name}.npz"


def load_embeddings(prefix: str, doc_id: str, rule_id: str) -> dict[str, np.ndarray] | None:
    """Load cached embeddings for a sample. Returns None if not cached."""
    path = get_cache_path(prefix, doc_id, rule_id)
    if path.exists():
        try:
            data = np.load(path)
            return {k: data[k] for k in data.files}
        except Exception:
            path.unlink(missing_ok=True)
    return None


def save_embeddings(prefix: str, doc_id: str, rule_id: str, arrays: dict[str, np.ndarray]):
    """Save embeddings to cache and enforce disk quota."""
    global _SAVE_COUNT
    path = get_cache_path(prefix, doc_id, rule_id)
    np.savez_compressed(path, **arrays)
    _SAVE_COUNT += 1
    if _SAVE_COUNT % _QUOTA_CHECK_INTERVAL == 0:
        _enforce_quota()


def cache_status() -> dict:
    """Return cache statistics."""
    cd = _cache_dir()
    files = list(cd.rglob("*.npz")) + list(cd.rglob("*.npy"))
    return {
        "dir": str(cd),
        "file_count": len(files),
        "size_gb": round(_total_size_gb(cd), 2),
        "max_gb": _MAX_CACHE_GB,
        "ttl_days": _CACHE_TTL_SECONDS // 86400,
    }
