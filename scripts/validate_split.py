#!/usr/bin/env python3
"""Validate partition exclusivity in pair- or document-oriented split JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _document_ids(data: dict, partition: str) -> set[str]:
    if "allocation" in data:
        from accl.revision import allocation
        return {doc for doc, (_,_,part) in allocation(data["allocation"]).items() if part==partition}
    explicit = data.get(f"{partition}_documents")
    if explicit is not None:
        return {str(value) for value in explicit}
    return {str(pair[0]) for pair in data.get(partition, [])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    partitions = {name: _document_ids(data, name) for name in ("train", "val", "test")}
    overlaps = {
        "train_val": sorted(partitions["train"] & partitions["val"]),
        "train_test": sorted(partitions["train"] & partitions["test"]),
        "val_test": sorted(partitions["val"] & partitions["test"]),
    }
    report = {
        "documents": {name: len(values) for name, values in partitions.items()},
        "overlap_counts": {name: len(values) for name, values in overlaps.items()},
        "valid": all(partitions.values()) and not any(overlaps.values()),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

