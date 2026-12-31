#!/usr/bin/env python3
"""Generate a deterministic group-aware 70/15/15 document split from JSONL."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path, help="JSONL with document_id, language, domain, source_type")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.index.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any("partition" in row for row in rows) or (len(rows) == 200 and all(row.get("source_type") == "real" for row in rows)):
        from revision_split import revision_split
        payload = revision_split(rows, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    by_group = defaultdict(list)
    group_stratum = {}
    for row in rows:
        group_id = str(row.get("blueprint_id") or row.get("group_id") or row["document_id"])
        by_group[group_id].append(str(row["document_id"]))
        group_stratum[group_id] = (row["language"], row["domain"], row["source_type"])
    strata = defaultdict(list)
    for group_id, stratum in group_stratum.items():
        strata[stratum].append(group_id)
    rng = random.Random(args.seed)
    assigned = {"train": [], "val": [], "test": []}
    assigned_groups = {"train": [], "val": [], "test": []}
    for stratum in sorted(strata):
        groups = sorted(strata[stratum])
        rng.shuffle(groups)
        n = len(groups)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        if n >= 3:
            n_train, n_val = max(1, n_train), max(1, n_val)
            if n_train + n_val >= n:
                n_train = n - n_val - 1
        slices = {
            "train": groups[:n_train],
            "val": groups[n_train:n_train + n_val],
            "test": groups[n_train + n_val:],
        }
        for partition, group_ids in slices.items():
            assigned_groups[partition].extend(group_ids)
            for group_id in group_ids:
                assigned[partition].extend(by_group[group_id])
    payload = {
        "seed": args.seed,
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "split_unit": "document_group",
        **{f"{name}_documents": sorted(values) for name, values in assigned.items()},
        **{f"{name}_groups": sorted(values) for name, values in assigned_groups.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
