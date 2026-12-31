#!/usr/bin/env python3
"""Portable entry point for one ACCL diagnostic experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accl.experiments.registry import list_experiment_types
from accl.experiments.runner import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", required=True, choices=list_experiment_types())
    parser.add_argument("--methods", nargs="+", default=["DeLP"])
    parser.add_argument("--dataset-root", type=Path, default=Path("data/examples"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    result = run_experiment(
        experiment_type=args.type,
        project_root=ROOT,
        output_root=args.output_root,
        method_names=args.methods,
        dataset_root=args.dataset_root,
        checkpoint_dir=args.checkpoint_dir,
    )
    result["result_path"] = str(result["result_path"])
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

