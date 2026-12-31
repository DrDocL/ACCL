"""Explicit, opt-in runs on adjudicated JSONL. No fallback to guessed links."""
import argparse
from accl.revision import load_inventory
import json
from pathlib import Path

from accl.methods.rag_compliance import RAGComplianceAdapter
from accl.methods.rag_structure import paired_controls
from accl.methods.rule_metrics import validate_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--allow-hosted", action="store_true")
    parser.add_argument("--original", action="store_true", help="legacy expansion, not a matched estimate")
    args = parser.parse_args()
    if not args.allow_hosted:
        parser.error("Hosted calls require --allow-hosted and may incur charges.")
    adapter = RAGComplianceAdapter()
    if not adapter.is_verifier_available:
        parser.error("Missing verifier credentials")
    catalog, allowed = load_inventory(args.catalog)
    seen = set()
    with args.cases.open(encoding="utf-8-sig") as source, args.output.open("x", encoding="utf-8") as out:
        for line in source:
            case = json.loads(line)
            validate_catalog(case, catalog, allowed)
            meta = {key: case[key] for key in ("document_id", "source", "cell", "instance_id", "rho_T", "repeat", "mask_id")}
            key = tuple(meta.values())
            if key in seen:
                raise ValueError("Duplicate case")
            seen.add(key)
            if args.original:
                case["rag_protocol"].update(original=True, k=8)
                result = adapter.structural_comparison(case, ("base", "topo"))
            else:
                result = paired_controls(adapter, case)
            print(json.dumps(dict(**meta, original=args.original, results=result), ensure_ascii=False,
                             allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
