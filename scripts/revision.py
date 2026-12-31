"""Offline validation, approved wording evaluation and descriptive summaries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from accl.revision import allocation, load_inventory
from accl.reporting import summarize, wording_tables
from accl.error_analysis.aggregate import figure7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("manifest","catalog","wordings","votes","diagnostics","errors"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--method", choices=("DeLP","NeuralConflict","Qwen-Plus","RAG-Compliance"))
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--allow-hosted", action="store_true")
    args = parser.parse_args()
    if args.task == "wordings":
        from accl.experiments.bridge import build_variant_cases_from_annotations
        from accl.experiments.variant import VariantExperiment
        from accl.methods.registry import get_method_spec
        if not args.method or not args.catalog:
            parser.error("Need --method and --catalog")
        if args.method in ("Qwen-Plus", "RAG-Compliance") and not args.allow_hosted:
            parser.error("Set --allow-hosted for external calls")
        catalog, allowed = load_inventory(args.catalog)
        adapter = get_method_spec(args.method).adapter_cls()
        for case in build_variant_cases_from_annotations(args.input):
            key = case["rule_id"]
            digest = sha256(case["variants"][0].encode()).hexdigest()
            if key not in allowed or catalog[key] != (case["background_type"],digest):
                raise ValueError("Unregistered original wording")
            row = VariantExperiment(None).evaluate_case(adapter,case)
            print(json.dumps(row, allow_nan=False),flush=True)
        return
    if args.task == "catalog":
        catalog, allowed = load_inventory(args.input)
        result = dict(registered=len(catalog), permitted=len(allowed))
    elif args.task == "manifest":
        result = dict(documents=len(allocation(json.loads(args.input.read_text(encoding="utf-8-sig"))["allocation"])))
    else:
        with args.input.open(encoding="utf-8-sig") as src:
            rows = [json.loads(line) for line in src if line.strip()]
        result = {"votes":wording_tables,"diagnostics":summarize,"errors":figure7}[args.task](rows)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
