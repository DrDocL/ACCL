"""Score reviewed inputs, not the design ledger. Requires an installed accl package."""
import argparse
from accl.revision import evidence_pair, load_inventory, verifier_pair
import json
from pathlib import Path

from accl.methods.registry import get_method_spec
from accl.methods.rule_metrics import validate_catalog, paired
from accl.methods.structural_views import structural_view, displaced
from accl.methods.rag_structure import paired_controls


def run_case(case, base, topo, task):
    if task == "span":
        from accl.experiments.multihop import MultihopExperiment
        from accl.methods.rule_metrics import eligible
        rules = list(eligible(case["rules"]))
        case = evidence_pair(case)
        if len(rules) != 1:
            raise ValueError("One approved rule and two distinct evidence blocks required")
        rule = rules[0]
        view = dict(case, rule_id=rule["id"], rule_text=rule["desc"], true_label=not rule["violation"])
        return MultihopExperiment(None).evaluate_case(base, view)
    if task == "ablation":
        # One Full ledger shared by S8 and all three F6 contrasts.
        views = case["views"]
        if set(views) != {"Full", "L+H", "L+R", "L"}:
            raise ValueError("Provide all four aligned document views")
        records = {}
        for name, inp in views.items():
            view = dict(inp, rules=case["rules"])
            if hasattr(base, "structural_comparison"):
                view["rag_protocol"] = dict(case["rag_protocol"], k=5, original=False)
            scored = base.evaluate_structural(view)
            records[name] = scored.details.get("decision_trace", {}).get("rows", [])
        return dict(records=records, common=paired(records))
    view = structural_view(case, case["mask"], case["mode"])
    trace = view["trace_artifacts"]
    meta = dict(mode=case["mode"], rho_T=view["rho_T"], mask_id=view["mask_id"],
                removed_chars=trace["removed_chars"], input_sha256=trace["input_sha256"])
    if hasattr(base, "structural_comparison"):
        return dict(meta, widths=paired_controls(base, view))
    method = base.canonical_name
    required = {"DeLP": ("delp_limits",), "NeuralConflict": ("section_budget","token_limit"),
                "Qwen-Plus": ("prompt_limit",)}
    caps = {k: view[k] for k in required[method]}
    control = displaced(view, method)
    meta.update(limits=caps, displacement=view.get("target_order", view.get("section_order")))
    records, usage = {}, {}
    for name, adapter in (("Base", base), ("Topo", topo), ("Displaced", topo)):
        result = adapter.evaluate_structural(control if name == "Displaced" else view)
        log = result.details.get("decision_trace", {})
        if log.get("excluded"):
            raise ValueError(log["excluded"])
        usage[name] = {k:v for k,v in log.items() if k != "rows"}
        records[name] = log.get("rows", [])
    return dict(meta, usage=usage, records=records, common=paired(records))


def main():
    methods = {"DeLP": "Topo-DeLP", "NeuralConflict": "Topo-Neural",
               "Qwen-Plus": "Topo-Qwen", "RAG-Compliance": "Topo-RAG"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--method", choices=methods, required=True)
    parser.add_argument("--task", choices=("structure", "ablation", "span", "verifier"), required=True)
    parser.add_argument("--allow-hosted", action="store_true")
    parser.add_argument("--seed-root", type=Path)
    args = parser.parse_args()
    if args.method in ("Qwen-Plus","RAG-Compliance") and not args.allow_hosted:
        parser.error("Hosted calls require --allow-hosted and may incur charges.")
    if args.task == "verifier" and args.method != "RAG-Compliance":
        parser.error("Use RAG-Compliance for the two frozen-packet verifiers")
    catalog, allowed = load_inventory(args.catalog)
    base = get_method_spec(args.method).adapter_cls()
    topo = get_method_spec(methods[args.method]).adapter_cls()
    if args.task == "verifier":
        from accl.methods.gemini import GeminiAdapter
        backends = {"Qwen": base._verifier, "Gemini": GeminiAdapter()._backend}
    seen, classifiers = set(), {}
    with args.cases.open(encoding="utf-8-sig") as src, args.output.open("x", encoding="utf-8") as out:
        for raw in src:
            case = json.loads(raw)
            validate_catalog(case, catalog, allowed)
            meta = {k:case[k] for k in ("document_id","source","cell","repeat")}
            if args.task in ("structure","span","verifier"):
                meta["instance_id"] = case["instance_id"]
                if args.method == "NeuralConflict":
                    from accl.training.neural_conflict import load_classifier
                    meta["seed"] = case["seed"]
                    # Load only the trusted model directory named on the command line.
                    model_dir = args.seed_root
                    if model_dir is None or type(meta["seed"]) is not int:
                        parser.error("Provide --seed-root with a directory per integer training seed")
                    seed = meta["seed"]
                    if seed not in classifiers:
                        classifiers[seed] = load_classifier(model_dir / str(seed))
                    base.classifier = topo.classifier = classifiers[seed]
                if args.method == "RAG-Compliance" and args.task != "verifier" and "rag_protocol" not in case:
                    raise ValueError("Missing retrieval and token settings")
            if args.task in ("span","verifier"):
                meta["span"] = evidence_pair(case)["span"]
                meta["pair_id"] = case["pair_id"]
            key = (*meta.values(), case.get("mode"), case.get("mask",{}).get("id"))
            if key in seen:
                raise ValueError("Duplicate run")
            seen.add(key)
            results = (verifier_pair(case, backends) if args.task == "verifier"
                       else run_case(case, base, topo, args.task))
            print(json.dumps(dict(meta, method=args.method, task=args.task, results=results),
                             ensure_ascii=False, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
