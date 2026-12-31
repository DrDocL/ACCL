import argparse
import json
import os
from pathlib import Path

from accl.config.loader import load_toml
from accl.datasets.inspect import summarize_roots
from accl.datasets.manifest import build_manifest, write_manifest
from accl.datasets.roots import ExternalRoots
from accl.error_analysis.aggregate import aggregate_document_errors, aggregate_method_errors
from accl.error_analysis.extract import extract_error_cases
from accl.experiments.registry import list_experiment_types
from accl.experiments.runner import run_experiment
from accl.preprocessing import preprocess_documents, preprocess_rules


def _project_root() -> Path:
    configured_root = os.environ.get("ACCL_PROJECT_ROOT")
    if configured_root:
        return Path(configured_root).resolve()
    return Path.cwd().resolve()


def _load_external_roots() -> ExternalRoots:
    config = load_toml(_project_root() / "configs" / "paths.toml")
    external = config["external"]
    return ExternalRoots(
        raw_data=Path(external["raw_data"]),
        processed_data=Path(external["processed_data"]),
        annotated_data=Path(external["annotated_data"]),
        generated_doc=Path(external["generated_doc"]),
        generated_data=Path(external["generated_data"]),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="accl")
    experiment_types = list_experiment_types()
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data")
    data_subparsers = data_parser.add_subparsers(dest="data_command", required=True)
    data_subparsers.add_parser("index")
    data_subparsers.add_parser("inspect")

    preprocess_parser = subparsers.add_parser("preprocess")
    preprocess_subparsers = preprocess_parser.add_subparsers(dest="preprocess_command", required=True)
    preprocess_subparsers.add_parser("documents")
    preprocess_subparsers.add_parser("rules")

    exp_parser = subparsers.add_parser("exp")
    exp_subparsers = exp_parser.add_subparsers(dest="exp_command", required=True)
    exp_subparsers.add_parser("list")
    exp_run_parser = exp_subparsers.add_parser("run")
    exp_run_parser.add_argument("--type", required=True, choices=experiment_types)
    exp_run_parser.add_argument("--dataset-root", default="data/experiments")
    exp_run_parser.add_argument(
        "--methods", nargs="+", default=["DeLP"],
        help="Methods to run. API-backed methods must be selected explicitly.",
    )
    exp_run_parser.add_argument("--checkpoint-dir")

    error_parser = subparsers.add_parser("error")
    error_subparsers = error_parser.add_subparsers(dest="error_command", required=True)
    error_extract_parser = error_subparsers.add_parser("extract")
    error_extract_parser.add_argument("--input", required=True)
    error_extract_parser.add_argument("--output", required=True)
    error_aggregate_parser = error_subparsers.add_parser("aggregate")
    error_aggregate_parser.add_argument("--input", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)

    if args.command == "data":
        roots = _load_external_roots()
        if args.data_command == "index":
            manifest = build_manifest(roots)
            write_manifest(_project_root() / "data" / "manifests" / "external_manifest.json", manifest)
            return 0
        if args.data_command == "inspect":
            print(json.dumps(summarize_roots(roots), indent=2))
            return 0

    if args.command == "preprocess":
        roots = _load_external_roots()
        output_dir = _project_root() / "outputs" / "preprocessing"
        if args.preprocess_command == "documents":
            preprocess_documents(input_dir=roots.raw_data, output_dir=output_dir)
            return 0
        if args.preprocess_command == "rules":
            preprocess_rules(input_dir=roots.raw_data, output_dir=output_dir)
            return 0

    if args.command == "exp":
        if args.exp_command == "list":
            print("\n".join(list_experiment_types()))
            return 0
        if args.exp_command == "run":
            result = run_experiment(
                experiment_type=args.type,
                project_root=_project_root(),
                output_root=_project_root() / "outputs",
                method_names=args.methods,
                dataset_root=Path(args.dataset_root),
                checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
            )
            print(json.dumps({
                "experiment_type": result["experiment_type"],
                "result_path": str(result["result_path"]),
                "summary": result["summary"],
            }, indent=2))
            return 0

    if args.command == "error":
        if args.error_command == "extract":
            cases = extract_error_cases(Path(args.input))
            output_path = _project_root() / args.output if not Path(args.output).is_absolute() else Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                "\n".join(
                    json.dumps(
                        {
                            "experiment_type": case.experiment_type,
                            "method": case.method,
                            "document_id": case.document_id,
                            "source_key": case.source_key,
                            "background_type": case.background_type,
                            "gold_label": case.gold_label,
                            "pred_label": case.pred_label,
                            "decision_artifacts": case.decision_artifacts,
                            "prelabel_category": case.prelabel_category,
                            "reviewed_category": case.reviewed_category,
                            "secondary_category": case.secondary_category,
                            "review_notes": case.review_notes,
                        }
                    )
                    for case in cases
                ),
                encoding="utf-8",
            )
            return 0
        if args.error_command == "aggregate":
            print(json.dumps({
                "document_rows": aggregate_document_errors(Path(args.input)),
                "method_rows": aggregate_method_errors(Path(args.input)),
            }, indent=2))
            return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
