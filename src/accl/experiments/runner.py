from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .base import ExperimentRun, ExperimentBase
from .registry import get_experiment_class


def _checkpoint_key(record: dict, method_name: str | None = None) -> tuple:
    primary_id = ""
    for field in ("group_id", "rule_id", "ablation_name", "page_count"):
        value = record.get(field, "")
        if value != "":
            primary_id = str(value)
            break
    deg = str(record.get("degradation_level", ""))
    rho = str(record.get("rho_T", ""))
    return (
        record.get("experiment_type", ""),
        record.get("document_id", ""),
        primary_id, record.get("pair_id"), record.get("instance_id"), record.get("repeat"),
        deg,
        rho,
        method_name if method_name is not None else record.get("method", ""),
    )


def run_experiment(
    experiment_type: str,
    project_root: Path,
    output_root: Path,
    method_names: list[str],
    dataset_root: Path,
    params: dict | None = None,
    checkpoint_dir: Path | None = None,
):
    resolved_project_root = project_root.resolve()
    resolved_output_root = output_root if output_root.is_absolute() else (resolved_project_root / output_root)
    resolved_dataset_root = dataset_root if dataset_root.is_absolute() else (resolved_project_root / dataset_root)
    run = ExperimentRun(
        experiment_type=experiment_type,
        run_id=datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8],
        output_dir=resolved_output_root / "experiments" / experiment_type,
        method_names=method_names,
        dataset_root=resolved_dataset_root,
        params={"project_root": str(resolved_project_root), **(params or {})},
    )
    experiment = get_experiment_class(experiment_type)(run)

    # Checkpoint support: incremental JSONL resume
    ckpt_file = None
    done_keys: set[tuple] = set()
    resumed_rows: list[dict] = []
    
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        params_slug = ""
        if params:
            lang = params.get("language", "")
            cat = params.get("category", "")
            if lang:
                params_slug = f"_{lang}_{cat}"
        ckpt_file = checkpoint_dir / f"{experiment_type}{params_slug}.jsonl"
        if ckpt_file.exists():
            for line in ckpt_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    resumed_rows.append(r)
                    key = _checkpoint_key(r)
                    done_keys.add(key)
                except json.JSONDecodeError:
                    pass

    if ckpt_file is not None and type(experiment).execute is ExperimentBase.execute:
        # Incremental execution with checkpoint resume
        rows = list(resumed_rows)
        new_rows = []
        capability_name = experiment_type
        skipped = 0
        errors = 0
        with open(ckpt_file, "a", encoding="utf-8") as ckpt_handle:
            for case in experiment.build_cases():
                for method_name in method_names:
                    from accl.methods.registry import get_method_spec as _get_spec
                    spec = _get_spec(method_name)
                    if capability_name not in spec.capabilities:
                        raise ValueError(f"Method '{method_name}' does not support experiment '{capability_name}'")
                    key = _checkpoint_key({"experiment_type": experiment_type, **case}, method_name)
                    if key in done_keys:
                        skipped += 1
                        continue
                    adapter = spec.adapter_cls()
                    try:
                        row = experiment.evaluate_case(adapter, case)
                    except Exception as e:
                        errors += 1
                        print(f"  [skip] {method_name} failed on {case.get('document_id','?')}: {str(e)[:100]}")
                        row = {
                            "experiment_type": experiment_type,
                            "document_id": case.get("document_id", "?"),
                            "method": method_name,
                            "real_status": "not_real",
                            "claim_safe_status": "not_claim_safe",
                            "claim_gaps": [f"evaluation_error:{type(e).__name__}"],
                            "decision_artifacts": {"error": str(e)[:200]},
                        }
                        for k in ["pair_id", "instance_id", "repeat", "rule_id", "group_id", "ablation_name", "degradation_level", "rho_T", "span", "span_bucket", "true_label", "background_type"]:
                            if k in case:
                                row[k] = case[k]
                    new_rows.append(row)
                    rows.append(row)
                    done_keys.add(key)
                    ckpt_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ckpt_handle.flush()
        if errors:
            print(f"  [warn] {errors} case(s) skipped due to errors")
        if done_keys:
            print(f"  [resume] skipped {skipped} completed, processed {len(new_rows)} new cases")
        result_path = experiment.write_results(rows)
        if ckpt_file is not None and ckpt_file.exists():
            ckpt_file.unlink()
            print(f"  [checkpoint] removed {ckpt_file.name}")
        return {
            "experiment_type": experiment_type,
            "result_path": result_path,
            "summary": {"num_rows": len(rows), "methods": method_names, "skipped": len(done_keys)},
        }

    rows = experiment.execute()  # uses own execute (e.g. topology, symbolic)
    result_path = experiment.write_results(rows)
    return {
        "experiment_type": experiment_type,
        "result_path": result_path,
        "summary": {"num_rows": len(rows), "methods": method_names, "skipped": len(done_keys) if ckpt_file else 0},
    }
