import json
from pathlib import Path

from .schemas import ErrorCaseRecord


def extract_error_cases(rows_path: Path) -> list[ErrorCaseRecord]:
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    cases = []
    for row in rows:
        pred_label = row.get("pred_label", row.get("decision_artifacts", {}).get("decision_trace", {}).get("pred_label"))
        gold_label = row.get("true_label", row.get("gold_label"))
        if pred_label == gold_label:
            continue
        source_key = row.get("rule_id") or row.get("group_id") or row.get("document_id")
        cases.append(
            ErrorCaseRecord(
                experiment_type=row["experiment_type"],
                method=row["method"],
                document_id=row["document_id"],
                source_key=source_key,
                background_type=row["background_type"],
                gold_label=gold_label,
                pred_label=pred_label,
                decision_artifacts=row.get("decision_artifacts", {}),
                prelabel_category="unclassified",
                reviewed_category="",
                secondary_category="",
                review_notes="",
            )
        )
    return cases
