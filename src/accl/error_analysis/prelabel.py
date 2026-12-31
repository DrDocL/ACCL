from dataclasses import replace

from .schemas import ErrorCaseRecord


def prelabel_error_case(record: ErrorCaseRecord) -> ErrorCaseRecord:
    trace = record.decision_artifacts.get("decision_trace", {})
    if record.method == "RAG-Compliance":
        requested = trace.get("requested_nodes", [])
        retrieved = trace.get("retrieved_nodes", [])
        if len(retrieved) < len(requested):
            return replace(record, prelabel_category="retrieval_missing")
    if record.method in ("Qwen-Plus", "Gemini-2.5-Pro") and "response" in trace:
        return replace(record, prelabel_category="reasoning_error")
    if record.method == "DeLP" and "mapped_rules" in trace:
        return replace(record, prelabel_category="rule_mapping_failure")
    if record.method == "NeuralConflict" and "representation_trace" in trace:
        return replace(record, prelabel_category="semantic_drift")
    return replace(record, prelabel_category="unclassified")
