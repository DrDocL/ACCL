"""Binary endpoints for structures and ablations. Positive means violation."""
from __future__ import annotations

from hashlib import sha256
from .base import MethodResult
from .rag_structure import verdict_f1


def eligible(rules):
    seen = set()
    for rule in rules:
        if rule.get("eligible") is not True or type(rule.get("violation")) is not bool:
            continue
        if not rule.get("id") or not rule.get("version") or not rule.get("desc", "").strip():
            raise ValueError("Scored rules require an ID, version and text")
        if rule["id"] in seen:
            raise ValueError("Repeated rule within document")
        seen.add(rule["id"])
        yield rule


def validate_catalog(case, catalog, allowed=None):
    """Formal input guard. catalog maps historical IDs to (cell, SHA256)."""
    if len(catalog) != 408:
        raise ValueError("Expected the complete historical inventory")
    for rule in case["rules"]:
        digest = sha256(rule["desc"].encode()).hexdigest()
        if catalog.get(rule["id"]) != (case["cell"], digest) or rule["version"] != digest:
            raise ValueError("Unregistered rule, stratum or version")
    scored = list(eligible(case["rules"]))
    if not scored or any(allowed is not None and r["id"] not in allowed for r in scored):
        raise ValueError("No eligible rules or out-of-scope entry")
    if case["cell"] == "English/Building" and ("mask" in case or "mask_id" in case):
        if any(r.get("structural_dependency") is not True for r in scored):
            raise ValueError("Missing documented structural dependency")


def decision(rule, predicted, **trace):
    if predicted is not None and type(predicted) is not bool:
        raise TypeError("Predictions must be binary or missing")
    return dict(rule_id=rule["id"], version=rule["version"],
                violation=rule["violation"], prediction=predicted, **trace)


def result(adapter, rows, **meta):
    valid = [r for r in rows if r["prediction"] is not None]
    metrics = verdict_f1(valid)
    metrics["accuracy"] = accuracy(valid)
    return MethodResult(method_name=adapter.canonical_name, metrics=metrics,
                        details={"decision_trace": dict(rows=rows, eligible=len(rows), **meta)},
                        real_status="real" if valid and not adapter.is_mock else "not_real",
                        claim_gaps=("requires_common_case_and_resource_audit",))


def accuracy(rows):
    return sum(r["prediction"] == r["violation"] for r in rows) / len(rows) if rows else None


def paired(records):
    """Intersect on rule ID and version; never let a missing output imply compliance."""
    masks = []
    labels = {}
    for rows in records.values():
        mask = set()
        seen = set()
        for row in rows:
            key = row["rule_id"], row["version"]
            if key in seen or labels.setdefault(key, row["violation"]) != row["violation"]:
                raise ValueError("Duplicate or incompatible labels")
            seen.add(key)
            if row["prediction"] is not None:
                mask.add(key)
        masks.append(mask)
    common = set.intersection(*masks)
    out = {}
    for name, rows in records.items():
        valid = [r for r in rows if (r["rule_id"], r["version"]) in common]
        out[name] = dict(**verdict_f1(valid), accuracy=accuracy(valid))
    return out


def ablation(adapter, case):
    rules = list(eligible(case["target_rule_set"]))
    records = {}
    for arm in ("full_input", "ablated_input"):
        inp = case[arm]
        # Never copy full-text offsets or context to an ablated text.
        trace = dict(inp.get("trace_artifacts", {}))
        view = dict(inp, rules=rules, trace_artifacts=trace)
        if "rag_protocol" in case:
            view["rag_protocol"] = case["rag_protocol"]
        if hasattr(adapter, "structural_comparison") and "rag_protocol" in view:
            text = inp["document_text"]
            trace.setdefault("section_structure", [dict(node_id="doc", char_start=0, char_end=len(text))])
            trace.setdefault("retained_links", [])
            view["rag_protocol"] = dict(view["rag_protocol"], k=5, original=False)
        scored = adapter.evaluate_structural(view)
        records[arm] = scored.details.get("decision_trace", {}).get("rows", [])
    summary = paired(records)
    full = summary["full_input"]["accuracy"]
    reduced = summary["ablated_input"]["accuracy"]
    metrics = dict(score=reduced, full_accuracy=full,
                   valid_rules=summary["full_input"]["valid_rules"],
                   full_vs_ablated_delta=None if full is None else full - reduced)
    return MethodResult(method_name=adapter.canonical_name, metrics=metrics,
                        details={"decision_trace": records},
                        real_status="real" if full is not None else "not_real",
                        claim_gaps=("requires_common_case_and_resource_audit",))
