import json
from collections import Counter, defaultdict
from pathlib import Path


def _load_reviewed_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["reviewed_category"] == "llm_reasoning_error":
                row["reviewed_category"] = "verifier_decision_error"
            rows.append(row)
    return rows


def aggregate_document_errors(reviewed_path: Path) -> list[dict]:
    grouped = defaultdict(list)
    for row in _load_reviewed_rows(reviewed_path):
        grouped[(row["document_id"], row["method"], row["background_type"])].append(row)

    summaries = []
    for (document_id, method, background_type), rows in grouped.items():
        counts = Counter(row["reviewed_category"] for row in rows)
        summaries.append(
            {
                "document_id": document_id,
                "method": method,
                "background_type": background_type,
                "num_error_cases": len(rows),
                "primary_error_category": counts.most_common(1)[0][0],
                "top_error_categories": [category for category, _ in counts.most_common(2)],
                "has_mixed_failure_modes": len(counts) > 1,
            }
        )
    return summaries


def aggregate_method_errors(reviewed_path: Path) -> list[dict]:
    grouped = defaultdict(list)
    for row in _load_reviewed_rows(reviewed_path):
        grouped[row["method"]].append(row)

    summaries = []
    for method, rows in grouped.items():
        counts = Counter(row["reviewed_category"] for row in rows)
        summaries.append(
            {
                "method": method,
                "num_error_cases": len(rows),
                "primary_error_category": counts.most_common(1)[0][0],
                "top_error_categories": [category for category, _ in counts.most_common(2)],
            }
        )
    return summaries

# Order follows Table 5. Lookup is only needed for a tie at the cutoff.
_TIES = {"DeLP": (3,3,1,4), "NeuralConflict": (5,7,6,None),
         "Qwen-Plus": (8,9,8,10), "RAG-Compliance": (13,12,None,14)}


def standardized_slots(method, domain, counts):
    """Allocate Figure 7 display slots, retaining integer raw counts separately."""
    from .taxonomy import PAPER_ERROR_TAXONOMY
    keys = PAPER_ERROR_TAXONOMY[method]
    start = {"DeLP": 1, "NeuralConflict": 5, "Qwen-Plus": 8, "RAG-Compliance": 12}[method]
    tie = _TIES[method][("Annual", "Legal", "Building", "Technical").index(domain)]
    if set(counts) - set(keys) or any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Use reviewed counts for one method and domain")
    total = sum(counts.values())
    if not total:
        raise ValueError("Empty error distribution")
    parts = {i: divmod(50*counts.get(k,0), total) for i,k in enumerate(keys, start)}
    seats = 50 - sum(q for q,_ in parts.values())
    ranked = sorted(parts, key=lambda i: (-parts[i][1], i != tie, i))
    if seats and parts[ranked[seats-1]][1] == parts[ranked[seats]][1]:
        tied = [i for i in ranked if parts[i][1] == parts[ranked[seats]][1]]
        if tie not in tied or len(set(tied) & set(ranked[:seats])) != 1:
            raise ValueError("Undisclosed tie in supplied distribution")
    return {f"E{i}": q + int(i in ranked[:seats]) for i,(q,_) in parts.items()}


def figure7(rows):
    groups = defaultdict(Counter)
    for row in rows:
        category = row["reviewed_category"]
        if category == "llm_reasoning_error":
            category = "verifier_decision_error"
        groups[row["method"], row["domain"]][category] += 1
    return [dict(method=m, domain=d, counts=c, slots=standardized_slots(m,d,c))
            for (m,d),c in groups.items()]
