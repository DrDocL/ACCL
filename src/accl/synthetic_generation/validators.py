import re
from typing import Iterable, Mapping


_CONTENT_BLOCKLIST_PATTERNS = [
    re.compile(r"bicyclic sulfonamide compounds(?:\s+as)?\s+.*sodium channel inhibitors", re.IGNORECASE),
    re.compile(r"the present invention provides compounds of formula\s+[ivx]+", re.IGNORECASE),
    re.compile(r"pharmaceutically acceptable salts", re.IGNORECASE),
    re.compile(r"voltage-gated sodium channels|\bnav1\.7\b", re.IGNORECASE),
    re.compile(r"\b[a-hj-z]\d{1,4}[a-z]?\b\s*\[phone\]", re.IGNORECASE),
    re.compile(r"\b[cg]0?7d\b", re.IGNORECASE),
    re.compile(r"(?:^|\n|\b)Section\s+\d+(?:\b|\s|$)", re.IGNORECASE),
    re.compile(r"\b(?:Annual|Legal|Building|Technical)_anchor_[^\s]+", re.IGNORECASE),
    re.compile(r"项目编号\s*[:：]\s*ZC-AZB\d+", re.IGNORECASE),
    re.compile(r"招标文件|投标文件|投标邀请"),
    re.compile(r"住宅设计标准\s*DGJ", re.IGNORECASE),
]


def validate_generated_content_cleanliness(text: str) -> bool:
    if not text or not isinstance(text, str):
        return False

    for pattern in _CONTENT_BLOCKLIST_PATTERNS:
        if pattern.search(text):
            return False

    return True


def validate_reuse_ratio(reused_units: int, total_units: int, cap: float) -> bool:
    if total_units <= 0 or reused_units < 0:
        return False

    return (reused_units / total_units) <= cap


def validate_evidence_traceability(text: str, evidence_records: Iterable[Mapping]) -> bool:
    for record in evidence_records:
        evidence_text = record.get("evidence_text", "")
        if evidence_text and not isinstance(evidence_text, str):
            return False
        if evidence_text and evidence_text not in text:
            return False

    return True


def validate_exact_span_limit(text: str, source_texts: Iterable[str], max_exact_span: int) -> bool:
    if max_exact_span <= 0:
        return False

    for source_text in source_texts:
        if not source_text:
            continue
        for start in range(0, max(0, len(text) - max_exact_span + 1)):
            span = text[start : start + max_exact_span]
            if span and span in source_text:
                return False
    return True
