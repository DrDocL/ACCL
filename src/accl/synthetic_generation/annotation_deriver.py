from datetime import datetime
import re
from typing import Any, Dict, List, Optional, Tuple

from .models import RuleTarget, SourceSegment


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def _traceable_evidence_text(segment: SourceSegment, rule_id: str) -> str:
    segment_text = (segment.text or "").strip()
    if not segment_text:
        return ""

    evidence_text = (segment.rule_evidence_texts.get(rule_id) or "").strip()
    if evidence_text and evidence_text in segment_text:
        return evidence_text

    for analysis in segment.rule_segment_analyses.get(rule_id, []):
        analysis_evidence = str(analysis.get("evidence") or "").strip()
        if analysis_evidence and analysis_evidence in segment_text:
            return analysis_evidence

    return _rule_local_fallback_snippet(segment, rule_id)


def _rule_anchor_tokens(segment: SourceSegment, rule_id: str) -> List[str]:
    rule_content = str(segment.rule_contents.get(rule_id) or "")
    tokens = []
    for token in _TOKEN_PATTERN.findall(rule_content):
        lowered = token.lower()
        if len(lowered) >= 4 and lowered not in tokens:
            tokens.append(lowered)
    return tokens


def _snippet_around_position(text: str, center: int, window: int = 120) -> str:
    if not text:
        return ""
    start = max(0, center - window)
    end = min(len(text), center + window)
    return text[start:end].strip()


def _stable_offset(text: str, rule_id: str, snippet_limit: int) -> int:
    if len(text) <= snippet_limit:
        return 0
    span = len(text) - snippet_limit
    seed = sum((idx + 1) * ord(char) for idx, char in enumerate(rule_id))
    return seed % (span + 1)


def _rule_local_fallback_snippet(segment: SourceSegment, rule_id: str) -> str:
    segment_text = (segment.text or "").strip()
    if not segment_text:
        return ""

    for token in _rule_anchor_tokens(segment, rule_id):
        position = segment_text.lower().find(token)
        if position >= 0:
            snippet = _snippet_around_position(segment_text, position + len(token) // 2)
            if snippet:
                return snippet

    snippet_limit = min(240, len(segment_text))
    offset = _stable_offset(segment_text, rule_id, snippet_limit)
    return segment_text[offset : offset + snippet_limit].strip()


def _has_traceable_rule_evidence(segment: SourceSegment, rule_id: str) -> bool:
    segment_text = (segment.text or "").strip()
    if not segment_text:
        return False
    evidence_text = (segment.rule_evidence_texts.get(rule_id) or "").strip()
    return bool(evidence_text and evidence_text in segment_text)


def _has_traceable_analysis_evidence(segment: SourceSegment, rule_id: str) -> bool:
    segment_text = (segment.text or "").strip()
    if not segment_text:
        return False
    for analysis in segment.rule_segment_analyses.get(rule_id, []):
        analysis_evidence = str(analysis.get("evidence") or "").strip()
        if analysis_evidence and analysis_evidence in segment_text:
            return True
    return False


def _segment_priority(segment: SourceSegment, rule_id: str) -> tuple:
    return (
        1 if _has_traceable_rule_evidence(segment, rule_id) else 0,
        1 if _has_traceable_analysis_evidence(segment, rule_id) else 0,
        1 if (segment.rule_contents.get(rule_id) or "").strip() else 0,
        1 if segment.rule_segment_analyses.get(rule_id, []) else 0,
    )


def _select_segment_for_rule(
    segments: List[SourceSegment],
    rule_id: str,
    source_usage_counts: Optional[Dict[str, int]] = None,
) -> Optional[SourceSegment]:
    candidates = [segment for segment in segments if rule_id in segment.evidence_rule_ids]
    if not candidates:
        return None
    source_usage_counts = source_usage_counts or {}
    return max(
        candidates,
        key=lambda segment: (
            _segment_priority(segment, rule_id),
            -source_usage_counts.get(segment.source_doc_id, 0),
            -segment.order_index,
        ),
    )


def derive_rule_records(
    rule_targets: List[RuleTarget],
    segments: List[SourceSegment],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    timestamp = datetime.utcnow().isoformat()
    annotation_records: List[Dict[str, Any]] = []
    evidence_records: List[Dict[str, Any]] = []
    source_usage_counts: Dict[str, int] = {}

    for target in rule_targets:
        segment = _select_segment_for_rule(segments, target.rule_id, source_usage_counts)
        if segment is None:
            continue

        rule_content = segment.rule_contents.get(target.rule_id, "")
        stage2_consolidation = segment.rule_stage2_consolidations.get(target.rule_id, {})
        evidence_text = _traceable_evidence_text(segment, target.rule_id)
        segment_analyses = segment.rule_segment_analyses.get(target.rule_id, [])

        annotation_records.append(
            {
                "rule_id": target.rule_id,
                "rule_content": rule_content,
                "stage2_consolidation": stage2_consolidation,
                "generation_candidate": {
                    "target_status": target.target_status,
                    "inherited_status": target.inherited_status,
                    "requires_text_verification": True,
                },
                "explanation": f"Derived from source segment {segment.source_doc_id}",
                "annotation_timestamp": timestamp,
            }
        )
        evidence_records.append(
            {
                "rule_id": target.rule_id,
                "evidence_text": evidence_text,
                "source_doc_id": segment.source_doc_id,
                "inherited_status": target.inherited_status,
                "segment_analyses": segment_analyses,
                "annotation_timestamp": timestamp,
            }
        )
        source_usage_counts[segment.source_doc_id] = source_usage_counts.get(segment.source_doc_id, 0) + 1

    return annotation_records, evidence_records
