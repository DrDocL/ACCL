from typing import List

from .models import SourceDocument, SourceSegment


def compose_variant_segments(
    source_docs: List[SourceDocument], target_segment_count: int
) -> List[SourceSegment]:
    if target_segment_count <= 0:
        return []

    available_docs = [doc for doc in source_docs if doc.segments]
    if not available_docs:
        return []

    segments: List[SourceSegment] = []
    doc_segment_positions = {doc.doc_id: 0 for doc in available_docs}
    for idx in range(target_segment_count):
        doc = available_docs[idx % len(available_docs)]
        seg_pos = doc_segment_positions[doc.doc_id] % len(doc.segments)
        source_segment = doc.segments[seg_pos]
        doc_segment_positions[doc.doc_id] += 1
        segments.append(
            SourceSegment(
                source_doc_id=source_segment.source_doc_id,
                section_name=source_segment.section_name,
                text=source_segment.text,
                order_index=idx,
                evidence_rule_ids=list(source_segment.evidence_rule_ids),
                inherited_rule_statuses=dict(source_segment.inherited_rule_statuses),
                rule_contents=dict(source_segment.rule_contents),
                rule_stage2_consolidations=dict(source_segment.rule_stage2_consolidations),
                rule_evidence_texts=dict(source_segment.rule_evidence_texts),
                rule_segment_analyses=dict(source_segment.rule_segment_analyses),
            )
        )

    return segments
