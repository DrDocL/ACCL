from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class SourceSegment:
    source_doc_id: str
    section_name: str
    text: str
    order_index: int
    evidence_rule_ids: List[str] = field(default_factory=list)
    inherited_rule_statuses: Dict[str, str] = field(default_factory=dict)
    rule_contents: Dict[str, str] = field(default_factory=dict)
    rule_stage2_consolidations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    rule_evidence_texts: Dict[str, str] = field(default_factory=dict)
    rule_segment_analyses: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


@dataclass
class SourceDocument:
    doc_id: str
    language: str
    category: str
    title: str
    content: str
    segments: List[SourceSegment] = field(default_factory=list)


@dataclass
class RuleTarget:
    rule_id: str
    target_status: str
    inherited_status: str = "unknown"


@dataclass
class VariantDocument:
    doc_id: str
    language: str
    category: str
    title: str
    segments: List[SourceSegment]
    rule_targets: List[RuleTarget]
    length_units: int = 0
    derived_annotation: List[Dict[str, Any]] = field(default_factory=list)
    derived_evidence: List[Dict[str, Any]] = field(default_factory=list)
