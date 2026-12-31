"""Topology-aware mitigation adapters — one per method family preserving document topology."""

import re
from accl.methods.delp import DeLPAdapter
from accl.methods.neural_conflict import NeuralConflictAdapter
from accl.methods.qwen import QwenPlusAdapter
from accl.methods.rag_compliance import RAGComplianceAdapter
from accl.methods.base import MethodResult
from accl.utils.tokenization import tokenize_set


class TopologyDeLPAdapter(DeLPAdapter):
    """Symbolic: topology markers from section metadata merged into fact base."""
    canonical_name = "Topo-DeLP"
    capabilities = frozenset({"structural", "multihop"})

    @staticmethod
    def _sanitize_symbol(raw: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_") or "_"

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_metric_alignment"],
            "multihop": ["missing_metric_alignment"],
        }

    def __init__(self):
        super().__init__()
        self._topo_sections: list[dict] | None = None

    def evaluate_structural(self, case):
        from .structural_views import topology_view
        return super().evaluate_structural(topology_view(case, self.canonical_name))

    def evaluate_multihop(self, case):
        self._topo_sections = case.get("trace_artifacts", {}).get("section_structure", [])
        return super().evaluate_multihop(case)

    def _build_fact_base(self, text: str) -> set[str]:
        base = tokenize_set(text)
        if not self._topo_sections:
            return base
        for sec in self._topo_sections:
            title = self._sanitize_symbol(sec.get("title", ""))
            for part in title.split("_"):
                if part and len(part) > 1:
                    base.add(part)
            sid = self._sanitize_symbol(sec.get("id", ""))
            if sid:
                base.add(sid)
        for kw in ["section", "heading", "chapter", "annex", "clause"]:
            base.add(kw)
        return base


class TopologyNeuralAdapter(NeuralConflictAdapter):
    """Neural: section-path prefix prepended to input for hierarchy-aware encoding."""
    canonical_name = "Topo-Neural"
    capabilities = frozenset({"structural", "multihop"})

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_metric_alignment", "missing_nn_backend"],
            "multihop": ["missing_metric_alignment", "missing_nn_backend"],
        }

    def _build_section_prefix(self, text: str, sections: list[dict] | None = None) -> str:
        if not sections:
            return text
        titles = [s.get("title", "").strip() for s in sections[:3] if s.get("title")]
        if titles:
            prefix = " > ".join(titles)
            return f"[Section Path: {prefix}] {text}"
        return text

    def evaluate_structural(self, case):
        from .structural_views import topology_view
        return super().evaluate_structural(topology_view(case, self.canonical_name))

    def evaluate_multihop(self, case):
        sections = case.get("trace_artifacts", {}).get("section_structure", [])
        modified = dict(case)
        if "trace_artifacts" in modified:
            modified["trace_artifacts"] = dict(modified["trace_artifacts"])
            ev = modified["trace_artifacts"].get("evidence_texts", {})
            enriched_ev = {k: self._build_section_prefix(v, sections) for k, v in ev.items()}
            modified["trace_artifacts"]["evidence_texts"] = enriched_ev
        result = super().evaluate_multihop(modified)
        details = dict(result.details)
        details["decision_trace"]["variant"] = "TOPO_HIERARCHY_PREFIX"
        return MethodResult(
            method_name=self.canonical_name,
            metrics=dict(result.metrics),
            details=details,
            real_status=result.real_status,
            claim_safe_status=result.claim_safe_status,
            claim_gaps=result.claim_gaps,
        )


class TopologyQwenAdapter(QwenPlusAdapter):
    """Direct prompting: structured serialization with heading paths and reference anchors."""
    canonical_name = "Topo-Qwen"
    capabilities = frozenset({"structural", "multihop"})

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_backend_trace"],
            "multihop": ["missing_backend_trace"],
        }

    def _structure_prompt(self, text: str) -> str:
        return (
            "Document with topology markers:\n"
            "---BEGIN DOCUMENT---\n"
            f"{text}\n"
            "---END DOCUMENT---\n"
            "When analyzing, consider section hierarchy, heading paths, "
            "and explicit cross-references between sections."
        )

    def evaluate_structural(self, case):
        from .structural_views import topology_view
        return super().evaluate_structural(topology_view(case, self.canonical_name))

    def evaluate_multihop(self, case):
        trace = case.get("trace_artifacts", {})
        doc_text = trace.get("document_text", "")
        structured_text = self._structure_prompt(doc_text)
        modified_trace = dict(trace)
        modified_trace["document_text"] = structured_text
        modified_trace["variant"] = "TOPO_STRUCTURED_SERIALIZATION"
        modified_case = dict(case)
        modified_case["trace_artifacts"] = modified_trace
        return super().evaluate_multihop(modified_case)


class TopologyRAGAdapter(RAGComplianceAdapter):
    """Same rule, candidates and verifier as Base; only evidence selection differs."""
    canonical_name = "Topo-RAG"
    structural_arm = "topo"
    capabilities = frozenset({"structural"})

