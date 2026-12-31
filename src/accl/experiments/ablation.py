import json
import re as _re

from .base import ExperimentBase
from .bridge import build_ablation_cases_from_annotations


class AblationExperiment(ExperimentBase):
    """Ablation Study: Dimensional Contribution.
    
    Creates 4 document variants per document:
      - Full:       H + L + R  (all dimensions preserved)
      - L-only:     L          (remove hierarchy markers AND cross-references)
      - L+H:        L + H      (remove cross-references only)
      - L+R:        L + R      (flatten hierarchy, keep cross-references)

    Where H = hierarchy (section/chapter/heading structure),
          L = linear text flow,
          R = cross-references (explicit/implicit "see Section X" etc.)
    """
    experiment_type = "ablation"

    _CROSSREF_PATTERN = _re.compile(
        r"(?i)\b(?:see|refer to|referenced in|as described in|per|pursuant to|in accordance with)"
        r"\s+(?:Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule)"
        r"\s+[\d]+[\.\-\d]*[A-Za-z]?"
        r"|\b(?:Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule)"
        r"\s+[\d]+[\.\-\d]*[A-Za-z]?"
        r"|\b(?:above|below|aforementioned|hereinabove|hereinafter)\b"
    )

    _HIERARCHY_PATTERN = _re.compile(
        r"(?i)\b(Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule|Heading|Subsection|Sub-clause)"
        r"\s+[\d]+[\.\-\d]*[A-Za-z]?"
        r"|\b(?:第\s*[一二三四五六七八九十百千万\d]+\s*(章|节|条|款|项|目))"
    )

    def build_cases(self) -> list[dict]:
        if self.run.params.get("real_dataset_mode"):
            return build_ablation_cases_from_annotations(
                dataset_root=self.run.dataset_root,
                document_limit=self.run.params.get("document_limit"),
            )
        document_path = self.run.dataset_root / "documents" / "document_alpha.json"
        if not document_path.exists():
            raise FileNotFoundError(f"Missing ablation source document: {document_path}")
        document = json.loads(document_path.read_text(encoding="utf-8"))
        return self._build_fixture_cases(document, document_path)

    def _build_fixture_cases(self, document: dict, document_path) -> list[dict]:
        full_input = {
            "document_text": document["document_text"],
            "rules": document.get("rules", []),
            "edges": document.get("edges", []),
        }
        text = document["document_text"]
        return [
            {
                "document_id": document["document_id"],
                "background_type": document["background_type"],
                "ablation_name": "Full",
                "full_input": full_input,
                "ablated_input": full_input,
                "target_rule_set": document.get("rules", []),
                "trace_artifacts": {"source_document": str(document_path)},
            },
            {
                "document_id": document["document_id"],
                "background_type": document["background_type"],
                "ablation_name": "L-only",
                "full_input": full_input,
                "ablated_input": {
                    **full_input,
                    "document_text": self._remove_hierarchy(self._remove_crossrefs(text)),
                    "edges": [],
                },
                "target_rule_set": document.get("rules", []),
                "trace_artifacts": {"source_document": str(document_path)},
            },
            {
                "document_id": document["document_id"],
                "background_type": document["background_type"],
                "ablation_name": "L+H",
                "full_input": full_input,
                "ablated_input": {
                    **full_input,
                    "document_text": self._remove_crossrefs(text),
                },
                "target_rule_set": document.get("rules", []),
                "trace_artifacts": {"source_document": str(document_path)},
            },
            {
                "document_id": document["document_id"],
                "background_type": document["background_type"],
                "ablation_name": "L+R",
                "full_input": full_input,
                "ablated_input": {
                    **full_input,
                    "document_text": self._remove_hierarchy(text),
                    "edges": [],
                },
                "target_rule_set": document.get("rules", []),
                "trace_artifacts": {"source_document": str(document_path)},
            },
        ]

    @classmethod
    def _remove_hierarchy(cls, text: str) -> str:
        """Remove hierarchy markers: section/chapter headings, keeping body text."""
        return cls._HIERARCHY_PATTERN.sub("", text)

    @classmethod
    def _remove_crossrefs(cls, text: str) -> str:
        """Remove cross-reference phrases (see Section X, as described in Chapter Y, etc.)."""
        return cls._CROSSREF_PATTERN.sub("[ref]", text)

    @staticmethod
    def _strip_text(d: dict, max_len: int = 200) -> dict:
        if isinstance(d, dict):
            return {k: (v[:max_len] if isinstance(v, str) and len(v) > max_len else AblationExperiment._strip_text(v, max_len)) for k, v in d.items()}
        if isinstance(d, list):
            return [AblationExperiment._strip_text(i, max_len) for i in d]
        return d

    def evaluate_case(self, adapter, case: dict) -> dict:
        result = adapter.evaluate_ablation(case)
        return {
            "experiment_type": self.experiment_type,
            "document_id": case["document_id"],
            "background_type": case["background_type"],
            "ablation_name": case["ablation_name"],
            "method": result.method_name,
            "real_status": result.real_status,
            "claim_safe_status": result.claim_safe_status,
            "claim_gaps": list(result.claim_gaps),
            "decision_artifacts": self._strip_text(result.details),
            **result.metrics,
        }
