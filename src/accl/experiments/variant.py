import json

from .base import ExperimentBase
from .bridge import build_variant_cases_from_annotations


class VariantExperiment(ExperimentBase):
    experiment_type = "variant"

    def build_cases(self) -> list[dict]:
        if self.run.params.get("real_dataset_mode"):
            return build_variant_cases_from_annotations(
                dataset_root=self.run.dataset_root,
                document_limit=self.run.params.get("document_limit"),
            )
        document_path = self.run.dataset_root / "documents" / "document_alpha.json"
        if not document_path.exists():
            raise FileNotFoundError(f"Missing variant source document: {document_path}")
        document = json.loads(document_path.read_text(encoding="utf-8"))
        return [
            {
                "group_id": "alpha_rule_1",
                "document_id": document["document_id"],
                "background_type": document["background_type"],
                "rule_id": "detail_rule_1",
                "fixture": True,
                "variants": ["The party shall comply.", "The party must comply."],
                "ground_truth": {"The party shall comply.": True, "The party must comply.": True},
                "trace_artifacts": {"fixed_evidence": document["document_text"]},
            }
        ]

    @staticmethod
    def _strip_text(d: dict, max_len: int = 200) -> dict:
        if isinstance(d, dict):
            return {k: (v[:max_len] if isinstance(v, str) and len(v) > max_len else VariantExperiment._strip_text(v, max_len)) for k, v in d.items()}
        if isinstance(d, list):
            return [VariantExperiment._strip_text(i, max_len) for i in d]
        return d

    def evaluate_case(self, adapter, case: dict) -> dict:
        result = adapter.evaluate_variant(case)
        return {
            "experiment_type": self.experiment_type,
            "group_id": case["group_id"],
            "source": case.get("source", "example"),
            "document_id": case["document_id"],
            "background_type": case["background_type"],
            "method": result.method_name,
            "real_status": result.real_status,
            "claim_safe_status": result.claim_safe_status,
            "claim_gaps": list(result.claim_gaps),
            "decision_artifacts": result.details,
            **result.metrics,
        }
