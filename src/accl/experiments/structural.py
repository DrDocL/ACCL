import json
from copy import deepcopy

from .base import ExperimentBase


class StructuralExperiment(ExperimentBase):
    experiment_type = "structural"
    degradation_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    def build_cases(self) -> list[dict]:
        if self.run.params.get("real_dataset_mode"):
            from accl.error_analysis.real_structural_bridge import build_structural_cases_for_category

            language = self.run.params["language"]
            category = self.run.params["category"]
            document_limit = int(self.run.params.get("document_limit", 20))
            cases = build_structural_cases_for_category(
                self.run.dataset_root, language=language, category=category, document_limit=document_limit
            )
            if not cases:
                raise ValueError(f"No structural cases generated for {language}/{category}")
            return cases

        document_path = self.run.dataset_root / "documents" / "document_alpha.json"
        if not document_path.exists():
            raise FileNotFoundError(document_path)

        document = json.loads(document_path.read_text(encoding="utf-8"))
        total_edges = len(document["edges"])
        cases = []
        for level in self.degradation_levels:
            retained_edges = max(0, total_edges - int(total_edges * level))
            retained_edge_list = deepcopy(document["edges"][:retained_edges])
            cases.append(
                {
                    "document_id": document["document_id"],
                    "background_type": document["background_type"],
                    "fixture": True,
                    "document_text": document["document_text"],
                    "rules": deepcopy(document["rules"]),
                    "degradation_level": level,
                    "rho_T": retained_edges / total_edges if total_edges else 1.0,
                    "trace_artifacts": {
                        "original_edges": deepcopy(document["edges"]),
                        "retained_edges": retained_edge_list,
                    },
                }
            )
        return cases

    @staticmethod
    def _strip_text(d: dict, max_len: int = 200) -> dict:
        if isinstance(d, dict):
            return {k: (v[:max_len] if isinstance(v, str) and len(v) > max_len else StructuralExperiment._strip_text(v, max_len)) for k, v in d.items()}
        if isinstance(d, list):
            return [StructuralExperiment._strip_text(i, max_len) for i in d]
        return d

    def evaluate_case(self, adapter, case: dict) -> dict:
        result = adapter.evaluate_structural(case)
        return {
            "experiment_type": self.experiment_type,
            "document_id": case["document_id"],
            "background_type": case["background_type"],
            "degradation_level": case["degradation_level"],
            "rho_T": case["rho_T"],
            "method": result.method_name,
            "real_status": "not_real" if case.get("fixture") else result.real_status,
            "claim_safe_status": result.claim_safe_status,
            "claim_gaps": list(result.claim_gaps),
            "decision_artifacts": self._strip_text(result.details),
            **result.metrics,
        }
