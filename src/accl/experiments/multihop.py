import json

from accl.revision import evidence_pair
from .base import ExperimentBase


class MultihopExperiment(ExperimentBase):
    experiment_type = "multihop"

    def build_cases(self) -> list[dict]:
        path = self.run.dataset_root / "reviewed_pairs.jsonl"
        if not path.exists():
            raise ValueError("Provide reviewed_pairs.jsonl with paired source chapter indices")
        return [evidence_pair(json.loads(line)) for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()]

    @staticmethod
    def _strip_text(d: dict, max_len: int = 200) -> dict:
        if isinstance(d, dict):
            return {k: (v[:max_len] if isinstance(v, str) and len(v) > max_len else MultihopExperiment._strip_text(v, max_len)) for k, v in d.items()}
        if isinstance(d, list):
            return [MultihopExperiment._strip_text(i, max_len) for i in d]
        return d

    def evaluate_case(self, adapter, case: dict) -> dict:
        result = adapter.evaluate_multihop(case)
        trace = result.details.get("decision_trace", {})
        # For the span comparison use a shared binary endpoint, never legacy
        # partial credit or an invalid answer defaulting to a negative label.
        prediction = trace.get("pred_label")
        if "verifier_pred" in trace or "parsed_label" in trace:
            answer = trace.get("verdict_text", trace.get("response", ""))
            token = str(answer).strip().lower().replace("-", "_")
            prediction = {"compliant": True, "non_compliant": False}.get(token)
        valid = (isinstance(prediction, bool) and isinstance(case["true_label"], bool)
                 and bool(case["rule_text"].strip()))
        return {
            "experiment_type": self.experiment_type,
            "document_id": case.get("document_id"),
            "rule_id": case["rule_id"],
            "background_type": case["background_type"],
            "span": case["span"], "pair_id": case["pair_id"],
            "instance_id": case["instance_id"], "repeat": case["repeat"],
            "span_bucket": case.get("span_bucket"),
            "true_label": case["true_label"],
            "method": result.method_name,
            "real_status": result.real_status,
            "claim_safe_status": result.claim_safe_status,
            "claim_gaps": list(result.claim_gaps),
            "decision_artifacts": self._strip_text(result.details),
            **result.metrics,
            "verdict_valid": valid,
            "binary_correct": int(prediction == case["true_label"]) if valid else None,
        }
