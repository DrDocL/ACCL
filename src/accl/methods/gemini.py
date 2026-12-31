"""Gemini 2.5 Pro adapter  -- uses OpenAI-compatible API."""
import os
from accl.methods.base import MethodAdapter, MethodResult
from accl.methods.llm_backend import LLMBackend
from accl.utils.tokenization import smart_truncate, split_sentences


class GeminiAdapter(MethodAdapter):
    """Gemini 2.5 Pro via LLM API  -- language-stratified sensitivity baseline.
    Shares prompt templates with QwenPlusAdapter for comparability.
    Hosted calls require explicit credentials.
    """
    canonical_name = "Gemini-2.5-Pro"
    capabilities = frozenset({"structural", "multihop"})

    def __init__(self):
        """Always use real API backend. No mock fallback allowed."""
        self._backend = LLMBackend(model_name=os.environ.get("ACCL_GEMINI_MODEL", "gemini-2.5-pro"))

    @property
    def is_mock(self) -> bool:
        return False

    def describe_dependencies(self):
        from accl.methods.dependencies import MethodDependencyReport
        return MethodDependencyReport(
            method_name=self.canonical_name,
            dependencies=("llm_api", "api_key"),
        )

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["heuristic_f1_formula", "no_api_key_fallback", "missing_metric_alignment"],
            "multihop": ["no_api_key_fallback", "missing_metric_alignment"],
        }

    @staticmethod
    def _require(case, *keys):
        for key in keys:
            if key not in case:
                raise KeyError(key)

    def _api_available(self):
        return self._backend.is_available

    def _build_structural_prompt(self, document_text: str, rules: list[dict], rho_T: float, retained_ratio: float) -> str:
        truncation_ratio = min(1.0, max(0.01, retained_ratio if retained_ratio < 1.0 else rho_T))
        truncated_len = max(1, int(len(document_text) * truncation_ratio))
        truncated = smart_truncate(document_text[:truncated_len], query="", max_chars=80000)
        rules_text = "\n".join(
            f"- Rule {r.get('id', i)}: {r.get('desc', '')}"
            for i, r in enumerate(rules)
        )
        return (
            f"You are a compliance checking system. Given a document and a set of structural "
            f"compliance rules, determine for each rule whether the document complies.\n\n"
            f"Rules:\n{rules_text}\n\n"
            f"Document:\n{truncated}\n\n"
            f"For each rule, respond with COMPLIANT or NON-COMPLIANT only."
        )

    def _build_multihop_prompt(self, rule_text: str, evidence_texts: dict[str, str]) -> str:
        evidence_blocks = "\n\n".join(
            f"[Evidence {node}]:\n{str(text)[:2000]}"
            for node, text in evidence_texts.items()
        )
        return (
            f"You are a compliance checking system. Determine whether the following rule "
            f"is satisfied based on the provided evidence.\n\n"
            f"Rule: {rule_text}\n\n"
            f"Evidence:\n{evidence_blocks}\n\n"
            f"Respond with COMPLIANT or NON-COMPLIANT only."
        )

    def _call_llm(self, prompt: str) -> str:
        return self._backend.generate([
            {"role": "system", "content": "You are a compliance auditor."},
            {"role": "user", "content": prompt},
        ])

    @staticmethod
    def _parse_verdict(text: str, default: bool = False) -> bool:
        text_upper = text.upper()
        if "COMPLIANT" in text_upper and "NON-COMPLIANT" not in text_upper:
            return True
        if "NON-COMPLIANT" in text_upper:
            return False
        return default

    def evaluate_structural(self, case):
        self._require(case, "document_text", "rules", "degradation_level", "rho_T", "trace_artifacts")
        trace = case.get("trace_artifacts", {})
        retained = trace.get("retained_edges", [])
        original = trace.get("original_edges", [])
        retained_ratio = len(retained) / max(1, len(original)) if original else case["rho_T"]
        prompt = self._build_structural_prompt(case["document_text"], case["rules"], case["rho_T"], retained_ratio)
        response = self._call_llm(prompt)
        verdict = self._parse_verdict(response)
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"predicted_label": verdict},
            details={
                "decision_trace": {
                    "prompt": prompt[:500],
                    "response": response[:200],
                    "parsed_verdict": verdict,
                    "has_api_key": self._api_available(),
                }
            },
            real_status="real" if self._api_available() else "not_real",
            claim_safe_status="claim_safe" if not self._api_available() else "not_claim_safe",
            claim_gaps=("no_api_key_fallback",) if not self._api_available() else ("heuristic_f1_formula", "missing_metric_alignment"),
        )

    def evaluate_multihop(self, case):
        self._require(case, "rule_text", "span", "true_label", "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        prompt = self._build_multihop_prompt(case["rule_text"], evidence_texts)
        response = self._call_llm(prompt)
        verdict = self._parse_verdict(response)
        pred_label = verdict
        gamma = 1.0 if pred_label == bool(case["true_label"]) else 0.0
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"gamma": round(gamma, 4), "pred_label": pred_label},
            details={
                "decision_trace": {
                    "prompt": prompt[:500],
                    "response": response[:200],
                    "parsed_verdict": verdict,
                    "pred_label": pred_label,
                    "has_api_key": self._api_available(),
                }
            },
            real_status="real" if self._api_available() else "not_real",
            claim_safe_status="claim_safe" if not self._api_available() else "not_claim_safe",
            claim_gaps=("no_api_key_fallback",) if not self._api_available() else ("missing_metric_alignment",),
        )
