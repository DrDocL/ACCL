import os
import re
from pathlib import Path

from accl.methods.base import MethodAdapter, MethodResult
from accl.methods.dependencies import MethodDependencyReport
from accl.methods.llm_backend import LLMBackend
from .token_budget import fit, tokenizer


class QwenBackend:
    def generate(self, messages: list[dict[str, str]], model_name: str) -> str:
        raise NotImplementedError


class DeterministicQwenBackend(QwenBackend):
    def generate(self, messages: list[dict[str, str]], model_name: str) -> str:
        joined = "\n".join(message["content"] for message in messages)
        lower = joined.lower()
        if "non-compliant" in lower or "exception" in lower or "section 6" in lower:
            return "non_compliant"
        if "\u4e0d\u5408\u89c4" in lower or "\u8fdd\u89c4" in lower or "\u8fdd\u6cd5" in lower:
            return "non_compliant"
        if "not applicable" in lower or "\u4e0d\u9002\u7528" in lower:
            return "not_applicable"
        return "compliant"


class RealQwenBackend(QwenBackend):
    def __init__(self, model_name: str | None = None, api_key: str | None = None):
        model_name = model_name or os.environ.get("ACCL_QWEN_MODEL", "qwen3.5-plus-2026-02-15")
        self._llm = LLMBackend(model_name=model_name, api_key=api_key)

    @property
    def is_available(self) -> bool:
        return self._llm.is_available

    def generate(self, messages: list[dict[str, str]], model_name: str) -> str:
        return self._llm.generate(
            messages,
            temperature=0.0,
            top_p=0.1, attempts=1,
            max_tokens=int(os.environ.get("ACCL_QWEN_MAX_OUTPUT_TOKENS", "4096")),
        )


class QwenPlusAdapter(MethodAdapter):
    canonical_name = "Qwen-Plus"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})
    context_limit = 1_000_000

    def __init__(self, backend: QwenBackend | None = None, model_name: str | None = None):
        """Create the disclosed hosted baseline or an explicitly injected test backend."""
        model_name = model_name or os.environ.get("ACCL_QWEN_MODEL", "qwen3.5-plus-2026-02-15")
        if backend is not None:
            self.backend = backend
        else:
            self.backend = RealQwenBackend(model_name=model_name)
        self.model_name = model_name

    @property
    def is_mock(self) -> bool:
        return not isinstance(self.backend, RealQwenBackend)

    @staticmethod
    def _require(case, *keys):
        for key in keys:
            if key not in case:
                raise KeyError(key)

    def prepare(self, case, rule, parts, prefix=""):
        def render(context):
            return [{"role": "system", "content": "You are a compliance auditor."},
                    {"role": "user", "content": f"Rule: {rule}\nContext: {prefix}{context}\nReturn compliant/non_compliant/not_applicable."}]
        if self.is_mock:
            return render("".join(parts)), {"test_backend": True}
        reserve = int(os.environ.get("ACCL_QWEN_MAX_OUTPUT_TOKENS", "4096"))
        if not 1 <= reserve <= 4096:
            raise ValueError("Invalid output allowance")
        limit = min(case.get("prompt_limit", self.context_limit), self.context_limit-reserve)
        return fit(parts, render, tokenizer(case.get("local_tokenizer")), limit)

    def describe_dependencies(self) -> MethodDependencyReport:
        return MethodDependencyReport(
            method_name=self.method_name,
            dependencies=("llm_backend", "prompt_templates", "response_parser"),
        )

    def describe_claim_safety(self) -> dict[str, list[str]]:
        base = ["missing_backend_trace"]
        if self.is_mock:
            base.append("mock_backend")
        return {
            "structural": ["requires_common_case_and_resource_audit"] + base,
            "multihop": base,
            "variant": ["missing_metric_alignment"] + base,
            "ablation": ["missing_metric_alignment"] + base,
        }

    @staticmethod
    def _parse_decision(response: str) -> str:
        normalized = response.strip().lower()
        if re.search(r"\bnon[_\s-]?compliant\b", normalized):
            return "non_compliant"
        if re.search(r"\bnot[_\s-]?applicable\b", normalized):
            return "not_applicable"
        if re.search(r"\bcompliant\b", normalized):
            return "compliant"
        return "not_applicable"

    def evaluate_structural(self, case):
        from .rule_metrics import decision, eligible, result

        rows = []
        for rule in eligible(case["rules"]):
            text = case["document_text"]
            sections = case.get("trace_artifacts", {}).get("section_structure", [])
            parts = case.get("prompt_sections") or [text[s["char_start"]:s["char_end"]] for s in sections]
            messages, log = self.prepare(case, rule["desc"], parts or [text], case.get("prefix", ""))
            response = self.backend.generate(messages, self.model_name)
            if not self.is_mock:
                log.update(requested_model=self.model_name, returned_model=self.backend._llm.returned_model)
            parsed = response.strip().lower().replace("-", "_")
            pred = {"compliant": False, "non_compliant": True}.get(parsed)
            rows.append(decision(rule, pred, response=response[:200], **log))
        return result(self, rows)

    def evaluate_multihop(self, case):
        self._require(case, "rule_text", "span", "true_label", "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        for node in case["evidence_nodes"]:
            if node not in evidence_texts:
                raise KeyError(f"Missing evidence text for Qwen multihop node '{node}'")
        parts = [f"Node {n}: {evidence_texts[n]}\n" for n in case["evidence_nodes"]]
        messages, log = self.prepare(case, case["rule_text"], parts)
        prompt = packed_context = messages[-1]["content"]
        response = self.backend.generate(messages, self.model_name)
        from .span_distance import distances
        blocks = [evidence_texts[n] for n in case["evidence_nodes"]]
        gap = distances(case, packed_context, blocks)
        if not self.is_mock:
            log.update(requested_model=self.model_name, returned_model=self.backend._llm.returned_model)
        label = response.strip().lower().replace("-", "_")
        pred_label = {"compliant": True, "non_compliant": False}.get(label)
        gamma = None if pred_label is None else float(pred_label == case["true_label"])
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"gamma": gamma},
            details={
                "decision_trace": {
                    "packing": log, "distance": gap,
                    "prompt": prompt[:500],
                    "response": response[:200],
                    "parsed_label": label,
                    "pred_label": pred_label,
                }
            },
            real_status="not_real" if self.is_mock else "real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_backend_trace",),
        )

    def evaluate_variant(self, case):
        from .wording import evaluate
        return evaluate(self, case)

    def evaluate_ablation(self, case):
        from .rule_metrics import ablation
        return ablation(self, case)
