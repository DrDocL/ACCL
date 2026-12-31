"""RAG-Compliance adapter  -- sentence-transformers retrieval + LLM verifier.

Uses all-MiniLM-L6-v2 for dense retrieval and Qwen-Plus as downstream verifier.
"""
import os

import numpy as np


from accl.methods.base import MethodAdapter, MethodResult
from accl.methods.dependencies import MethodDependencyReport
from accl.methods.llm_backend import LLMBackend

_scorer = None
_scorer_available: bool | None = None


def _get_scorer():
    global _scorer, _scorer_available
    if _scorer_available is not None:
        return _scorer
    try:
        from accl.training.rag_compliance import load_scorer
        _scorer = load_scorer()
        _scorer_available = True
    except (FileNotFoundError, ImportError, ModuleNotFoundError):
        _scorer_available = False
        _scorer = None
    return _scorer


def _score_chunk(chunk_emb, rule_emb):
    scorer = _get_scorer()
    if scorer is not None:
        import numpy as np
        features = np.concatenate([chunk_emb, rule_emb]).reshape(1, -1)
        proba = scorer.predict_proba(features)[0]
        return float(proba[1]) if len(proba) > 1 else float(proba[0]), True
    import numpy as np
    return float(np.dot(chunk_emb, rule_emb)), False

_MODEL_PATH = os.environ.get(
    "ACCL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
_encoder = None


def _get_encoder():
    from sentence_transformers import SentenceTransformer
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(_MODEL_PATH)
    return _encoder


class RAGComplianceAdapter(MethodAdapter):
    canonical_name = "RAG-Compliance"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})
    is_mock = False
    _CHUNK_TOKENS = 512
    _CHUNK_OVERLAP = 64
    _TOP_K = 5

    def __init__(self):
        self._verifier = LLMBackend(
            model_name=os.environ.get("ACCL_QWEN_MODEL", "qwen3.5-plus-2026-02-15")
        )

    @staticmethod
    def _require(case, *keys):
        for key in keys:
            if key not in case:
                raise KeyError(key)

    @property
    def is_verifier_available(self) -> bool:
        return self._verifier.is_available

    def describe_dependencies(self) -> MethodDependencyReport:
        deps = ("sentence-transformers", "all-MiniLM-L6-v2", "llm_api")
        if _get_scorer() is not None:
            deps = deps + ("trained_mlp_scorer",)
        return MethodDependencyReport(
            method_name=self.method_name,
            dependencies=deps,
        )

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit"],
            "multihop": ["missing_metric_alignment"],
            "variant": ["missing_metric_alignment"],
            "ablation": ["missing_metric_alignment"],
        }

    @staticmethod
    def _embed(texts: list[str]) -> np.ndarray:
        return _get_encoder().encode(texts, normalize_embeddings=True)

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    @classmethod
    def _chunk_document(cls, document_text, path=None):
        from .token_budget import chunks, tokenizer
        return list(chunks(document_text, tokenizer(path), cls._CHUNK_TOKENS, cls._CHUNK_OVERLAP))

    def _retrieve(self, query: str, document_text: str, top_k: int | None = None) -> list[dict]:
        chunks = [chunk for chunk in self._chunk_document(document_text) if len(chunk) > 20]
        if not chunks:
            chunks = [document_text]
        top_k = top_k or self._TOP_K
        query_emb = self._embed([query])[0]
        chunk_embs = self._embed(chunks)
        scores = []
        for i in range(len(chunks)):
            score, trained = _score_chunk(chunk_embs[i], query_emb)
            scores.append((score, trained, i, chunks[i]))
        scores.sort(reverse=True)
        return [
            {
                "segment_index": i,
                "segment_text": text,
                "score": round(s, 4),
                "trained_scorer": trained,
            }
            for s, trained, i, text in scores[:top_k]
        ]

    @staticmethod
    def _verification_messages(rule_text, compact_evidence):
        prompt = (
            f"You are a compliance auditor. Given a rule and retrieved evidence, "
            f"determine whether the evidence supports compliance.\n\n"
            f"Rule: {rule_text}\n\n"
            f"Retrieved Evidence:\n{compact_evidence}\n\n"
            f"Answer with COMPLIANT or NON-COMPLIANT only."
        )
        return [
            {"role": "system", "content": "You are a compliance auditor."},
            {"role": "user", "content": prompt},
        ]

    def _llm_verify(self, rule_text: str, evidence: str, *, frozen=False) -> str:
        if not frozen or not evidence.strip():
            raise ValueError("Provide a frozen evidence block")
        compact = evidence
        return self._verifier.generate(self._verification_messages(rule_text, compact),
                                       temperature=0.0, top_p=0.1, max_tokens=4096, attempts=1)

    @staticmethod
    def _parse_verdict(text):
        from .wording import binary
        return binary(text)

    structural_arm = "base"

    def _score_packets(self, rule_text, texts):
        query = self._embed([rule_text])[0]
        return [_score_chunk(emb, query)[0] for emb in self._embed(texts)]

    def _verify_packets(self, query, evidence, cfg):
        from time import perf_counter
        from .token_budget import prompt_length, tokenizer

        path = cfg["local_tokenizer"]
        if not path:
            raise ValueError("A local verifier tokenizer is required")
        tok = tokenizer(path)
        messages = self._verification_messages(query, evidence)
        tokens = len(tok.encode(evidence, add_special_tokens=False))
        total = prompt_length(tok, messages)
        log = dict(evidence_tokens=tokens, prompt_tokens=total, calls=0, verifier_ms=0.0,
                   evidence_limit=cfg["evidence_limit"], prompt_limit=cfg["prompt_limit"])
        if tokens > cfg["evidence_limit"] or total > cfg["prompt_limit"]:
            return "", dict(log, status="over_budget")
        start = perf_counter()
        log["calls"] = 1
        try:
            reply = self._verifier.generate(messages, temperature=0.0, top_p=0.1,
                                            max_tokens=4096, attempts=1)
        except RuntimeError:
            reply = ""
        log["verifier_ms"] = 1000 * (perf_counter() - start)
        log["status"] = "valid" if reply.strip().upper() in {"COMPLIANT", "NON-COMPLIANT"} else "invalid"
        log.update(tokenizer=path, requested_model=self._verifier._model,
                   returned_model=self._verifier.returned_model)
        return reply, log

    def structural_comparison(self, case, arms=("base", "topo", "displaced")):
        from accl.methods.rag_structure import evaluate

        path = case["rag_protocol"]["local_tokenizer"]
        return evaluate(case, arms, lambda t: self._chunk_document(t, path),
                        self._score_packets, self._verify_packets)

    def evaluate_structural(self, case):
        if "rag_protocol" not in case or "retained_links" not in case.get("trace_artifacts", {}):
            return MethodResult(method_name=self.canonical_name, metrics={"F1": None, "valid_rules": 0},
                                claim_gaps=("missing_structural_protocol_or_typed_links",))
        record = self.structural_comparison(case, (self.structural_arm,))[self.structural_arm]
        return MethodResult(method_name=self.canonical_name, metrics=record["metrics"],
                            details={"decision_trace": record}, real_status="real" if record["common_ids"] else "not_real",
                            claim_gaps=("requires_common_case_and_resource_audit",))

    def evaluate_multihop(self, case):
        self._require(case, "rule_id", "rule_text", "span", "true_label",
                      "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        requested = list(case["evidence_nodes"])
        # Rank the recorded candidate pool independently of the two reference IDs.
        candidates = case["trace_artifacts"]["retrieval_candidates"]
        if not candidates or any(not t.strip() for t in candidates.values()):
            raise ValueError("Supply the original retrieval pool with nonempty passage texts")
        ids = list(candidates)
        scores = self._score_packets(case["rule_text"], list(candidates.values()))
        ranked = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
        retrieved_nodes = [ids[i] for i in ranked[:self._TOP_K]]
        retrieval_success = set(requested).issubset(retrieved_nodes)
        evidence_concat = "\n\n".join(f"[{n}]: {candidates[n]}" for n in retrieved_nodes)
        from .span_distance import distances
        compact = evidence_concat
        blocks = [evidence_texts[n] for n in retrieved_nodes if n in requested]
        if "rag_protocol" in case:
            verdict_text, budget = self._verify_packets(case["rule_text"], compact, case["rag_protocol"])
        else:
            verdict_text, budget = self._llm_verify(case["rule_text"], compact, frozen=True), {}
        gap = distances(case, compact, blocks) if retrieval_success else {"status": "missing_node"}
        verifier_pred = {"COMPLIANT": True, "NON-COMPLIANT": False}.get(verdict_text.strip().upper())
        gamma = None if verifier_pred is None else float(verifier_pred == case["true_label"])
        if budget.get("status") == "over_budget":
            gap = dict(status="over_budget", packed_char_gap=None, packed_token_gap=None)
        delivered = gap.get("packed_char_gap") is not None
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"gamma": gamma, "eps_ret": float(not retrieval_success),
                     "eps_rea": None if not delivered or gamma is None else 1.0 - gamma},
            details={
                "decision_trace": {
                    "distance": gap,
                    "retrieval_model": _MODEL_PATH + ("+MLP" if _get_scorer() is not None else ""),
                    "verifier_model": self._verifier._model, "packing": budget,
                    "retrieved_nodes": retrieved_nodes,
                    "retrieval_success": retrieval_success, "evidence_delivered": delivered,
                    "verifier_pred": verifier_pred,
                    "verdict_text": verdict_text[:200],
                    "true_label": case["true_label"],
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )

    def evaluate_variant(self, case):
        from .wording import evaluate
        return evaluate(self, case)

    def evaluate_ablation(self, case):
        from .rule_metrics import ablation
        return ablation(self, case)
