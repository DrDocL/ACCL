"""NeuralConflict adapter -- sentence-transformers + trained MLP classifier for compliance checking.

Uses all-MiniLM-L6-v2 to encode document chunks and rule text.
When a trained classifier is available (70/15/15 split training),
replaces the zero-shot cosine similarity heuristic with the trained MLP.
"""
import numpy as np


import os
import re
from accl.methods.base import MethodAdapter, MethodResult
from accl.methods.dependencies import MethodDependencyReport

_MODEL_PATH = os.environ.get(
    "ACCL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
_encoder = None
_classifier = None
_classifier_available: bool | None = None


def _get_encoder():
    from sentence_transformers import SentenceTransformer
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(_MODEL_PATH)
    return _encoder


def _get_classifier():
    global _classifier, _classifier_available
    if _classifier_available is not None:
        return _classifier
    try:
        from accl.training.neural_conflict import load_classifier
        _classifier = load_classifier()
        _classifier_available = True
    except (FileNotFoundError, ImportError, ModuleNotFoundError):
        _classifier_available = False
        _classifier = None
    return _classifier


def _predict_compliance(doc_emb, rule_emb):
    clf = _get_classifier()
    if clf is not None:
        features = np.concatenate([doc_emb, rule_emb]).reshape(1, -1)
        proba = clf.predict_proba(features)[0]
        score = float(proba[1]) if len(proba) > 1 else float(proba[0])
        return score, True
    return float(np.dot(doc_emb, rule_emb)), False


class NeuralConflictAdapter(MethodAdapter):
    canonical_name = "NeuralConflict"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})
    is_mock = False

    @staticmethod
    def _require(case, *keys):
        for key in keys:
            if key not in case:
                raise KeyError(key)

    def describe_dependencies(self) -> MethodDependencyReport:
        clf = getattr(self, "classifier", None) or _get_classifier()
        deps = ("sentence-transformers", "all-MiniLM-L6-v2")
        if clf is not None:
            deps = deps + ("trained_mlp_classifier",)
        return MethodDependencyReport(
            method_name=self.method_name,
            dependencies=deps,
        )

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_metric_alignment"],
            "multihop": ["missing_metric_alignment"],
            "variant": ["missing_metric_alignment"],
            "ablation": ["missing_metric_alignment"],
        }

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        return _get_encoder().encode([text], normalize_embeddings=True)[0]

    @staticmethod
    def _similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        return float(np.dot(emb_a, emb_b))

    def evaluate_structural(self, case):
        from .rule_metrics import decision, eligible, result

        text = case["document_text"]
        sections = case.get("trace_artifacts", {}).get("section_structure", [])
        nodes = [s["node_id"] for s in sections]
        pieces = {s["node_id"]: text[s["char_start"]:s["char_end"]] for s in sections}
        if not nodes:
            nodes, pieces = ["document"], {"document": text}
        rows = []
        for r in eligible(case["rules"]):
            paths = case.get("topology_paths")
            cap = case.get("section_budget", 5 if paths else 3)
            if not isinstance(cap, int) or cap < 1:
                raise ValueError("Missing section budget")
            # Common text-only anchor; never look at gold evidence identifiers.
            from accl.utils.tokenization import tokenize_set
            query = tokenize_set(r["desc"])
            anchor = max(nodes, key=lambda n: len(query & tokenize_set(pieces[n])))
            nearby = sorted(nodes, key=lambda n: abs(nodes.index(n)-nodes.index(anchor)))
            bias, positions = {}, {}
            order = [anchor]
            if paths:
                for e in case["trace_artifacts"]["retained_links"]:
                    if anchor not in (e["source"], e["target"]):
                        continue
                    other = e["target"] if e["source"] == anchor else e["source"]
                    order.append(other)
                    if e["type"] == "reference":
                        bias[other] = float(e.get("specificity", 1.0))
                for n,path in paths.items():
                    siblings = [v for v in paths if paths[v][:-1] == path[:-1]]
                    positions[n] = len(path)-1, siblings.index(n)+1
            window = list(dict.fromkeys(order + nearby))[:cap]
            tokens = None
            if "token_limit" in case:
                from .token_budget import tokenizer
                tok = tokenizer(case.get("local_tokenizer"))
                tokens = sum(len(tok.encode(pieces[n], add_special_tokens=False)) for n in window)
                if tokens > case["token_limit"]:
                    raise ValueError("Section window exceeds shared token allowance")
            if case.get("shift_bias"):
                # Move bias inside the retained window, keeping content and selection fixed.
                if bias and len(window) < 2:
                    raise ValueError("Displacement requires two retained sections")
                mapped = {n:nodes[case["section_order"][i]] for i,n in enumerate(nodes)}
                if all(mapped[n] in window for n in window):
                    shift = mapped
                else:
                    ranked = sorted(window, key=lambda n: case["section_order"][nodes.index(n)])
                    shift = dict(zip(ranked, ranked[1:] + ranked[:1]))
                bias = {shift[n]: v for n,v in bias.items() if n in shift}
            pred, prob = self._classify_nodes(r["desc"], window, pieces, positions, bias)[:2]
            rows.append(decision(r, not pred, compliance_probability=prob, sections=len(window),
                                 selected=window, input_tokens=tokens, attention_bias=bias))
        return result(self, rows)

    def evaluate_multihop(self, case):
        self._require(case, "rule_text", "span", "true_label", "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        nodes = list(case["evidence_nodes"])
        if not nodes or len(set(nodes)) != len(nodes):
            raise ValueError("Expected distinct evidence node IDs")
        if not isinstance(case["rule_text"], str) or not case["rule_text"].strip():
            raise ValueError("Missing rule text")
        for node in nodes:
            if node not in evidence_texts:
                raise KeyError(f"Missing evidence text for node '{node}'")
            if not isinstance(evidence_texts[node], str) or not evidence_texts[node].strip():
                raise ValueError(f"Empty evidence text for node '{node}'")
        pred_label, probability, similarities = self._classify_nodes(case["rule_text"], nodes, evidence_texts)
        avg_similarity = sum(similarities) / len(similarities)
        match_ratio = sum(s >= avg_similarity for s in similarities) / len(nodes)
        from .span_distance import distances
        gap = distances(case, "", [], separate=True)
        if not isinstance(case["true_label"], (bool, np.bool_)):
            raise ValueError("Expected a binary ground-truth label")
        target_label = bool(case["true_label"])
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"gamma": float(pred_label == target_label), "trained": True},
            details={
                "decision_trace": {
                    "model": "all-MiniLM-L6-v2+MLP",
                    "decision_rule": "pooled_evidence_mlp_v1",
                    "threshold": 0.5,
                    "compliance_probability": probability,
                    "evidence_nodes": nodes, "distance": gap,
                    "node_similarities": [round(s, 4) for s in similarities],
                    "match_ratio": round(match_ratio, 4),
                    "avg_similarity": round(avg_similarity, 4),
                    "pred_label": pred_label,
                    "true_label": target_label,
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )

    def _classify_nodes(self, rule_text, nodes, evidence_texts, positions=None, bias=None, *, encoded=None):
        if len(set(nodes)) != len(nodes) or any(not evidence_texts[n].strip() for n in nodes):
            raise ValueError("Empty or duplicate section")
        classifier = getattr(self, "classifier", None) or _get_classifier()
        if classifier is None:
            raise RuntimeError("NeuralConflict span evaluation requires a frozen trained classifier")
        classes = list(classifier.classes_)
        if len(classes) != 2 or set(classes) != {0, 1}:
            raise ValueError("Expected both classifier classes: 0 and 1")

        rule_emb = self._embed(rule_text)
        vectors = np.stack([encoded[n] if encoded is not None else self._embed(evidence_texts[n]) for n in nodes])
        # Match the training layout [unit text vector; unit rule vector].
        # Pool the supplied nodes equally, before classifying, not their votes.
        if positions:
            for i, node in enumerate(nodes):
                depth, sibling = positions[node]
                phase = (depth+1) / (10000 ** (np.arange(vectors.shape[1])/vectors.shape[1]))
                vectors[i] += np.sin(phase) / (sibling * np.sqrt(vectors.shape[1]))
        if bias is not None:
            logits = vectors @ rule_emb + np.array([bias.get(n, 0.) for n in nodes])
            pooled = np.average(vectors, axis=0, weights=np.exp(logits-logits.max()))
        else:
            pooled = vectors.mean(axis=0)
        norm = np.linalg.norm(pooled)
        if (not np.isfinite(norm) or norm < 1e-8 or not np.isfinite(rule_emb).all()
                or np.linalg.norm(rule_emb) < 1e-8 or np.any(np.linalg.norm(vectors, axis=1) < 1e-8)):
            raise ValueError("Invalid embedding for evidence or rule")
        features = np.concatenate([pooled / norm, rule_emb]).reshape(1, -1)
        probs = np.asarray(classifier.predict_proba(features), dtype=float)
        if (probs.shape != (1, 2) or not np.isfinite(probs).all()
                or np.any((probs < 0) | (probs > 1)) or not np.isclose(probs.sum(), 1.0)):
            raise ValueError("Invalid binary classifier probabilities")
        probability = float(probs[0, classes.index(1)])
        pred_label = probability >= 0.5
        # The within-case match ratio is retained for old trace readers only.
        similarities = [self._similarity(rule_emb, v) for v in vectors]
        return pred_label, probability, similarities


    def evaluate_variant(self, case):
        from .wording import evaluate
        return evaluate(self, case)

    def evaluate_ablation(self, case):
        from .rule_metrics import ablation
        return ablation(self, case)
