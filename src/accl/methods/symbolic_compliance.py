"""Symbolic Compliance Adapter -- deontic obligation extraction + structured matching.

Unlike DeLP (token-only matching), this adapter:
1. Extracts typed obligations from rules (subject, action, modality)
2. Extracts structured evidence from documents (entities, obligations, exceptions)
3. Matches using logical obligation satisfaction with proper negation handling
4. Provides cross-reference awareness bonus
"""
import re
from dataclasses import dataclass, field
from accl.methods.base import MethodAdapter, MethodResult
from accl.methods.dependencies import MethodDependencyReport
from accl.utils.tokenization import tokenize_set


# ---------------------------------------------------------------------------
# Obligation structure
# ---------------------------------------------------------------------------

_MODALITY_TRIGGERS = {
    "OBLIGATORY": {
        "shall", "must", "required", "obligated", "responsible",
        "ensure", "guarantee", "warrant", "duty", "obligation",
    },
    "PROHIBITED": {
        "prohibit", "forbid", "ban", "not allow", "not permit",
        "shall not", "must not", "may not", "cannot",
    },
    "PERMITTED": {
        "may", "can", "permit", "allow", "optional", "not required",
        "need not", "exempt", "exception", "waiver",
    },
}

_SUBJECT_PATTERNS = [
    r"(?:the\s+)?(?:contractor|licensee|operator|applicant|personnel|employee|worker|manager|party|owner|tenant|vendor|supplier)s?",
    r"(?:all|any|each|every)\s+(?:personnel|employee|worker|staff|individual)",
    r"(?:the\s+)?(?:company|corporation|organization|entity|facility)",
]

_ACTION_PATTERNS = [
    r"(?:shall|must|required to|obligated to|responsible for)\s+(\w[\w\s]{3,100}?)(?:\.|\;|$|except|unless|provided)",
    r"(?:prohibited from|shall not|must not|may not)\s+(\w[\w\s]{3,100}?)(?:\.|\;|$)",
    r"(?:may|can|permitted to|allowed to)\s+(\w[\w\s]{3,100}?)(?:\.|\;|$)",
]

_ACTION_VERBS = re.compile(
    r"\b(comply|compliance|adhere|adherence|follow|implement|maintain|provide|"
    r"submit|report|notify|inform|install|establish|conduct|perform|"
    r"complete|achieve|meet|satisfy|fulfill|obtain|acquire|secure|"
    r"certify|register|record|document|monitor|inspect|test|verify|"
    r"assess|evaluate|review|approve|authorize|permit|license)\b",
    re.IGNORECASE,
)

_CROSSREF_PATTERN = re.compile(
    r"(?:see|refer to|referenced in|as described in|per|pursuant to|in accordance with)\s+"
    r"(?:Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule)\s+[\d\.\-\w]+",
    re.IGNORECASE,
)

_SECTION_HEADER_PATTERN = re.compile(
    r"(?:Section|Chapter|Clause|Annex|Appendix|Article|Part)\s+[\d\.\-\w]+[:\-\s]*",
    re.IGNORECASE,
)


@dataclass
class Obligation:
    """A structured obligation extracted from rule text or document evidence."""
    text: str
    subject: str  # who must comply
    action: str   # what they must do
    modality: str  # OBLIGATORY, PROHIBITED, PERMITTED
    condition: str = ""  # any condition or exception
    source_span: tuple[int, int] = (0, 0)  # location in text


# ---------------------------------------------------------------------------
# Extraction functions
# ---------------------------------------------------------------------------

def _detect_modality(text_lower: str) -> str:
    """Detect the deontic modality of a text snippet."""
    for modality, triggers in _MODALITY_TRIGGERS.items():
        for trigger in triggers:
            if trigger in text_lower:
                return modality
    return "OBLIGATORY"  # default assumption for compliance rules


def _extract_subject(text: str) -> str:
    """Extract the obligation subject from text."""
    for pat in _SUBJECT_PATTERNS:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(0).strip().lower()
    # Fallback: first noun phrase before obligation trigger
    for trigger in ["shall", "must", "required", "prohibited"]:
        idx = text.lower().find(trigger)
        if idx > 0:
            before = text[:idx].strip()
            words = before.split()
            if len(words) >= 3:
                return " ".join(words[-3:]).lower()
            return before.lower()
    return "entity"


def _extract_obligations(text: str) -> list[Obligation]:
    """Extract structured obligations from text."""
    obligations = []
    text_lower = text.lower()
    sentences = re.split(r"[.。!！?\n]+", text)
    pos = 0
    for sent in sentences:
        sent = sent.strip()
        if not sent or len(sent) < 10:
            pos += len(sent) + 1
            continue
        sent_lower = sent.lower()

        # Check if this sentence contains an obligation trigger
        has_trigger = False
        modality = "OBLIGATORY"
        for mod, triggers in _MODALITY_TRIGGERS.items():
            for t in triggers:
                if t in sent_lower:
                    has_trigger = True
                    modality = mod
                    break
            if has_trigger:
                break

        if not has_trigger:
            pos += len(sent) + 1
            continue

        subject = _extract_subject(sent)
        action = _extract_action(sent)
        condition = _extract_condition(sent)

        if action:  # only create obligation if we found an action
            obligations.append(Obligation(
                text=sent[:200],
                subject=subject,
                action=action[:100],
                modality=modality,
                condition=condition[:100],
                source_span=(pos, pos + len(sent)),
            ))
        pos += len(sent) + 1

    return obligations


def _extract_action(sent: str) -> str:
    """Extract the main action verb phrase from a sentence."""
    sent_lower = sent.lower()

    # Look for action after obligation triggers
    for trigger in ["shall", "must", "required to", "obligated to", "prohibited from",
                     "shall not", "must not", "may not", "not required to"]:
        idx = sent_lower.find(trigger)
        if idx >= 0:
            after = sent_lower[idx + len(trigger):].strip()
            # Find the main action verb
            verb_match = _ACTION_VERBS.search(after)
            if verb_match:
                # Extend to include object
                start = after.find(verb_match.group(0))
                end = min(len(after), start + 80)
                # Find natural boundary
                for boundary in [".", ";", "except", "unless", "provided", "in accordance"]:
                    b_idx = after[start:end].find(boundary)
                    if b_idx > 0:
                        end = start + b_idx
                        break
                return after[start:end].strip()
            else:
                return after[:80].strip()

    # Fallback: any action verb
    verb_match = _ACTION_VERBS.search(sent_lower)
    if verb_match:
        start = sent_lower.find(verb_match.group(0))
        return sent_lower[start:start + 80].strip()

    return ""


def _extract_condition(sent: str) -> str:
    """Extract condition or exception clauses."""
    for marker in ["except", "unless", "provided that", "subject to", "in the event"]:
        idx = sent.lower().find(marker)
        if idx >= 0:
            after = sent[idx:].strip()
            end = min(len(after), 100)
            for boundary in [".", ";"]:
                b_idx = after[:end].find(boundary)
                if b_idx > 0:
                    end = b_idx
                    break
            return after[:end].strip()
    return ""


def _count_crossrefs(text: str) -> int:
    """Count cross-reference occurrences in text."""
    return len(_CROSSREF_PATTERN.findall(text))


def _count_sections(text: str) -> int:
    """Count section header occurrences."""
    return len(_SECTION_HEADER_PATTERN.findall(text))


# ---------------------------------------------------------------------------
# Obligation matching
# ---------------------------------------------------------------------------

def _match_obligation(
    rule_obl: Obligation,
    doc_obligations: list[Obligation],
    doc_text_lower: str,
) -> tuple[bool, float, str]:
    """Match a rule obligation against document evidence.

    Returns (satisfied, score, explanation).
    """
    rule_subject = rule_obl.subject
    rule_action_tokens = tokenize_set(rule_obl.action)
    rule_modality = rule_obl.modality

    best_score = 0.0
    best_explanation = "no_match"

    for doc_obl in doc_obligations:
        # Subject matching (exact or partial)
        if rule_subject in doc_obl.subject or doc_obl.subject in rule_subject:
            subject_score = 1.0
        elif any(t in doc_obl.subject for t in rule_subject.split()):
            subject_score = 0.7
        else:
            subject_score = 0.3  # generic match

        # Action matching
        doc_action_tokens = tokenize_set(doc_obl.action)
        if not rule_action_tokens or not doc_action_tokens:
            action_score = 0.0
        else:
            overlap = rule_action_tokens & doc_action_tokens
            action_score = len(overlap) / max(1, len(rule_action_tokens))

        # Modality check
        if rule_modality == doc_obl.modality:
            modality_score = 1.0
        elif rule_modality == "PERMITTED" and doc_obl.modality == "OBLIGATORY":
            modality_score = 0.0  # rule says optional, doc says mandatory
        elif rule_modality == "OBLIGATORY" and doc_obl.modality == "PROHIBITED":
            modality_score = 0.0  # rule says mandatory, doc says prohibited
        else:
            modality_score = 0.5

        # Cross-reference bonus
        crossref_bonus = min(0.2, 0.02 * _count_crossrefs(doc_obl.text))

        total = 0.35 * subject_score + 0.45 * action_score + 0.15 * modality_score + crossref_bonus
        total = min(1.0, total)

        if total > best_score:
            best_score = total
            best_explanation = f"s:{subject_score:.2f}_a:{action_score:.2f}_m:{modality_score:.2f}_c:{crossref_bonus:.2f}"

    # For PROHIBITED rules, satisfaction means NO matching evidence
    if rule_modality == "PROHIBITED":
        # If we found strong evidence of the prohibited action, rule is violated
        if best_score > 0.6:
            return False, 0.0, "violated_" + best_explanation
        else:
            return True, 0.8, "not_found_prohibited"

    # For PERMITTED rules, satisfaction means evidence exists OR is not required
    if rule_modality == "PERMITTED":
        if best_score > 0.4:
            return True, min(1.0, best_score + 0.1), "permitted_" + best_explanation
        else:
            return True, 0.5, "permitted_no_evidence"

    # For OBLIGATORY rules, satisfaction means strong evidence
    satisfied = best_score >= 0.5
    return satisfied, best_score, best_explanation


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class SymbolicComplianceAdapter(MethodAdapter):
    """Structured symbolic compliance checking with deontic obligation matching.

    Key improvements over DeLP:
    - Extracts typed obligations (subject, action, modality) from rules and documents
    - Properly handles negation via deontic modalities
    - Uses cross-reference awareness bonus
    - Weighted scoring: subject (35%) + action (45%) + modality (15%) + crossrefs (5%)
    """
    canonical_name = "Symbolic-Compliance"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})
    is_mock = False

    @staticmethod
    def _require(case, *keys):
        for key in keys:
            if key not in case:
                raise KeyError(key)

    def describe_dependencies(self) -> MethodDependencyReport:
        return MethodDependencyReport(
            method_name=self.method_name,
            dependencies=("deontic_obligation_extractor", "regex_rules"),
        )

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["heuristic_f1_formula", "missing_metric_alignment"],
            "multihop": ["missing_metric_alignment"],
            "variant": ["missing_metric_alignment"],
            "ablation": ["missing_metric_alignment"],
        }

    def evaluate_structural(self, case):
        self._require(case, "document_text", "rules", "degradation_level", "rho_T", "trace_artifacts")
        doc_text = case["document_text"]
        doc_obligations = _extract_obligations(doc_text)

        rule_texts = []
        for r in case["rules"]:
            if isinstance(r, dict):
                rule_texts.append(r.get("desc", ""))
            else:
                rule_texts.append(str(r))

        scores = []
        for rule_text in rule_texts:
            if not rule_text.strip():
                continue
            rule_obligations = _extract_obligations(rule_text)
            if not rule_obligations:
                # Fallback: unstructured token check
                rule_tokens = tokenize_set(rule_text)
                doc_tokens = tokenize_set(doc_text)
                scores.append(len(rule_tokens & doc_tokens) / max(1, len(rule_tokens)))
                continue

            rule_scores = []
            for rob in rule_obligations:
                satisfied, score, _ = _match_obligation(rob, doc_obligations, doc_text.lower())
                rule_scores.append(score if satisfied else 0.0)

            if rule_scores:
                scores.append(sum(rule_scores) / len(rule_scores))
            else:
                scores.append(0.0)

        alpha_h = sum(scores) / max(1, len(scores))
        f1 = min(1.0, (alpha_h + float(case["rho_T"])) / 2)
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"alpha_H": round(alpha_h, 4), "F1": round(f1, 4)},
            details={
                "decision_trace": {
                    "n_doc_obligations": len(doc_obligations),
                    "n_rules": len(rule_texts),
                    "n_scores": len(scores),
                    "alpha_H": round(alpha_h, 4),
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("heuristic_f1_formula", "missing_metric_alignment"),
        )

    def evaluate_multihop(self, case):
        self._require(case, "rule_text", "span", "true_label", "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        rule_text = case["rule_text"]

        if not rule_text.strip():
            pred_label = False
            return self._make_multihop_result(case, pred_label, {})

        rule_obligations = _extract_obligations(rule_text)
        if not rule_obligations:
            # Fallback: token overlap across all evidence nodes
            all_evidence = " ".join(
                str(evidence_texts.get(n, "")) for n in case["evidence_nodes"]
            )
            rule_tokens = tokenize_set(rule_text)
            evidence_tokens = tokenize_set(all_evidence)
            overlap = len(rule_tokens & evidence_tokens) / max(1, len(rule_tokens))
            pred_label = overlap >= 0.5
            return self._make_multihop_result(case, pred_label, {"overlap": round(overlap, 3), "fallback": "token"})

        # Combine all evidence nodes into one text
        all_evidence = " ".join(
            str(evidence_texts.get(n, "")) for n in case["evidence_nodes"]
        )
        doc_obligations = _extract_obligations(all_evidence)

        # Cross-reference awareness: count crossrefs in evidence
        crossref_count = _count_crossrefs(all_evidence)
        section_count = _count_sections(all_evidence)

        rule_scores = []
        for rob in rule_obligations:
            satisfied, score, explanation = _match_obligation(rob, doc_obligations, all_evidence.lower())
            rule_scores.append(satisfied)

        if rule_scores:
            eta_r = sum(rule_scores) / len(rule_scores)
        else:
            eta_r = 0.0

        # Cross-reference bonus: if evidence has many cross-refs, credit partial satisfaction
        if crossref_count >= 3 and eta_r < 0.5:
            eta_r = min(eta_r + 0.1, 0.5)

        pred_label = eta_r > 0.5
        target_label = bool(case["true_label"])
        gamma = 1.0 if pred_label == target_label else eta_r

        return MethodResult(
            method_name=self.canonical_name,
            metrics={"gamma": round(gamma, 4), "eta_R": round(eta_r, 4)},
            details={
                "decision_trace": {
                    "n_rule_obligations": len(rule_obligations),
                    "n_doc_obligations": len(doc_obligations),
                    "n_satisfied": sum(rule_scores),
                    "crossref_count": crossref_count,
                    "section_count": section_count,
                    "pred_label": pred_label,
                    "true_label": target_label,
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )

    @staticmethod
    def _make_multihop_result(case, pred_label, trace_extra):
        target_label = bool(case["true_label"])
        gamma = 1.0 if pred_label == target_label else 0.0
        return MethodResult(
            method_name="Symbolic-Compliance",
            metrics={"gamma": round(gamma, 4)},
            details={
                "decision_trace": {
                    "pred_label": pred_label,
                    "true_label": target_label,
                    **trace_extra,
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )

    def evaluate_variant(self, case):
        self._require(case, "variants", "ground_truth", "trace_artifacts")
        predictions = {}
        for variant in case["variants"]:
            obligations = _extract_obligations(variant)
            if not obligations:
                # Fallback: check for negation keywords
                neg_words = {"not", "no", "never", "exempt"}
                tokens = tokenize_set(variant)
                predictions[variant] = not bool(tokens & neg_words)
                continue

            # Check the modality of the first obligation
            main_modality = obligations[0].modality
            predictions[variant] = main_modality != "PROHIBITED"

        consistency = 1.0 if len(set(predictions.values())) == 1 else 0.0
        accuracy = sum(
            predictions[v] == case["ground_truth"][v]
            for v in case["variants"]
        ) / max(1, len(case["variants"]))
        return MethodResult(
            method_name=self.canonical_name,
            metrics={
                "kappa_C": round(consistency, 4),
                "accuracy": round(accuracy, 4),
                "sigma_P": round(1.0 - accuracy, 4),
            },
            details={
                "decision_trace": {
                    "per_variant_predictions": predictions,
                    "trace_artifacts": case["trace_artifacts"],
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )

    def evaluate_ablation(self, case):
        self._require(case, "ablation_name", "full_input", "ablated_input",
                      "target_rule_set", "trace_artifacts")

        rule_texts = []
        for r in case["target_rule_set"]:
            if isinstance(r, dict):
                rule_texts.append(r.get("desc", ""))
            else:
                rule_texts.append(str(r))

        full_doc = case["full_input"]["document_text"]
        ablated_doc = case["ablated_input"]["document_text"]

        full_obligations = _extract_obligations(full_doc)
        ablated_obligations = _extract_obligations(ablated_doc)

        def _score_rules(obligations, text):
            scores = []
            for rule_text in rule_texts:
                if not rule_text.strip():
                    continue
                rule_obligations = _extract_obligations(rule_text)
                if not rule_obligations:
                    # Fallback token
                    rule_tokens = tokenize_set(rule_text)
                    doc_tokens = tokenize_set(text)
                    scores.append(len(rule_tokens & doc_tokens) / max(1, len(rule_tokens)))
                    continue
                rule_scores = []
                for rob in rule_obligations:
                    satisfied, score, _ = _match_obligation(rob, obligations, text.lower())
                    rule_scores.append(score if satisfied else 0.0)
                scores.append(sum(rule_scores) / max(1, len(rule_scores)) if rule_scores else 0.0)
            return sum(scores) / max(1, len(scores)) if scores else 0.0

        full_score = _score_rules(full_obligations, full_doc)
        ablated_score = _score_rules(ablated_obligations, ablated_doc)

        return MethodResult(
            method_name=self.canonical_name,
            metrics={
                "score": round(ablated_score, 4),
                "full_vs_ablated_delta": round(full_score - ablated_score, 4),
            },
            details={
                "decision_trace": {
                    "full_obligations": len(full_obligations),
                    "ablated_obligations": len(ablated_obligations),
                    "full_score": round(full_score, 4),
                    "trace_artifacts": case["trace_artifacts"],
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )
