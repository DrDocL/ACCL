"""DeLP symbolic sensitivity adapters: S2 (hierarchy-preserving) and S3 (ontology-enhanced)."""
import re
from accl.methods.delp import DeLPAdapter
from accl.utils.tokenization import tokenize_set


_HIERARCHY_KEYWORDS = ["section", "chapter", "heading", "parent", "hierarchy", "annex", "clause"]
_ONTOLOGY_KEYWORDS = ["obligat", "except", "satisf", "requir", "permit", "prohibit"]
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "do", "does", "did", "will", "would",
    "shall", "should", "may", "might", "can", "could", "must",
    "to", "of", "in", "on", "at", "by", "for", "with", "from",
    "and", "or", "but", "not", "no", "nor",
})


def _content_tokens(tokens: set[str]) -> set[str]:
    return {t for t in tokens if t not in _STOP_WORDS}


def _match_any_keyword(token: str, keywords: list[str]) -> bool:
    return any(token.startswith(kw) for kw in keywords)


def _classify_rules(symbolic_rules: list) -> dict[str, list]:
    structural = []
    obligation = []
    content = []
    for rule_obj in symbolic_rules:
        tokens = set(str(lit) for lit in rule_obj.body)
        if any(_match_any_keyword(t, _HIERARCHY_KEYWORDS) for t in tokens):
            structural.append(rule_obj)
        elif any(_match_any_keyword(t, _ONTOLOGY_KEYWORDS) for t in tokens):
            obligation.append(rule_obj)
        else:
            content.append(rule_obj)
    return {"structural": structural, "obligation": obligation, "content": content}


class DeLPHierarchyAdapter(DeLPAdapter):
    """S2: Hierarchy and cross-reference encoding.

    Extends chunk-local fact construction with typed section, heading,
    parent-child, and reference-link relations.
    Its structural matcher also handles hierarchy terms explicitly; it is
    not an ablation of a single relation type.
    """
    canonical_name = "DeLP-Hierarchy"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})

    @staticmethod
    def _sanitize_symbol(raw: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_") or "_"

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_metric_alignment"],
            "multihop": ["missing_metric_alignment"],
            "variant": ["missing_metric_alignment"],
            "ablation": ["missing_metric_alignment"],
        }

    @staticmethod
    def _decompose_tokens(composite: str) -> set[str]:
        """Split a sanitized composite token into individual word tokens for matching."""
        return set(composite.split("_")) - {""}

    def _build_hierarchy_facts(self, text: str, sections: list[dict] | None = None) -> set[str]:
        base_facts = tokenize_set(text)
        if not sections:
            return base_facts
        hierarchy_facts: set[str] = set(base_facts)
        for sec in sections:
            sec_id = self._sanitize_symbol(sec.get("id", ""))
            sec_title = self._sanitize_symbol(sec.get("title", ""))
            if sec_id:
                composite = f"section_{sec_id}"
                hierarchy_facts.add(composite)
                hierarchy_facts |= self._decompose_tokens(composite)
                if sec_title:
                    composite = f"heading_{sec_id}_{sec_title}"
                    hierarchy_facts.add(composite)
                    hierarchy_facts |= self._decompose_tokens(composite)
                else:
                    hierarchy_facts.add(f"heading_{sec_id}")
            parent = sec.get("parent")
            if parent and sec_id:
                p_id = self._sanitize_symbol(str(parent))
                composite = f"parent_{p_id}_to_{sec_id}"
                hierarchy_facts.add(composite)
                hierarchy_facts |= self._decompose_tokens(composite)
            for ref in sec.get("references", []):
                r_id = self._sanitize_symbol(str(ref))
                composite = f"references_{sec_id}_to_{r_id}"
                hierarchy_facts.add(composite)
                hierarchy_facts |= self._decompose_tokens(composite)
        return hierarchy_facts

    def _build_fact_base(self, text: str) -> set[str]:
        return tokenize_set(text)

    def evaluate_structural(self, case):
        sections = case.get("trace_artifacts", {}).get("section_structure", [])
        fact_base = self._build_hierarchy_facts(case["document_text"], sections)
        return self._evaluate_structural_with_facts(case, fact_base, variant="S2")

    def evaluate_multihop(self, case):
        sections = case.get("trace_artifacts", {}).get("section_structure", [])
        fact_base = self._build_hierarchy_facts(
            case["trace_artifacts"].get("document_text", ""), sections
        )
        return self._evaluate_multihop_with_facts(case, fact_base, variant="S2")

    def evaluate_variant(self, case):
        return super().evaluate_variant(case)

    def evaluate_ablation(self, case):
        return super().evaluate_ablation(case)

    def _evaluate_structural_with_facts(self, case, fact_base, variant="S2"):
        from .rule_metrics import eligible, decision, result
        inputs = list(eligible(case["rules"]))
        symbolic_rules = self._build_symbolic_rules(inputs)
        all_facts = tokenize_set(case["document_text"]) | fact_base

        classified = _classify_rules(symbolic_rules)
        rule_type_trace = {}

        def _flat_match(rule) -> bool:
            return _content_tokens(set(set(str(lit) for lit in rule.body))).issubset(all_facts)

        def _hierarchy_match(rule) -> bool:
            content = _content_tokens(set(set(str(lit) for lit in rule.body)))
            hier_in_rule = {t for t in content if _match_any_keyword(t, _HIERARCHY_KEYWORDS)}
            if not hier_in_rule:
                return content.issubset(all_facts)
            has_hier = any("section_" in t or "heading_" in t or "parent_" in t for t in all_facts)
            if not has_hier:
                return False
            remaining = content - hier_in_rule
            return not remaining or remaining.issubset(all_facts)

        mapped_rules = []
        for rtype, rules in classified.items():
            matched = []
            for rule in rules:
                if rtype == "structural" and variant == "S2":
                    ok = _hierarchy_match(rule)
                else:
                    ok = _flat_match(rule)
                matched.append(ok)
                if ok:
                    mapped_rules.append(rule)
            rule_type_trace[rtype] = {
                "count": len(rules),
                "matched": sum(matched),
            }

        ids = {r.rule_id for r in mapped_rules}
        rows = [decision(r, r["id"] not in ids) for r in inputs]
        return result(self, rows, rule_type_matches=rule_type_trace, variant=variant)

    def _evaluate_multihop_with_facts(self, case, fact_base, variant="S2"):
        from accl.methods.base import MethodResult
        self._require(case, "rule_text", "span", "true_label", "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        for node in case["evidence_nodes"]:
            if node not in evidence_texts:
                raise KeyError(f"Missing evidence text for DeLP-Hierarchy multihop node '{node}'")
        rule_tokens = tokenize_set(case["rule_text"])
        connectivity_trace = []
        matched_nodes = []
        for node in case["evidence_nodes"]:
            evidence_tokens = tokenize_set(evidence_texts[node]) | fact_base
            coverage = len(rule_tokens & evidence_tokens) / max(1, len(rule_tokens))
            matched = coverage > 0.3
            connectivity_trace.append({
                "node": node, "facts": sorted(evidence_tokens),
                "coverage": round(coverage, 4), "matched": matched
            })
            if matched:
                matched_nodes.append(node)
        eta_r = len(matched_nodes) / max(1, len(case["evidence_nodes"]))
        pred_label = eta_r > 0.5
        gamma = 1.0 if pred_label == bool(case["true_label"]) else eta_r
        return MethodResult(
            method_name=self.canonical_name,
            metrics={"gamma": round(gamma, 4), "eta_R": round(eta_r, 4)},
            details={
                "decision_trace": {
                    "connectivity_trace": connectivity_trace,
                    "matched_nodes": matched_nodes,
                    "hierarchy_facts": sorted(fact_base),
                    "pred_label": pred_label,
                    "variant": f"{variant}_HIERARCHY",
                }
            },
            real_status="real",
            claim_safe_status="not_claim_safe",
            claim_gaps=("missing_metric_alignment",),
        )


class DeLPOntologyAdapter(DeLPHierarchyAdapter):
    """S3: Recursive hierarchy encoding + lightweight ontology.

    Extends hierarchy facts with typed entity relations:
    type(X, section), obligates(Y, Z), excepts(E, C), satisfies_by(X, M).
    Structural rules get hierarchy-coverage bonus; obligation rules
    additionally get ontology-coverage bonus.
    """
    canonical_name = "DeLP-Ontology"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_metric_alignment"],
            "multihop": ["missing_metric_alignment"],
            "variant": ["missing_metric_alignment"],
            "ablation": ["missing_metric_alignment"],
        }

    def _build_ontology_facts(self, text: str, sections: list[dict] | None = None) -> set[str]:
        hierarchy_facts = super()._build_hierarchy_facts(text, sections)
        if not sections:
            return hierarchy_facts
        ontology_facts: set[str] = set(hierarchy_facts)
        for sec in sections:
            sec_id = self._sanitize_symbol(sec.get("id", ""))
            sec_type = self._sanitize_symbol(sec.get("type", "section"))
            if sec_id:
                composite = f"type_{sec_id}_{sec_type}"
                ontology_facts.add(composite)
                ontology_facts |= self._decompose_tokens(composite)
            for obl in sec.get("obligations", []):
                o_id = self._sanitize_symbol(str(obl))
                composite = f"obligates_{sec_id}_to_{o_id}"
                ontology_facts.add(composite)
                ontology_facts |= self._decompose_tokens(composite)
            for exc in sec.get("exceptions", []):
                e_id = self._sanitize_symbol(str(exc))
                composite = f"excepts_{e_id}_from_{sec_id}"
                ontology_facts.add(composite)
                ontology_facts |= self._decompose_tokens(composite)
            for sat in sec.get("satisfied_by", []):
                s_id = self._sanitize_symbol(str(sat))
                composite = f"satisfies_{sec_id}_via_{s_id}"
                ontology_facts.add(composite)
                ontology_facts |= self._decompose_tokens(composite)
        return ontology_facts

    def evaluate_structural(self, case):
        sections = case.get("trace_artifacts", {}).get("section_structure", [])
        fact_base = self._build_ontology_facts(case["document_text"], sections)
        return self._evaluate_structural_with_facts(case, fact_base, variant="S3")

    def evaluate_multihop(self, case):
        sections = case.get("trace_artifacts", {}).get("section_structure", [])
        fact_base = self._build_ontology_facts(
            case["trace_artifacts"].get("document_text", ""), sections
        )
        return self._evaluate_multihop_with_facts(case, fact_base, variant="S3")

    def _evaluate_structural_with_facts(self, case, fact_base, variant="S3"):
        from .rule_metrics import eligible, decision, result
        inputs = list(eligible(case["rules"]))
        symbolic_rules = self._build_symbolic_rules(inputs)
        all_facts = tokenize_set(case["document_text"]) | fact_base

        classified = _classify_rules(symbolic_rules)
        rule_type_trace = {}

        def _flat_match(rule) -> bool:
            return _content_tokens(set(set(str(lit) for lit in rule.body))).issubset(all_facts)

        def _hierarchy_match(rule) -> bool:
            content = _content_tokens(set(set(str(lit) for lit in rule.body)))
            hier_in_rule = {t for t in content if _match_any_keyword(t, _HIERARCHY_KEYWORDS)}
            if not hier_in_rule:
                return content.issubset(all_facts)
            has_hier = any("section_" in t or "heading_" in t or "parent_" in t for t in all_facts)
            if not has_hier:
                return False
            remaining = content - hier_in_rule
            return not remaining or remaining.issubset(all_facts)

        def _ontology_match(rule) -> bool:
            content = _content_tokens(set(set(str(lit) for lit in rule.body)))
            onto_in_rule = {t for t in content if _match_any_keyword(t, _ONTOLOGY_KEYWORDS)}
            if not onto_in_rule:
                return content.issubset(all_facts)
            has_onto = any("obligates_" in t or "excepts_" in t or "satisfies_" in t for t in all_facts)
            if not has_onto:
                return False
            remaining = content - onto_in_rule
            return not remaining or remaining.issubset(all_facts)

        mapped_rules = []
        for rtype, rules in classified.items():
            matched = []
            for rule in rules:
                if rtype == "structural":
                    ok = _hierarchy_match(rule)
                elif rtype == "obligation":
                    ok = _ontology_match(rule)
                else:
                    ok = _flat_match(rule)
                matched.append(ok)
                if ok:
                    mapped_rules.append(rule)
            rule_type_trace[rtype] = {
                "count": len(rules),
                "matched": sum(matched),
            }

        ids = {r.rule_id for r in mapped_rules}
        rows = [decision(r, r["id"] not in ids) for r in inputs]
        return result(self, rows, rule_type_matches=rule_type_trace, variant=variant)


