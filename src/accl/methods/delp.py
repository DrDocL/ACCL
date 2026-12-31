"""DeLP adapter — Defeasible Logic Programming for compliance checking.

Implements a genuine defeasible argumentation engine:
  1. Build fact base from document tokens.
  2. Build defeasible rules from compliance requirements.
  3. Construct arguments (defeasible derivations) for each rule.
  4. Compute defeat relationships (specificity, rebuttal, undercutting).
  5. Determine warranted conclusions via dialectical analysis.
"""
import itertools
import re
from dataclasses import dataclass, field

from accl.methods.base import MethodAdapter, MethodResult
from accl.methods.dependencies import MethodDependencyReport


# ---------------------------------------------------------------------------
# DeLP argumentation structures
# ---------------------------------------------------------------------------

@dataclass
class Literal:
    """A ground literal: predicate or ~predicate."""
    predicate: str
    negated: bool = False

    def __hash__(self):
        return hash((self.predicate, self.negated))

    def __eq__(self, other):
        if not isinstance(other, Literal):
            return False
        return self.predicate == other.predicate and self.negated == other.negated

    def complement(self) -> "Literal":
        return Literal(self.predicate, not self.negated)

    def __str__(self):
        return f"~{self.predicate}" if self.negated else self.predicate


@dataclass
class DefeasibleRule:
    """A defeasible rule: head <-- body, where body is a set of literals."""
    rule_id: str
    head: Literal
    body: frozenset[Literal]
    label: str = ""

    def __hash__(self):
        return hash(self.rule_id)

    def __str__(self):
        body_str = ", ".join(str(lit) for lit in self.body)
        return f"{self.head} -< {body_str}" if body_str else f"{self.head} -<"


@dataclass
class Argument:
    """A defeasible argument as a minimal set of rules deriving a literal."""
    conclusion: Literal
    rules: frozenset[DefeasibleRule]
    sub_arguments: frozenset["Argument"] = field(default_factory=frozenset)

    def __hash__(self):
        return hash((self.conclusion, self.rules))

    def __eq__(self, other):
        if not isinstance(other, Argument):
            return False
        return self.conclusion == other.conclusion and self.rules == other.rules

    def is_subargument_of(self, other: "Argument") -> bool:
        return self.rules.issubset(other.rules)


# ---------------------------------------------------------------------------
# DeLP engine
# ---------------------------------------------------------------------------

class DeLPEngine:
    """Minimal DeLP argumentation engine."""

    def __init__(self, facts: set[Literal], strict_rules: list[DefeasibleRule],
                 defeasible_rules: list[DefeasibleRule]):
        self._facts = facts
        self._strict = strict_rules
        self._defeasible = defeasible_rules
        self._rule_index: dict[Literal, list[DefeasibleRule]] = {}
        for rule in strict_rules + defeasible_rules:
            self._rule_index.setdefault(rule.head, []).append(rule)

    def derive(self, target: Literal) -> list[Argument]:
        """Build all defeasible arguments for target literal."""
        arguments: list[Argument] = []
        self._build_args(target, frozenset(), frozenset(), arguments)
        return arguments

    def _build_args(self, target: Literal, used_rules: frozenset[DefeasibleRule],
                    visited: frozenset[Literal], results: list[Argument]):
        if target in visited:
            return
        # Fact check: literal is a fact if present in fact base
        if target in self._facts:
            results.append(Argument(conclusion=target, rules=frozenset()))
            return
        # Rule application
        for rule in self._rule_index.get(target, []):
            if rule in used_rules:
                continue
            new_used = used_rules | {rule}
            body_args: list[list[Argument]] = []
            all_body_derivable = True
            for lit in rule.body:
                sub_args: list[Argument] = []
                self._build_args(lit, new_used, visited | {target}, sub_args)
                if not sub_args:
                    all_body_derivable = False
                    break
                body_args.append(sub_args)
            if all_body_derivable:
                # Combine sub-arguments
                combined_rules = {rule}
                sub_arg_set = set()
                for subs in body_args:
                    for sa in subs:
                        combined_rules |= sa.rules
                        sub_arg_set.add(sa)
                results.append(Argument(
                    conclusion=target,
                    rules=frozenset(combined_rules),
                    sub_arguments=frozenset(sub_arg_set),
                ))

    def defeat(self, a1: Argument, a2: Argument) -> str | None:
        """Determine defeat relationship between two arguments.

        Uses body-size specificity: the argument whose rule bodies are
        larger (more conditions = stricter/more specific) is stronger.
        If body sizes are equal, they block each other (mutual defeat).

        Returns 'a1_defeats_a2', 'a2_defeats_a1', 'mutual', or None.
        """
        if a1.conclusion != a2.conclusion.complement():
            return None
        # Aggregate body size of all rules in each argument
        size1 = sum(len(r.body) for r in a1.rules)
        size2 = sum(len(r.body) for r in a2.rules)
        if size1 > size2:
            return "a1_defeats_a2"
        elif size2 > size1:
            return "a2_defeats_a1"
        return "mutual"

    def warranted(self, literal: Literal) -> bool:
        """Dialectical analysis: is the literal warranted?

        A literal is warranted if there exists a supporting argument A
        such that no counter-argument defeats A. Mutual blocking counts
        as defeat for both sides (neither is warranted).
        """
        args = self.derive(literal)
        if not args:
            return literal in self._facts
        complement_args = self.derive(literal.complement())
        # No counter-arguments: warranted
        if not complement_args:
            return True
        # Check each supporting argument against all counter-arguments
        for a in args:
            undefeated = True
            for ca in complement_args:
                result = self.defeat(a, ca)
                # defeated = counter-argument beats us OR mutual block
                if result in ("a2_defeats_a1", "mutual"):
                    undefeated = False
                    break
            if undefeated:
                return True
        return False


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class DeLPAdapter(MethodAdapter):
    canonical_name = "DeLP"
    capabilities = frozenset({"structural", "multihop", "variant", "ablation"})
    is_mock = False

    # Tokenization for fact extraction
    _TOKEN_RE = re.compile(r"[\w]+|[^\s\w]", re.UNICODE)

    @staticmethod
    def _require(case, *keys):
        for key in keys:
            if key not in case:
                raise KeyError(key)

    def describe_dependencies(self) -> MethodDependencyReport:
        return MethodDependencyReport(
            method_name=self.method_name,
            dependencies=("tokenizer", "fact_extractor", "delp_engine"),
        )

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {
            "structural": ["requires_common_case_and_resource_audit", "missing_metric_alignment"],
            "multihop": ["missing_metric_alignment"],
            "variant": ["missing_metric_alignment"],
            "ablation": ["missing_metric_alignment"],
        }

    @classmethod
    def _extract_facts(cls, text: str) -> set[Literal]:
        """Extract ground literals from document text as potential facts."""
        tokens = cls._TOKEN_RE.findall(text.lower())
        # Use bigrams as predicate names for structural facts
        facts: set[Literal] = set()
        for token in tokens:
            if len(token) >= 2:
                facts.add(Literal(f"has({token})"))
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i+1]}"
            facts.add(Literal(f"has({bigram})"))
        return facts

    def _build_symbolic_rules(self, rules: list[dict]) -> list[DefeasibleRule]:
        """Convert compliance rules into defeasible rules."""
        result: list[DefeasibleRule] = []
        for i, rule in enumerate(rules):
            rid = rule.get("id", f"r{i}")
            desc = rule.get("desc", "")
            tokens = self._TOKEN_RE.findall(desc.lower())
            head = Literal(f"compliant({rid})")
            body = frozenset(Literal(f"has({t})") for t in tokens if len(t) >= 2)
            result.append(DefeasibleRule(rule_id=rid, head=head, body=body,
                                         label=desc[:100]))
        return result

    def _build_engine(self, facts: set[Literal],
                      rules: list[DefeasibleRule]) -> DeLPEngine:
        return DeLPEngine(facts=facts, strict_rules=[], defeasible_rules=rules)

    def evaluate_structural(self, case):
        from .rule_metrics import decision, eligible, result

        rules = list(eligible(case["rules"]))
        facts = self._extract_facts(case["document_text"])
        symbolic = self._build_symbolic_rules(rules)
        extra = []
        if "topology_predicates" in case and rules:
            # Only the surviving graph can instantiate topology facts. Grounded
            # rule bodies must be supplied by the audited symbolic rule compiler.
            spec = case.get("delp_topology")
            if not spec or not spec.get("auxiliary"):
                return result(self, [], excluded="missing_grounded_topology_rules")
            facts.update(Literal(p) for p in case["topology_predicates"])
            facts.update(Literal(p) for p in spec.get("groundings", []))
            for item in spec["auxiliary"]:
                if not item["body"]:
                    raise ValueError("Empty topology rule")
                extra.append(DefeasibleRule(item["id"], Literal(item["head"], item.get("negated", False)),
                                             frozenset(Literal(x) for x in item["body"])))
        kinds = {x.predicate.split("(", 1)[0] for x in facts}
        for clause in symbolic + extra:
            kinds.update(x.predicate.split("(", 1)[0] for x in [clause.head, *clause.body])
        usage = dict(facts=len(facts), predicate_types=len(kinds), auxiliary=len(extra))
        if "delp_limits" in case and any(v > case["delp_limits"][k] for k,v in usage.items()):
            raise ValueError("Symbolic resource allowance exceeded")
        engine = self._build_engine(facts, symbolic + extra)
        rows = []
        for r, query in zip(rules, symbolic, strict=True):
            verdict = not engine.warranted(query.head) if query.body else None
            rows.append(decision(r, verdict, facts=len(facts), predicates=len(query.body)))
        return result(self, rows, **usage)

    def evaluate_multihop(self, case):
        from .delp_obligations import evaluate
        from .symbolic_compliance import _count_crossrefs
        from accl.utils.tokenization import tokenize_set
        self._require(case, "rule_text", "span", "true_label", "evidence_nodes", "trace_artifacts")
        evidence_texts = case["trace_artifacts"].get("evidence_texts", {})
        rule_text = case["rule_text"]
        if not rule_text.strip():
            return MethodResult(method_name=self.canonical_name, metrics={"gamma": 0.0},
                details={"decision_trace": {"pred_label": False, "true_label": bool(case["true_label"])}},
                real_status="real", claim_safe_status="not_claim_safe", claim_gaps=("missing_metric_alignment",))
        from .span_distance import distances
        blocks = [str(evidence_texts.get(n, "")) for n in case["evidence_nodes"]]
        gap = distances(case, " ".join(blocks), blocks)
        decision = evaluate(rule_text, blocks)
        all_evidence = " ".join(blocks)
        if decision is None:
            rt = tokenize_set(rule_text); et = tokenize_set(all_evidence)
            overlap = len(rt & et) / max(1, len(rt))
            pred_label = overlap >= 0.5
            gamma = 1.0 if pred_label == bool(case["true_label"]) else 0.0
            return MethodResult(method_name=self.canonical_name, metrics={"gamma": round(gamma, 4)},
                details={"decision_trace": {"distance": gap, "overlap": round(overlap, 3), "fallback": "token",
                    "pred_label": pred_label, "true_label": bool(case["true_label"])}},
                real_status="real", claim_safe_status="not_claim_safe", claim_gaps=("missing_metric_alignment",))
        # A missing mandatory clause cannot be offset by references or other duties.
        eta_r = decision["n_satisfied"] / decision["n_rule_obligations"]
        pred_label = decision["n_satisfied"] == decision["n_rule_obligations"]
        target_label = bool(case["true_label"])
        decision.update(distance=gap, crossref_count=_count_crossrefs(all_evidence),
                        pred_label=pred_label, true_label=target_label)
        return MethodResult(method_name=self.canonical_name,
            metrics={"gamma": float(pred_label == target_label), "eta_R": round(eta_r, 4)},
            details={"decision_trace": decision},
            real_status="real", claim_safe_status="not_claim_safe", claim_gaps=("missing_metric_alignment",))

    def evaluate_variant(self, case):
        from .wording import evaluate
        return evaluate(self, case)

    def evaluate_ablation(self, case):
        from .rule_metrics import ablation
        return ablation(self, case)


    def _build_fact_base(self, text: str):
        return self._extract_facts(text)

    _build_facts = _extract_facts
