"""Explicit English duties for DeLP span checks only; never infer from the label."""
from dataclasses import dataclass
import re

# Longest negative forms take precedence. A quoted modal is a mention, not a duty.
_MODAL = re.compile(
    r"""(?<!["'“‘])\b(?:not\s+required\s+to|need\s+not|"""
    r"""(?:must|shall|may|can)\s+not|cannot|prohibited\s+from|"""
    r"""(?:required|obligated|permitted)\s+to|shall|must|may)\b(?!["'”’])""", re.I)
_EXAMPLE = re.compile(r"\b(?:examples?|e\.g\.)\s*:", re.I)
_CLAUSE = re.compile(r"[^.!?;\n。！？；]+")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""a an the of for in under by on as to and or with from that this these
    those it its their be been is are was were has have had all each every any at such
    only also both into than then so you hereby duly""".split())
# Only common auxiliary/inflection variants, no document-specific vocabulary.
_FORMS = {"submitted": "submit", "submitting": "submit", "provided": "provide",
          "filed": "file", "filing": "file", "made": "make", "paid": "pay"}


def _terms(text):
    for token in _WORD.findall(text.lower()):
        if token not in _STOP:
            if len(token) > 4 and token.endswith("ies"):
                token = token[:-3] + "y"
            elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "is", "us")):
                token = token[:-1]
            yield _FORMS.get(token, token)


@dataclass(frozen=True)
class Duty:
    mode: str
    subject: str
    action: str
    objects: frozenset[str]
    offset: int


def duties(text, *, rule=False):
    """Keep offsets in the original block. Never join two passages into a clause."""
    if rule:
        text = _EXAMPLE.split(text, maxsplit=1)[0]
    for sentence in _CLAUSE.finditer(text):
        clause = sentence.group()
        clause = _EXAMPLE.split(clause, maxsplit=1)[0]
        marks = list(_MODAL.finditer(clause))
        # A heading followed by an imperative is not the grammatical subject.
        direct = re.match(r"(?:[^:]+:)?\s*(ensure|guarantee)\b", clause, re.I)
        if direct and not marks:
            marks = [direct]
        subject = ""
        for i, mark in enumerate(marks):
            modal = " ".join((mark.group(1) if mark is direct else mark.group()).lower().split())
            if modal in {"not required to", "need not", "may", "permitted to"}:
                mode = "permission"
            elif modal.endswith("not") or modal == "prohibited from":
                mode = "prohibition"
            else:
                mode = "duty"
            prefix = clause[:mark.start()].rsplit(",", 1)[-1].rsplit(":", 1)[-1]
            if i:
                prefix = re.split(r"\b(?:and|but|or)\b", prefix, flags=re.I)[-1]
            words = list(_terms(prefix))
            if words and (not i or re.search(r"\b(?:and|but|or)\s+\w+\s*$", clause[:mark.start()], re.I)):
                subject = words[-1]
            end = marks[i + 1].start() if i + 1 < len(marks) else len(clause)
            tail = clause[mark.end():end]
            if mark is direct:
                tail = modal + " " + tail
            if re.match(r"\s+(?:never|not)\b", tail, re.I):
                mode = "prohibition"
                tail = re.sub(r"^\s+(?:never|not)\b", "", tail, flags=re.I)
            tokens = list(_terms(tail))
            if tokens:
                yield Duty(mode, subject, tokens[0], frozenset(tokens[1:]),
                           sentence.start() + mark.start())

def completed_actions(text, rules):
    """Direct evidence such as 'The operator has submitted the records'.

    Restrict this path to an explicit subject and a completed action. Mere
    co-occurrence of words anywhere in the paragraph is not a fact.
    """
    targets = [r for r in rules if r.subject and r.objects and r.mode == "duty"]
    if not targets:
        return
    for sentence in _CLAUSE.finditer(text):
        clause = sentence.group().lower()
        if _MODAL.search(clause) or re.search(
                r"\b(if|not|never|without|unless|example|whether|no|would|could|should)\b", clause):
            continue
        for rule in targets:
            if rule.subject not in clause:
                continue
            past = rule.action + ("d" if rule.action.endswith("e") else "ed")
            variants = {past} | {k for k, v in _FORMS.items() if v == rule.action and not k.endswith("ing")}
            pattern = (r"\b" + re.escape(rule.subject) + r"s?\s+(?:(?:has|have|had)\s+)?("
                       + "|".join(sorted(variants)) + r")\b")
            for m in re.finditer(pattern, clause):
                yield Duty("duty", rule.subject, rule.action, frozenset(_terms(clause[m.end():])),
                           sentence.start() + m.start(1))


def check(rule, candidates):
    """A strict majority of object terms, plus the action and compatible subject.

    This is a lexical support test, not an entailment probability. Absence of
    support and conflicting evidence are distinguished in the trace.
    """
    best = dict(mode=rule.mode, subject=rule.subject, action=rule.action,
                objects=sorted(rule.objects), coverage=0., reason="no_action",
                supported=False, block=None, offset=None)
    contrary = False
    for block, fact, kind in candidates:
        if fact.action != rule.action:
            continue
        if rule.subject and fact.subject and rule.subject != fact.subject:
            continue
        common = rule.objects & fact.objects
        coverage = len(common) / len(rule.objects) if rule.objects else 1.
        enough = not rule.objects or 2 * len(common) > len(rule.objects)
        if enough and rule.mode != fact.mode:
            if "prohibition" in (rule.mode, fact.mode):
                contrary = True
            if not best["supported"] and not best["coverage"]:
                best.update(reason="modality_mismatch", block=block, offset=fact.offset, kind=kind)
            continue
        if fact.mode != rule.mode:
            continue
        if best["block"] is None or coverage > best["coverage"]:
            best.update(block=block, offset=fact.offset, coverage=coverage, kind=kind,
                        reason="matched" if enough else "insufficient_object_overlap",
                        supported=enough)
    if contrary and best["supported"]:
        best.update(reason="conflicting_modalities", supported=False)
    return best


def evaluate(rule_text, blocks):
    rules = list(duties(rule_text, rule=True))
    if not rules:
        return None
    facts = [(i, duty, "modal") for i, block in enumerate(blocks) for duty in duties(block)]
    modal_count = len(facts)
    facts.extend((i, duty, "completed") for i, block in enumerate(blocks)
                 for duty in completed_actions(block, rules))
    checks = [check(rule, facts) for rule in rules]
    return dict(decision_rule="delp_span_v2", n_rule_obligations=len(rules),
                n_doc_obligations=modal_count, n_completed=len(facts)-modal_count,
                n_satisfied=sum(c["supported"] for c in checks),
                checks=checks, object_threshold="strict majority", aggregation="all")
