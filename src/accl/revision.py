"""Validate supplied inventories without inferring membership from published totals."""
from collections import Counter
import csv
from hashlib import sha256
import re

EXTRA = {"English/Annual": 10, "Chinese/Annual": 12, "English/Building": 12,
         "Chinese/Building": 11, "English/Legal": 12, "Chinese/Legal": 11,
         "English/Technical": 11, "Chinese/Technical": 11}
WORDING = {f"r{i}" for i in (6, 9, 10, 13, 18, 20, 24, 28)}


def allocation(rows):
    docs, cells, counts = {}, Counter(), Counter()
    for r in rows:
        doc, cohort, cell, part = (r[k] for k in ("document_id", "cohort", "cell", "split"))
        if not doc or doc in docs or cell not in EXTRA:
            raise ValueError("Missing or duplicate document, or unknown stratum")
        docs[doc] = (cohort, cell, part)
        counts[cohort, part] += 1
        if part == "test":
            cells[cohort, cell] += 1
    expected = {("additional", "test"): 90}
    for cohort, n in (("core", 1), ("synthetic", 4)):
        for part, size in zip(("train", "val", "test"), (140, 30, 30)):
            expected[cohort, part] = n*size
    if counts != expected:
        raise ValueError("Incompatible document split")
    for cell, n in EXTRA.items():
        if [cells[c,cell] for c in ("core","additional","synthetic")] != [15-n, n, 15]:
            raise ValueError("Incompatible test stratum " + cell)
    return docs


def inventory(rows):
    catalog, permitted, register = {}, set(), set()
    bg = en = overlap = 0
    for r in rows:
        key, cell, digest = r["rule_id"], r["cell"], r["sha256"]
        if not key or key in catalog or cell not in EXTRA or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid or duplicate catalogue entry")
        catalog[key] = (cell, digest)
        if r["background"] not in ("0", "1"):
            raise ValueError("Require explicit background flag")
        context = r["background"] == "1"
        building = cell == "English/Building"
        bg += context
        en += building
        overlap += context and building
        if building:
            local = r["register_id"]
            register.add(local)
            if local in WORDING and not context:
                permitted.add(key)
        elif not context:
            permitted.add(key)
    if (len(catalog), bg, en, overlap, len(permitted)) != (408,43,32,8,349) or register != {f"r{i}" for i in range(32)}:
        raise ValueError("Require 341 main candidates and eight English building wording criteria")
    return catalog, permitted


def load_inventory(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return inventory(csv.DictReader(src))


def evidence_pair(case):
    nodes = case["evidence_nodes"]
    trace = case["trace_artifacts"]
    if len(nodes) != 2 or len(set(nodes)) != 2 or not case["pair_id"]:
        raise ValueError("One identified pair per input required")
    if any(not trace["evidence_texts"][n].strip() for n in nodes):
        raise ValueError("Missing evidence")
    a, b = [trace["chapters"][n] for n in nodes]
    if (not a["sequence"] or a["sequence"] != b["sequence"] or
            any(type(c["index"]) is not int or c["index"] < 0 for c in (a,b))):
        raise ValueError("Invalid source chapter sequence")
    gap = abs(a["index"] - b["index"]) - 1
    if gap < 1 or case.get("span", gap) != gap:
        raise ValueError("Incorrect or ineligible chapter gap")
    return dict(case, span=gap, span_bucket=max(x for x in (0,2,5,9) if gap >= x),
                background_type=case["cell"])


def verifier_pair(case, backends):
    """One immutable, already packed retrieval result per rule and repetition."""
    from .methods.rag_compliance import RAGComplianceAdapter
    from .methods.rule_metrics import eligible
    from .methods.wording import binary
    results = []
    rules = list(eligible(case["rules"]))
    if len(rules) != 1:
        raise ValueError("Provide one rule application per evidence pair")
    for rule in rules:
        packet = case["frozen_packets"][rule["id"]]
        evidence = packet["evidence"]
        digest = sha256(evidence.encode()).hexdigest()
        if not evidence.strip() or not packet["selected"] or digest != packet["sha256"]:
            raise ValueError("Supply the final retrieved packet and its digest")
        messages = RAGComplianceAdapter._verification_messages(rule["desc"], evidence)
        votes = {}
        for name, backend in backends.items():
            reply = backend.generate(messages, temperature=0.0, top_p=0.1, max_tokens=4096, attempts=1)
            vote = binary(reply)
            votes[name] = dict(compliant=vote, returned_model=backend.returned_model,
                               correct=None if vote is None else vote != rule["violation"])
        results.append(dict(rule_id=rule["id"], evidence_sha256=digest,
                            selected=packet["selected"], votes=votes))
    return results
