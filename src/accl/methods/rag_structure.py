"""Section-aware retrieval for the manuscript and its fixed-width controls."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np


from accl.utils.tokenization import tokenize


@dataclass(frozen=True)
class Packet:
    key: str
    section: str
    text: str
    opening: bool


def section_packets(case, chunk):
    """Only typed retained links are usable. Linear adjacency is not a citation."""
    trace = case["trace_artifacts"]
    sections = trace["section_structure"]
    text = case["document_text"]
    nodes = {s["node_id"] for s in sections}
    if len(nodes) != len(sections) or not nodes:
        raise ValueError("Missing or repeated section ID")
    packets = []
    previous = 0
    for s in sorted(sections, key=lambda s: s["char_start"]):
        sid = s["node_id"]
        lo, hi = s["char_start"], s["char_end"]
        if not previous <= lo < hi <= len(text):
            raise ValueError("Invalid section offsets")
        previous = hi
        for i, body in enumerate(chunk(text[lo:hi])):
            if body.strip():
                packets.append(Packet(f"{sid}:{i}", sid, body, i == 0))
    if not packets:
        raise ValueError("No nonempty evidence packets")
    refs, parents = set(), set()
    for edge in trace["retained_links"]:
        a, b = edge["source"], edge["target"]
        if a not in nodes or b not in nodes or a == b:
            raise ValueError("Invalid retained edge")
        kind = edge["type"]
        if kind not in ("reference", "parent"):
            raise ValueError("Expected reference or child-to-parent link")
        (refs if kind == "reference" else parents).add((a, b))
    return packets, refs, parents


def select(packets, scores, rule, refs, parents, *, k, original=False):
    """Dense seeds, one-hop citations and parent introductions, no recursive expansion."""
    if k not in (5, 8) or (original and k != 8):
        raise ValueError("Matched k=5/8; legacy variable-width arm uses at most 8")
    if len(scores) != len(packets) or not np.isfinite(scores).all():
        raise ValueError("Invalid retrieval scores")
    ranked = sorted(range(len(packets)), key=lambda i: (-scores[i], i))
    if not original and len(ranked) < 10:
        raise ValueError("Fewer than ten candidates for a matched comparison")
    pool = [packets[i] for i in (ranked if original else ranked[:10])]
    seeds = {p.section for p in pool[:5]}
    targets = {b for a, b in refs if a in seeds}
    intro = {b for a, b in parents if a in seeds}
    cue = [p.section in targets or (p.opening and p.section in intro) for p in pool]
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectors = TfidfVectorizer(analyzer=tokenize).fit_transform([rule, *[p.text for p in pool]])
    similarity = (vectors[1:] @ vectors[0].T).toarray().ravel()

    def expand(flags):
        keep = k - 3
        # Union by packet ID: a cited parent introduction occupies one place.
        eligible = [i for i in range(keep, len(pool)) if flags[i]]
        eligible.sort(key=lambda i: (-similarity[i], i))
        picked = list(range(keep)) + eligible[:3]
        if not original:
            picked += [i for i in range(len(pool)) if i not in picked][:k - len(picked)]
        return [pool[i] for i in picked]

    arms = {"base": pool[:5 if original else k], "topo": expand(cue)}
    if not original:
        arms["displaced"] = expand(cue[-1:] + cue[:-1])
    return arms, {"candidate_ids": [p.key for p in pool],
                  "linked_ids": [p.key for p, hit in zip(pool, cue) if hit],
                  "sections_scored": len({p.section for p in packets}),
                  "chunks_scored": len(packets)}


def verdict_f1(rows):
    """Violation is positive. Undefined F1 is not a perfect or zero score."""
    valid = [r for r in rows if r["prediction"] is not None]
    tp = sum(r["violation"] and r["prediction"] for r in valid)
    fp = sum(not r["violation"] and r["prediction"] for r in valid)
    fn = sum(r["violation"] and not r["prediction"] for r in valid)
    denom = 2 * tp + fp + fn
    return {"TP": tp, "FP": fp, "FN": fn, "valid_rules": len(valid),
            "F1": 2 * tp / denom if denom else None}


def evaluate(case, arms, chunk, score, verify):
    """Evaluate one document at one mask/repeat. Never pass labels/targets to retrieval."""
    cfg = case["rag_protocol"]
    k = cfg["k"]
    original = cfg.get("original", False)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= (
        {"base", "topo"} if original else {"base", "topo", "displaced"}
    ):
        raise ValueError("Invalid arm selection")
    start = perf_counter()
    packets, refs, parents = section_packets(case, chunk)
    graph_ms = 1000 * (perf_counter() - start)
    rules = case["rules"]
    if len({r["id"] for r in rules}) != len(rules):
        raise ValueError("Repeated rule ID")
    rows = {arm: [] for arm in arms}
    for r in rules:
        if r.get("eligible") is not True or type(r.get("violation")) is not bool:
            continue
        if not r.get("version"):
            raise ValueError("Eligible rules require a version")
        query = r["desc"].strip()
        if not query:
            raise ValueError("Missing rule text")
        start = perf_counter()
        scores = score(query, [p.text for p in packets])
        options, trace = select(packets, scores, query, refs, parents, k=k, original=original)
        retrieval_ms = 1000 * (perf_counter() - start)
        required = set(r.get("required_packet_ids", []))
        if required.difference(p.key for p in packets):
            raise ValueError("Unknown required packet")
        for arm in arms:
            selected = options[arm]
            ids = [p.key for p in selected]
            reply, log = verify(query, "\n\n".join(p.text for p in selected), cfg)
            pred = {"COMPLIANT": False, "NON-COMPLIANT": True}.get(reply.strip().upper())
            base_set = {p.key for p in options["base"]}
            rows[arm].append(dict(trace, rule_id=r["id"], version=r.get("version"),
                                  replaced=len(set(ids) - base_set), attempted=log.get("calls")==1,
                                  violation=r["violation"], prediction=pred, selected=ids,
                                  support=required.issubset(ids) if required else None,
                                  retrieval_ms=retrieval_ms, reply=reply, **log))
    # An invalid output excludes that rule across the requested arms.
    common = {r["rule_id"] for r in rows[arms[0]]}
    for records in rows.values():
        common &= {r["rule_id"] for r in records if r["prediction"] is not None}
    results = {}
    for arm, records in rows.items():
        paired = [r for r in records if r["rule_id"] in common]
        results[arm] = {"metrics": verdict_f1(paired), "rows": records,
                        "common_ids": sorted(common), "eligible": len(records),
                        "graph_ms": graph_ms, "arm": arm, "original": original, "k": k}
    return results



def paired_controls(adapter, case):
    """One common validity mask across widths, including the displaced controls."""
    by_width = {}
    for k in (5, 8):
        cfg = dict(case["rag_protocol"], k=k, original=False)
        if "limits_by_width" in cfg:
            limits = cfg["limits_by_width"][str(k)]
            cfg.update({key: limits[key] for key in ("prompt_limit", "evidence_limit")})
        by_width[k] = adapter.structural_comparison(dict(case, rag_protocol=cfg))
    common = set(by_width[5]["base"]["common_ids"]) & set(by_width[8]["base"]["common_ids"])
    for arms in by_width.values():
        for result in arms.values():
            result["common_ids"] = sorted(common)
            result["metrics"] = verdict_f1([r for r in result["rows"] if r["rule_id"] in common])
        counts = dict(recovered=0, lost=0, fixed=0, broken=0, evidence_known=0)
        for b, t in zip(arms["base"]["rows"], arms["topo"]["rows"], strict=True):
            if b["rule_id"] not in common:
                continue
            if b["support"] is not None:
                counts["evidence_known"] += 1
                counts["recovered"] += int(t["support"] and not b["support"])
                counts["lost"] += int(b["support"] and not t["support"])
            if b["prediction"] != t["prediction"]:
                counts["fixed" if t["prediction"] == t["violation"] else "broken"] += 1
        arms["changes"] = counts
    return by_width
