"""Vote statistics for reviewed wordings on fixed evidence."""
from collections import defaultdict
from itertools import combinations
from statistics import fmean
import numpy as np
from .base import MethodResult


def binary(value):
    if type(value) is bool:
        return value
    return {"compliant": True, "non_compliant": False}.get(
        str(value).strip().lower().replace("-", "_"))


def cosine_distance(vectors):
    v = np.asarray(vectors, dtype=float)
    if v.ndim != 2 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Invalid representations")
    norms = np.linalg.norm(v, axis=1)
    if not np.all(norms > 0):
        raise ValueError("Empty representation")
    return fmean(1 - float(np.clip(x @ y, -1, 1))
                 for x, y in combinations(v / norms[:, None], 2))


def evaluate(adapter, case):
    names = case["variants"]
    if len(names) < 2 or len(set(names)) != len(names) or any(not v.strip() for v in names):
        raise ValueError("Supply distinct approved wordings including the original")
    labels = {binary(case["ground_truth"][v]) for v in names}
    if None in labels or len(labels) != 1:
        raise ValueError("Equivalent wordings require one resolved binary verdict")
    truth = labels.pop()
    trace = case["trace_artifacts"]
    evidence = trace.get("fixed_evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Missing frozen evidence")
    name = adapter.canonical_name
    predictions, models = {}, {}
    for v in names:
        if name == "RAG-Compliance":
            pred = binary(adapter._llm_verify(v, evidence, frozen=True))
        elif name == "Qwen-Plus":
            pred = binary(adapter.backend.generate([
                {"role": "system", "content": "Return compliant or non_compliant."},
                {"role": "user", "content": f"Evidence: {evidence}\nRule: {v}"}
            ], adapter.model_name))
        elif name == "NeuralConflict":
            pred = bool(adapter._classify_nodes(v, ["fixed"], {"fixed": evidence})[0])
        elif name == "DeLP":
            rule = dict(id=case["rule_id"], version="wording", desc=v,
                        eligible=True, violation=not truth)
            result = adapter.evaluate_structural(dict(document_text=evidence, rules=[rule]))
            violation = result.details["decision_trace"]["rows"][0]["prediction"]
            pred = None if violation is None else not violation
        else:
            raise ValueError("No wording protocol for " + name)
        predictions[v] = pred
        if name == "Qwen-Plus" and not adapter.is_mock:
            models[v] = adapter.backend._llm.returned_model
        elif name == "RAG-Compliance":
            models[v] = adapter._verifier.returned_model
    votes = [v for v in predictions.values() if v is not None]
    n = len(votes)
    correct = votes.count(truth)
    minority = min(sum(votes), n - sum(votes))
    metrics = dict(valid_votes=n, invalid_votes=len(names)-n, correct_votes=correct,
                   kappa_C=int(minority == 0) if n else None,
                   accuracy=correct/n if n else None)
    if name == "RAG-Compliance":
        metrics.update(minority_votes=minority, minority_fraction=minority/n if n else None)
    elif name in ("NeuralConflict", "Qwen-Plus"):
        vectors = ([adapter._embed(v) for v in names] if name == "NeuralConflict"
                   else trace.get("representations"))
        if vectors is not None and len(vectors) != len(names):
            raise ValueError("One representation per wording required")
        metrics["sigma_R"] = cosine_distance(vectors) if vectors is not None else None
    elif name == "DeLP":
        ids = trace.get("template_ids")
        if ids is not None and (len(ids) != len(names) or not ids[0]):
            raise ValueError("Supply the original template and all recovered IDs")
        metrics["nu_R"] = fmean(t != ids[0] for t in ids[1:]) if ids is not None else None
    test = adapter.is_mock or case.get("fixture", False)
    return MethodResult(method_name=name, metrics=metrics,
                        real_status="real" if n and not test else "not_real",
                        claim_gaps=("test_input",) if test else (),
                        details={"fixture":test, "returned_models": models, "decision_trace": {"per_variant_predictions": predictions,
                                                    "true_label": truth}})


def summary(rows):
    """One method and source. Keep vote, group and document denominators distinct."""
    rows = list(rows)
    exclusions = dict(invalid_votes=sum(r["invalid_votes"] for r in rows),
                      excluded_groups=sum(not r["valid_votes"] for r in rows))
    docs = defaultdict(list)
    confusion = np.zeros((2, 2))
    unanimous = [0, 0]
    ties = 0
    for row in rows:
        if not row["valid_votes"]:
            continue
        docs[row["document_id"]].append(row)
        t = row["decision_artifacts"]["decision_trace"]
        y = int(t["true_label"])
        v = list(t["per_variant_predictions"].values())
        margin = v.count(True) - v.count(False)
        if margin == 0:
            confusion[y] += .5
            ties += 1
        else:
            confusion[y, int(margin > 0)] += 1
        unanimous[y] += int(row["correct_votes"] == row["valid_votes"])
    if not docs:
        return dict(documents=0, groups=0, votes=0, **exclusions)
    valid = [r for group in docs.values() for r in group]
    def ratio(group, field):
        return sum(r[field] for r in group) / sum(r["valid_votes"] for r in group)
    n = len(valid)
    c = confusion
    totals = c.sum(axis=1)
    out = dict(documents=len(docs), groups=n, votes=sum(r["valid_votes"] for r in valid),
               micro=ratio(valid, "correct_votes"), kappa_C=fmean(r["kappa_C"] for r in valid),
               majority=float(c.trace()/n), tie_rate=ties/n,
               document_accuracy=fmean(ratio(g, "correct_votes") for g in docs.values()),
               document_unanimity=fmean(fmean(r["kappa_C"] for r in g) for g in docs.values()),
               balanced_accuracy=float((c.diagonal()/totals).mean()) if min(totals) else None,
               macro_f1=float((2*c.diagonal()/(totals+c.sum(axis=0))).mean()) if min(totals) else None)
    for y, label in enumerate(("UC-", "UC+")):
        out[label] = float(unanimous[y]/totals[y]) if totals[y] else None
    if "minority_votes" in valid[0]:
        out["sigma_P"] = fmean(ratio(g, "minority_votes") for g in docs.values())
    for field in ("sigma_R", "nu_R"):
        vals = [r[field] for r in valid if r.get(field) is not None]
        if field in valid[0]:
            out[field] = fmean(vals) if vals else None
    return dict(out, **exclusions)
