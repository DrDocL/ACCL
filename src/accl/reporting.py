"""Descriptive summaries of reviewed inputs. Each call is nested in an instance."""
from collections import defaultdict
from statistics import fmean, stdev
from .revision import EXTRA
from .methods.wording import summary


def stats(values):
    v = list(values)
    return dict(documents=len(v), mean=fmean(v) if v else None, sd=stdev(v) if len(v)>1 else None)


def summarize(rows):
    """One method, source and task at a time. Retain all denominators."""
    if not rows or len({(r["method"], r["source"], r["task"]) for r in rows}) != 1:
        raise ValueError("Supply one nonempty method/source/task batch")
    method, task = rows[0]["method"], rows[0]["task"]
    if task not in ("structure", "span"):
        raise ValueError("Expected structure or span")
    calls, instances = defaultdict(dict), defaultdict(set)
    refs, cells, signatures, labels = {}, {}, {}, {}
    for r in rows:
        result = r["results"]
        doc, cell, inst = r["document_id"], r["cell"], r["instance_id"]
        if (r.get("real_status") == "not_real" or result.get("real_status") == "not_real"
                or cell not in EXTRA or cells.setdefault(doc, cell) != cell):
            raise ValueError("Invalid stratum, fixture or test backend")
        if task == "span":
            condition = r["pair_id"]
            signature = (result["span"], result["rule_id"], result["true_label"])
            if refs.setdefault((doc,condition), signature) != signature:
                raise ValueError("Evidence pair changed between repetitions")
            key = doc, result["rule_id"]
            if labels.setdefault(key,result["true_label"]) != result["true_label"]:
                raise ValueError("Reference verdict changed within one application")
            scores = dict(accuracy=result["binary_correct"])
        else:
            condition = result["mode"], result["rho_T"]
            if condition[1] is None:
                raise ValueError("Undefined structural retention")
            sig = result["mask_id"], result["input_sha256"]
            if signatures.setdefault((doc,condition,inst), sig) != sig:
                raise ValueError("Mask changed between calls")
            if "widths" in result:
                scores = {arm.title()+str(width): record["metrics"]["F1"]
                          for width, arms in result["widths"].items()
                          for arm, record in arms.items() if arm != "changes"}
            else:
                scores = {arm: record["F1"] for arm, record in result["common"].items()}
        key = doc, condition, inst
        if r["repeat"] in calls[key]:
            raise ValueError("Duplicate repetition")
        calls[key][r["repeat"]] = (scores,r.get("seed"))
        instances[doc,condition if task == "structure" else None].add(inst)
    matched = {}
    for (doc, condition), ids in instances.items():
        if len(ids) != 32 or matched.setdefault(doc, ids) != ids:
            raise ValueError("Require 32 matched instance IDs per document and condition")
    docs, paired_levels = defaultdict(list), defaultdict(dict)
    seed_set = None
    excluded = excluded_runs = 0
    for (doc, condition, inst), runs in calls.items():
        if len(runs) != (1 if method == "DeLP" else 3):
            raise ValueError("Incomplete or excess repetitions")
        if method == "NeuralConflict":
            seeds = {seed for _,seed in runs.values()}
            if seed_set is None:
                seed_set = seeds
            if None in seeds or len(seeds) != 3 or seeds != seed_set:
                raise ValueError("Need three distinct training seeds")
        records = [scores for scores,_ in runs.values()]
        if any(set(s) != set(records[0]) for s in records):
            raise ValueError("Unmatched arms")
        valid = [s for s in records if all(x is not None for x in s.values())]
        excluded_runs += len(records) - len(valid)
        if not valid:
            excluded += 1
            continue
        values = {arm:fmean(s[arm] for s in valid) for arm in valid[0]}
        if task == "span":
            docs[doc,refs[doc,condition][0],"accuracy"].append(values["accuracy"])
        else:
            for suffix in (("5","8") if "Base5" in values else ("",)):
                for other in ("Base","Displaced"):
                    values["Topo-"+other+suffix] = values["Topo"+suffix]-values[other+suffix]
            for metric, value in values.items():
                docs[doc,condition,metric].append(value)
                mode, rho = condition
                if rho in (0,1) and metric.startswith("Base"):
                    paired_levels[doc,mode,metric,inst][rho] = value
    for (doc,mode,metric,_), levels in paired_levels.items():
        if len(levels) == 2:
            docs[doc,(mode,None),metric+" intact-masked"].append(levels[1]-levels[0])
    out = dict(instances=len(calls), excluded_instances=excluded, repetitions=len(rows),
               excluded_repetitions=excluded_runs)
    by_doc = {k:fmean(v) for k,v in docs.items()}
    if task == "span":
        groups = defaultdict(lambda: defaultdict(list))
        for (doc,s,_), value in by_doc.items():
            for key in (("exact",s), ("window",s//3*3), ("bin",max(x for x in (0,2,5,9) if x<=s))):
                groups[key][doc].append(value)
        out["spans"] = [dict(group=k, start=s, **stats(fmean(v) for v in g.values()))
                        for (k,s),g in sorted(groups.items())]
        endpoints = {x["start"]:x["mean"] for x in out["spans"] if x["group"] == "bin"}
        out["loss_points"] = (100*(endpoints[0]-endpoints[9])
                              if {0,9} <= endpoints.keys() else None)
        return out
    grouped = defaultdict(lambda: defaultdict(list))
    for (doc,condition,metric),value in by_doc.items():
        grouped[condition,metric][cells[doc]].append(value)
    out["conditions"] = []
    for ((mode, rho),metric),g in grouped.items():
        out["conditions"].append(dict(mode=mode,rho_T=rho,metric=metric,
            strata={k: stats(v) for k,v in g.items()},
            macro=fmean(fmean(v) for v in g.values()) if set(g)==set(EXTRA) else None))
    gains = defaultdict(list)
    for r in out["conditions"]:
        if r["metric"].startswith("Topo-") and r["macro"] is not None:
            gains[r["mode"],r["metric"]].append(r["macro"])
    out["six_level_gains"] = [dict(mode=mode, metric=metric, points=100*fmean(vals))
                              for (mode,metric), vals in gains.items() if len(vals)==6]
    return out


def wording_tables(rows):
    groups, seen = defaultdict(lambda: defaultdict(list)), set()
    for r in rows:
        if r["decision_artifacts"].get("fixture") or (r["real_status"] == "not_real" and r["valid_votes"]):
            raise ValueError("Exclude test data")
        key = r["method"],r["source"],r["group_id"]
        if key in seen or r["background_type"] not in EXTRA:
            raise ValueError("Duplicate wording group or unknown cell")
        seen.add(key)
        groups[r["method"],r["source"]][r["background_type"]].append(r)
    result = []
    for (method,source),g in groups.items():
        cells = {cell:summary(batch) for cell,batch in g.items()}
        pooled = summary([x for batch in g.values() for x in batch])
        macro = {}
        if set(g)==set(EXTRA):
            for key in pooled.keys() - {"votes","groups","documents","invalid_votes","excluded_groups"}:
                values = [v.get(key) for v in cells.values()]
                macro[key] = None if None in values else fmean(values)
        result.append(dict(method=method,source=source,strata=cells,pooled=pooled,macro=macro))
    return result
