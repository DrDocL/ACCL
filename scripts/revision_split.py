"""Validate and export the frozen revision split without resampling."""
from collections import Counter

PARTS = ("train", "val", "test")


def revision_split(rows, seed):
    if seed != 42:
        raise ValueError("The real-document revision split is frozen at seed 42")
    docs = {p: set() for p in PARTS}
    groups = {}
    languages, domains, strata = Counter(), Counter(), Counter()
    for row in rows:
        doc, group, part = (row.get(k) for k in ("document_id", "group_id", "partition"))
        lang, domain = row["language"], row["domain"]
        if (not doc or not group or part not in PARTS or row.get("source_type") != "real"
                or any(doc in values for values in docs.values())
                or groups.setdefault(group, (lang, domain, part)) != (lang, domain, part)):
            raise ValueError(f"Missing or conflicting revision assignment: {doc}")
        docs[part].add(doc)
        languages[lang, part] += 1
        domains[domain, part] += 1
        strata[lang, domain] += 1
    for lang in ("Chinese", "English"):
        if [languages[lang, p] for p in PARTS] != [70, 15, 15]:
            raise ValueError(f"Invalid language allocation for {lang}")
        for domain in ("Annual", "Building", "Legal", "Technical"):
            if strata[lang, domain] != 25 or sorted(domains[domain, p] for p in PARTS) != [7, 8, 35]:
                raise ValueError(f"Invalid domain allocation for {domain}")
    if len(rows) != 200:
        raise ValueError("Expected 200 real documents")
    result = dict(seed=seed, ratios={"train": .70, "val": .15, "test": .15},
                  split_unit="document_group", version="revision1-real200-v1",
                  historical_run_binding=False)
    for part in PARTS:
        result[part+"_documents"] = sorted(docs[part])
        result[part+"_groups"] = sorted(g for g, (_, _, p) in groups.items() if p == part)
    return result
