"""Rebuild evidence from explicit masks. Retention is a reported input, never a score."""
from hashlib import sha256


def structural_view(case, mask, mode):
    if mode not in ("edges_only", "fragmentation"):
        raise ValueError("Unknown degradation mode")
    text = case["document_text"]
    trace = case["trace_artifacts"]
    sections = sorted(trace["section_structure"], key=lambda s: s["char_start"])
    nodes = {s["node_id"] for s in sections}
    drop = set(mask.get("removed_headings", []))
    if not sections or len(nodes) != len(sections) or not drop <= nodes:
        raise ValueError("Invalid mask or sections")
    if mode == "edges_only" and drop:
        raise ValueError("Edges-only masks must preserve all text")
    edges = trace["links"]
    keep = set(mask["retained_edge_indices"])
    if not keep <= set(range(len(edges))):
        raise ValueError("Unknown edge")
    surviving = [e for i, e in enumerate(edges) if i in keep]
    if any(e["source"] not in nodes or e["target"] not in nodes or
           e["type"] not in ("parent", "reference", "predecessor") for e in surviving):
        raise ValueError("Invalid retained link")
    chunks, view = [], []
    pos = start = 0
    for sec in sections:
        a, b = sec["char_start"], sec["char_end"]
        if a != start or not a < b <= len(text):
            raise ValueError("Sections must partition the text")
        start = b
        if sec["node_id"] in drop:
            stop = sec["heading_end"]
            if not a < stop < b:
                raise ValueError("Need an explicit heading range, not the body")
            a = stop
        chunks.append(text[a:b])
        view.append(dict(node_id=sec["node_id"], char_start=pos, char_end=pos+b-a,
                         title="" if sec["node_id"] in drop else sec.get("title", "")))
        pos += b-a
    if start != len(text):
        raise ValueError("Unassigned text")
    rebuilt = "".join(chunks)
    structural = [i for i,e in enumerate(edges) if e["type"] in ("parent","predecessor")]
    rho = sum(i in keep for i in structural)/len(structural) if structural else None
    meta = dict(section_structure=view, retained_links=[e for e in surviving if e["type"] != "predecessor"],
                linear_links=[e for e in surviving if e["type"] == "predecessor"],
                removed_chars=len(text)-len(rebuilt), input_sha256=sha256(rebuilt.encode()).hexdigest())
    return dict(case, document_text=rebuilt, trace_artifacts=meta, mask_id=mask["id"],
                degradation_mode=mode, rho_T=rho)


def topology_view(case, method):
    tr = case["trace_artifacts"]
    if "retained_links" not in tr:
        # A legacy adjacency-only file does not identify hierarchy or citations.
        return dict(case, rules=[])
    parent, refs = {}, {}
    for edge in tr["retained_links"]:
        a,b = edge["source"], edge["target"]
        if edge["type"] == "parent":
            parent[a] = b
        elif edge["type"] == "reference":
            refs.setdefault(a, []).append(b)
    paths, predicates = {}, []
    for sec in tr["section_structure"]:
        node = sec["node_id"]
        path = [node]
        while path[0] in parent:
            if parent[path[0]] in path:
                raise ValueError("Cyclic hierarchy")
            path.insert(0, parent[path[0]])
        paths[node] = path
        title = sec.get("title","")
        predicates.extend([f"section({node},{title},{parent.get(node,'')})",
                           f"heading({node},{title},{len(path)-1})", f"type({node},section)"])
        if node in parent:
            predicates.append(f"parent({parent[node]},{node})")
    predicates.extend(f"predecessor({e['source']},{e['target']})" for e in tr.get("linear_links",[]))
    predicates.extend(f"references({e['source']},{e['target']},{e.get('label','')})"
                      for e in tr["retained_links"] if e["type"]=="reference")
    if method == "Topo-Qwen":
        toc = "\n".join(" > ".join(map(str,path)) for path in paths.values())
        prefix = "Use the TOC and verify referenced evidence.\n"+toc+"\n"
        order = case.get("metadata_order", list(range(len(paths))))
        bodies = [case["document_text"][s["char_start"]:s["char_end"]] for s in tr["section_structure"]]
        # Reassign metadata only. Never move the underlying bodies.
        rendered = []
        for i, j in enumerate(order):
            node = tr["section_structure"][j]["node_id"]
            header = f"[Section {node} (parent: {parent.get(node,'-')}, depth: {len(paths[node])-1})] "
            hint = "\n[Cross-references: "+", ".join(map(str, refs[node]))+"]" if refs.get(node) else ""
            rendered.append(header+bodies[i]+hint+"\n")
        return dict(case, prefix=prefix, prompt_sections=rendered)
    return dict(case, topology_paths=paths, topology_predicates=predicates)


def displaced(view, method):
    """Use supplied within-document permutations, without changing text or caps."""
    tr = view["trace_artifacts"]
    nodes = [s["node_id"] for s in tr["section_structure"]]
    if method == "DeLP":
        links = tr["retained_links"]
        order = view["target_order"]
        if sorted(order) != list(range(len(links))):
            raise ValueError("Expected a permutation of relation targets")
        moved = [dict(e, target=links[j]["target"]) for e,j in zip(links, order)]
        if links and (moved == links or any(e["source"] == e["target"] for e in moved)):
            raise ValueError("Unchanged or self-linked displacement")
        spec = view["displaced_delp_topology"]
        for key in ("groundings", "auxiliary"):
            if len(spec.get(key, [])) != len(view["delp_topology"].get(key, [])):
                raise ValueError("Displacement changed the grounding or clause count")
        return dict(view, trace_artifacts=dict(tr, retained_links=moved), delp_topology=spec)
    order = view["section_order"]
    if sorted(order) != list(range(len(nodes))) or any(i == j for i,j in enumerate(order)):
        raise ValueError("Displace each section exactly once")
    if method == "Qwen-Plus":
        return dict(view, metadata_order=order)
    if method == "NeuralConflict":
        return dict(view, shift_bias=True)
    raise ValueError("Unsupported control")
