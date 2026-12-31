import json
import re
from pathlib import Path

_CATEGORY_MAP = {
    "Annual": "annual_report",
    "Building": "building_code",
    "Legal": "legal_contract",
    "Technical": "technical_manual",
}

_HEADING_PATTERNS: dict[str, list[str]] = {
    "Chinese": [
        r'第[一二三四五六七八九十百\d]+[章节条部编]',
        r'[（(][一二三四五六七八九十\d]+[）)]',
    ],
    "English": [
        r'(?m)^\s*(?:TITLE|CHAPTER|ANNEX)\s+\w+',
    ],
}

_MIN_SECTION_CHARS = 300


def _keyword_set(text: str) -> set[str]:
    return {token.lower() for token in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]{2,}", text)}


def _normalize_inline(text: str, max_chars: int = 120) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3] + "..."


def _section_title(content: str) -> str:
    first_line = next((line.strip() for line in content.splitlines() if line.strip()), "")
    if not first_line:
        return "Untitled Section"
    return _normalize_inline(first_line, 80)


def _section_preview(content: str) -> str:
    preview = content.replace("\n", " ").strip()
    return _normalize_inline(preview, 160)


def _serialize_rule_summary(rules: list[dict], max_chars: int = 700, max_rules: int = 5) -> str:
    lines: list[str] = []
    total = 0
    for rule in rules[:max_rules]:
        rule_id = rule.get("id", "rule")
        desc = _normalize_inline(rule.get("desc", ""), 120)
        line = f"- {rule_id}: {desc}"
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _rank_sections(sections: list[dict], retained_edges: list[list[str]], rule_text: str) -> list[dict]:
    retained_nodes = {node for edge in retained_edges for node in edge}
    rule_terms = _keyword_set(rule_text)
    scored = []
    for idx, section in enumerate(sections):
        text = f"{section.get('title', '')} {section.get('preview', '')}"
        overlap = len(rule_terms & _keyword_set(text))
        retained_bonus = 3 if section["node_id"] in retained_nodes else 0
        scored.append((-(overlap + retained_bonus), idx, section))
    scored.sort()
    return [section for _, _, section in scored]


def _serialize_flat_context(
    sections: list[dict],
    retained_edges: list[list[str]],
    rule_text: str,
    max_chars: int = 1400,
    max_sections: int = 8,
) -> str:
    ranked_sections = _rank_sections(sections, retained_edges, rule_text)
    retained_nodes = {node for edge in retained_edges for node in edge}
    chunks: list[str] = []
    total = 0
    for section in ranked_sections[:max_sections]:
        node_id = section["node_id"]
        if node_id in retained_nodes:
            block = f"{section['title']}: {section['preview']}"
        else:
            block = section["preview"]
        if total + len(block) + 2 > max_chars:
            break
        chunks.append(block)
        total += len(block) + 2
    return "\n".join(chunks)


def _serialize_topology_context(
    sections: list[dict],
    retained_edges: list[list[str]],
    rule_text: str,
    max_chars: int = 1400,
    max_sections: int = 8,
) -> str:
    ranked_sections = _rank_sections(sections, retained_edges, rule_text)
    retained_nodes = {node for edge in retained_edges for node in edge}
    lines = ["Document topology summary:"]
    total = len(lines[0])
    for section in ranked_sections[:max_sections]:
        node_id = section["node_id"]
        if node_id in retained_nodes:
            block = f"- {node_id} | {section['title']} | {section['preview']}"
        else:
            block = f"- Fragment | {section['preview']}"
        if total + len(block) + 1 > max_chars:
            break
        lines.append(block)
        total += len(block) + 1
    edge_text = "; ".join(f"{src}->{dst}" for src, dst in retained_edges[:10]) or "none"
    edge_line = f"Retained structural links: {edge_text}"
    if total + len(edge_line) + 1 <= max_chars:
        lines.append(edge_line)
    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _parse_sections(text: str, language: str) -> list[dict]:
    patterns = _HEADING_PATTERNS.get(language, _HEADING_PATTERNS["Chinese"])
    positions: set[int] = set()
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.MULTILINE):
            positions.add(match.start())
    if not positions:
        page_positions = sorted(m.start() for m in re.finditer(r"\[Page \d+\]", text))
        if page_positions:
            positions = set(page_positions)
        else:
            chunk_size = 6000
            positions = set(range(0, len(text), chunk_size))
    sorted_positions = sorted(positions)
    if len(sorted_positions) < 2:
        sorted_positions = [0, len(text)]
    merged = []
    for i, start in enumerate(sorted_positions):
        end = sorted_positions[i + 1] if i + 1 < len(sorted_positions) else len(text)
        content = text[start:end].strip()
        if merged and len(content) < _MIN_SECTION_CHARS and i + 1 < len(sorted_positions):
            merged[-1]["content"] += "\n" + content
            merged[-1]["char_end"] = end
            continue
        merged.append(
            {
                "node_id": f"S{i + 1}",
                "content": content,
                "char_start": start,
                "char_end": end,
                "title": _section_title(content),
                "preview": _section_preview(content),
            }
        )
    return merged


def _build_document_case(document_path: Path, rules: list[dict], language: str) -> dict:
    raw = document_path.read_text(encoding="utf-8")
    # Support both .json (single object) and .jsonl (one line per doc) formats
    if document_path.suffix == ".jsonl":
        doc = json.loads(raw.splitlines()[0].strip())
    else:
        doc = json.loads(raw)
    text = doc["content"]
    sections = _parse_sections(text, language)
    total_edges = len(sections) - 1
    edges = [[sections[i]["node_id"], sections[i + 1]["node_id"]] for i in range(total_edges)]
    return {
        "document_id": document_path.stem,
        "background_type": _CATEGORY_MAP.get(doc.get("category", ""), "unknown"),
        "document_text": text,
        "rules": rules,
        "edges": edges,
        "sections": sections,
    }


def build_structural_cases_for_category(
    dataset_root: Path, language: str, category: str, document_limit: int = 20
) -> list[dict]:
    doc_dir = dataset_root / "processed_data" / language / category / "doc"
    rule_path = (
        dataset_root / "processed_rule" / language / category / f"{language}_{category}_regulation_rules.jsonl"
    )
    if not rule_path.exists():
        return []
    rules_raw = _read_jsonl(rule_path)
    rules = [
        {"id": r["rule_id"], "type": "structure", "desc": r.get("rule_content", "")} for r in rules_raw
    ]
    degradation_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    cases = []
    for doc_path in sorted(doc_dir.glob(f"{language}_{category}_*.json*"))[:document_limit]:
        doc_case = _build_document_case(doc_path, rules, language)
        total_edges = len(doc_case["edges"])
        # Build lightweight trace without full section content
        trace_sections = [
            {
                "node_id": s["node_id"],
                "title": s["title"],
                "preview": s["preview"],
                "char_start": s["char_start"],
                "char_end": s["char_end"],
            }
            for s in doc_case["sections"]
        ]
        for level in degradation_levels:
            retained_count = max(0, total_edges - int(total_edges * level))
            retained_edges = doc_case["edges"][:retained_count]
            rule_text = " ".join(rule["desc"] for rule in doc_case["rules"])
            llm_flat_context = _serialize_flat_context(trace_sections, retained_edges, rule_text)
            llm_topology_context = _serialize_topology_context(trace_sections, retained_edges, rule_text)
            llm_rule_summary = _serialize_rule_summary(doc_case["rules"])
            cases.append(
                {
                    "document_id": doc_case["document_id"],
                    "background_type": doc_case["background_type"],
                    "document_text": doc_case["document_text"],
                    "rules": doc_case["rules"],
                    "degradation_level": level,
                    "rho_T": retained_count / max(1, total_edges),
                    "trace_artifacts": {
                        "original_edges": list(doc_case["edges"]),
                        "retained_edges": list(retained_edges),
                        "section_structure": trace_sections,
                        "llm_flat_context": llm_flat_context,
                        "llm_topology_context": llm_topology_context,
                        "llm_rule_summary": llm_rule_summary,
                    },
                }
            )
    return cases
