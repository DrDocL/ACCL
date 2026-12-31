"""Bridge functions for building real-data variant and ablation cases from CLIMB annotations."""

import json
import os
import re
from pathlib import Path
from typing import Optional


_CATEGORY_MAP = {
    "Annual": "annual_report",
    "Building": "building_code",
    "Legal": "legal_contract",
    "Technical": "technical_manual",
}


def _climb_root() -> Path:
    root = os.environ.get("CLIMB_ROOT")
    if not root:
        raise EnvironmentError("CLIMB_ROOT not set — cannot build real-data cases")
    return Path(root)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_char_range(segment_location: str) -> tuple[int, int]:
    match = re.search(r"Chars\s+(\d+)-(\d+)", segment_location)
    if not match:
        raise ValueError(f"Unsupported segment_location format: {segment_location}")
    return int(match.group(1)), int(match.group(2))


def build_variant_cases_from_annotations(dataset_root=None, document_limit=None):
    """Read reviewed equivalents. No rule text is rewritten during evaluation."""
    path = (dataset_root or _climb_root()) / "approved_wordings.jsonl"
    docs, seen, cases = set(), set(), []
    for record in _read_jsonl(path):
        key = record["document_id"], record["rule_id"]
        if key in seen or record.get("approved") is not True or type(record["compliant"]) is not bool:
            raise ValueError("Need a unique reviewed group with a binary reference")
        seen.add(key)
        if document_limit and key[0] not in docs and len(docs) >= document_limit:
            continue
        docs.add(key[0])
        names = [record["original"], *record["paraphrases"]]
        cases.append(dict(group_id=json.dumps(key), document_id=key[0], rule_id=key[1],
                          background_type=record["cell"], source=record["source"], variants=names,
                          ground_truth=dict.fromkeys(names, record["compliant"]),
                          trace_artifacts=record["trace_artifacts"]))
    if not cases:
        raise ValueError("No approved wording groups")
    return cases


def build_ablation_cases_from_annotations(
    dataset_root: Optional[Path] = None,
    document_limit: Optional[int] = None,
) -> list[dict]:
    """Build ablation experiment cases from real CLIMB documents.

    Each document produces 4 variants:
      - Full:   complete document (H + L + R)
      - L-only: hierarchy markers AND cross-references removed
      - L+H:    cross-references removed, hierarchy preserved
      - L+R:    hierarchy flattened (markers removed + edges dropped), cross-references preserved

    Uses the same removal logic as AblationExperiment._remove_hierarchy / _remove_crossrefs.
    """
    import re
    root = dataset_root or _climb_root()
    cases = []

    CROSSREF_PATTERN = re.compile(
        r"(?i)\b(?:see|refer to|referenced in|as described in|per|pursuant to|in accordance with)"
        r"\s+(?:Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule)"
        r"\s+[\d]+[\.\-\d]*[A-Za-z]?"
        r"|\b(?:Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule)"
        r"\s+[\d]+[\.\-\d]*[A-Za-z]?"
        r"|\b(?:above|below|aforementioned|hereinabove|hereinafter)\b"
    )

    HIERARCHY_PATTERN = re.compile(
        r"(?i)\b(Section|Chapter|Clause|Annex|Appendix|Article|Part|Paragraph|Schedule|Heading|Subsection|Sub-clause)"
        r"\s+[\d]+[\.\-\d]*[A-Za-z]?"
        r"|\b(?:第\s*[一二三四五六七八九十百千万\d]+\s*(章|节|条|款|项|目))"
    )

    def _remove_hierarchy(text: str) -> str:
        return HIERARCHY_PATTERN.sub("", text)

    def _remove_crossrefs(text: str) -> str:
        return CROSSREF_PATTERN.sub("[ref]", text)

    proc_root = root / "processed_data"
    doc_count = 0
    per_cat_abl = document_limit

    for language_dir in sorted(proc_root.iterdir()):
        if not language_dir.is_dir():
            continue
        language = language_dir.name
        for category_dir in sorted(language_dir.iterdir()):
            if not category_dir.is_dir():
                continue
            category = category_dir.name
            cat_abl_count = 0
            doc_dir = category_dir / "doc"
            if not doc_dir.exists():
                continue
            rule_path = root / "processed_rule" / language / category / f"{language}_{category}_regulation_rules.jsonl"
            rules_raw = _read_jsonl(rule_path) if rule_path.exists() else []
            rules = [{"id": f"real_rule_{i}", "type": "structure", "desc": r.get("rule_content", "")}
                     for i, r in enumerate(rules_raw)]

            for doc_file in sorted(doc_dir.glob(f"{language}_{category}_*.json*")):
                if per_cat_abl is not None and cat_abl_count >= per_cat_abl:
                    break
                doc = _read_json(doc_file)
                doc_id = doc_file.stem
                document_text = doc.get("content", doc.get("text", ""))
                edges = doc.get("edges", [])
                sections = doc.get("section_structure", [])

                full_input = {
                    "document_text": document_text,
                    "rules": rules,
                    "edges": edges,
                }

                # Full
                cases.append({
                    "document_id": doc_id,
                    "background_type": _CATEGORY_MAP.get(category, category),
                    "ablation_name": "Full",
                    "full_input": full_input,
                    "ablated_input": full_input,
                    "target_rule_set": rules,
                    "trace_artifacts": {
                        "source_document": str(doc_file),
                        "has_section_structure": bool(sections),
                    },
                })

                # L-only: remove hierarchy + cross-refs, drop edges
                l_text = _remove_crossrefs(_remove_hierarchy(document_text))
                cases.append({
                    "document_id": doc_id,
                    "background_type": _CATEGORY_MAP.get(category, category),
                    "ablation_name": "L-only",
                    "full_input": full_input,
                    "ablated_input": {"document_text": l_text, "rules": rules, "edges": []},
                    "target_rule_set": rules,
                    "trace_artifacts": {
                        "source_document": str(doc_file),
                        "has_section_structure": bool(sections),
                    },
                })

                # L+H: hierarchy preserved, cross-refs removed
                lh_text = _remove_crossrefs(document_text)
                cases.append({
                    "document_id": doc_id,
                    "background_type": _CATEGORY_MAP.get(category, category),
                    "ablation_name": "L+H",
                    "full_input": full_input,
                    "ablated_input": {"document_text": lh_text, "rules": rules, "edges": edges},
                    "target_rule_set": rules,
                    "trace_artifacts": {
                        "source_document": str(doc_file),
                        "has_section_structure": bool(sections),
                    },
                })

                # L+R: hierarchy flattened (markers removed + edges dropped), cross-refs kept
                lr_text = _remove_hierarchy(document_text)
                cases.append({
                    "document_id": doc_id,
                    "background_type": _CATEGORY_MAP.get(category, category),
                    "ablation_name": "L+R",
                    "full_input": full_input,
                    "ablated_input": {"document_text": lr_text, "rules": rules, "edges": []},
                    "target_rule_set": rules,
                    "trace_artifacts": {
                        "source_document": str(doc_file),
                        "has_section_structure": bool(sections),
                    },
                })

                cat_abl_count += 1
                break
        if document_limit is not None and doc_count >= document_limit:
            break
    return cases
