import json
import re
from pathlib import Path


_CATEGORY_MAP = {
    "Annual": "annual_report",
    "Building": "building_code",
    "Legal": "legal_contract",
    "Technical": "technical_manual",
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _extract_char_range(segment_location: str) -> tuple[int, int]:
    match = re.search(r"Chars\s+(\d+)-(\d+)", segment_location)
    if not match:
        raise ValueError(f"Unsupported segment_location format: {segment_location}")
    return int(match.group(1)), int(match.group(2))


def _char_bucket(span: int) -> str:
    if span < 50:
        return "short"
    if span < 500:
        return "medium"
    return "long"


def build_multihop_cases_from_annotations(
    document_path: Path,
    rule_path: Path,
    evidence_path: Path,
    annotation_path: Path,
) -> list[dict]:
    document = _read_json(document_path)
    rules = {row["rule_id"]: row for row in _read_jsonl(rule_path)}
    evidence_rows = _read_jsonl(evidence_path)[1:]
    annotation_rows = _read_jsonl(annotation_path)[1:]
    annotations = {row["rule_id"]: row for row in annotation_rows}

    document_text = document["content"]
    cases = []
    for row in evidence_rows:
        relevant_segments = [segment for segment in row.get("segment_analyses", []) if segment.get("is_relevant")]
        if len(relevant_segments) < 2:
            continue
        deduplicated_segments = []
        seen_locations = set()
        for segment in relevant_segments:
            location = segment["segment_location"]
            if location in seen_locations:
                continue
            seen_locations.add(location)
            deduplicated_segments.append(segment)
        if len(deduplicated_segments) < 2:
            continue
        char_ranges = [_extract_char_range(segment["segment_location"]) for segment in deduplicated_segments]
        starts = [cr[0] for cr in char_ranges]
        span = max(starts) - min(starts)
        if span <= 0:
            continue
        evidence_nodes = [f"{segment['segment_id']}_{start}" for segment, start in zip(deduplicated_segments, starts)]
        evidence_texts = {}
        annotated_evidence_summaries = {}
        for segment, (char_start, char_end) in zip(deduplicated_segments, char_ranges):
            node_id = f"{segment['segment_id']}_{char_start}"
            raw_text = document_text[char_start:char_end]
            evidence_texts[node_id] = raw_text
            annotated_evidence_summaries[node_id] = segment.get("evidence", "")
        final = annotations[row["rule_id"]].get("final_determination", {}).get("compliance_status")
        if final not in ("compliant", "non_compliant"):
            continue
        cases.append(
            {
                "document_id": row["document_id"],
                "background_type": _CATEGORY_MAP[row["category"]],
                "rule_id": row["rule_id"],
                "rule_text": rules[row["rule_id"]]["rule_content"],
                "evidence_nodes": evidence_nodes,
                "character_start_range": span, "span": None,
                "character_bucket": _char_bucket(span),
                "true_label": final == "compliant",
                "trace_artifacts": {
                    "document_source_path": str(document_path),
                    "annotation_source_path": str(evidence_path),
                    "batched_annotation_source_path": str(annotation_path),
                    "document_text": document_text,
                    "segment_analyses": deduplicated_segments,
                    "evidence_texts": evidence_texts,
                    "annotated_evidence_summaries": annotated_evidence_summaries,
                },
            }
        )
    return cases


def _resolve_doc_file(dataset_root: Path, language: str, category: str, doc_id: str) -> Path | None:
    candidates = [
        dataset_root / "processed_data" / language / category / "doc" / f"{doc_id}.jsonl",
        dataset_root / "processed_data" / language / category / "doc" / f"{doc_id}.json",
        dataset_root / "generated_doc" / language / category / "doc" / f"{doc_id}.jsonl",
        dataset_root / "generated_doc" / language / category / "doc" / f"{doc_id}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _category_from_map(category: str) -> str:
    return _CATEGORY_MAP.get(category, "unknown")


def build_multihop_cases_from_generated(
    dataset_root: Path,
    language: str,
    category: str,
    document_limit: int | None = None,
) -> list[dict]:
    rule_path = dataset_root / "processed_rule" / language / category / f"{language}_{category}_regulation_rules.jsonl"
    if not rule_path.exists():
        return []
    rules = {row["rule_id"]: row for row in _read_jsonl(rule_path)}

    gen_dir = dataset_root / "generated_data" / language / category
    ann_files = sorted(gen_dir.glob(f"{language}_{category}_*_rule_batched_annotation.jsonl"))
    if document_limit is not None:
        ann_files = ann_files[:document_limit]

    cases = []
    for ann_file in ann_files:
        doc_id = ann_file.stem.replace("_rule_batched_annotation", "")
        ev_file = gen_dir / f"{doc_id}_rule_evidence.jsonl"
        if not ev_file.exists():
            continue

        # Load the target document (being evaluated)
        target_doc_path = _resolve_doc_file(dataset_root, language, category, doc_id)
        if target_doc_path is None:
            continue
        target_doc = _read_json(target_doc_path)
        document_text = target_doc.get("content", target_doc.get("text", ""))

        # Load evidence and annotation rows keyed by rule_id (skip header line)
        evidence_rows = {}
        for line in ev_file.read_text(encoding="utf-8").splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            evidence_rows[ev["rule_id"]] = ev

        annotation_rows = {}
        for line in ann_file.read_text(encoding="utf-8").splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            ann = json.loads(line)
            annotation_rows[ann["rule_id"]] = ann

        shared_rule_ids = set(evidence_rows) & set(annotation_rows)
        for rule_id in sorted(shared_rule_ids):
            ev_row = evidence_rows[rule_id]
            ann_row = annotation_rows[rule_id]
            segments = [s for s in ev_row.get("segment_analyses", []) if s.get("is_relevant")]
            if not segments:
                continue
            deduped = []
            seen = set()
            for s in segments:
                loc = s["segment_location"]
                if loc in seen:
                    continue
                seen.add(loc)
                deduped.append(s)
            if not deduped:
                continue

            # Resolve source document for evidence text extraction
            source_doc_id = ev_row.get("source_doc_id")
            source_doc_text = document_text  # default to target doc
            if source_doc_id and source_doc_id != doc_id:
                source_doc_path = _resolve_doc_file(dataset_root, language, category, source_doc_id)
                if source_doc_path:
                    source_doc = _read_json(source_doc_path)
                    source_doc_text = source_doc.get("content", source_doc.get("text", document_text))

            char_ranges = [_extract_char_range(s["segment_location"]) for s in deduped]
            starts = [cr[0] for cr in char_ranges]
            evidence_nodes = [f"{s['segment_id']}_{start}" for s, start in zip(deduped, starts)]
            evidence_texts = {}
            for s, (cs, ce) in zip(deduped, char_ranges):
                nid = f"{s['segment_id']}_{cs}"
                evidence_texts[nid] = source_doc_text[cs:ce]

            span = max(starts) - min(starts) if len(starts) > 1 else 0
            final_status = ann_row.get("final_determination", {}).get("compliance_status")
            if final_status not in ("compliant", "non_compliant"):
                continue
            cases.append({
                "document_id": doc_id,
                "background_type": _category_from_map(category),
                "rule_id": rule_id,
                "rule_text": rules[rule_id]["rule_content"] if rule_id in rules else ann_row.get("rule_content", ""),
                "evidence_nodes": evidence_nodes,
                "character_start_range": span, "span": None,
                "character_bucket": _char_bucket(span) if span > 0 else "single",
                "true_label": final_status == "compliant",
                "trace_artifacts": {
                    "document_source_path": str(target_doc_path),
                    "evidence_source_path": str(ev_file),
                    "annotation_source_path": str(ann_file),
                    "document_text": document_text,
                    "segment_analyses": deduped,
                    "evidence_texts": evidence_texts,
                    "annotated_evidence_summaries": {
                        nid: deduped[i].get("evidence", "")
                        for i, nid in enumerate(evidence_nodes)
                    },
                },
            })
    return cases


def build_multihop_cases_for_generated_category(
    dataset_root: Path, language: str, category: str, document_limit: int | None = None
) -> list[dict]:
    return build_multihop_cases_from_generated(
        dataset_root=dataset_root,
        language=language,
        category=category,
        document_limit=document_limit,
    )


def build_multihop_cases_for_category(dataset_root: Path, language: str, category: str, document_limit: int | None = None) -> list[dict]:
    doc_dir = dataset_root / "processed_data" / language / category / "doc"
    rule_path = dataset_root / "processed_rule" / language / category / f"{language}_{category}_regulation_rules.jsonl"
    annotation_dir = dataset_root / "annotated_data" / language / category

    cases = []
    docs_used = 0
    for document_path in sorted(doc_dir.glob(f"{language}_{category}_*.json*")):
        if document_limit is not None and docs_used >= document_limit:
            break
        document_id = document_path.stem
        evidence_path = annotation_dir / f"{document_id}_rule_evidence.jsonl"
        annotation_path = annotation_dir / f"{document_id}_rule_batched_annotation.jsonl"
        if not evidence_path.exists() or not annotation_path.exists() or not rule_path.exists():
            continue
        doc_cases = build_multihop_cases_from_annotations(
            document_path=document_path,
            rule_path=rule_path,
            evidence_path=evidence_path,
            annotation_path=annotation_path,
        )
        if doc_cases:
            docs_used += 1
        cases.extend(doc_cases)
    return cases
