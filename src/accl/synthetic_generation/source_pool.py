import json
import os
import re
from typing import Dict, List, Optional, Tuple

from .models import SourceDocument, SourceSegment
from .validators import validate_generated_content_cleanliness


MAX_SOURCE_SEGMENT_LENGTH = 50000
_SOURCE_META_KEYS = {"doc_id", "language", "category", "title", "content", "file_type"}
_TARGET_SOURCE_SEGMENT_SIZE = 1800
_MAX_CHINESE_ARTICLE_SEGMENT_SIZE = 160


def _segment_matches_language(part: str, language: str) -> bool:
    chinese = len(re.findall(r"[\u4e00-\u9fff]", part or ""))
    latin = len(re.findall(r"[A-Za-z]", part or ""))
    if not (part or "").strip():
        return False

    if language == "Chinese":
        if chinese == 0:
            return False
        return chinese >= latin

    if latin == 0:
        return False
    return latin >= chinese * 3


def _parse_segment_range(segment_location: str) -> Optional[Tuple[int, int]]:
    match = re.match(r"Chars\s+(\d+)-(\d+)", segment_location or "")
    if not match:
        return None

    start, end = int(match.group(1)), int(match.group(2))
    if end <= start:
        return None
    return start, end


def _load_evidence_map(evidence_file: str) -> Tuple[
    Dict[str, List[str]],
    List[Tuple[int, int, str]],
    Dict[str, str],
    Dict[str, List[Dict[str, object]]],
]:
    if not os.path.isfile(evidence_file):
        return {}, [], {}, {}

    evidence_map: Dict[str, List[str]] = {}
    segment_rule_ranges: List[Tuple[int, int, str]] = []
    evidence_text_by_rule: Dict[str, str] = {}
    segment_analyses_by_rule: Dict[str, List[Dict[str, object]]] = {}
    with open(evidence_file, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not line.strip():
                continue
            record = json.loads(line)
            evidence_text = record.get("evidence_text", "")
            rule_id = record.get("rule_id", "")
            if evidence_text and rule_id:
                evidence_map.setdefault(evidence_text, []).append(rule_id)
                evidence_text_by_rule[rule_id] = evidence_text

            analyses = record.get("segment_analyses", [])
            if rule_id and analyses:
                segment_analyses_by_rule[rule_id] = list(analyses)
                if not evidence_text_by_rule.get(rule_id):
                    for analysis in analyses:
                        analysis_evidence = analysis.get("evidence")
                        if analysis_evidence:
                            evidence_text_by_rule[rule_id] = analysis_evidence
                            break

            for analysis in analyses:
                segment_range = _parse_segment_range(analysis.get("segment_location", ""))
                if segment_range and rule_id:
                    segment_rule_ranges.append((*segment_range, rule_id))
    return evidence_map, segment_rule_ranges, evidence_text_by_rule, segment_analyses_by_rule


def _load_annotation_status_map(annotation_file: str) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Dict[str, object]]]:
    if not os.path.isfile(annotation_file):
        return {}, {}, {}

    status_map: Dict[str, str] = {}
    rule_content_map: Dict[str, str] = {}
    stage2_consolidation_map: Dict[str, Dict[str, object]] = {}
    with open(annotation_file, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not line.strip():
                continue
            record = json.loads(line)
            rule_id = record.get("rule_id", "")
            final_determination = record.get("final_determination") or {}
            status = final_determination.get("compliance_status", "")
            if rule_id and status:
                status_map[rule_id] = status
            if rule_id:
                rule_content_map[rule_id] = record.get("rule_content", "")
                stage2_consolidation_map[rule_id] = record.get("stage2_consolidation") or {}
    return status_map, rule_content_map, stage2_consolidation_map


def _clean_segment_text(part: str) -> str:
    text = (part or "").strip()
    if not text:
        return ""

    def _decode_fragment(fragment: str) -> str:
        try:
            return json.loads(f'"{fragment}"').strip()
        except Exception:
            repaired = fragment.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")
            repaired = repaired.replace(r'\"', '"').replace("\\\\", "\\")
            return repaired.strip()

    chunk_match = re.search(r'"chunk_text"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if chunk_match:
        return _decode_fragment(chunk_match.group(1))

    append_match = re.search(r'"append_text"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if append_match:
        return _decode_fragment(append_match.group(1))

    if text.startswith("{") and text.endswith("}"):
        try:
            payload = json.loads(text)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            extracted = payload.get("chunk_text") or payload.get("append_text") or ""
            return extracted.strip()

    return text


def _extract_document_title_and_content(record: Dict[str, object], fallback_name: str) -> Tuple[str, str]:
    title = str(record.get("title") or "").strip()
    content = str(record.get("content") or "").strip()
    if content:
        if content.startswith("{") and content.endswith("}"):
            try:
                parsed_content = json.loads(content)
            except Exception:
                parsed_content = None
            if isinstance(parsed_content, dict):
                record = parsed_content
                title = title or str(next(iter(parsed_content.keys()), fallback_name)).strip()
                content = ""
            else:
                return title, content
        else:
            return title, content

    if not record:
        return title or fallback_name, content

    section_parts: List[str] = []
    first_section_title = ""
    for key, value in record.items():
        if key in _SOURCE_META_KEYS:
            continue
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        if not first_section_title:
            first_section_title = str(key).strip()
        if text.startswith(str(key)):
            text = text[len(str(key)):].lstrip("\n\r\t ：:")
        section_parts.append(text)

    if not section_parts:
        return title or fallback_name, content

    derived_title = title or first_section_title or fallback_name
    return derived_title, "\n\n".join(section_parts)


def _is_valid_source_segment(part: str, language: str) -> bool:
    if len(part) > MAX_SOURCE_SEGMENT_LENGTH:
        return False

    if not validate_generated_content_cleanliness(part):
        return False

    return _segment_matches_language(part, language)


def _chunk_large_part(part: str) -> List[str]:
    normalized = (part or "").strip()
    if not normalized:
        return []
    if len(normalized) <= _TARGET_SOURCE_SEGMENT_SIZE:
        return [normalized]

    def _looks_like_natural_language(text: str) -> bool:
        if len(set(text)) <= 4:
            return False
        words = re.findall(r"[A-Za-z]{2,}", text)
        return len(words) >= 20

    def _slice_by_width(text: str) -> List[str]:
        chunks: List[str] = []
        cursor = 0
        while cursor < len(text):
            end = min(cursor + _TARGET_SOURCE_SEGMENT_SIZE, len(text))
            chunk = text[cursor:end].strip()
            if chunk:
                chunks.append(chunk)
            cursor = end
        return chunks

    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    if len(lines) <= 1:
        if not _looks_like_natural_language(normalized):
            return []
        return _slice_by_width(normalized)

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for line in lines:
        if len(line) > _TARGET_SOURCE_SEGMENT_SIZE:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            chunks.extend(_slice_by_width(line))
            continue
        projected = current_len + len(line) + (1 if current else 0)
        if current and projected > _TARGET_SOURCE_SEGMENT_SIZE:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
            continue
        current.append(line)
        current_len = projected

    if current:
        chunks.append("\n".join(current))
    return chunks or _slice_by_width(normalized)


def _merge_rule_segment_analyses(
    current: Dict[str, List[Dict[str, object]]],
    incoming: Dict[str, List[Dict[str, object]]],
) -> Dict[str, List[Dict[str, object]]]:
    merged = {rule_id: list(analyses) for rule_id, analyses in current.items()}
    for rule_id, analyses in incoming.items():
        merged.setdefault(rule_id, []).extend(analyses)
    return merged


def _looks_like_chinese_article_segment(text: str) -> bool:
    return bool(re.match(r"^第[一二三四五六七八九十百千万零两0-9]+条\b", (text or "").strip()))


def _merge_chinese_part_entries(part_entries: List[Dict[str, object]]) -> List[Dict[str, object]]:
    if not part_entries:
        return []

    merged_entries: List[Dict[str, object]] = []
    current_entry = dict(part_entries[0])
    for next_entry in part_entries[1:]:
        current_text = str(current_entry["text"])
        next_text = str(next_entry["text"])
        projected_length = len(current_text) + 2 + len(next_text)
        should_merge = (
            projected_length <= _TARGET_SOURCE_SEGMENT_SIZE
            and len(current_text) <= _MAX_CHINESE_ARTICLE_SEGMENT_SIZE
            and len(next_text) <= _MAX_CHINESE_ARTICLE_SEGMENT_SIZE
            and _looks_like_chinese_article_segment(current_text)
            and _looks_like_chinese_article_segment(next_text)
        )
        if not should_merge:
            merged_entries.append(current_entry)
            current_entry = dict(next_entry)
            continue

        merged_rule_ids = sorted(set(current_entry["evidence_rule_ids"]) | set(next_entry["evidence_rule_ids"]))
        current_entry = {
            "text": f"{current_text}\n\n{next_text}",
            "evidence_rule_ids": merged_rule_ids,
            "inherited_rule_statuses": {
                **current_entry["inherited_rule_statuses"],
                **next_entry["inherited_rule_statuses"],
            },
            "rule_contents": {
                **current_entry["rule_contents"],
                **next_entry["rule_contents"],
            },
            "rule_stage2_consolidations": {
                **current_entry["rule_stage2_consolidations"],
                **next_entry["rule_stage2_consolidations"],
            },
            "rule_evidence_texts": {
                **current_entry["rule_evidence_texts"],
                **next_entry["rule_evidence_texts"],
            },
            "rule_segment_analyses": _merge_rule_segment_analyses(
                current_entry["rule_segment_analyses"],
                next_entry["rule_segment_analyses"],
            ),
        }

    merged_entries.append(current_entry)
    return merged_entries


def _split_segments(
    title: str,
    content: str,
    evidence_map: Dict[str, List[str]],
    segment_rule_ranges: List[Tuple[int, int, str]],
    annotation_status_map: Dict[str, str],
    rule_content_map: Dict[str, str],
    stage2_consolidation_map: Dict[str, Dict[str, object]],
    evidence_text_by_rule: Dict[str, str],
    segment_analyses_by_rule: Dict[str, List[Dict[str, object]]],
    language: str,
) -> List[SourceSegment]:
    normalized = (content or "").replace("\r\n", "\n")
    normalized_title = (title or "").replace("\r\n", "\n").strip()
    parts = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    if parts and parts[0] == normalized_title:
        parts = parts[1:]
    segments: List[SourceSegment] = []
    part_entries: List[Dict[str, object]] = []
    content_cursor = normalized.find(parts[0]) if parts else 0

    for part in parts:
        part = _clean_segment_text(part)
        if not part:
            continue
        part_start = normalized.find(part, content_cursor)
        if part_start < 0:
            part_start = normalized.find(part)
        part_end = part_start + len(part) if part_start >= 0 else -1
        if part_start >= 0:
            content_cursor = part_end

        matched_rules: List[str] = []
        for evidence_text, rule_ids in evidence_map.items():
            if evidence_text in part:
                matched_rules.extend(rule_ids)
        if part_start >= 0:
            for range_start, range_end, rule_id in segment_rule_ranges:
                if part_start < range_end and part_end > range_start:
                    matched_rules.append(rule_id)

        unique_rules = sorted(set(matched_rules))
        inherited_rule_statuses = {
            rule_id: annotation_status_map[rule_id]
            for rule_id in unique_rules
            if rule_id in annotation_status_map
        }
        rule_contents = {
            rule_id: rule_content_map[rule_id]
            for rule_id in unique_rules
            if rule_id in rule_content_map
        }
        rule_stage2_consolidations = {
            rule_id: stage2_consolidation_map[rule_id]
            for rule_id in unique_rules
            if rule_id in stage2_consolidation_map
        }
        rule_evidence_texts = {
            rule_id: evidence_text_by_rule[rule_id]
            for rule_id in unique_rules
            if rule_id in evidence_text_by_rule
        }
        rule_segment_analyses = {
            rule_id: segment_analyses_by_rule[rule_id]
            for rule_id in unique_rules
            if rule_id in segment_analyses_by_rule
        }

        part_entries.append(
            {
                "text": part,
                "evidence_rule_ids": unique_rules,
                "inherited_rule_statuses": inherited_rule_statuses,
                "rule_contents": rule_contents,
                "rule_stage2_consolidations": rule_stage2_consolidations,
                "rule_evidence_texts": rule_evidence_texts,
                "rule_segment_analyses": rule_segment_analyses,
            }
        )

    if language == "Chinese":
        part_entries = _merge_chinese_part_entries(part_entries)

    segment_index = 0
    for part_entry in part_entries:
        for chunk in _chunk_large_part(str(part_entry["text"])):
            if not _is_valid_source_segment(chunk, language):
                continue
            segments.append(
                SourceSegment(
                    source_doc_id="",
                    section_name=f"Segment {segment_index}",
                    text=chunk,
                    order_index=segment_index,
                    evidence_rule_ids=part_entry["evidence_rule_ids"],
                    inherited_rule_statuses=part_entry["inherited_rule_statuses"],
                    rule_contents=part_entry["rule_contents"],
                    rule_stage2_consolidations=part_entry["rule_stage2_consolidations"],
                    rule_evidence_texts=part_entry["rule_evidence_texts"],
                    rule_segment_analyses=part_entry["rule_segment_analyses"],
                )
            )
            segment_index += 1

    return segments


def load_source_documents(
    generated_doc_dir: str,
    generated_data_dir: str,
    language: str,
    category: str,
) -> List[SourceDocument]:
    doc_dir = os.path.join(generated_doc_dir, language, category, "doc")
    data_dir = os.path.join(generated_data_dir, language, category)
    results: List[SourceDocument] = []

    if not os.path.isdir(doc_dir):
        return results

    for name in sorted(os.listdir(doc_dir)):
        if not name.endswith(".jsonl"):
            continue

        with open(os.path.join(doc_dir, name), "r", encoding="utf-8") as file_obj:
            records = [json.loads(line) for line in file_obj if line.strip()]
        if not records:
            continue
        if len(records) > 1:
            raise ValueError(f"Expected single-record document file, got {len(records)} records: {name}")
        record = records[0]
        doc_id = record.get("doc_id") or name[:-6]
        title, content = _extract_document_title_and_content(record, doc_id)

        evidence_file = os.path.join(data_dir, f"{doc_id}_rule_evidence.jsonl")
        annotation_file = os.path.join(data_dir, f"{doc_id}_rule_batched_annotation.jsonl")
        evidence_map, segment_rule_ranges, evidence_text_by_rule, segment_analyses_by_rule = _load_evidence_map(evidence_file)
        annotation_status_map, rule_content_map, stage2_consolidation_map = _load_annotation_status_map(annotation_file)
        segments = _split_segments(
            title,
            content,
            evidence_map,
            segment_rule_ranges,
            annotation_status_map,
            rule_content_map,
            stage2_consolidation_map,
            evidence_text_by_rule,
            segment_analyses_by_rule,
            language,
        )
        if not segments:
            continue
        if len(segments) <= 1 and len(content) > 100000:
            continue
        for segment in segments:
            segment.source_doc_id = doc_id

        results.append(
            SourceDocument(
                doc_id=doc_id,
                language=record.get("language", language),
                category=record.get("category", category),
                title=title,
                content=content,
                segments=segments,
            )
        )

    return results
