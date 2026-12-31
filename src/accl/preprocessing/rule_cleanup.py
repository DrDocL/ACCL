"""Rule parsing and cleanup utilities."""

import json
import os
import re
from typing import Dict, List


CHINESE_NOISE_KEYWORDS = [
    "主编单位", "参编单位", "批准部门", "施行日期",
    "前言", "公告", "起草人员", "审查人员",
    "邮政编码", "关于发布", "中华人民共和国住房和城乡建设部",
]

ENGLISH_NOISE_KEYWORDS = [
    "letter from the ceo", "detailed guidelines for writing",
    "general structure of the annual report", "table of contents",
    "design elements", "visual appeal", "to shareholders",
]

CHINESE_RULE_HINTS = ["应当", "不得", "必须", "不应", "严禁", "禁止", "可以"]
ENGLISH_RULE_HINTS = ["must", "shall", "should", "required", "comply", "prohibit", "not be"]


def _normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[，。；：、,.!?:;\-—()（）\[\]{}\"'`]+", "", text)
    return text


def _is_noise_line(line: str, language: str = "English") -> bool:
    """Check whether a line should be excluded as boilerplate/metadata noise."""
    normalized = _normalize_text(line)
    if len(normalized) < 10:
        return True
    keywords = CHINESE_NOISE_KEYWORDS if language == "Chinese" else ENGLISH_NOISE_KEYWORDS
    for kw in keywords:
        if _normalize_text(kw) in normalized:
            return True
    return False


def _is_potential_rule(line: str, language: str = "English") -> bool:
    """Check if a line contains rule-oriented language keywords."""
    normalized = _normalize_text(line)
    hints = CHINESE_RULE_HINTS if language == "Chinese" else ENGLISH_RULE_HINTS
    return any(hint in normalized for hint in hints)


def parse_rules_from_text(
    text: str,
    language: str = "English",
    source_identifier: str = "",
    min_rule_length: int = 20,
) -> List[Dict]:
    """Parse normalized rule records from pre-extracted regulation text.

    Returns a list of dicts with keys:
        rule_id, rule_content, language, deontic_type,
        source_identifier
    """
    rules = []
    lines = text.split("\n")
    rule_idx = 0

    for line in lines:
        line = line.strip()
        if not line or _is_noise_line(line, language):
            continue
        if len(line) < min_rule_length:
            continue
        if _is_potential_rule(line, language):
            rule_id = f"rule_{source_identifier}_{rule_idx:04d}" if source_identifier else f"rule_{rule_idx:04d}"
            rule = {
                "rule_id": rule_id,
                "rule_content": line,
                "language": language,
                "source_identifier": source_identifier,
            }
            rules.append(rule)
            rule_idx += 1

    return rules


def deduplicate_rules(rules: List[Dict]) -> List[Dict]:
    """Remove duplicate rules (by normalized content)."""
    seen = set()
    unique = []
    for r in rules:
        norm = _normalize_text(r["rule_content"])
        if norm not in seen:
            seen.add(norm)
            unique.append(r)
    return unique

