#!/usr/bin/env python3
"""Fail on common secret, machine-path, cache, and generated-artifact leaks."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"legacy_pair_split_70_15_15.json", "DISCLOSURE_AUDIT.md", "README.md"}
TEXT_SUFFIXES = {".py", ".toml", ".md", ".json", ".jsonl", ".yml", ".yaml", ".txt", ".cff"}
PATTERNS = {
    "windows_absolute_path": re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?![nrt])"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "api_secret": re.compile(r"(?i)(?:api[_-]?key|secret|password)\s*[=:]\s*['\"]?(?!\s*$|\s*['\"]?$)[A-Za-z0-9_\-]{12,}"),
}


def main() -> int:
    findings = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.name in SKIP or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{path.relative_to(ROOT)}:{line}: {name}")
    forbidden_names = {".env", "__pycache__", ".pytest_cache"}
    for path in ROOT.rglob("*"):
        if path.name in forbidden_names or path.suffix == ".pyc":
            findings.append(f"{path.relative_to(ROOT)}: forbidden generated/secret artifact")
    if findings:
        print("\n".join(findings))
        return 1
    print("Release audit passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
