"""Rule preprocessing pipeline.

Adapted from the CLIMB processing pipeline.

Converts regulation PDFs into normalized structured rule records
per the corpus schema defined in docs/DATA_SCHEMA.md.
"""
import json
from pathlib import Path
from datetime import datetime
import logging

from accl.preprocessing.documents import extract_pdf_text
from accl.preprocessing.rule_cleanup import parse_rules_from_text, deduplicate_rules

logger = logging.getLogger("ACCL_Preprocess")


def preprocess_rules(
    input_dir: Path,
    output_dir: Path,
    language: str | None = None,
    category: str | None = None,
) -> Path:
    """Process regulation PDFs and write normalized JSONL output.

    Returns the path to the output file.
    """
    from accl.preprocessing.documents import LANGUAGES, CATEGORIES as _CATS

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    languages = [language] if language else LANGUAGES
    categories = [category] if category else _CATS
    all_rules = []

    for lang in languages:
        for cat in categories:
            search_dir = input_dir / lang / cat / "regulation"
            if not search_dir.is_dir():
                logger.debug("Skipping missing regulation dir: %s", search_dir)
                continue
            for fpath in sorted(search_dir.glob("*")):
                if fpath.suffix.lower() != ".pdf":
                    continue
                logger.info("Parsing regulation PDF: %s", fpath.name)
                text = extract_pdf_text(str(fpath), language=lang)
                if not text:
                    logger.warning("No text extracted from: %s", fpath.name)
                    continue

                source_id = fpath.stem.replace(" ", "_").lower()
                rules = parse_rules_from_text(text, language=lang, source_identifier=source_id)
                all_rules.extend(rules)

    unique_rules = deduplicate_rules(all_rules)
    for i, rule in enumerate(unique_rules):
        rule["rule_id"] = f"RULE_{i:06d}"

    out_path = output_dir / "rules.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for rule in unique_rules:
            f.write(json.dumps(rule, ensure_ascii=False) + "\n")

    logger.info("Preprocessed %d rules (%d unique) → %s", len(all_rules), len(unique_rules), out_path)
    return out_path

