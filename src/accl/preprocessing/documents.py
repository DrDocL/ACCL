"""Document preprocessing pipeline.

Adapted from the CLIMB processing pipeline.

Converts raw documents (PDF, JSON, JSONL) into normalized structured records
per the corpus schema defined in docs/DATA_SCHEMA.md.
"""
import json
import os
import re
import hashlib
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger("ACCL_Preprocess")

# ── PII Anonymization patterns ───────────────────────────────────────────────
ANONYMIZATION_PATTERNS = {
    "phone": re.compile(r'(?<!\d)(1[3-9]\d{9}|0\d{2,3}-?\d{7,8})(?!\d)'),
    "email": re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
    "id_card_cn": re.compile(r'[1-9]\d{5}(18|19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]'),
    "ip_address": re.compile(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'),
}

LANGUAGES = ["Chinese", "English"]
CATEGORIES = ["Annual", "Building", "Legal", "Technical"]


def anonymize_text(text: str) -> str:
    """Replace sensitive information with placeholders."""
    if not text:
        return text
    text = ANONYMIZATION_PATTERNS["phone"].sub("[PHONE]", text)
    text = ANONYMIZATION_PATTERNS["email"].sub("[EMAIL]", text)
    text = ANONYMIZATION_PATTERNS["id_card_cn"].sub("[ID_CARD]", text)
    text = ANONYMIZATION_PATTERNS["ip_address"].sub("[IP_ADDR]", text)
    return text


def _clean_pdf_text(text: str) -> str:
    """Normalise whitespace and remove watermark artefacts."""
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'^\s*(watermark|copyright|draft|copie contrôlée)\s*$', '', text, flags=re.IGNORECASE)
    return text.strip()


def extract_pdf_text(pdf_path: str, language: str = "English") -> str | None:
    """Extract text from a PDF using pdfplumber, falling back to OCR."""
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            pages = []
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    pages.append(t)
            if pages:
                return _clean_pdf_text("\n".join(pages))
    except Exception:
        pass

    try:
        from accl.preprocessing.ocr_handler import extract_text_with_ocr
        return extract_text_with_ocr(pdf_path, language)
    except Exception as e:
        logger.error("Extraction failed for %s: %s", pdf_path, e)
        return None


def load_json_text(json_path: str) -> str | None:
    """Extract and concatenate all string fields from a JSON or JSONL file."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        lines = []
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        lines.append(json.loads(line))
                    except json.JSONDecodeError:
                        lines.append(line)
            if lines and isinstance(lines[0], dict):
                data = lines
            else:
                return "\n".join(lines)
        except Exception:
            return None

    parts = []
    _collect_strings(data, parts)
    return " ".join(parts) if parts else None


def _collect_strings(obj, out: list) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings(item, out)


def _checksum_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def process_file(
    file_path: str,
    language: str = "English",
    category: str = "Annual",
    source_type: str = "doc",
    source_identifier: str = "",
) -> dict | None:
    """Process a single document file into a normalized record."""
    ext = os.path.splitext(file_path)[1].lower()
    raw_text = None

    if ext == ".pdf":
        raw_text = extract_pdf_text(file_path, language)
    elif ext in (".json", ".jsonl"):
        raw_text = load_json_text(file_path)
    else:
        logger.warning("Unsupported file type: %s", file_path)
        return None

    if not raw_text or len(raw_text.strip()) < 50:
        logger.warning("No usable text from: %s", file_path)
        return None

    raw_text = anonymize_text(raw_text)
    doc_id = f"{language[:2].upper()}_{category[:3]}_{Path(file_path).stem}"

    return {
        "document_id": doc_id,
        "language": language,
        "domain": category,
        "source_type": source_type,
        "text": raw_text,
        "source_identifier": source_identifier or Path(file_path).name,
        "checksum_sha256": _checksum_sha256(raw_text),
        "processed_at": datetime.utcnow().isoformat(),
    }


def preprocess_documents(
    input_dir: Path,
    output_dir: Path,
    language: str | None = None,
    category: str | None = None,
) -> Path:
    """Process all supported files in *input_dir* and write JSONL output.

    Returns the path to the output file.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    languages = [language] if language else LANGUAGES
    categories = [category] if category else CATEGORIES

    for lang in languages:
        for cat in categories:
            search_dir = input_dir / lang / cat / "doc"
            if not search_dir.is_dir():
                continue
            for root, _, files in os.walk(str(search_dir)):
                for fname in sorted(files):
                    fp = os.path.join(root, fname)
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in (".pdf", ".json", ".jsonl"):
                        continue
                    rec = process_file(fp, language=lang, category=cat)
                    if rec:
                        records.append(rec)

    out_path = output_dir / "documents.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info("Preprocessed %d documents → %s", len(records), out_path)
    return out_path

