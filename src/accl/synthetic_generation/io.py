import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Union

from .models import VariantDocument


def _write_jsonl(path: Path, header: Mapping[str, Any], records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(header), ensure_ascii=False) + "\n")
            for record in records:
                handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise


def write_variant_outputs(
    generated_doc_root: Union[str, Path],
    generated_data_root: Union[str, Path],
    doc: VariantDocument,
    content: str,
) -> None:
    doc_root = Path(generated_doc_root) / doc.language / doc.category / "doc"
    data_root = Path(generated_data_root) / doc.language / doc.category

    _write_jsonl(
        doc_root / f"{doc.doc_id}.jsonl",
        {
            "doc_id": doc.doc_id,
            "language": doc.language,
            "category": doc.category,
            "title": doc.title,
            "content": content,
        },
        [],
    )
    _write_jsonl(
        data_root / f"{doc.doc_id}_rule_batched_annotation.jsonl",
        {"doc_id": doc.doc_id, "file_type": "rule_batched_annotation"},
        doc.derived_annotation,
    )
    _write_jsonl(
        data_root / f"{doc.doc_id}_rule_evidence.jsonl",
        {"doc_id": doc.doc_id, "file_type": "rule_evidence_detailed"},
        doc.derived_evidence,
    )
