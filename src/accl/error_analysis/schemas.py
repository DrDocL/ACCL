from dataclasses import dataclass
from typing import Any

from .taxonomy import PAPER_ERROR_TAXONOMY


@dataclass(frozen=True, slots=True)
class ErrorCaseRecord:
    experiment_type: str
    method: str
    document_id: str
    source_key: str
    background_type: str
    gold_label: bool
    pred_label: bool
    decision_artifacts: dict[str, Any]
    prelabel_category: str
    reviewed_category: str
    secondary_category: str
    review_notes: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision_artifacts", dict(self.decision_artifacts))
        if self.method not in PAPER_ERROR_TAXONOMY:
            raise ValueError(f"Unknown error-analysis method: {self.method}")

        valid_categories = set(PAPER_ERROR_TAXONOMY[self.method]) | {"", "unclassified"}
        for field_name in ("prelabel_category", "reviewed_category", "secondary_category"):
            value = getattr(self, field_name)
            if value not in valid_categories:
                raise ValueError(f"Invalid category '{value}' for method '{self.method}'")
