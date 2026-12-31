from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ExternalRoots:
    raw_data: Path
    processed_data: Path
    annotated_data: Path
    generated_doc: Path
    generated_data: Path

    def as_dict(self) -> dict[str, Path]:
        return {
            "raw_data": self.raw_data,
            "processed_data": self.processed_data,
            "annotated_data": self.annotated_data,
            "generated_doc": self.generated_doc,
            "generated_data": self.generated_data,
        }

    def missing(self) -> list[str]:
        return [name for name, path in self.as_dict().items() if not path.is_dir()]
