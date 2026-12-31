from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from accl.methods.registry import get_method_spec


@dataclass(slots=True)
class ExperimentRun:
    experiment_type: str
    run_id: str
    output_dir: Path
    method_names: list[str]
    dataset_root: Path
    params: dict[str, Any] = field(default_factory=dict)


class ExperimentBase(ABC):
    experiment_type = ""

    def __init__(self, run: ExperimentRun):
        self.run = run

    @abstractmethod
    def build_cases(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def evaluate_case(self, adapter: Any, case: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def execute(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        capability_name = self.experiment_type
        for case in self.build_cases():
            for method_name in self.run.method_names:
                spec = get_method_spec(method_name)
                if capability_name not in spec.capabilities:
                    raise ValueError(f"Method '{method_name}' does not support experiment '{capability_name}'")
                adapter = spec.adapter_cls()
                rows.append(self.evaluate_case(adapter, case))
        return rows

    def write_results(self, rows: list[dict[str, Any]]) -> Path:
        path = self.run.output_dir / f"{self.experiment_type}_{self.run.run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
