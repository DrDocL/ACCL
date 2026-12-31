from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal
from typing import Any

from accl.methods.dependencies import MethodDependencyReport


REAL_STATUSES = {"real", "not_real"}
CLAIM_SAFE_STATUSES = {"claim_safe", "not_claim_safe"}


@dataclass(frozen=True, slots=True)
class MethodResult:
    method_name: str
    metrics: dict[str, float | None]
    artifacts: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    real_status: Literal["real", "not_real"] = "not_real"
    claim_safe_status: Literal["claim_safe", "not_claim_safe"] = "not_claim_safe"
    claim_gaps: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", dict(self.metrics))
        object.__setattr__(self, "artifacts", dict(self.artifacts))
        object.__setattr__(self, "details", dict(self.details))
        object.__setattr__(self, "claim_gaps", tuple(self.claim_gaps))
        if self.real_status not in REAL_STATUSES:
            raise ValueError(f"Unsupported real_status: {self.real_status}")
        if self.claim_safe_status not in CLAIM_SAFE_STATUSES:
            raise ValueError(f"Unsupported claim_safe_status: {self.claim_safe_status}")


class MethodAdapter:
    canonical_name = ""
    capabilities: frozenset[str] = frozenset()
    is_mock = True

    @property
    def method_name(self) -> str:
        return self.canonical_name

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.canonical_name,
            "capabilities": sorted(self.capabilities),
            "is_mock": self.is_mock,
        }

    def describe_capabilities(self) -> list[str]:
        return sorted(self.capabilities)

    def describe_dependencies(self) -> MethodDependencyReport:
        return MethodDependencyReport(method_name=self.method_name, dependencies=())

    def describe_claim_safety(self) -> dict[str, list[str]]:
        return {}

    def evaluate_structural(self, case: dict[str, Any]) -> MethodResult:
        raise NotImplementedError

    def evaluate_multihop(self, case: dict[str, Any]) -> MethodResult:
        raise NotImplementedError

    def evaluate_variant(self, case: dict[str, Any]) -> MethodResult:
        raise NotImplementedError

    def evaluate_ablation(self, case: dict[str, Any]) -> MethodResult:
        raise NotImplementedError
