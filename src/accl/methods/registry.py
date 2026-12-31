"""Updated method registry including reviewer-requested experiment adapters."""
from dataclasses import dataclass

from accl.methods.delp import DeLPAdapter
from accl.methods.neural_conflict import NeuralConflictAdapter
from accl.methods.qwen import QwenPlusAdapter
from accl.methods.rag_compliance import RAGComplianceAdapter
from accl.methods.delp_sensitivity import DeLPHierarchyAdapter, DeLPOntologyAdapter
from accl.methods.topology_adapters import (
    TopologyDeLPAdapter,
    TopologyNeuralAdapter,
    TopologyQwenAdapter,
    TopologyRAGAdapter,
)
from accl.methods.gemini import GeminiAdapter


@dataclass(frozen=True, slots=True)
class MethodSpec:
    canonical_name: str
    adapter_cls: type
    capabilities: frozenset[str]
    is_mock: bool
    grounding_type: str
    grounding_source: str


_REGISTERED_ADAPTERS = [
    # Main evaluation methods
    DeLPAdapter,
    NeuralConflictAdapter,
    QwenPlusAdapter,
    RAGComplianceAdapter,
    # Symbolic sensitivity (S2, S3)
    DeLPHierarchyAdapter,
    DeLPOntologyAdapter,
    # Topology-aware mitigation
    TopologyDeLPAdapter,
    TopologyNeuralAdapter,
    TopologyQwenAdapter,
    TopologyRAGAdapter,
    # LLM sensitivity
    GeminiAdapter,
]

_GROUNDING = {
    # Main
    "DeLP": ("paper_backed", "Azam et al. 2025"),
    "NeuralConflict": ("paper_backed", "Huang et al. 2024"),
    "Qwen-Plus": ("implementation_backed_baseline", "ACCL hosted Qwen baseline"),
    "RAG-Compliance": ("paper_backed", "Sun et al. 2025"),
    # Symbolic sensitivity
    "DeLP-Hierarchy": ("variant", "ACCL R&R symbolic sensitivity S2"),
    "DeLP-Ontology": ("variant", "ACCL R&R symbolic sensitivity S3"),
    # Topology-aware mitigation
    "Topo-DeLP": ("variant", "ACCL R&R topology mitigation"),
    "Topo-Neural": ("variant", "ACCL R&R topology mitigation"),
    "Topo-Qwen": ("variant", "ACCL R&R topology mitigation"),
    "Topo-RAG": ("variant", "ACCL R&R topology mitigation"),
    # LLM sensitivity
    "Gemini-2.5-Pro": ("variant", "ACCL R&R LLM sensitivity"),
}

_REGISTERED_NAMES = {adapter_cls.canonical_name for adapter_cls in _REGISTERED_ADAPTERS}
if _REGISTERED_NAMES != set(_GROUNDING):
    raise RuntimeError(
        f"Method grounding mismatch. "
        f"Registered: {_REGISTERED_NAMES - set(_GROUNDING)}. "
        f"Grounded: {set(_GROUNDING) - _REGISTERED_NAMES}"
    )


def _build_spec(adapter_cls: type) -> MethodSpec:
    grounding_type, grounding_source = _GROUNDING[adapter_cls.canonical_name]
    is_mock_val = adapter_cls.is_mock
    if not isinstance(is_mock_val, bool):
        is_mock_val = False
    return MethodSpec(
        canonical_name=adapter_cls.canonical_name,
        adapter_cls=adapter_cls,
        capabilities=adapter_cls.capabilities,
        is_mock=is_mock_val,
        grounding_type=grounding_type,
        grounding_source=grounding_source,
    )


def list_method_specs() -> list[MethodSpec]:
    return [_build_spec(adapter_cls) for adapter_cls in _REGISTERED_ADAPTERS]


def get_method_spec(name: str) -> MethodSpec:
    for adapter_cls in _REGISTERED_ADAPTERS:
        if adapter_cls.canonical_name == name:
            return _build_spec(adapter_cls)
    raise KeyError(name)
