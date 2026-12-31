from accl.experiments.ablation import AblationExperiment
from accl.experiments.multihop import MultihopExperiment
from accl.experiments.scalability import ScalabilityExperiment
from accl.experiments.structural import StructuralExperiment
from accl.experiments.variant import VariantExperiment
from accl.experiments.reviewer_experiments import (
    SymbolicSensitivityExperiment,
    TopologyMitigationExperiment,
    LLMSensitivityExperiment,
)


_EXPERIMENTS = {
    "structural": StructuralExperiment,
    "multihop": MultihopExperiment,
    "variant": VariantExperiment,
    "ablation": AblationExperiment,
    "scalability": ScalabilityExperiment,
    "symbolic_sensitivity": SymbolicSensitivityExperiment,
    "topology_mitigation": TopologyMitigationExperiment,
    "llm_sensitivity": LLMSensitivityExperiment,
}


def list_experiment_types() -> list[str]:
    return list(_EXPERIMENTS)


def get_experiment_class(name: str):
    return _EXPERIMENTS[name]
