from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TraceBundle:
    input_evidence: dict = field(default_factory=dict)
    decision_evidence: dict = field(default_factory=dict)
    metric_evidence: dict = field(default_factory=dict)
    failure_evidence: dict = field(default_factory=dict)
    config_evidence: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_evidence", dict(self.input_evidence))
        object.__setattr__(self, "decision_evidence", dict(self.decision_evidence))
        object.__setattr__(self, "metric_evidence", dict(self.metric_evidence))
        object.__setattr__(self, "failure_evidence", dict(self.failure_evidence))
        object.__setattr__(self, "config_evidence", dict(self.config_evidence))
