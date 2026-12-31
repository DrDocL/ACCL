from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MethodDependencyReport:
    method_name: str
    dependencies: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "dependencies", tuple(self.dependencies))
