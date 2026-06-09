from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from materialdft.core.store import RunPaths
from materialdft.models import SimulationSpec


@dataclass
class BackendRunResult:
    output: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    run_meta: dict[str, Any] = field(default_factory=dict)


class BackendExecutionError(RuntimeError):
    def __init__(
        self,
        message: str,
        error_type: str,
        stage: str = "POSTPROCESS",
        *,
        exit_code: int | None = None,
        raw_message: str | None = None,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.stage = stage
        self.exit_code = exit_code
        self.raw_message = raw_message


class Backend(Protocol):
    name: str

    def execute(self, spec: SimulationSpec, paths: RunPaths) -> BackendRunResult:
        ...
