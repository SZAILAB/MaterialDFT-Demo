from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"
    TIMEOUT = "timeout"


class SimulationSpec(BaseModel):
    api_version: str = Field(default="replica-api-v1")
    behavior_target: str = Field(default="vasp-6.5.1")
    contract_version: str = Field(default="vasp-contract-v0")
    case_id: str = Field(min_length=1)
    mode: str = Field(pattern=r"^(static|relax)$")
    input: dict[str, Any]
    resources: dict[str, Any] = Field(default_factory=dict)
    runtime_policy: dict[str, Any] = Field(default_factory=dict)


class ManifestRunRequest(BaseModel):
    manifest_path: str = Field(min_length=1)
    timeout_sec: int | None = Field(default=None, ge=1, le=86400)
    omp_num_threads: int | None = Field(default=None, ge=1, le=256)
    potcar_root: str | None = None
    potcar_set: str | None = None


class RunSummary(BaseModel):
    run_id: str
    case_id: str
    status: RunStatus
    api_version: str
    behavior_target: str
    contract_version: str
    created_utc: datetime
    updated_utc: datetime


class RunResultEnvelope(BaseModel):
    run_id: str
    status: RunStatus
    output: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    run_meta: dict[str, Any] = Field(default_factory=dict)
    contract: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: str
    detail: str
