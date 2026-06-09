from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from materialdft.models import RunResultEnvelope, RunStatus, RunSummary, SimulationSpec


class RunNotFoundError(FileNotFoundError):
    pass


class RunNotReadyError(RuntimeError):
    pass


@dataclass
class RunPaths:
    run_dir: Path
    spec_file: Path
    state_file: Path
    result_file: Path
    artifacts_dir: Path


class RunStore:
    def __init__(self, runs_dir: Path):
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def _utcnow(self) -> datetime:
        return datetime.now(timezone.utc)

    def _new_run_id(self) -> str:
        ts = self._utcnow().strftime("%Y%m%dT%H%M%SZ")
        return f"run_{ts}_{uuid.uuid4().hex[:10]}"

    def _paths(self, run_id: str) -> RunPaths:
        run_dir = self.runs_dir / run_id
        return RunPaths(
            run_dir=run_dir,
            spec_file=run_dir / "spec.json",
            state_file=run_dir / "state.json",
            result_file=run_dir / "result.json",
            artifacts_dir=run_dir / "artifacts",
        )

    def get_paths(self, run_id: str) -> RunPaths:
        paths = self._paths(run_id)
        if not paths.state_file.exists():
            raise RunNotFoundError(run_id)
        return paths

    def _write_json(self, path: Path, obj: dict[str, Any]) -> None:
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    def _read_json(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def create_run(self, spec: SimulationSpec) -> RunSummary:
        run_id = self._new_run_id()
        paths = self._paths(run_id)
        paths.run_dir.mkdir(parents=True, exist_ok=False)
        paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

        now = self._utcnow()
        summary = RunSummary(
            run_id=run_id,
            case_id=spec.case_id,
            status=RunStatus.QUEUED,
            api_version=spec.api_version,
            behavior_target=spec.behavior_target,
            contract_version=spec.contract_version,
            created_utc=now,
            updated_utc=now,
        )

        self._write_json(paths.spec_file, spec.model_dump(mode="json"))
        self._write_json(paths.state_file, summary.model_dump(mode="json"))
        return summary

    def get_spec(self, run_id: str) -> SimulationSpec:
        paths = self.get_paths(run_id)
        if not paths.spec_file.exists():
            raise RunNotFoundError(run_id)
        return SimulationSpec.model_validate(self._read_json(paths.spec_file))

    def get_summary(self, run_id: str) -> RunSummary:
        paths = self._paths(run_id)
        if not paths.state_file.exists():
            raise RunNotFoundError(run_id)
        return RunSummary.model_validate(self._read_json(paths.state_file))

    def update_status(self, run_id: str, status: RunStatus) -> RunSummary:
        current = self.get_summary(run_id)
        updated = current.model_copy(update={"status": status, "updated_utc": self._utcnow()})
        self._write_json(self._paths(run_id).state_file, updated.model_dump(mode="json"))
        return updated

    def cancel_run(self, run_id: str) -> RunSummary:
        current = self.get_summary(run_id)
        if current.status in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELED, RunStatus.TIMEOUT}:
            return current
        return self.update_status(run_id, RunStatus.CANCELED)

    def write_result(self, run_id: str, envelope: RunResultEnvelope) -> None:
        paths = self._paths(run_id)
        if not paths.state_file.exists():
            raise RunNotFoundError(run_id)
        self._write_json(paths.result_file, envelope.model_dump(mode="json"))
        self.update_status(run_id, envelope.status)

    def get_result(self, run_id: str) -> RunResultEnvelope:
        paths = self._paths(run_id)
        if not paths.state_file.exists():
            raise RunNotFoundError(run_id)
        if not paths.result_file.exists():
            raise RunNotReadyError(run_id)
        return RunResultEnvelope.model_validate(self._read_json(paths.result_file))

    def list_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        paths = self._paths(run_id)
        if not paths.state_file.exists():
            raise RunNotFoundError(run_id)
        artifacts: list[dict[str, Any]] = []
        for path in sorted(paths.run_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(paths.run_dir))
            artifacts.append({"path": rel, "bytes": path.stat().st_size})
        return artifacts
