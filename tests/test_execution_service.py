from __future__ import annotations

import tempfile
from pathlib import Path

import materialdft.execution.service as service_module
from materialdft.backends.types import BackendExecutionError, BackendRunResult
from materialdft.core.store import RunStore
from materialdft.execution.service import RunExecutionService
from materialdft.models import RunStatus, SimulationSpec


def _spec(case_id: str, mode: str = "static") -> SimulationSpec:
    return SimulationSpec(
        case_id=case_id,
        mode=mode,
        input={
            "structure": {
                "lattice": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Si", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "PBE",
                "encut_ev": 520,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "ismear": 0,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        runtime_policy={},
        resources={"omp_num_threads": 1},
    )


def _service() -> RunExecutionService:
    store = RunStore(Path(tempfile.mkdtemp(prefix="materialdft_exec_service_")))
    return RunExecutionService(
        store=store,
        vasp_bin=Path("vasp_std"),
        default_potcar_root=None,
        default_potcar_set=None,
    )


def test_extract_termination_msg_prefers_stderr() -> None:
    svc = _service()
    msg = svc._extract_termination_msg(
        stderr_tail="\nwarning line\n final stderr line ",
        stdout_tail="stdout line",
    )
    assert msg == "final stderr line"


def test_extract_termination_msg_falls_back_to_stdout() -> None:
    svc = _service()
    msg = svc._extract_termination_msg(
        stderr_tail=" \n ",
        stdout_tail="line A\nline B",
    )
    assert msg == "line B"


class _BackendStub:
    def __init__(self, *, result: BackendRunResult | None = None, exc: Exception | None = None):
        self.name = "backend_stub"
        self._result = result
        self._exc = exc
        self.calls = 0

    def execute(self, spec: SimulationSpec, paths) -> BackendRunResult:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        assert self._result is not None
        return self._result


def _service_with_backend(monkeypatch, tmp_path, backend: _BackendStub) -> tuple[RunStore, RunExecutionService]:
    monkeypatch.setattr(service_module, "create_backend", lambda *args, **kwargs: backend)
    store = RunStore(tmp_path / "runs")
    svc = RunExecutionService(
        store=store,
        vasp_bin=Path("vasp_std"),
        default_potcar_root=None,
        default_potcar_set=None,
        backend_name="backend_stub",
    )
    return store, svc


def test_execute_run_marks_succeeded_only_for_status_ok(monkeypatch, tmp_path) -> None:
    backend = _BackendStub(result=BackendRunResult(output={"status": "ok"}, diagnostics={}, run_meta={}))
    store, svc = _service_with_backend(monkeypatch, tmp_path, backend)

    run_id = store.create_run(_spec("ok_case")).run_id
    svc.execute_run(run_id)

    result = store.get_result(run_id)
    assert result.status == RunStatus.SUCCEEDED
    assert result.output["status"] == "ok"
    assert backend.calls == 1


def test_execute_run_normalizes_invalid_output_status_to_error(monkeypatch, tmp_path) -> None:
    backend = _BackendStub(result=BackendRunResult(output={"status": "placeholder"}, diagnostics={}, run_meta={}))
    store, svc = _service_with_backend(monkeypatch, tmp_path, backend)

    run_id = store.create_run(_spec("invalid_status_case")).run_id
    svc.execute_run(run_id)

    result = store.get_result(run_id)
    assert result.status == RunStatus.FAILED
    assert result.output["status"] == "error"
    assert result.output["error"]["type"] == "RUNTIME_ERROR"
    assert "invalid output.status" in result.output["error"]["message"]


def test_execute_run_maps_timeout_error_to_timeout_status(monkeypatch, tmp_path) -> None:
    backend = _BackendStub(
        result=BackendRunResult(
            output={"status": "error", "error": {"type": "TIMEOUT", "stage": "SCF", "message": "timed out"}},
            diagnostics={},
            run_meta={},
        )
    )
    store, svc = _service_with_backend(monkeypatch, tmp_path, backend)

    run_id = store.create_run(_spec("timeout_case")).run_id
    svc.execute_run(run_id)

    result = store.get_result(run_id)
    assert result.status == RunStatus.TIMEOUT
    assert result.output["error"]["type"] == "TIMEOUT"


def test_execute_run_handles_backend_execution_error(monkeypatch, tmp_path) -> None:
    backend = _BackendStub(exc=BackendExecutionError("missing POTCAR", "POTENTIAL_MISSING", "PREPARE"))
    store, svc = _service_with_backend(monkeypatch, tmp_path, backend)

    run_id = store.create_run(_spec("prep_fail_case")).run_id
    svc.execute_run(run_id)

    result = store.get_result(run_id)
    assert result.status == RunStatus.FAILED
    assert result.output["status"] == "error"
    assert result.output["error"]["type"] == "POTENTIAL_MISSING"
    assert result.diagnostics["errors"][0]["type"] == "POTENTIAL_MISSING"


def test_execute_run_returns_early_for_canceled_run(monkeypatch, tmp_path) -> None:
    backend = _BackendStub(result=BackendRunResult(output={"status": "ok"}, diagnostics={}, run_meta={}))
    store, svc = _service_with_backend(monkeypatch, tmp_path, backend)

    run_id = store.create_run(_spec("canceled_case")).run_id
    store.cancel_run(run_id)
    svc.execute_run(run_id)

    summary = store.get_summary(run_id)
    assert summary.status == RunStatus.CANCELED
    assert backend.calls == 0
