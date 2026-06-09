from __future__ import annotations

import copy
from pathlib import Path

import pytest
import materialdft_cpp_core

from materialdft.backends.cpp_core import CppCoreBackend
from materialdft.core.store import RunPaths
from materialdft.models import SimulationSpec


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903


def _paths(tmp_path: Path) -> RunPaths:
    run_dir = tmp_path / "run"
    artifacts_dir = run_dir / "artifacts"
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_dir=run_dir,
        spec_file=run_dir / "spec.json",
        state_file=run_dir / "state.json",
        result_file=run_dir / "result.json",
        artifacts_dir=artifacts_dir,
    )


def _static_spec(*, nelm: int) -> SimulationSpec:
    a_ang = 10.0 * BOHR_TO_ANG
    settings = {
        "xc": "NONE",
        "encut_ev": 6.0 * HA_TO_EV,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
        "ediff": 1.0e-6,
        "ismear": 0,
        "mix_beta": 0.4,
    }
    if nelm > 0:
        settings["nelm"] = nelm
    return SimulationSpec(
        case_id="cpp_core_backend_nelm_static",
        mode="static",
        input={
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": settings,
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        resources={},
        runtime_policy={},
    )


def test_cpp_core_backend_static_execute_preserves_explicit_low_nelm(monkeypatch, tmp_path: Path) -> None:
    backend = CppCoreBackend()
    backend._module = object()

    captured: dict[str, object] = {}

    def _stub(_module, request: dict) -> dict:
        captured["request"] = copy.deepcopy(request)
        return {
            "output": {
                "status": "error",
                "error": {
                    "type": "SCF_NOT_CONVERGED",
                    "stage": "SCF",
                    "message": "synthetic backend stub",
                },
                "warnings": [],
            },
            "diagnostics": {},
            "run_meta": {},
        }

    monkeypatch.setattr(backend, "_invoke_cpp_with_symmetry", _stub)

    result = backend.execute(_static_spec(nelm=8), _paths(tmp_path))

    assert result.output["status"] == "error"
    request = captured["request"]
    assert isinstance(request, dict)
    assert request["input"]["settings"]["nelm"] == 8  # type: ignore[index]


def test_cpp_core_backend_static_execute_applies_gate_profile_min_nelm(monkeypatch, tmp_path: Path) -> None:
    backend = CppCoreBackend()
    backend._module = object()

    captured: dict[str, object] = {}

    def _stub(_module, request: dict) -> dict:
        captured["request"] = copy.deepcopy(request)
        return {
            "output": {
                "status": "error",
                "error": {
                    "type": "SCF_NOT_CONVERGED",
                    "stage": "SCF",
                    "message": "synthetic backend stub",
                },
                "warnings": [],
            },
            "diagnostics": {},
            "run_meta": {},
        }

    monkeypatch.setattr(backend, "_invoke_cpp_with_symmetry", _stub)

    spec = _static_spec(nelm=8)
    spec.runtime_policy = {"gate_profile": {"name": "bounded", "min_nelm": 60}}
    result = backend.execute(spec, _paths(tmp_path))

    assert result.output["status"] == "error"
    request = captured["request"]
    assert isinstance(request, dict)
    assert request["input"]["settings"]["nelm"] == 60  # type: ignore[index]


def test_cpp_core_backend_static_execute_sets_gate_profile_min_nelm_when_missing(monkeypatch, tmp_path: Path) -> None:
    backend = CppCoreBackend()
    backend._module = object()

    captured: dict[str, object] = {}

    def _stub(_module, request: dict) -> dict:
        captured["request"] = copy.deepcopy(request)
        return {
            "output": {
                "status": "error",
                "error": {
                    "type": "SCF_NOT_CONVERGED",
                    "stage": "SCF",
                    "message": "synthetic backend stub",
                },
                "warnings": [],
            },
            "diagnostics": {},
            "run_meta": {},
        }

    monkeypatch.setattr(backend, "_invoke_cpp_with_symmetry", _stub)

    spec = _static_spec(nelm=0)
    spec.runtime_policy = {"gate_profile": {"name": "bounded", "min_nelm": 60}}
    result = backend.execute(spec, _paths(tmp_path))

    assert result.output["status"] == "error"
    request = captured["request"]
    assert isinstance(request, dict)
    assert request["input"]["settings"]["nelm"] == 60  # type: ignore[index]


def test_cpp_core_backend_static_execute_skips_payload_by_default(monkeypatch, tmp_path: Path) -> None:
    backend = CppCoreBackend()
    backend._module = object()

    def _stub(_module, request: dict) -> dict:
        return {
            "output": {
                "status": "ok",
                "energy_free_ev": -1.0,
                "energy_no_entropy_ev": -1.0,
                "energy_sigma0_ev": -1.0,
                "forces_ev_per_a": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            },
            "diagnostics": {},
            "run_meta": {},
        }

    monkeypatch.setattr(backend, "_invoke_cpp_with_symmetry", _stub)
    monkeypatch.setattr("materialdft.backends.cpp_core.write_vasp_like_outputs", lambda **_kwargs: {})

    spec = _static_spec(nelm=1)
    paths = _paths(tmp_path)

    result = backend.execute(spec, paths)

    assert result.output["status"] == "ok"
    assert not (paths.artifacts_dir / "cpp_core_payload.json").exists()


def test_cpp_core_backend_static_execute_writes_payload_when_enabled(monkeypatch, tmp_path: Path) -> None:
    backend = CppCoreBackend()
    backend._module = object()

    def _stub(_module, request: dict) -> dict:
        return {
            "output": {
                "status": "ok",
                "energy_free_ev": -1.0,
                "energy_no_entropy_ev": -1.0,
                "energy_sigma0_ev": -1.0,
                "forces_ev_per_a": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            },
            "diagnostics": {},
            "run_meta": {},
        }

    monkeypatch.setattr(backend, "_invoke_cpp_with_symmetry", _stub)
    monkeypatch.setattr("materialdft.backends.cpp_core.write_vasp_like_outputs", lambda **_kwargs: {})

    spec = _static_spec(nelm=1)
    spec.runtime_policy = {"dump_cpp_core_payload": True}
    paths = _paths(tmp_path)

    result = backend.execute(spec, paths)

    assert result.output["status"] == "ok"
    assert (paths.artifacts_dir / "cpp_core_payload.json").exists()


def test_cpp_core_backend_static_execute_rejects_missing_requested_stress(monkeypatch, tmp_path: Path) -> None:
    backend = CppCoreBackend()
    backend._module = object()

    def _stub(_module, request: dict) -> dict:
        assert request["input"]["settings"]["compute_stress"] is True  # type: ignore[index]
        return {
            "output": {
                "status": "ok",
                "energy_free_ev": -1.0,
                "energy_no_entropy_ev": -1.0,
                "energy_sigma0_ev": -1.0,
                "forces_ev_per_a": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            },
            "diagnostics": {
                "stress": {
                    "available": False,
                    "reason": "stress_fd_failed",
                    "message": "synthetic stress failure",
                }
            },
            "run_meta": {"stress_available": False, "stress_failure_reason": "synthetic stress failure"},
        }

    monkeypatch.setattr(backend, "_invoke_cpp_with_symmetry", _stub)

    spec = _static_spec(nelm=8)
    spec.input["settings"]["compute_stress"] = True  # type: ignore[index]
    result = backend.execute(spec, _paths(tmp_path))

    assert result.output["status"] == "error"
    assert result.output["error"]["type"] == "RUNTIME_ERROR"
    assert result.output["error"]["stage"] == "POSTPROCESS"
    assert "missing stress_kbar" in result.output["error"]["message"]
    assert result.run_meta["stress_available"] is False
