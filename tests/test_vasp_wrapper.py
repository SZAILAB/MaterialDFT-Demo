from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import materialdft.backends.vasp_wrapper as vasp_wrapper_module
from materialdft.backends.types import BackendExecutionError
from materialdft.backends.vasp_wrapper import VaspWrapperBackend
from materialdft.core.store import RunPaths
from materialdft.execution.runner import ExecutionOutcome
from materialdft.models import SimulationSpec
from materialdft.parsers.vasprun import ParserError


def _spec(mode: str = "static") -> SimulationSpec:
    return SimulationSpec(
        case_id=f"vasp_wrapper_{mode}",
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
        runtime_policy={"timeout_sec": 30, "omp_num_threads": 1},
        resources={"omp_num_threads": 1},
    )


def _paths(tmp_path: Path) -> RunPaths:
    run_dir = tmp_path / "run"
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True)
    return RunPaths(
        run_dir=run_dir,
        spec_file=run_dir / "spec.json",
        state_file=run_dir / "state.json",
        result_file=run_dir / "result.json",
        artifacts_dir=artifacts_dir,
    )


def _backend(tmp_path: Path) -> VaspWrapperBackend:
    vasp_bin = tmp_path / "vasp_std"
    vasp_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    return VaspWrapperBackend(
        vasp_bin=vasp_bin,
        default_potcar_root=None,
        default_potcar_set=None,
    )


def test_execute_timeout_maps_to_timeout_error(monkeypatch, tmp_path) -> None:
    backend = _backend(tmp_path)
    paths = _paths(tmp_path)
    spec = _spec("static")

    stdout_path = paths.artifacts_dir / "vasp.stdout"
    stderr_path = paths.artifacts_dir / "vasp.stderr"
    stdout_path.write_text("stdout line\n", encoding="utf-8")
    stderr_path.write_text("timed out line\n", encoding="utf-8")

    monkeypatch.setattr(
        vasp_wrapper_module,
        "prepare_inputs",
        lambda **kwargs: SimpleNamespace(workdir=paths.artifacts_dir),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "run_vasp",
        lambda **kwargs: ExecutionOutcome(
            return_code=124,
            timed_out=True,
            elapsed_sec=30.0,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        ),
    )

    result = backend.execute(spec, paths)
    assert result.output["status"] == "error"
    assert result.output["error"]["type"] == "TIMEOUT"
    assert result.output["error"]["stage"] == "SCF"
    assert result.diagnostics["errors"][0]["type"] == "TIMEOUT"


def test_execute_non_zero_return_overrides_parser_ok(monkeypatch, tmp_path) -> None:
    backend = _backend(tmp_path)
    paths = _paths(tmp_path)
    spec = _spec("static")

    stdout_path = paths.artifacts_dir / "vasp.stdout"
    stderr_path = paths.artifacts_dir / "vasp.stderr"
    stdout_path.write_text("stdout line\n", encoding="utf-8")
    stderr_path.write_text("non-zero return line\n", encoding="utf-8")
    (paths.artifacts_dir / "vasprun.xml").write_text("<xml/>\n", encoding="utf-8")

    monkeypatch.setattr(
        vasp_wrapper_module,
        "prepare_inputs",
        lambda **kwargs: SimpleNamespace(workdir=paths.artifacts_dir),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "run_vasp",
        lambda **kwargs: ExecutionOutcome(
            return_code=2,
            timed_out=False,
            elapsed_sec=3.2,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        ),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "parse_vasprun_output",
        lambda **kwargs: {
            "status": "ok",
            "converged_electronic": True,
            "electronic_stop_reason": "ediff_reached",
            "scf_steps": 5,
        },
    )

    result = backend.execute(spec, paths)
    assert result.output["status"] == "error"
    assert result.output["error"]["type"] == "RUNTIME_ERROR"
    assert result.output["error"]["stage"] == "SCF"
    assert result.output["raw_vasp_termination_msg"] == "non-zero return line"


def test_execute_populates_prec_and_lreal_effective_from_vasprun(monkeypatch, tmp_path) -> None:
    backend = _backend(tmp_path)
    paths = _paths(tmp_path)
    spec = _spec("static")

    stdout_path = paths.artifacts_dir / "vasp.stdout"
    stderr_path = paths.artifacts_dir / "vasp.stderr"
    stdout_path.write_text("stdout line\n", encoding="utf-8")
    stderr_path.write_text("stderr line\n", encoding="utf-8")
    (paths.artifacts_dir / "vasprun.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<modeling>
  <parameters>
    <separator name="electronic">
      <i name="PREC" type="string">Accurate</i>
    </separator>
    <separator name="electronic projectors">
      <i name="LREAL" type="string">Auto</i>
    </separator>
  </parameters>
  <calculation>
    <energy>
      <i name="e_fr_energy">-1.0</i>
      <i name="e_wo_entrp">-1.0</i>
      <i name="e_0_energy">-1.0</i>
    </energy>
    <varray name="forces">
      <v>0.0 0.0 0.0</v>
    </varray>
  </calculation>
</modeling>
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        vasp_wrapper_module,
        "prepare_inputs",
        lambda **kwargs: SimpleNamespace(workdir=paths.artifacts_dir),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "run_vasp",
        lambda **kwargs: ExecutionOutcome(
            return_code=0,
            timed_out=False,
            elapsed_sec=1.2,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        ),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "parse_vasprun_output",
        lambda **kwargs: {
            "status": "ok",
            "converged_electronic": True,
            "electronic_stop_reason": "ediff_reached",
            "energy_free_ev": -1.0,
            "energy_no_entropy_ev": -1.0,
            "energy_sigma0_ev": -1.0,
            "energy_per_atom_ev": -1.0,
            "energy_per_atom_kind": "sigma0",
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "forces_semantics": "raw_physical_pre_constraint_projection",
            "scf_steps": 1,
        },
    )

    result = backend.execute(spec, paths)
    assert result.output["status"] == "ok"
    assert result.run_meta["prec_effective"] == "Accurate"
    assert result.run_meta["lreal_effective"] == "Auto"


def test_execute_missing_vasprun_maps_to_postprocess_error(monkeypatch, tmp_path) -> None:
    backend = _backend(tmp_path)
    paths = _paths(tmp_path)
    spec = _spec("static")

    stdout_path = paths.artifacts_dir / "vasp.stdout"
    stderr_path = paths.artifacts_dir / "vasp.stderr"
    stdout_path.write_text("stdout line\n", encoding="utf-8")
    stderr_path.write_text("stderr line\n", encoding="utf-8")

    monkeypatch.setattr(
        vasp_wrapper_module,
        "prepare_inputs",
        lambda **kwargs: SimpleNamespace(workdir=paths.artifacts_dir),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "run_vasp",
        lambda **kwargs: ExecutionOutcome(
            return_code=0,
            timed_out=False,
            elapsed_sec=1.8,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        ),
    )

    result = backend.execute(spec, paths)
    assert result.output["status"] == "error"
    assert result.output["error"]["type"] == "RUNTIME_ERROR"
    assert result.output["error"]["stage"] == "POSTPROCESS"
    assert "vasprun.xml not found" in result.output["error"]["message"]


def test_execute_parser_error_raises_backend_execution_error(monkeypatch, tmp_path) -> None:
    backend = _backend(tmp_path)
    paths = _paths(tmp_path)
    spec = _spec("static")

    stdout_path = paths.artifacts_dir / "vasp.stdout"
    stderr_path = paths.artifacts_dir / "vasp.stderr"
    stdout_path.write_text("stdout line\n", encoding="utf-8")
    stderr_path.write_text("stderr line\n", encoding="utf-8")
    (paths.artifacts_dir / "vasprun.xml").write_text("<xml/>\n", encoding="utf-8")

    monkeypatch.setattr(
        vasp_wrapper_module,
        "prepare_inputs",
        lambda **kwargs: SimpleNamespace(workdir=paths.artifacts_dir),
    )
    monkeypatch.setattr(
        vasp_wrapper_module,
        "run_vasp",
        lambda **kwargs: ExecutionOutcome(
            return_code=0,
            timed_out=False,
            elapsed_sec=1.1,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        ),
    )

    def _raise_parser_error(**kwargs):
        raise ParserError("broken vasprun.xml")

    monkeypatch.setattr(vasp_wrapper_module, "parse_vasprun_output", _raise_parser_error)

    with pytest.raises(BackendExecutionError) as exc_info:
        backend.execute(spec, paths)
    assert exc_info.value.error_type == "RUNTIME_ERROR"
    assert exc_info.value.stage == "POSTPROCESS"


def test_execute_resolves_binary_name_via_path_lookup(monkeypatch, tmp_path) -> None:
    backend = VaspWrapperBackend(
        vasp_bin=Path("vasp_std"),
        default_potcar_root=None,
        default_potcar_set=None,
    )
    paths = _paths(tmp_path)
    spec = _spec("static")

    resolved_bin = (tmp_path / "bin" / "vasp_std").resolve()
    resolved_bin.parent.mkdir(parents=True)
    resolved_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    stdout_path = paths.artifacts_dir / "vasp.stdout"
    stderr_path = paths.artifacts_dir / "vasp.stderr"
    stdout_path.write_text("stdout line\n", encoding="utf-8")
    stderr_path.write_text("stderr line\n", encoding="utf-8")
    (paths.artifacts_dir / "vasprun.xml").write_text("<xml/>\n", encoding="utf-8")

    monkeypatch.setattr(vasp_wrapper_module.shutil, "which", lambda name: str(resolved_bin) if name == "vasp_std" else None)
    monkeypatch.setattr(
        vasp_wrapper_module,
        "prepare_inputs",
        lambda **kwargs: SimpleNamespace(workdir=paths.artifacts_dir),
    )

    def _run_vasp(**kwargs):
        assert kwargs["vasp_bin"] == resolved_bin
        return ExecutionOutcome(
            return_code=0,
            timed_out=False,
            elapsed_sec=0.8,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )

    monkeypatch.setattr(vasp_wrapper_module, "run_vasp", _run_vasp)
    monkeypatch.setattr(
        vasp_wrapper_module,
        "parse_vasprun_output",
        lambda **kwargs: {
            "status": "ok",
            "converged_electronic": True,
            "electronic_stop_reason": "ediff_reached",
            "scf_steps": 4,
        },
    )

    result = backend.execute(spec, paths)
    assert result.output["status"] == "ok"
    assert result.run_meta["vasp_bin"] == str(resolved_bin)
