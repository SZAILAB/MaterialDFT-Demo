from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import materialdft_cpp_core


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_potcar_text() -> str:
    return """  PAW_PBE Xx 01Jan2000
   4.00000000000000
   TITEL  = PAW_PBE Xx 01Jan2000
   POMASS =   10.000; ZVAL   =    4.000    mass and valenz
   ENMAX  =  200.000; ENMIN  =  150.000 eV
 local part
   1.00000000E+00 2.00000000E+00  3.00000000E+00
 gradient corrections used for XC
           5
 PAW radial sets
         3  1.0
 grid
   0.10  0.20  0.30
 augmentation charges (non sperical)
   0.01  0.02  0.03
 uccopancies in atom
   0.0
 core charge-density
   0.10  0.00 -0.10
 core charge-density (pseudized)
   0.05  0.00 -0.05
 pseudo wavefunction
   0.10  0.20  0.30
 ae wavefunction
   0.10  0.20  0.30
 Non local Part
           0           2   1.00000000000000
   1.0  0.0  2.0
 Reciprocal Space Part
   1.0  2.0  3.0
 Real Space Part
   4.0  5.0  6.0
 Reciprocal Space Part
   7.0  8.0  9.0
 Real Space Part
   10.0  11.0  12.0
 End of Dataset
"""


def _write_manifest(
    case_dir: Path,
    *,
    case_id: str,
    element: str,
    settings_overrides: dict[str, object] | None = None,
    potentials: list[dict[str, object]] | None = None,
    resources: dict[str, object] | None = None,
) -> None:
    a_ang = 10.0 * BOHR_TO_ANG
    settings: dict[str, object] = {
        "xc": "NONE",
        "encut_ev": 6.0 * HA_TO_EV,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
        "ediff": 1.0e-6,
        "ismear": 0,
        "nelm": 40,
        "mix_beta": 0.4,
    }
    if settings_overrides:
        settings.update(settings_overrides)
    input_obj: dict[str, object] = {
        "structure": {
            "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
            "coordinate_mode": "Direct",
            "atoms": [
                {"element": element, "position": [0.0, 0.0, 0.0]},
                {"element": element, "position": [0.5, 0.5, 0.5]},
            ],
        },
        "settings": settings,
        "files": {
            "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
            "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
            "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
        },
    }
    if potentials is not None:
        input_obj["potentials"] = potentials
    manifest = {
        "schema_version": "vasp-contract-v0",
        "case_id": case_id,
        "mode": "static",
        "input": input_obj,
        "resources": resources or {},
        "oracle": {"code": "VASP", "version": "pending"},
        "output": {"status": "ok"},
    }
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _latest_run_spec(runs_dir: Path) -> dict[str, object]:
    run_dirs = sorted([p for p in runs_dir.iterdir() if p.is_dir()])
    assert run_dirs
    latest = run_dirs[-1]
    return json.loads((latest / "spec.json").read_text(encoding="utf-8"))


def _write_oracle_vasprun(case_dir: Path, *, isym: int) -> None:
    oracle_dir = case_dir / "oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    (oracle_dir / "vasprun.xml").write_text(
        (
            "<modeling>\n"
            "  <parameters>\n"
            '    <separator name="symmetry">\n'
            f'      <i type="int" name="ISYM">     {isym}</i>\n'
            "    </separator>\n"
            "  </parameters>\n"
            "</modeling>\n"
        ),
        encoding="utf-8",
    )


def _write_oracle_outcar(case_dir: Path, *, isym: int) -> None:
    oracle_dir = case_dir / "oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    (oracle_dir / "OUTCAR").write_text(
        f"   ISYM   =      {isym}    0-nonsym 1-usesym 2-fastsym\n",
        encoding="utf-8",
    )


def _write_input_incar(case_dir: Path, text: str) -> None:
    input_dir = case_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "INCAR").write_text(text, encoding="utf-8")


def test_step29_eval_bridge_runs_cpp_core_for_nc_pp_covered_cases(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    _write_manifest(
        cases_root / "covered_h",
        case_id="covered_h",
        element="H",
        settings_overrides={"nelm": 8},
    )
    _write_manifest(cases_root / "uncovered_al", case_id="uncovered_al", element="Al")
    stale_manifest = replica_root / "uncovered_al" / "manifest.json"
    stale_manifest.parent.mkdir(parents=True, exist_ok=True)
    stale_manifest.write_text('{"stale": true}\n', encoding="utf-8")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--upf-root",
        str(REPO_ROOT / "data" / "pseudopotentials" / "sg15"),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AssertionError(f"run_eval_bridge failed:\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}")

    assert "covered=1" in done.stdout
    assert "skipped=1" in done.stdout
    assert "schema_pass=1/1" in done.stdout
    assert "Gate bounded profile enabled" not in done.stdout

    manifest_path = replica_root / "covered_h" / "manifest.json"
    assert manifest_path.exists()
    assert not stale_manifest.exists()
    replica = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = replica["output"]
    assert output["status"] == "ok"
    assert output["converged_electronic"] is True
    assert "energy_free_ev" in output
    assert "forces_ev_per_a" in output
    assert "stress_kbar" in output

    spec = _latest_run_spec(runs_dir)
    settings = spec["input"]["settings"]  # type: ignore[index]
    assert settings["isym"] == 2  # type: ignore[index]
    assert settings["nelm"] == 8  # type: ignore[index]
    assert spec["input"]["settings"]["use_nonlocal"] is True  # type: ignore[index]
    assert int(spec["resources"]["omp_num_threads"]) >= 1  # type: ignore[index]


def test_step29_eval_bridge_infers_missing_isym_from_oracle_vasprun(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    case_dir = cases_root / "covered_h"
    _write_manifest(
        case_dir,
        case_id="covered_h",
        element="H",
        settings_overrides={"nelm": 8},
    )
    _write_oracle_vasprun(case_dir, isym=0)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--upf-root",
        str(REPO_ROOT / "data" / "pseudopotentials" / "sg15"),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AssertionError(f"run_eval_bridge failed:\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}")

    spec = _latest_run_spec(runs_dir)
    settings = spec["input"]["settings"]  # type: ignore[index]
    assert settings["isym"] == 0  # type: ignore[index]


def test_step29_eval_bridge_falls_back_to_oracle_outcar_for_missing_isym(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    case_dir = cases_root / "covered_h"
    _write_manifest(
        case_dir,
        case_id="covered_h",
        element="H",
        settings_overrides={"nelm": 8},
    )
    _write_oracle_outcar(case_dir, isym=1)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--upf-root",
        str(REPO_ROOT / "data" / "pseudopotentials" / "sg15"),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise AssertionError(f"run_eval_bridge failed:\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}")

    spec = _latest_run_spec(runs_dir)
    settings = spec["input"]["settings"]  # type: ignore[index]
    assert settings["isym"] == 1  # type: ignore[index]


def test_step29_gate_bounded_profile_clamps_inputs_when_enabled(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    _write_manifest(
        cases_root / "covered_h",
        case_id="covered_h",
        element="H",
        settings_overrides={
            "encut_ev": 300.0,
            "kpoints": {"scheme": "Monkhorst-Pack", "grid": [4, 4, 4], "shift": [0.0, 0.0, 0.0]},
            "ediff": 1.0e-8,
            "nelm": 8,
            "ispin": 2,
            "ismear": -5,
        },
    )

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--upf-root",
        str(REPO_ROOT / "data" / "pseudopotentials" / "sg15"),
    ]
    env = os.environ.copy()
    env["MaterialDFT_GATE_BOUNDED_PROFILE"] = "1"
    env["MaterialDFT_GATE_MAX_ENCUT_EV"] = "50"
    env["MaterialDFT_GATE_MAX_MP_GRID"] = "2"
    env["MaterialDFT_GATE_MIN_NELM"] = "60"
    env["MaterialDFT_GATE_FORCE_ISPIN1"] = "1"
    done = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if done.returncode != 0:
        raise AssertionError(f"run_eval_bridge failed:\nSTDOUT:\n{done.stdout}\nSTDERR:\n{done.stderr}")

    assert "Gate bounded profile enabled" in done.stdout
    assert "covered=1" in done.stdout
    assert "clamped ISMEAR from -5 to 0 for cpp_core support" not in done.stderr
    assert "raised NELM from 8 to 60" in done.stderr
    spec = _latest_run_spec(runs_dir)
    settings = spec["input"]["settings"]  # type: ignore[index]
    assert settings["encut_ev"] == pytest.approx(50.0)  # type: ignore[index]
    assert settings["kpoints"]["grid"] == [2, 2, 2]  # type: ignore[index]
    assert settings["nelm"] == 60  # type: ignore[index]
    assert settings["ispin"] == 1  # type: ignore[index]
    assert settings["ismear"] == -5  # type: ignore[index]
    assert settings["ediff"] >= 5.0e-3  # type: ignore[index]


def test_step29_upf_path_in_input_potentials_counts_as_covered(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    upf_root = tmp_path / "empty_upf"
    upf_root.mkdir(parents=True, exist_ok=True)
    custom_upf = tmp_path / "custom" / "Al_custom.upf"
    custom_upf.parent.mkdir(parents=True, exist_ok=True)
    custom_upf.write_text((REPO_ROOT / "data" / "pseudopotentials" / "sg15" / "H.upf").read_text(encoding="utf-8"), encoding="utf-8")
    _write_manifest(
        cases_root / "covered_by_potential_path",
        case_id="covered_by_potential_path",
        element="Al",
        potentials=[{"element": "Al", "tag": "CUSTOM_UPF", "upf_path": str(custom_upf)}],
    )

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--upf-root",
        str(upf_root),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert "covered=1" in done.stdout
    assert "skipped=0" in done.stdout


def test_step35_eval_bridge_paw_mode_injects_runtime_policy_and_uses_potcar_coverage(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    case_dir = cases_root / "covered_h_paw"
    _write_manifest(case_dir, case_id="covered_h_paw", element="H")
    manifest = json.loads((case_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["input"]["settings"].pop("mix_beta", None)
    (case_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_input_incar(case_dir, "IMIX = 1\nBMIX = 1.0\n")

    potcar_root = tmp_path / "potcars"
    potcar = potcar_root / "potpaw_PBE.64" / "H" / "POTCAR"
    potcar.parent.mkdir(parents=True, exist_ok=True)
    potcar.write_text(_synthetic_potcar_text(), encoding="utf-8")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--potential-mode",
        "PAW",
        "--potcar-root",
        str(potcar_root),
        "--potcar-set",
        "potpaw_PBE.64",
        "--no-paw-runtime-experimental",
        "--timeout-sec",
        "42",
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert "covered=1" in done.stdout
    assert "skipped=0" in done.stdout
    assert "compute_pass=0/1" in done.stdout

    spec = _latest_run_spec(runs_dir)
    settings = spec["input"]["settings"]  # type: ignore[index]
    assert settings["IMIX"] == 1  # type: ignore[index]
    assert settings["BMIX"] == pytest.approx(1.0)  # type: ignore[index]
    assert "mix_beta" not in settings  # type: ignore[operator]
    runtime_policy = spec["runtime_policy"]  # type: ignore[index]
    assert runtime_policy["potential_mode"] == "PAW"  # type: ignore[index]
    assert runtime_policy["paw_runtime_experimental"] is False  # type: ignore[index]
    assert runtime_policy["paw_use_radial_onsite_energy_model"] is False  # type: ignore[index]
    assert runtime_policy["paw_auto_disable_onsite_for_forced_ispin1_magnetic"] is True  # type: ignore[index]
    assert runtime_policy["paw_onsite_reference_occupancy_scale"] == 0.0  # type: ignore[index]
    assert runtime_policy["paw_radial_onsite_core_mode"] == "xc_only"  # type: ignore[index]
    assert runtime_policy["paw_radial_onsite_core_density_mode"] == "rho"  # type: ignore[index]
    assert runtime_policy["paw_apply_onsite_nuclear_local_terms"] is False  # type: ignore[index]
    assert runtime_policy["paw_apply_onsite_ebar_compensation_term"] is False  # type: ignore[index]
    assert runtime_policy["paw_onsite_nuclear_local_reference_subtraction_scale"] == 0.0  # type: ignore[index]
    assert runtime_policy["paw_apply_alpha_z_correction"] is True  # type: ignore[index]
    assert runtime_policy["paw_apply_eatom_reference_shift"] is True  # type: ignore[index]
    assert runtime_policy["potcar_root"] == str(potcar_root)  # type: ignore[index]
    assert runtime_policy["potcar_set"] == "potpaw_PBE.64"  # type: ignore[index]
    assert runtime_policy["timeout_sec"] == 42  # type: ignore[index]


def test_step35_eval_bridge_warns_on_missing_potcar_set_and_falls_back_to_root(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    cases_root = tmp_path / "cases"
    replica_root = tmp_path / "replica"
    runs_dir = tmp_path / "runs"
    _write_manifest(cases_root / "covered_h_paw", case_id="covered_h_paw", element="H")

    potcar_root = tmp_path / "potcars"
    potcar = potcar_root / "H" / "POTCAR"
    potcar.parent.mkdir(parents=True, exist_ok=True)
    potcar.write_text(_synthetic_potcar_text(), encoding="utf-8")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval_bridge.py"),
        "--cases-root",
        str(cases_root),
        "--replica-root",
        str(replica_root),
        "--runs-dir",
        str(runs_dir),
        "--schema",
        str(REPO_ROOT / "schema" / "contract.schema.json"),
        "--potential-mode",
        "PAW",
        "--potcar-root",
        str(potcar_root),
        "--potcar-set",
        "missing_set",
        "--no-paw-runtime-experimental",
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert "potcar_set='missing_set' not found under" in done.stderr
    assert "covered=1" in done.stdout
    assert "skipped=0" in done.stdout
