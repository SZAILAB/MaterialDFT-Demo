from __future__ import annotations

import math
import os
import tarfile
from pathlib import Path

import pytest

import materialdft_cpp_core

HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
SC_A_ANG = 10.0 * BOHR_TO_ANG
FORCE_HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG
STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959


def _resolve_archive(filename: str, env_var: str) -> Path | None:
    from_env = os.environ.get(env_var)
    if from_env:
        candidate = Path(from_env).expanduser().resolve()
        if candidate.exists():
            return candidate

    root_env = os.environ.get("MaterialDFT_POTPAW_ROOT")
    if root_env:
        candidate = Path(root_env).expanduser().resolve() / filename
        if candidate.exists():
            return candidate

    repo_root = Path(__file__).resolve().parents[1]
    for candidate in (
        repo_root.parent / filename,
        Path.cwd().resolve() / filename,
    ):
        if candidate.exists():
            return candidate
    return None


POTPAW_PBE_ARCHIVE = _resolve_archive("potpaw_PBE.64.tgz", "MaterialDFT_POTPAW_PBE_TGZ")


def _extract_potcar(tmp_path: Path, species: str, archive: Path | None = POTPAW_PBE_ARCHIVE) -> Path:
    if archive is None or not archive.exists():
        pytest.skip("missing POTCAR archive; set MaterialDFT_POTPAW_PBE_TGZ or MaterialDFT_POTPAW_ROOT")
    with tarfile.open(archive, "r:gz") as tf:
        raw = tf.extractfile(f"{species}/POTCAR")
        if raw is None:
            raise RuntimeError(f"failed to extract {species}/POTCAR from {archive}")
        data = raw.read()
    out = tmp_path / f"{species}.POTCAR"
    out.write_bytes(data)
    return out


def _execute_static_paw(
    *,
    potcar_path: Path,
    atoms: list[dict[str, object]],
    compute_stress: bool,
    lattice: list[list[float]] | None = None,
    kpoints: dict[str, object] | None = None,
) -> dict:
    req = {
        "case_id": "step33_execute_case_paw_production",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": lattice
                if lattice is not None
                else [[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
                "coordinate_mode": "Direct",
                "atoms": atoms,
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 160.0,
                "kpoints": kpoints
                if kpoints is not None
                else {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1.0e-3,
                "nelm": 20,
                "ismear": 0,
                "mix_beta": 0.4,
                "use_nonlocal": True,
                "compute_stress": compute_stress,
            },
            "potentials": [{"element": "H", "potcar_path": str(potcar_path)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }
    return materialdft_cpp_core.execute_case(req)


def _max_norm(vectors: list[tuple[float, float, float]]) -> float:
    out = 0.0
    for x, y, z in vectors:
        out = max(out, math.sqrt(x * x + y * y + z * z))
    return out


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step33_paw_force_stress_formula_surface() -> None:
    out = materialdft_cpp_core.test_paw_force_stress_formula_surface()

    assert out["displacement_bohr"] > 0.0
    assert out["strain_delta"] > 0.0
    assert out["volume_bohr3"] > 0.0
    assert out["fd_force_uses_central_difference"] is True
    assert out["stress_independent_components"] == 6
    assert out["stress_tensor_symmetric"] is True
    assert out["force_formula_residual"] == pytest.approx(0.0, abs=1e-14)
    assert out["stress_formula_residual"] == pytest.approx(0.0, abs=1e-14)
    assert out["pstress_offset_ha_per_bohr3"] == pytest.approx(
        -out["pstress_kbar"] / STRESS_HA_PER_BOHR3_TO_KBAR,
        abs=1e-15,
    )
    assert out["pstress_formula_residual"] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step33_si_force_and_stress_fd_consistency(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    out = materialdft_cpp_core.test_paw_forces_stress(str(si), dataset_index=0, displacement_bohr=1e-3, strain_delta=1e-3)

    assert out["n_atoms"] == 2
    assert out["n_projectors"] >= 2
    assert out["n_active_waves"] >= 2
    assert math.isfinite(out["e_total_ha"])
    assert abs(out["e_onsite_ha"]) > 0.0

    assert out["forces_finite"] is True
    assert out["stress_finite"] is True
    assert out["stress_fd_components"] == 6
    assert out["force_balance_abs_ha_per_bohr"] < 1e-10
    assert out["force_fd_max_abs_err_ha_per_bohr"] < 1e-5
    assert out["stress_fd_max_abs_err_kbar"] < 0.5


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step33_fe_onsite_force_component_nonzero(tmp_path: Path) -> None:
    fe = _extract_potcar(tmp_path, "Fe")
    out = materialdft_cpp_core.test_paw_forces_stress(str(fe), dataset_index=0, displacement_bohr=1e-3, strain_delta=1e-3)

    onsite_forces = out["forces_onsite_ha_per_bohr"]
    total_forces = out["forces_total_ha_per_bohr"]
    assert len(onsite_forces) == 2
    assert len(total_forces) == 2
    assert _max_norm(onsite_forces) > 0.0
    assert out["force_fd_rms_err_ha_per_bohr"] < 1e-5


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step33_execute_case_real_paw_force_stress_fd_consistency(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    atoms = [
        {"element": "H", "position": [0.0, 0.0, 0.0]},
        {"element": "H", "position": [0.5, 0.5, 0.5]},
    ]
    out_base = _execute_static_paw(potcar_path=h, atoms=atoms, compute_stress=True)
    assert out_base["output"]["status"] == "ok", out_base

    run_meta = out_base["run_meta"]
    output = out_base["output"]
    assert run_meta["potential_mode"] == "PAW"
    assert run_meta["paw_stress_fd_nonlocal_disabled"] is False
    assert run_meta["paw_stress_fd_pulay_disabled"] is False
    assert run_meta["paw_stress_fd_callbacks_cleared"] is True
    assert run_meta["stress_fd_use_nonlocal"] is True
    assert "paw_stress_path1_disabled_reason" not in run_meta
    assert run_meta["stress_fd_use_pulay"] is True
    assert run_meta["n_fd_tasks_stress"] == 12
    assert run_meta["forces_fd_fallback_used"] is False

    sigma_nonlocal = output["stress_components_kbar"]["nonlocal"]
    sigma_pulay = output["stress_components_kbar"]["pulay"]
    sigma_nonlocal_max_abs = max(abs(float(sigma_nonlocal[i][j])) for i in range(3) for j in range(3))
    sigma_pulay_max_abs = max(abs(float(sigma_pulay[i][j])) for i in range(3) for j in range(3))
    assert sigma_nonlocal_max_abs > 1e-4
    assert sigma_pulay_max_abs > 1e-6

    force_model_x = output["forces_ev_per_a"][1][0] / FORCE_HA_PER_BOHR_TO_EV_PER_ANG
    displacement_bohr = 1.0e-3
    displacement_frac = displacement_bohr / 10.0
    atoms_plus = [
        {"element": "H", "position": [0.0, 0.0, 0.0]},
        {"element": "H", "position": [0.5 + displacement_frac, 0.5, 0.5]},
    ]
    atoms_minus = [
        {"element": "H", "position": [0.0, 0.0, 0.0]},
        {"element": "H", "position": [0.5 - displacement_frac, 0.5, 0.5]},
    ]
    out_plus = _execute_static_paw(potcar_path=h, atoms=atoms_plus, compute_stress=False)
    out_minus = _execute_static_paw(potcar_path=h, atoms=atoms_minus, compute_stress=False)
    assert out_plus["output"]["status"] == "ok", out_plus
    assert out_minus["output"]["status"] == "ok", out_minus
    e_plus = out_plus["output"]["energy_components_ha"]["e_total_path1"]
    e_minus = out_minus["output"]["energy_components_ha"]["e_total_path1"]
    force_fd_x = -(e_plus - e_minus) / (2.0 * displacement_bohr)
    assert abs(force_model_x - force_fd_x) < 1e-8

    strain_delta = 1.0e-3
    lattice_plus = [[SC_A_ANG * (1.0 + strain_delta), 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]]
    lattice_minus = [[SC_A_ANG * (1.0 - strain_delta), 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]]
    out_sigma_plus = _execute_static_paw(
        potcar_path=h,
        atoms=atoms,
        compute_stress=False,
        lattice=lattice_plus,
    )
    out_sigma_minus = _execute_static_paw(
        potcar_path=h,
        atoms=atoms,
        compute_stress=False,
        lattice=lattice_minus,
    )
    assert out_sigma_plus["output"]["status"] == "ok", out_sigma_plus
    assert out_sigma_minus["output"]["status"] == "ok", out_sigma_minus
    e_sigma_plus = out_sigma_plus["output"]["energy_components_ha"]["e_total_path1"]
    e_sigma_minus = out_sigma_minus["output"]["energy_components_ha"]["e_total_path1"]
    sigma_fd_xx_ha_per_bohr3 = (e_sigma_plus - e_sigma_minus) / (2.0 * strain_delta * (10.0**3))
    sigma_fd_xx_kbar = sigma_fd_xx_ha_per_bohr3 * STRESS_HA_PER_BOHR3_TO_KBAR
    sigma_model_xx_kbar = output["stress_kbar"][0][0]
    assert abs(sigma_model_xx_kbar - sigma_fd_xx_kbar) < 1.0


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step33_multik_paw_disables_recursive_path1_stress_probe(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    atoms = [
        {"element": "H", "position": [0.0, 0.0, 0.0]},
        {"element": "H", "position": [0.5, 0.5, 0.5]},
    ]
    out = _execute_static_paw(
        potcar_path=h,
        atoms=atoms,
        compute_stress=True,
        kpoints={"scheme": "Monkhorst-Pack", "grid": [2, 2, 2], "shift": [0.0, 0.0, 0.0]},
    )
    run_meta = out["run_meta"]
    assert run_meta["potential_mode"] == "PAW"
    assert run_meta["stress_fd_use_nonlocal"] is False
    assert run_meta["paw_stress_path1_disabled_reason"] == "multi_k_paw_recursive_scf_unsupported"
