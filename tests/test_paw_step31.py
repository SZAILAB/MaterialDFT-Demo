from __future__ import annotations

import math
import os
import tarfile
from pathlib import Path

import pytest

import materialdft_cpp_core

BOHR_TO_ANG = 0.529177210903
SC_A_ANG = 10.0 * BOHR_TO_ANG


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
        pytest.skip(
            "missing POTCAR archive; set MaterialDFT_POTPAW_PBE_TGZ or MaterialDFT_POTPAW_ROOT"
        )
    with tarfile.open(archive, "r:gz") as tf:
        raw = tf.extractfile(f"{species}/POTCAR")
        if raw is None:
            raise RuntimeError(f"failed to extract {species}/POTCAR from {archive}")
        data = raw.read()
    out = tmp_path / f"{species}.POTCAR"
    out.write_bytes(data)
    return out


def _synthetic_two_channel_potcar_text() -> str:
    return """  PAW_PBE Xx 01Jan2000
   4.00000000000000
   TITEL  = PAW_PBE Xx 01Jan2000
   POMASS =   10.000; ZVAL   =    4.000    mass and valenz
   ENMAX  =  200.000; ENMIN  =  150.000 eV
 local part
   1.00000000E+00 2.00000000E+00 3.00000000E+00 4.00000000E+00
 gradient corrections used for XC
           5
 PAW radial sets
         4  1.0
 grid
   0.10  0.20  0.30  0.40
 augmentation charges (non sperical)
   1.0  2.0  3.0  4.0
   5.0  6.0  7.0  8.0
   9.0 10.0 11.0 12.0
  13.0 14.0 15.0 16.0
 uccopancies in atom
   1.0 0.0 0.0 0.0
   0.0 1.0 0.0 0.0
   0.0 0.0 1.0 0.0
   0.0 0.0 0.0 1.0
 core charge-density
   0.10  0.00 -0.05 -0.10
 core charge-density (pseudized)
   0.05  0.00 -0.02 -0.05
 pseudo wavefunction
   0.10  0.20  0.30  0.40
 ae wavefunction
   0.12  0.21  0.29  0.38
 pseudo wavefunction
   0.20  0.10  0.25  0.35
 ae wavefunction
   0.22  0.12  0.27  0.33
 pseudo wavefunction
   0.15  0.30  0.20  0.10
 ae wavefunction
   0.18  0.32  0.19  0.09
 pseudo wavefunction
   0.05  0.12  0.18  0.24
 ae wavefunction
   0.07  0.14  0.20  0.22
 Non local Part
           0           2   1.00000000000000
   1.0  0.0  2.0
 Reciprocal Space Part
   1.0  2.0  3.0  4.0
 Real Space Part
   4.0  5.0  6.0  7.0
 Reciprocal Space Part
   1.5  2.5  3.5  4.5
 Real Space Part
   4.5  5.5  6.5  7.5
 Non local Part
           1           2   1.00000000000000
   3.0  0.0  4.0
 Reciprocal Space Part
   0.5  1.5  2.5  3.5
 Real Space Part
   3.5  2.5  1.5  0.5
 Reciprocal Space Part
   0.2  1.2  2.2  3.2
 Real Space Part
   3.2  2.2  1.2  0.2
 End of Dataset
"""


def _execute_static_paw(
    *,
    potcar_path: Path,
    atoms: list[dict[str, object]],
    return_density: bool = False,
) -> dict:
    req = {
        "case_id": "step31_execute_case_paw_production",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
                "coordinate_mode": "Direct",
                "atoms": atoms,
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 160.0,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1.0e-3,
                "nelm": 25,
                "ismear": 0,
                "mix_beta": 0.4,
                "use_nonlocal": True,
                "return_density": return_density,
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


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_paw_projector_formfactor_and_overlap_smoke(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    out = materialdft_cpp_core.test_paw_projector_infrastructure(str(si), dataset_index=0, n_atoms_reference=2)

    assert out["n_projectors"] >= 2
    assert out["n_bands"] == 3
    assert out["n_pw"] > 0
    assert out["q_grid_size"] >= 128
    assert out["overlap_finite"] is True
    assert out["overlap_abs_max"] > 0.0
    assert out["n_overlap_bands"] == out["n_bands"]
    assert out["n_overlap_projectors"] == out["n_projectors"]


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_si_diamond_compensation_charge_integral_matches(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    out = materialdft_cpp_core.test_paw_projector_infrastructure(str(si), dataset_index=0, n_atoms_reference=2)

    assert out["n_atoms_reference"] == 2
    assert out["delta_rho_integral_abs"] > 0.0
    assert abs(out["augmentation_charge_qij_total"]) > 0.0
    # Step 31 reference metric: augmentation model integrates to target compensation charge.
    assert out["compensation_abs_error"] < 1e-10
    assert out["compensation_rel_error"] < 1e-10
    assert out["qij_g_monotonic"] is True


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_execute_case_real_paw_density_partition_and_bridge_metadata(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        return_density=True,
    )
    assert out["output"]["status"] == "ok", out

    run_meta = out["run_meta"]
    output = out["output"]
    assert run_meta["potential_mode"] == "PAW"
    assert run_meta["paw_runtime_experimental"] is False
    assert run_meta["paw_runtime_mode"] == "upf_like_from_potcar"
    assert run_meta["paw_potcar_bridge_mode"] == "upf_like_nonlocal_compatibility"
    assert run_meta["paw_potcar_bridge_one_center_source"] == "potcar_dataset_runtime"
    assert run_meta["paw_potcar_bridge_hamiltonian_projector_source"] == "potcar_reciprocal_block"
    assert float(run_meta["paw_potcar_bridge_reciprocal_q_step_bohr_inv"]) > 0.0
    assert run_meta["projector_count_by_element"]["H"] >= 1
    assert run_meta["paw_potcar_bridge_local_grid_size_by_element"]["H"] > 0
    assert run_meta["paw_potcar_bridge_radial_grid_size_by_element"]["H"] > 1
    assert run_meta["paw_potcar_bridge_reciprocal_grid_size_by_element"]["H"] >= 2
    assert run_meta["paw_potcar_bridge_projector_radial_transform_scale_by_element"]["H"] > 0.0
    assert isinstance(run_meta["paw_potcar_bridge_resample_any"], bool)
    bridge_proj_diag = run_meta["paw_potcar_bridge_projector_diagnostics_by_element"]["H"]
    assert len(bridge_proj_diag) == run_meta["projector_count_by_element"]["H"]
    assert bridge_proj_diag[0]["q_grid_size"] >= 2
    assert math.isfinite(bridge_proj_diag[0]["form_factor_lsq_scale_transformed_over_reciprocal"])
    assert math.isfinite(bridge_proj_diag[0]["form_factor_rms_rel_diff"])

    rho_total = [float(v) for v in output["rho_r"]]
    rho_tilde = [float(v) for v in output["rho_tilde_r"]]
    rho_aug = [float(v) for v in output["rho_aug_r"]]
    assert len(rho_total) == len(rho_tilde) == len(rho_aug)
    assert len(rho_total) > 0
    rho_partition_closure = max(abs(r - (rt + ra)) for r, rt, ra in zip(rho_total, rho_tilde, rho_aug))
    assert rho_partition_closure < 1e-12

    volume_bohr3 = 10.0**3
    dv = volume_bohr3 / float(len(rho_aug))
    rho_aug_integral = sum(rho_aug) * dv
    assert rho_aug_integral == pytest.approx(float(run_meta["paw_rho_aug_integral"]), abs=1e-9)
    aug_matrix_charge = float(run_meta["paw_aug_matrix_charge_last"])
    aug_profile_charge = float(run_meta["paw_aug_profile_charge_last"])
    aug_grid_charge = float(run_meta["paw_rho_aug_integral"])
    assert aug_profile_charge == pytest.approx(aug_matrix_charge, abs=1e-10)
    assert aug_grid_charge == pytest.approx(aug_matrix_charge, abs=1e-10)
    assert float(run_meta["paw_aug_charge_closure_abs_last"]) < 1e-10

    assert len(run_meta["paw_onsite_hamiltonian_update_history_abs_max"]) == output["scf_steps"]
    assert len(run_meta["paw_overlap_residual_history"]) == output["scf_steps"]
    assert len(run_meta["paw_rho_aug_integral_history"]) == output["scf_steps"]

    components = output["energy_components_ha"]
    assert components["e_closure_diff"] == pytest.approx(0.0, abs=1e-12)
    assert components["e_component_sum_diff"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_runtime_onsite_matrix_diagnostic_exposes_square_matrices(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = materialdft_cpp_core.test_paw_runtime_onsite_matrices(str(h), dataset_index=0)

    assert out["n_projectors"] >= out["onsite_n_active"] >= 1
    assert len(out["projector_l"]) == out["n_projectors"]
    assert len(out["onsite_delta_t_ha"]) == out["n_projectors"]
    assert len(out["onsite_qij_ha"]) == out["n_projectors"]
    assert len(out["onsite_ref_rho_ij"]) == out["n_projectors"]
    assert len(out["onsite_t_ae_ha"]) == out["n_projectors"]
    assert len(out["onsite_t_ps_ha"]) == out["n_projectors"]
    assert math.isfinite(out["onsite_ref_q_contract"])
    assert math.isfinite(out["onsite_lambda_h"])
    assert math.isfinite(out["onsite_lambda_xc"])


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_runtime_onsite_matrix_uses_only_same_l_augmentation_entries(tmp_path: Path) -> None:
    potcar = tmp_path / "two_channel_same_l.POTCAR"
    potcar.write_text(_synthetic_two_channel_potcar_text(), encoding="utf-8")

    out = materialdft_cpp_core.test_paw_runtime_onsite_matrices(str(potcar), dataset_index=0)

    assert out["projector_l"] == [0, 0, 1, 1]
    assert out["onsite_qij_ha"] == pytest.approx(
        [
            [1.0, 2.0, 0.0, 0.0],
            [5.0, 6.0, 0.0, 0.0],
            [0.0, 0.0, 11.0, 12.0],
            [0.0, 0.0, 15.0, 16.0],
        ],
        abs=1e-12,
    )


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_onsite_hamiltonian_multipole_moments_use_bohr_grid_units() -> None:
    out = materialdft_cpp_core.test_paw_onsite_hamiltonian_multipole_grid_unit_conversion()

    assert out["onsite_hamiltonian_00_ev"] == pytest.approx(out["expected_grid_units_ev"], abs=1e-12)
    assert out["unconverted_abs_delta"] > 1.0


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step31_runtime_onsite_matrix_diagnostic_reconstructs_reference_nuclear_local_for_al(
    tmp_path: Path,
) -> None:
    al = _extract_potcar(tmp_path, "Al")
    out = materialdft_cpp_core.test_paw_runtime_onsite_matrices(str(al), dataset_index=0)

    assert out["onsite_ref_nuclear_ae_no_core_matrix_contraction_ha"] == pytest.approx(
        out["onsite_ref_nuclear_ae_no_core_ha"], abs=1e-8
    )
    assert out["onsite_ref_local_ps_total_no_core_matrix_contraction_ha"] == pytest.approx(
        out["onsite_ref_local_ps_no_core_ha"], abs=1e-8
    )
    assert out["onsite_ref_local_ps_total_no_core_matrix_contraction_ha"] == pytest.approx(
        out["onsite_ref_local_ps_base_no_core_matrix_contraction_ha"]
        + out["onsite_ref_local_ps_comp_no_core_matrix_contraction_ha"],
        abs=1e-12,
    )
    assert len(out["onsite_nuclear_ae_matrix_no_core_ha"]) == out["n_projectors"]
    assert len(out["onsite_local_ps_total_matrix_no_core_ha"]) == out["n_projectors"]
