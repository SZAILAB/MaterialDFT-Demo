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
    xc: str = "NONE",
    runtime_policy: dict[str, object] | None = None,
) -> dict:
    req = {
        "case_id": "step32_execute_case_paw_production",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
                "coordinate_mode": "Direct",
                "atoms": atoms,
            },
            "settings": {
                "xc": xc,
                "encut_ev": 160.0,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1.0e-3,
                "nelm": 25,
                "ismear": 0,
                "mix_beta": 0.4,
                "use_nonlocal": True,
            },
            "potentials": [{"element": "H", "potcar_path": str(potcar_path)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": runtime_policy or {},
    }
    return materialdft_cpp_core.execute_case(req)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_paw_hamiltonian_energy_decomposition_and_apply_consistency(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    out = materialdft_cpp_core.test_paw_hamiltonian_energy(str(si), dataset_index=0, n_atoms_reference=2)

    assert out["n_projectors"] >= 2
    assert out["n_active_waves"] >= 2
    assert out["n_pw"] > 0
    assert out["n_bands"] == 3
    assert math.isfinite(out["e_total_ha"])
    assert out["energy_balance_abs_error"] < 1e-10
    assert math.isfinite(out["e1_ae_total_ha"])
    assert math.isfinite(out["e1_ps_total_ha"])
    assert math.isfinite(out["e1_delta_from_split_ha"])
    assert out["e1_ae_total_ha"] == pytest.approx(
        out["e1_ae_kin_ha"] + out["e1_ae_hartree_ha"] + out["e1_ae_xc_ha"],
        abs=1e-10,
    )
    assert out["e1_ps_total_ha"] == pytest.approx(
        out["e1_ps_kin_ha"] + out["e1_ps_hartree_ha"] + out["e1_ps_xc_ha"],
        abs=1e-10,
    )
    assert out["e1_delta_from_split_ha"] == pytest.approx(
        out["e1_ae_total_ha"] - out["e1_ps_total_ha"],
        abs=1e-10,
    )
    assert out["one_center_correction_ha"] == pytest.approx(out["e1_delta_from_split_ha"], abs=1e-10)
    assert out["e1_ae_total_ha"] == pytest.approx(
        out["e1_ae_single_ha"] * out["n_atoms_reference"], abs=1e-10
    )
    assert out["e1_ps_total_ha"] == pytest.approx(
        out["e1_ps_single_ha"] * out["n_atoms_reference"], abs=1e-10
    )
    assert out["one_center_correction_ha"] == pytest.approx(
        out["one_center_single_ha"] * out["n_atoms_reference"], abs=1e-10
    )
    assert math.isfinite(out["t_ae_diag0_ha"])
    assert math.isfinite(out["t_ps_diag0_ha"])
    assert math.isfinite(out["v_h_ae_diag0_ha"])
    assert math.isfinite(out["v_h_ps_diag0_ha"])
    assert out["rho_ij_synthetic"] is True
    assert out["rho_ij_override_used"] is False
    assert math.isfinite(out["rho_q_single"])
    assert math.isfinite(out["rho_ij_trace"])
    assert math.isfinite(out["rho_ij_diag0"])
    assert math.isfinite(out["rho_ij_diag1"])

    assert out["dij_update_abs_max"] > 0.0
    assert out["dij_symmetry_max_abs"] < 1e-10

    assert out["hamiltonian_apply_finite"] is True
    assert out["hamiltonian_apply_max_abs_err"] < 1e-10
    assert out["hamiltonian_apply_rel_err"] < 1e-10

    assert out["forces_finite"] is True
    assert out["force_balance_abs_ha_per_bohr"] < 1e-10
    assert len(out["forces_ha_per_bohr"]) == 2
    assert len(out["forces_ev_per_a"]) == 2

    n_active = int(out["n_active_waves"])
    rho_override = [[0.0 for _ in range(n_active)] for _ in range(n_active)]
    for i in range(n_active):
        rho_override[i][i] = 1.0
    out_override = materialdft_cpp_core.test_paw_hamiltonian_energy(
        str(si),
        dataset_index=0,
        n_atoms_reference=2,
        rho_ij_override=rho_override,
    )
    assert out_override["rho_ij_override_used"] is True
    assert out_override["rho_ij_synthetic"] is False
    assert out_override["rho_ij_trace"] == pytest.approx(float(n_active), abs=1e-12)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_fe_nlcc_adds_core_charge_for_xc(tmp_path: Path) -> None:
    fe = _extract_potcar(tmp_path, "Fe")
    out = materialdft_cpp_core.test_paw_hamiltonian_energy(str(fe), dataset_index=0, n_atoms_reference=2)

    assert out["nlcc_applied"] is True
    assert out["rho_xc_integral_with_core"] > out["rho_xc_integral_valence"]
    assert abs(out["nlcc_delta_exc_ha"]) > 1e-8
    assert out["energy_balance_abs_error"] < 1e-10


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_rejects_inconsistent_atom_count_for_fixed_diagnostic_geometry(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    with pytest.raises(ValueError, match="n_atoms_reference=2"):
        materialdft_cpp_core.test_paw_hamiltonian_energy(str(si), dataset_index=0, n_atoms_reference=4)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_real_paw_energy_closure_and_dij_history(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
    )
    assert out["output"]["status"] == "ok", out

    run_meta = out["run_meta"]
    output = out["output"]
    components = output["energy_components_ha"]

    assert run_meta["potential_mode"] == "PAW"
    assert run_meta["paw_runtime_experimental"] is False
    assert run_meta["paw_runtime_mode"] == "upf_like_from_potcar"
    assert run_meta["paw_potcar_bridge_one_center_source"] == "potcar_dataset_runtime"
    assert run_meta["projector_count_by_element"]["H"] >= 1
    assert run_meta["paw_onsite_hamiltonian_update_abs_max"] > 0.0
    assert run_meta["paw_onsite_hamiltonian_symmetry_max_abs"] < 1e-10
    assert len(run_meta["paw_onsite_hamiltonian_update_history_abs_max"]) == output["scf_steps"]
    assert len(run_meta["paw_onsite_hamiltonian_trace_runtime_history_ha"]) == output["scf_steps"]
    assert len(run_meta["paw_onsite_hamiltonian_trace_delta_history_ha"]) == output["scf_steps"]
    assert len(run_meta["paw_onsite_hamiltonian_frob_delta_history_ha"]) == output["scf_steps"]
    assert len(run_meta["paw_onsite_hamiltonian_abs_max_delta_history_ha"]) == output["scf_steps"]
    assert math.isfinite(run_meta["paw_onsite_hamiltonian_trace_d0_total_ha"])
    assert math.isfinite(run_meta["paw_onsite_hamiltonian_trace_runtime_total_ha"])
    assert math.isfinite(run_meta["paw_onsite_hamiltonian_trace_delta_total_ha"])
    assert math.isfinite(run_meta["paw_onsite_hamiltonian_frob_delta_total_ha"])
    assert math.isfinite(run_meta["paw_onsite_hamiltonian_abs_max_delta_ha"])
    assert len(run_meta["paw_onsite_hamiltonian_trace_d0_by_species_ha"]) >= 1
    assert len(run_meta["paw_onsite_hamiltonian_trace_runtime_by_species_ha"]) == len(run_meta["paw_onsite_hamiltonian_trace_d0_by_species_ha"])
    assert len(run_meta["paw_onsite_hamiltonian_trace_delta_by_species_ha"]) == len(run_meta["paw_onsite_hamiltonian_trace_d0_by_species_ha"])
    assert len(run_meta["paw_overlap_residual_history"]) == output["scf_steps"]
    assert len(run_meta["paw_overlap_snorm_weighted_delta_history"]) == output["scf_steps"]
    assert len(run_meta["paw_overlap_snorm_max_abs_minus_one_history"]) == output["scf_steps"]
    assert len(run_meta["paw_overlap_snorm_minus_euclid_max_abs_history"]) == output["scf_steps"]
    assert math.isfinite(run_meta["paw_overlap_snorm_weighted_sum"])
    assert math.isfinite(run_meta["paw_overlap_euclid_norm_weighted_sum"])
    assert math.isfinite(run_meta["paw_overlap_snorm_weighted_delta"])
    assert math.isfinite(run_meta["paw_overlap_snorm_max_abs_minus_one"])
    assert math.isfinite(run_meta["paw_overlap_snorm_minus_euclid_max_abs"])
    assert len(run_meta["paw_rho_aug_integral_history"]) == output["scf_steps"]
    onsite_atom0 = run_meta["paw_onsite_per_atom"][0]
    assert onsite_atom0["rho_trace_with_ref"] == pytest.approx(
        onsite_atom0["rho_trace"] + onsite_atom0["rho_trace_reference_contrib"], abs=1e-12
    )
    assert onsite_atom0["q_contract_total"] == pytest.approx(
        onsite_atom0["q_contract_raw"] + onsite_atom0["q_contract_reference_contrib"], abs=1e-12
    )
    assert onsite_atom0["q_contract_active"] == pytest.approx(
        onsite_atom0["q_contract_active_raw"] + onsite_atom0["q_contract_active_reference_contrib"],
        abs=1e-12,
    )
    assert run_meta["paw_onsite_atom_q_contract_total"][0] == pytest.approx(
        onsite_atom0["q_contract_total"], abs=1e-12
    )
    assert run_meta["paw_onsite_atom_rho_trace_with_ref"][0] == pytest.approx(
        onsite_atom0["rho_trace_with_ref"], abs=1e-12
    )
    assert run_meta["paw_apply_onsite_nuclear_local_terms"] is False
    assert run_meta["paw_onsite_double_counting_delta_legacy_ha"] == pytest.approx(
        run_meta["paw_onsite_double_counting_delta_ha"], abs=1e-12
    )
    assert run_meta["paw_onsite_double_counting_delta_formal_ha"] == pytest.approx(
        components["e_paw_onsite_double_counting_delta"], abs=1e-12
    )

    assert components["e_total_path1"] == pytest.approx(components["e_total_path2"], abs=1e-12)
    assert components["e_closure_diff"] == pytest.approx(0.0, abs=1e-12)
    assert components["e_component_sum_diff"] == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(components["e_band_raw"])
    assert math.isfinite(components["e_band_xc_shift"])
    assert math.isfinite(components["e_band_xc_shift_correction"])
    assert math.isfinite(components["e_band_occupied_electron_sum"])
    assert components["e_paw_onsite_e1_delta_from_split"] == pytest.approx(
        components["e_paw_onsite_double_counting_delta"], abs=1e-12
    )
    assert components["e_paw_onsite_e1_delta_runtime_raw"] == pytest.approx(
        components["e_paw_onsite_correction_raw"], abs=1e-12
    )
    assert components["e_paw_onsite_hartree_comp_total"] == pytest.approx(
        components["e_paw_onsite_hartree_comp_self"] + components["e_paw_onsite_hartree_comp_cross"],
        abs=1e-12,
    )
    assert components["e_paw_onsite_hartree_elec_delta"] == pytest.approx(
        (components["e_paw_onsite_ae_hartree"] - components["e_paw_onsite_ae_nuclear"])
        - (components["e_paw_onsite_ps_hartree"] - components["e_paw_onsite_ps_local_potential"]),
        abs=1e-12,
    )
    assert components["e_paw_onsite_nuclear_local_delta"] == pytest.approx(
        components["e_paw_onsite_ae_nuclear"] - components["e_paw_onsite_ps_local_potential"],
        abs=1e-12,
    )
    assert math.isfinite(components["e_nonlocal"])


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_real_paw_outcar_xcenc_partition_matches_one_center_xc(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
    )
    assert out["output"]["status"] == "ok", out

    components = out["output"]["energy_components_ha"]
    run_meta = out["run_meta"]

    assert components["e_paw_outcar_xcenc_like"] == pytest.approx(
        components["e_xcenc_like"] + components["e_paw_onsite_xc_delta"],
        abs=1e-12,
    )
    assert components["e_paw_outcar_paw_dc_like"] == pytest.approx(
        components["e_paw_onsite_double_counting_delta"] - components["e_paw_onsite_xc_delta"],
        abs=1e-12,
    )
    assert (
        components["e_paw_outcar_xcenc_like"] + components["e_paw_outcar_paw_dc_like"]
    ) == pytest.approx(
        components["e_xcenc_like"] + components["e_paw_onsite_double_counting_delta"],
        abs=1e-12,
    )
    assert run_meta["paw_outcar_xcenc_like_ha"] == pytest.approx(
        components["e_paw_outcar_xcenc_like"], abs=1e-12
    )
    assert run_meta["paw_outcar_paw_dc_like_ha"] == pytest.approx(
        components["e_paw_outcar_paw_dc_like"], abs=1e-12
    )


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_nonspherical_lda_response_uses_independent_lm_projection() -> None:
    out = materialdft_cpp_core.test_nonspherical_lda_xc_response_surface()

    assert out["lm_components"] >= 4
    assert out["rho_points"] == 3
    assert out["y00"] == pytest.approx(1.0 / math.sqrt(4.0 * math.pi), abs=1e-15)
    assert out["y00_formula_residual"] == pytest.approx(0.0, abs=1e-15)
    assert out["independent_lm_linear_residual_max"] == pytest.approx(0.0, abs=1e-12)
    assert out["lm_independence_residual_max"] == pytest.approx(0.0, abs=1e-12)
    assert out["monopole_back_response_projection_residual_max"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert out["monopole_back_response_rotation_residual_max"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert out["local_monopole_response_status"] == "implemented_local_second_order_projection"
    assert out["lm_size_mismatch_raises"] is True
    assert out["low_density_response_finite"] is True
    assert out["ae_ps_contract_residual_max"] == pytest.approx(0.0, abs=1e-12)
    assert out["linear_kernel_finite"] is True
    assert out["curvature_kernel_finite"] is True


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_lda_xc_kernel_is_implemented() -> None:
    out = materialdft_cpp_core.test_vasp_lda_xc_kernel_surface()

    assert out["status"] == "implemented"
    assert out["functional"] == "Slater exchange + PW92 unpolarized correlation"
    assert out["density_floor_ang3"] == pytest.approx(1.0e-8, abs=0.0)
    assert out["spin_unpolarized_path"] == "implemented"
    assert out["spin_polarized_correlation_path"] == "interface_only_libxc_contract"
    assert out["polarized_contract_raises"] is True
    assert out["sample_count"] == 10
    assert out["energy_derivative_self_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["potential_derivative_self_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["first_response_self_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["second_response_self_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["floor_derivatives_zero"] is True
    assert out["finite_terms"] is True


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_pbe_gradient_driver_uses_public_formula_surface() -> None:
    out = materialdft_cpp_core.test_vasp_pbe_gradient_driver_surface()

    assert out["sample_count"] == 3
    assert out["exchange_kappa"] == pytest.approx(0.8040, abs=1e-15)
    assert out["exchange_mu"] == pytest.approx(0.2195149727645171, abs=1e-15)
    assert out["correlation_beta"] == pytest.approx(0.06672455060314922, abs=1e-15)
    assert out["correlation_gamma"] == pytest.approx(
        0.03109069086965489503494086371273, abs=1e-15
    )
    assert out["exchange_s_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["exchange_enhancement_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["exchange_enhancement_derivative_residual_max"] < 1e-9
    assert out["exchange_energy_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["correlation_t_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["correlation_a_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["correlation_log_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["correlation_response_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["driver_additivity_residual_max"] == pytest.approx(0.0, abs=1e-15)
    assert out["gga_potential_divergence_residual"] == pytest.approx(0.0, abs=1e-15)
    assert out["finite_terms"] is True


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_raw_radial_hartree_green_function_surface() -> None:
    out = materialdft_cpp_core.test_radial_one_center_hartree_placeholder()

    assert out["status"] == "implemented"
    assert out["lmax_tested"] == 3
    assert out["grid_points"] == 801
    assert out["max_abs_potential_error"] < 1e-4
    assert out["min_abs_dhartree_ev"] > 0.0
    assert out["finite_terms"] is True


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_paw_energy_double_counting_formula_surface() -> None:
    out = materialdft_cpp_core.test_paw_energy_double_counting_formula_surface()

    assert out["smooth_plus_ae_minus_ps_ha"] == pytest.approx(
        out["smooth_energy_ha"] + out["ae_one_center_ha"] - out["ps_one_center_ha"],
        abs=1e-14,
    )
    assert out["smooth_decomposition_residual_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["band_sum_minus_dc_ha"] == pytest.approx(
        out["band_sum_ha"] - out["double_counting_ha"],
        abs=1e-14,
    )
    assert out["band_sum_dc_residual_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["assembled_ae_dc_ha"] != pytest.approx(0.0, abs=1e-14)
    assert out["assembled_ps_dc_ha"] != pytest.approx(0.0, abs=1e-14)
    assert out["assembled_total_dc_ha"] == pytest.approx(
        out["assembled_ae_dc_ha"] + out["assembled_ps_dc_ha"],
        abs=1e-14,
    )
    assert out["assembled_total_residual_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["core_shift_residual_abs"] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_onsite_paw_correction_functional_invariants() -> None:
    out = materialdft_cpp_core.test_onsite_paw_correction_functional_synthetic(
        profile="gaussian",
        anisotropy=0.25,
    )

    assert out["onsite_correction_status"] == "implemented"
    assert out["moment_carrier_size"] > 0
    assert out["ps_energy_correction_ha"] == pytest.approx(
        -out["ps_hartree_energy_ha"]
        + out["ps_xc_energy_ha"]
        - out["ps_xc_potential_expectation_ha"],
        abs=1e-12,
    )
    assert out["ps_energy_correction_formula_residual_ha"] == pytest.approx(0.0, abs=1e-12)
    assert out["total_energy_correction_ha"] == pytest.approx(
        out["ae_energy_correction_ha"] - out["ps_energy_correction_ha"], abs=1e-12
    )
    assert out["nonlocal_hamiltonian_symmetry_abs"] == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(out["zero_nonlocal_hamiltonian_abs"])
    assert math.isfinite(out["zero_total_energy_correction_ha"])


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_projection_density_moment_invariants() -> None:
    out = materialdft_cpp_core.test_projection_density_moment_surface()

    assert out["projection_density_moments_status"] == "implemented"
    assert out["moment_carrier_size"] > 0
    assert out["projection_density_moment_linearity_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["projection_density_moment_pair_symmetry_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["occupancy_roundtrip_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["channel_symmetry_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["nonlocal_hamiltonian_composition_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["nonlocal_hamiltonian_symmetry_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["projector_nonlocal_hamiltonian_symmetry_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["compensation_density_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["compensation_charge_abs"] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_reports_smooth_density_denc_diagnostics(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
    )
    assert out["output"]["status"] == "ok", out

    components = out["output"]["energy_components_ha"]
    run_meta = out["run_meta"]

    assert run_meta["smooth_density_energy_components_available"] is True
    assert components["e_denc_aug_delta"] == pytest.approx(
        components["e_denc_like"] - components["e_denc_smooth_like"],
        abs=1e-12,
    )
    assert components["e_xcenc_aug_delta"] == pytest.approx(
        components["e_xcenc_like"] - components["e_xcenc_smooth_like"],
        abs=1e-12,
    )
    assert components["e_paw_outcar_denc_smooth_like"] == pytest.approx(
        components["e_denc_smooth_like"]
        + components["e_paw_onsite_ps_local_potential_comp"]
        + components["e_paw_onsite_hartree_comp_cross"]
        + components["e_paw_onsite_ebar_compensation"],
        abs=1e-12,
    )
    assert run_meta["denc_smooth_like_ha"] == pytest.approx(
        components["e_denc_smooth_like"], abs=1e-12
    )
    assert run_meta["paw_outcar_denc_smooth_like_ha"] == pytest.approx(
        components["e_paw_outcar_denc_smooth_like"], abs=1e-12
    )


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_accepts_paw_onsite_hamiltonian_one_center_term_mode(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
        runtime_policy={"paw_onsite_hamiltonian_one_center_term_mode": "delta_t_only"},
    )
    assert out["output"]["status"] == "ok", out
    assert out["run_meta"]["paw_onsite_hamiltonian_one_center_term_mode"] == "delta_t_only"


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_defaults_paw_onsite_hamiltonian_one_center_term_mode_to_lambda_q_only(
    tmp_path: Path,
) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
    )
    assert out["output"]["status"] == "ok", out
    assert out["run_meta"]["paw_onsite_hamiltonian_one_center_term_mode"] == "lambda_q_only"
    assert out["run_meta"]["paw_onsite_hamiltonian_add_one_center_correction"] is True


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_accepts_runtime_hartree_matrix_flag(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
        runtime_policy={"paw_onsite_hamiltonian_use_runtime_hartree_matrix": True},
    )
    assert out["output"]["status"] == "ok", out
    assert out["run_meta"]["paw_onsite_hamiltonian_use_runtime_hartree_matrix"] is True
    assert len(out["run_meta"]["paw_runtime_hartree_trace_by_species_ha"]) >= 1
    assert "paw_runtime_hartree_matrix_contraction_raw_total_ha" in out["run_meta"]
    assert "paw_exact_hartree_elec_delta_total_ha" in out["run_meta"]
    per_atom = out["run_meta"]["paw_onsite_per_atom"]
    assert len(per_atom) == 2
    assert "runtime_hartree_matrix_available" in per_atom[0]
    assert "runtime_hartree_matrix_contraction_raw_ha" in per_atom[0]
    assert "runtime_hartree_matrix_half_contraction_raw_ha" in per_atom[0]
    assert "runtime_hartree_ae_matrix_half_contraction_ha" in per_atom[0]
    assert "runtime_hartree_ps_matrix_half_contraction_ha" in per_atom[0]
    assert per_atom[0]["runtime_hartree_matrix_half_contraction_raw_ha"] == pytest.approx(
        0.5 * per_atom[0]["runtime_hartree_matrix_contraction_raw_ha"]
    )
    assert per_atom[0]["runtime_hartree_delta_matrix_half_contraction_ha"] == pytest.approx(
        per_atom[0]["runtime_hartree_ae_matrix_half_contraction_ha"]
        - per_atom[0]["runtime_hartree_ps_matrix_half_contraction_ha"]
    )


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_reports_runtime_nuclear_local_matrix_diagnostics(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
    )
    assert out["output"]["status"] == "ok", out

    run_meta = out["run_meta"]
    per_atom = run_meta["paw_onsite_per_atom"]
    assert len(per_atom) == 2

    assert run_meta["paw_runtime_nuclear_ae_matrix_contraction_total_ha"] == pytest.approx(
        sum(run_meta["paw_runtime_nuclear_ae_matrix_contraction_by_atom_ha"]),
        abs=1e-12,
    )
    assert run_meta["paw_runtime_local_ps_base_matrix_contraction_total_ha"] == pytest.approx(
        sum(run_meta["paw_runtime_local_ps_base_matrix_contraction_by_atom_ha"]),
        abs=1e-12,
    )
    assert run_meta["paw_runtime_local_ps_comp_matrix_contraction_total_ha"] == pytest.approx(
        sum(run_meta["paw_runtime_local_ps_comp_matrix_contraction_by_atom_ha"]),
        abs=1e-12,
    )
    assert run_meta["paw_runtime_local_ps_total_matrix_contraction_total_ha"] == pytest.approx(
        sum(run_meta["paw_runtime_local_ps_total_matrix_contraction_by_atom_ha"]),
        abs=1e-12,
    )
    assert per_atom[0]["runtime_local_ps_total_matrix_contraction_ha"] == pytest.approx(
        per_atom[0]["runtime_local_ps_base_matrix_contraction_ha"]
        + per_atom[0]["runtime_local_ps_comp_matrix_contraction_ha"],
        abs=1e-12,
    )
    assert per_atom[0]["runtime_nuclear_ae_matrix_residual_ha"] == pytest.approx(
        per_atom[0]["ae_nuclear_ha"] - per_atom[0]["runtime_nuclear_ae_matrix_contraction_ha"],
        abs=1e-12,
    )
    assert per_atom[0]["runtime_local_ps_total_matrix_residual_ha"] == pytest.approx(
        per_atom[0]["ps_local_potential_ha"] - per_atom[0]["runtime_local_ps_total_matrix_contraction_ha"],
        abs=1e-12,
    )


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_reports_smooth_electrostatic_onsite_diagnostics(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
    )
    assert out["output"]["status"] == "ok", out

    run_meta = out["run_meta"]
    per_atom = run_meta["paw_onsite_per_atom"]
    assert len(per_atom) == 2
    assert run_meta["paw_onsite_smooth_electro_ps_base_total_ha"] == pytest.approx(
        sum(run_meta["paw_onsite_atom_smooth_electro_ps_base_ha"]), abs=1e-12
    )
    assert run_meta["paw_onsite_smooth_electro_comp_total_ha"] == pytest.approx(
        sum(run_meta["paw_onsite_atom_smooth_electro_comp_ha"]), abs=1e-12
    )
    assert run_meta["paw_onsite_smooth_electro_ps_total_total_ha"] == pytest.approx(
        sum(run_meta["paw_onsite_atom_smooth_electro_ps_total_ha"]), abs=1e-12
    )
    assert run_meta["paw_onsite_smooth_electro_ae_total_ha"] == pytest.approx(
        sum(run_meta["paw_onsite_atom_smooth_electro_ae_ha"]), abs=1e-12
    )
    assert per_atom[0]["smooth_electro_ps_total_ha"] == pytest.approx(
        per_atom[0]["smooth_electro_ps_base_ha"] + per_atom[0]["smooth_electro_comp_ha"],
        abs=1e-12,
    )


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step32_execute_case_reports_paw_psp_correction_candidate_diagnostic(tmp_path: Path) -> None:
    h = _extract_potcar(tmp_path, "H")
    out = _execute_static_paw(
        potcar_path=h,
        atoms=[
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ],
        xc="LDA",
    )
    assert out["output"]["status"] == "ok", out

    ec = out["output"]["energy_components_ha"]
    run_meta = out["run_meta"]
    assert ec["e_psp_correction"] == pytest.approx(0.0, abs=1e-12)
    assert ec["e_paw_psp_correction_candidate"] == pytest.approx(
        run_meta["paw_psp_correction_candidate_ha"], abs=1e-12
    )
    assert abs(float(run_meta["paw_psp_correction_candidate_ha"])) > 0.0
