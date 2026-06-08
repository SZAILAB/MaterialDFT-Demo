from __future__ import annotations

import math
from pathlib import Path

import pytest

import materialdft_cpp_core


BOHR_TO_ANG = 0.529177210903
SC_A_ANG = 10.0 * BOHR_TO_ANG
EV_TO_HA = 1.0 / 27.211386245988
H_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "H.upf"


def _synthetic_potcar_text() -> str:
    return """  PAW_PBE Xx 01Jan2000
   4.00000000000000
   TITEL  = PAW_PBE Xx 01Jan2000
   POMASS =   10.000; ZVAL   =    4.000    mass and valenz
   ENMAX  =  200.000; ENMIN  =  150.000 eV
 local part
   2.00000000000000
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
 atomic pseudo charge-density
   4.00000000E+00  3.60000000E+00  2.50000000E+00  1.50000000E+00  5.00000000E-01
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


def _synthetic_potcar_text_with_reference_terms(
    *,
    eatom_ev: float,
    pscenc_ev: float,
    dexc_ev: float = 0.0,
) -> str:
    return _synthetic_potcar_text().replace(
        "   POMASS =   10.000; ZVAL   =    4.000    mass and valenz",
        (
            "   POMASS =   10.000; ZVAL   =    4.000; "
            f"EATOM = {eatom_ev:.6f}; PSCENC = {pscenc_ev:.6f}; DEXC = {dexc_ev:.6f} mass and valenz"
        ),
    )


def _synthetic_potcar_text_with_kinetic_error_table(
    *,
    eatom_ev: float,
    pscenc_ev: float,
    kinetic_values_ev: list[float],
    step_start_ev: float,
    step_factor: float,
    dexc_ev: float = 0.0,
) -> str:
    values_lines = []
    for start in range(0, len(kinetic_values_ev), 8):
        chunk = kinetic_values_ev[start : start + 8]
        values_lines.append("   " + " ".join(f"{value:.3E}" for value in chunk))
    kinetic_block = "\n".join(
        [
            " Error from kinetic energy argument (eV)",
            f"   NDATA  =      {len(kinetic_values_ev)}",
            f"   STEP   =   {step_start_ev:8.3f}   {step_factor:5.3f}",
            *values_lines,
        ]
    )
    potcar_text = _synthetic_potcar_text_with_reference_terms(
        eatom_ev=eatom_ev,
        pscenc_ev=pscenc_ev,
        dexc_ev=dexc_ev,
    )
    return potcar_text.replace(" local part", kinetic_block + "\n local part")


def _synthetic_potcar_text_with_local_rmax_header() -> str:
    return _synthetic_potcar_text().replace(
        "   1.00000000E+00 2.00000000E+00  3.00000000E+00",
        "   9.00000000E+00 1.00000000E+00 2.00000000E+00 3.00000000E+00",
    )


def _request(
    mode: str,
    *,
    xc: str = "NONE",
    scheme: str = "Gamma",
    grid: list[int] | None = None,
    shift: list[float] | None = None,
) -> dict:
    if grid is None:
        grid = [1, 1, 1]
    if shift is None:
        shift = [0.0, 0.0, 0.0]
    return {
        "case_id": f"cpp_core_{mode}",
        "mode": mode,
        "input": {
            "structure": {
                "lattice": [[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": xc,
                "encut_ev": 6.0 * 27.211386245988,
                "kpoints": {"scheme": scheme, "grid": grid, "shift": shift},
                "ediff": 1e-6,
                "ismear": 0,
                "nelm": 40,
                "mix_beta": 0.4,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }

def test_cpp_core_module_metadata_when_available() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")
    info = materialdft_cpp_core.core_info()
    assert info["backend"] == "cpp_core"


def test_generalized_vasp_blocked_davidson_preserves_s_overlap_contract() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    result = materialdft_cpp_core.test_generalized_vasp_blocked_davidson_contract(
        n=36,
        n_roots=8,
        block_size=4,
        seed=13,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["method"] == "generalized_vasp_blocked_davidson"
    assert result["passed"] is True
    assert result["max_s_orthonormality_err"] < 1.0e-9
    assert result["max_generalized_residual_norm"] < 1.0e-2
    assert result["max_abs_err"] < 1.0e-4


def test_cpp_core_unavailable_path_raises_runtime_error() -> None:
    if materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is available")
    with pytest.raises(RuntimeError, match="unavailable"):
        materialdft_cpp_core.execute_case(_request("static"))


def test_cpp_core_execute_static_supported_subset_returns_ok() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    static_out = materialdft_cpp_core.execute_case(_request("static", xc="NONE"))

    output = static_out["output"]
    assert output["status"] == "ok"
    assert output["converged_electronic"] is True
    assert output["electronic_stop_reason"] == "ediff_reached"
    assert output["scf_steps"] >= 1
    assert math.isfinite(output["energy_sigma0_ev"])
    assert output["energy_free_ev"] == pytest.approx(output["energy_sigma0_ev"], abs=1e-12)
    assert output["energy_no_entropy_ev"] == pytest.approx(output["energy_sigma0_ev"], abs=1e-12)
    assert len(output["forces_ev_per_a"]) == 2
    assert len(output["forces_ev_per_a"][0]) == 3
    assert static_out["diagnostics"]["scf"]["converged"] is True
    assert static_out["diagnostics"]["scf"]["stop_reason"] == "ediff_reached"
    assert len(static_out["diagnostics"]["scf"]["free_energy_history_ha"]) == output["scf_steps"]
    assert len(static_out["diagnostics"]["scf"]["delta_e_history_ha"]) == output["scf_steps"]
    assert static_out["diagnostics"]["errors"] == []
    assert static_out["run_meta"]["algo"] == "Normal"
    assert static_out["run_meta"]["electronic_convergence_metric"] == "ediff"
    assert static_out["run_meta"]["prec_effective"] == "Normal"
    assert static_out["run_meta"]["lreal_effective"] == "False"
    assert static_out["run_meta"]["potential_mode"] == "NC_PP"
    assert static_out["run_meta"]["eigensolver"] in {
        "dense_lapack",
        "davidson",
        "davidson_matfree",
        "dense_lapack_davidson_fallback",
        "rmm_diis",
        "rmm_diis_matfree",
        "dense_lapack_rmm_fallback",
    }
    assert static_out["run_meta"]["omp_num_threads_actual"] >= 1
    assert static_out["run_meta"]["wall_fd_force_s"] >= 0.0
    assert static_out["run_meta"]["n_fd_tasks_force"] >= 0
    assert static_out["run_meta"]["wall_fd_stress_s"] >= 0.0
    assert static_out["run_meta"]["n_fd_tasks_stress"] == 0


def test_cpp_core_execute_timeout_sec_returns_timeout_error() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE", scheme="Monkhorst-Pack", grid=[10, 10, 10])
    req["case_id"] = "cpp_core_static_timeout_sec"
    req["input"]["settings"]["nelm"] = 200
    req["runtime_policy"]["timeout_sec"] = 3

    out = materialdft_cpp_core.execute_case(req)
    output = out["output"]
    diagnostics = out["diagnostics"]
    run_meta = out["run_meta"]

    assert output["status"] == "error"
    assert output["error"]["type"] == "TIMEOUT"
    assert output["error"]["stage"] == "SCF"
    assert diagnostics["scf"]["stop_reason"] == "timeout"
    assert diagnostics["scf"]["converged"] is False
    assert run_meta["timeout_sec_requested"] == pytest.approx(3.0)
    assert run_meta["scf_stop_reason_internal"] == "timeout"


def test_cpp_core_execute_non_paw_default_amix_bmix_match_vasp_defaults() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    del req["input"]["settings"]["mix_beta"]
    req["input"]["settings"]["skip_scf"] = True
    req["input"]["settings"]["nelm"] = 1

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["run_meta"]["potential_mode"] == "NC_PP"
    assert out["run_meta"]["amix"] == pytest.approx(0.8, abs=1e-12)
    assert out["run_meta"]["bmix_ang_inv"] == pytest.approx(1.0, abs=1e-12)
    assert out["diagnostics"]["scf"]["amix"] == pytest.approx(0.8, abs=1e-12)
    assert out["diagnostics"]["scf"]["bmix_ang_inv"] == pytest.approx(1.0, abs=1e-12)


def test_cpp_core_execute_paw_default_amix_bmix_match_vasp_defaults(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_default_mix.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    del req["input"]["settings"]["mix_beta"]
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["input"]["settings"]["use_nonlocal"] = False
    req["input"]["settings"]["skip_scf"] = True
    req["input"]["settings"]["nelm"] = 1
    req["runtime_policy"]["paw_runtime_experimental"] = True

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["run_meta"]["potential_mode"] == "PAW"
    assert out["run_meta"]["amix"] == pytest.approx(0.4, abs=1e-12)
    assert out["run_meta"]["bmix_ang_inv"] == pytest.approx(1.0, abs=1e-12)
    assert out["diagnostics"]["scf"]["amix"] == pytest.approx(0.4, abs=1e-12)
    assert out["diagnostics"]["scf"]["bmix_ang_inv"] == pytest.approx(1.0, abs=1e-12)


def test_cpp_core_execute_explicit_mix_beta_still_falls_back_to_amix() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["mix_beta"] = 0.3
    req["input"]["settings"]["skip_scf"] = True
    req["input"]["settings"]["nelm"] = 1

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["run_meta"]["amix"] == pytest.approx(0.3, abs=1e-12)
    assert out["diagnostics"]["scf"]["amix"] == pytest.approx(0.3, abs=1e-12)


def test_cpp_core_execute_imix_one_selects_fixed_kerker_mixing() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["IMIX"] = 1
    req["input"]["settings"]["AMIX"] = 0.4
    req["input"]["settings"]["BMIX"] = 1.0
    req["input"]["settings"]["skip_scf"] = True
    req["input"]["settings"]["nelm"] = 1

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["run_meta"]["imix"] == 1
    assert out["diagnostics"]["scf"]["imix"] == 1
    assert out["diagnostics"]["scf"]["mixing_scheme"] == "kerker"


def test_cpp_core_execute_nelmdl_boundary_step_blocks_convergence_but_updates_density() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["nelm"] = 1
    req["input"]["settings"]["NELMDL"] = -1
    req["input"]["settings"]["ediff"] = 1.0e-30
    req["input"]["settings"]["return_density"] = True
    req["input"]["settings"]["IMIX"] = 4
    req["input"]["potentials"] = [{"element": "H", "upf_path": str(H_UPF)}]
    req["runtime_policy"]["return_first_step_spectrum_on_nonconvergence"] = True

    out = materialdft_cpp_core.execute_case(req)
    scf = out["diagnostics"]["scf"]
    rho = [float(value) for value in out["output"]["rho_r"]]

    assert out["output"]["status"] == "ok"
    assert out["output"]["converged_electronic"] is False
    assert out["run_meta"]["nelmdl"] == -1
    assert scf["nelmdl"] == -1
    assert scf["nelmdl_delay_steps_requested"] == 1
    assert scf["nelmdl_delay_steps_performed"] == 1
    assert scf["anderson_steps"] == 0
    assert scf["residual_history_inf"][0] > 0.0
    assert scf["oszicar_has_density_rms_history"][0] == 1
    assert scf["convergence_nelmdl_gate_history"][0] == 0
    assert max(rho) > min(rho)


def test_cpp_core_execute_nelmdl_resumes_density_updates_after_delay() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["nelm"] = 2
    req["input"]["settings"]["nelmdl"] = 1
    req["input"]["settings"]["ediff"] = 1.0e-30
    req["input"]["settings"]["return_density"] = True
    req["input"]["potentials"] = [{"element": "H", "upf_path": str(H_UPF)}]
    req["runtime_policy"]["return_first_step_spectrum_on_nonconvergence"] = True

    out = materialdft_cpp_core.execute_case(req)
    scf = out["diagnostics"]["scf"]

    assert out["output"]["status"] == "ok"
    assert out["output"]["scf_steps"] == 2
    assert scf["nelmdl_delay_steps_performed"] == 1
    assert scf["residual_history_inf"][0] > 0.0
    assert scf["residual_history_inf"][1] > 0.0
    assert list(scf["convergence_nelmdl_gate_history"]) == [0, 1]


def test_cpp_core_execute_rejects_unsupported_prec_value() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["prec"] = "Accurate"

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "input.settings.prec currently supports only Normal" in out["output"]["error"]["message"]


def test_cpp_core_execute_rejects_mixed_case_unsupported_prec_value() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["Prec"] = "Accurate"

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "input.settings.prec currently supports only Normal" in out["output"]["error"]["message"]


def test_cpp_core_execute_rejects_unsupported_lreal_value() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["lreal"] = "Auto"

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "input.settings.lreal currently supports only False" in out["output"]["error"]["message"]


def test_cpp_core_execute_rejects_mixed_case_unsupported_lreal_value() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["Lreal"] = "Auto"

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "input.settings.lreal currently supports only False" in out["output"]["error"]["message"]


def test_cpp_core_execute_rejects_non_positive_ediff_with_direct_message() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["ediff"] = 0.0

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "input.settings.ediff must be positive when provided" in out["output"]["error"]["message"]


def test_cpp_core_execute_defaults_missing_ediff_to_vasp_default() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    del req["input"]["settings"]["ediff"]

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["run_meta"]["ediff_ev_input"] == pytest.approx(1.0e-4)
    assert out["run_meta"]["electronic_convergence_metric"] == "ediff"


def test_cpp_core_execute_allows_explicit_rho_tol_inf_as_separate_internal_stop_metric() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["input"]["settings"]["rho_tol_inf"] = 1.0e-6
    req["input"]["settings"]["ediff"] = 1.0e-12

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["output"]["converged_electronic"] is True
    assert out["output"]["electronic_stop_reason"] == "other"
    assert out["diagnostics"]["scf"]["stop_reason"] == "rho_tol_inf_reached"
    assert out["diagnostics"]["scf"]["density_converged"] is True
    assert out["run_meta"]["electronic_convergence_metric"] == "rho_tol_inf"


def test_cpp_core_potcar_atomic_rho_reciprocal_initial_density_reconstructs_nonuniform_profile(
    tmp_path: Path,
) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_recip.POTCAR"
    potcar_path.write_text(
        _synthetic_potcar_text().replace("   2.00000000000000\n", "   8.00000000000000\n", 1),
        encoding="utf-8",
    )

    out = materialdft_cpp_core.test_potcar_atomic_rho_reciprocal_initial_density(
        str(potcar_path),
        lattice_ang=[[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
        atom_frac_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        ecut_ev=160.0,
    )

    rho_r = [float(v) for v in out["rho_r"]]
    fft_size = out["fft_size"]
    dv = 10.0**3 / float(fft_size[0] * fft_size[1] * fft_size[2])

    assert out["element"] == "Xx"
    assert out["n_atoms"] == 2
    assert out["atomic_rho_size"] == 5
    assert out["atomic_rho_qmax"] == pytest.approx(8.0 * BOHR_TO_ANG, abs=1e-12)
    assert out["reference_charge_single_atom"] == pytest.approx(4.0, abs=1e-12)
    assert out["rho_max"] > out["rho_min"]
    assert sum(rho_r) * dv == pytest.approx(out["integral"], abs=1e-12)
    assert out["integral"] == pytest.approx(8.0, rel=1e-6, abs=1e-6)


def test_cpp_core_potcar_atomic_rho_reciprocal_density_gspace_is_hermitian(
    tmp_path: Path,
) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_recip_hermitian.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    out = materialdft_cpp_core.test_potcar_atomic_rho_reciprocal_initial_density(
        str(potcar_path),
        lattice_ang=[[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
        atom_frac_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        ecut_ev=160.0,
    )

    hermitian = out["rho_g_hermitian"]
    assert hermitian["pair_count"] > 0
    assert hermitian["max_pair_abs"] == pytest.approx(0.0, abs=1e-12)
    assert hermitian["max_real_even_abs"] == pytest.approx(0.0, abs=1e-12)
    assert hermitian["max_imag_odd_abs"] == pytest.approx(0.0, abs=1e-12)
    assert hermitian["gamma_imag_abs"] == pytest.approx(0.0, abs=1e-12)


def test_cpp_core_omp_thread_selection_priority_prefers_resources() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("static", xc="NONE")
    req["resources"]["omp_num_threads"] = 2
    req["runtime_policy"]["omp_num_threads"] = 4
    out = materialdft_cpp_core.execute_case(req)

    run_meta = out["run_meta"]
    assert run_meta["omp_num_threads_source"] == "resources"
    assert run_meta["omp_num_threads_requested"] == 2
    assert run_meta["omp_num_threads_actual"] >= 1


def test_cpp_core_execute_relax_returns_ionic_fields() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("relax", xc="NONE")
    req["input"]["settings"]["nsw"] = 3
    req["input"]["settings"]["ediffg"] = -1.0e6
    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["output"]["converged_ionic"] is True
    assert out["output"]["ionic_steps"] >= 1
    assert out["output"]["ionic_stop_reason"] == "force_threshold"
    assert "final_structure" in out["output"]
    assert out["diagnostics"]["ionic"]["available"] is True
    assert out["diagnostics"]["ionic"]["converged"] is True


def test_cpp_core_execute_relax_supports_isif3_stress_coupled_loop() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    req = _request("relax", xc="NONE")
    req["input"]["settings"]["isif"] = 3
    req["input"]["settings"]["nsw"] = 2
    req["input"]["settings"]["potim"] = 0.2
    req["input"]["settings"]["ediffg"] = -1.0e6
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["ionic_steps"] >= 1
    assert out["run_meta"]["isif"] == 3
    assert out["run_meta"]["relax_driver"] == "cpp_core_execute_case_ionic_loop"
    assert len(out["output"]["ionic_trajectory"]) >= 1
    assert "stress_kbar" in out["output"]["ionic_trajectory"][0]
    if out["output"]["status"] == "ok":
        assert out["output"]["converged_ionic"] is True
    else:
        assert out["output"]["error"]["type"] == "IONIC_NOT_CONVERGED"
        assert out["output"]["error"]["stage"] == "IONIC"


def test_cpp_core_execute_returns_explicit_error_for_unsupported_kpoints() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    out = materialdft_cpp_core.execute_case(_request("static", xc="NONE", scheme="Gamma", grid=[2, 1, 1]))
    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert out["output"]["error"]["stage"] == "PREPARE"
    assert "kpoints" in out["output"]["error"]["message"]


def test_cpp_core_execute_supports_monkhorst_pack_kpoints() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    out = materialdft_cpp_core.execute_case(
        _request("static", xc="NONE", scheme="Monkhorst-Pack", grid=[2, 1, 1])
    )
    assert out["output"]["status"] == "ok"
    assert out["run_meta"]["kpoints_scheme"] == "Monkhorst-Pack"
    assert out["run_meta"]["n_kpoints"] == 2
    assert out["diagnostics"]["scf"]["converged"] is True


def test_cpp_core_execute_handles_pbe_xc_with_explicit_libxc_behavior() -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    out = materialdft_cpp_core.execute_case(_request("static", xc="PBE"))
    probe = materialdft_cpp_core.test_libxc_lda([0.05])
    if probe.get("available", False):
        if out["output"]["status"] == "ok":
            assert "GGA_X_PBE+GGA_C_PBE" in out["run_meta"]["xc_functional"]
        else:
            # Libxc availability does not guarantee SCF convergence for every synthetic test input.
            assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
            assert out["output"]["error"]["stage"] == "SCF"
    else:
        assert out["output"]["status"] == "error"
        assert out["output"]["error"]["type"] == "RUNTIME_ERROR"
        assert out["output"]["error"]["stage"] == "PREPARE"
        assert "Libxc" in out["output"]["error"]["message"]


def test_cpp_core_execute_runs_default_paw_runtime_without_experimental_gate(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_mode"
    req["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
    ]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]

    out = materialdft_cpp_core.execute_case(req)
    if out["output"]["status"] == "ok":
        assert math.isfinite(out["output"]["energy_sigma0_ev"])
    else:
        assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
        assert out["output"]["error"]["stage"] == "SCF"
    assert out["run_meta"]["potential_mode"] == "PAW"
    assert out["run_meta"]["paw_runtime_experimental"] is False
    assert out["run_meta"]["paw_runtime_mode"] == "upf_like_from_potcar"
    assert out["run_meta"]["paw_potcar_bridge_mode"] == "upf_like_nonlocal_compatibility"
    assert out["run_meta"]["paw_potcar_bridge_one_center_source"] == "potcar_dataset_runtime"
    assert out["run_meta"]["paw_potcar_bridge_local_resample_by_element"]["Xx"] is False
    assert out["run_meta"]["paw_potcar_bridge_projector_resample_count_by_element"]["Xx"] == 0
    assert out["run_meta"]["paw_potcar_bridge_resample_any"] is False
    assert out["run_meta"]["paw_potcar_bridge_local_grid_size_by_element"]["Xx"] == 3
    assert out["run_meta"]["paw_potcar_bridge_radial_grid_size_by_element"]["Xx"] == 3
    assert out["run_meta"]["paw_potcar_bridge_local_had_leading_rmax_header_by_element"]["Xx"] is False
    assert out["run_meta"]["paw_potcar_bridge_local_parse_mode_by_element"]["Xx"] == "already_on_target_grid"
    assert out["run_meta"]["paw_potcar_bridge_local_source_rmax_bohr_by_element"]["Xx"] > 0.0
    assert out["run_meta"]["paw_potcar_local_divide_by_r"] is False


def test_cpp_core_execute_paw_bridge_parses_leading_local_rmax_header(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_local_header.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text_with_local_rmax_header(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_local_header_bridge"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]

    out = materialdft_cpp_core.execute_case(req)
    if out["output"]["status"] != "ok":
        assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
        assert out["output"]["error"]["stage"] == "SCF"

    run_meta = out["run_meta"]
    assert run_meta["paw_potcar_bridge_local_had_leading_rmax_header_by_element"]["Xx"] is True
    assert run_meta["paw_potcar_bridge_local_parse_mode_by_element"]["Xx"] == "leading_rmax_header_uniform"
    assert run_meta["paw_potcar_bridge_local_source_rmax_bohr_by_element"]["Xx"] == pytest.approx(9.0, abs=1e-12)
    assert run_meta["paw_potcar_bridge_local_resample_by_element"]["Xx"] is True


def test_cpp_core_execute_rejects_empty_local_potential_in_paw_bridge(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_empty_local.POTCAR"
    potcar_path.write_text(
        _synthetic_potcar_text().replace("   1.00000000E+00 2.00000000E+00  3.00000000E+00\n", ""),
        encoding="utf-8",
    )

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_empty_local_bridge"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]

    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "POTENTIAL_MISSING"
    assert out["output"]["error"]["stage"] == "PREPARE"
    assert "empty local potential" in out["output"]["error"]["message"]


def test_cpp_core_execute_runs_experimental_paw_runtime_when_enabled(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_experimental"
    req["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["paw_runtime_experimental"] = True
    req["runtime_policy"]["paw_radial_onsite_core_mode"] = "hartree_and_xc"
    req["runtime_policy"]["paw_radial_onsite_local_subtract_z_over_r"] = False
    req["runtime_policy"]["paw_onsite_nuclear_local_reference_subtraction_scale"] = 0.125
    req["runtime_policy"]["paw_onsite_nuclear_local_reference_normalization_mode"] = "diag_abs_sqrt"

    out = materialdft_cpp_core.execute_case(req)
    if out["output"]["status"] == "ok":
        assert math.isfinite(out["output"]["energy_sigma0_ev"])
    else:
        # Synthetic POTCAR can still fail SCF convergence, but runtime path must reach SCF.
        assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
        assert out["output"]["error"]["stage"] == "SCF"
    assert out["run_meta"]["potential_mode"] == "PAW"
    assert out["run_meta"]["paw_runtime_mode"] == "upf_like_from_potcar_experimental"
    assert out["run_meta"]["paw_onsite_hamiltonian_update_abs_max"] >= 0.0
    assert out["run_meta"]["paw_onsite_hamiltonian_symmetry_max_abs"] >= 0.0
    assert out["run_meta"]["paw_overlap_residual_max"] >= 0.0
    assert out["run_meta"]["paw_rho_aug_abs_max"] >= 0.0
    assert out["run_meta"]["paw_projector_overlap_abs_max"] >= 0.0
    assert out["run_meta"]["paw_rho_matrix_abs_max"] >= 0.0
    assert math.isfinite(out["run_meta"]["paw_onsite_energy_ha"])
    assert math.isfinite(out["run_meta"]["paw_onsite_kinetic_ha"])
    assert math.isfinite(out["run_meta"]["paw_onsite_hartree_ha"])
    assert math.isfinite(out["run_meta"]["paw_onsite_xc_ha"])
    assert math.isfinite(out["run_meta"]["paw_onsite_ae_nuclear_ha"])
    assert math.isfinite(out["run_meta"]["paw_onsite_ps_local_potential_ha"])
    parse_mode_by_el = out["run_meta"]["paw_local_potential_parse_mode_by_element"]
    source_rmax_by_el = out["run_meta"]["paw_local_potential_source_rmax_bohr_by_element"]
    has_header_by_el = out["run_meta"]["paw_local_potential_had_leading_rmax_header_by_element"]
    assert isinstance(parse_mode_by_el, dict)
    assert isinstance(source_rmax_by_el, dict)
    assert isinstance(has_header_by_el, dict)
    for element, mode in parse_mode_by_el.items():
        assert isinstance(element, str)
        assert isinstance(mode, str)
        assert mode != ""
        assert element in source_rmax_by_el
        assert element in has_header_by_el
        assert float(source_rmax_by_el[element]) > 0.0
        assert isinstance(has_header_by_el[element], bool)
    assert isinstance(out["run_meta"]["paw_force_fd_on_overlap_fallback"], bool)
    assert out["run_meta"]["paw_force_fd_projector_overlap_threshold"] >= 0.0
    assert out["run_meta"]["paw_radial_onsite_local_subtract_z_over_r"] is False
    assert out["run_meta"]["paw_radial_onsite_hartree_ps_use_ae_core"] is True
    assert out["run_meta"]["paw_onsite_nuclear_local_reference_subtraction_scale"] == pytest.approx(
        0.125, abs=1e-12
    )
    assert out["run_meta"]["paw_onsite_nuclear_local_reference_normalization_mode"] == "diag_abs_sqrt"
    assert out["run_meta"]["paw_potcar_local_divide_by_r"] is False
    if out["output"]["status"] == "ok":
        assert isinstance(out["run_meta"]["paw_force_fd_guard_triggered"], bool)
        assert isinstance(out["run_meta"]["paw_force_fd_guard_by_overlap"], bool)
        assert isinstance(out["run_meta"]["paw_force_fd_guard_by_overlap_fallback"], bool)
    assert math.isfinite(out["run_meta"]["paw_atom_veff_stddev_last"])
    assert math.isfinite(out["run_meta"]["paw_aug_matrix_charge_last"])
    assert math.isfinite(out["run_meta"]["paw_aug_profile_charge_last"])
    assert math.isfinite(out["run_meta"]["paw_aug_charge_closure_abs_last"])
    assert out["run_meta"]["paw_augmentation_profile_mode"] in {
        "inactive",
        "dataset_partial_wave_qij",
    }
    assert out["run_meta"]["paw_qij_profile_fallback_count"] >= 0
    assert len(out["run_meta"]["paw_onsite_hamiltonian_update_history_abs_max"]) >= 0
    assert len(out["run_meta"]["paw_overlap_residual_history"]) >= 0
    assert len(out["run_meta"]["paw_rho_aug_integral_history"]) >= 0
    assert len(out["run_meta"]["paw_onsite_energy_history_ha"]) >= 0
    if out["output"]["status"] == "ok":
        comp = out["output"]["energy_components_ha"]
        assert comp["e_paw_onsite_e1_delta_from_split"] == pytest.approx(
            comp["e_paw_onsite_double_counting_delta"],
            abs=1e-12,
        )
        assert comp["e_paw_onsite_e1_delta_runtime_raw"] == pytest.approx(
            comp["e_paw_onsite_correction_raw"],
            abs=1e-12,
        )
        assert comp["e_paw_onsite_e1_delta_closure_abs"] < 1e-10
        assert comp["e_paw_onsite_hartree_comp_total"] == pytest.approx(
            comp["e_paw_onsite_hartree_comp_self"] + comp["e_paw_onsite_hartree_comp_cross"],
            abs=1e-12,
        )
        assert math.isfinite(comp["e_paw_onsite_ae_nuclear"])
        assert math.isfinite(comp["e_paw_onsite_ps_local_potential"])
        assert comp["e_paw_onsite_hartree_comp_decomp_residual_max"] >= 0.0
        assert math.isfinite(comp["e_paw_onsite_comp_charge_total"])
        assert math.isfinite(comp["e_paw_onsite_comp_charge_minus_q_total"])
        assert comp["e_paw_onsite_hartree_elec_delta"] == pytest.approx(
            (comp["e_paw_onsite_ae_hartree"] - comp["e_paw_onsite_ae_nuclear"])
            - (comp["e_paw_onsite_ps_hartree"] - comp["e_paw_onsite_ps_local_potential"]),
            abs=1e-12,
        )
        assert comp["e_paw_onsite_nuclear_local_delta"] == pytest.approx(
            comp["e_paw_onsite_ae_nuclear"] - comp["e_paw_onsite_ps_local_potential"],
            abs=1e-12,
        )

        assert abs(comp["e_paw_onsite_hartree_split_residual"]) < 1e-10
        assert abs(comp["e_paw_onsite_channel_reconstruct_residual"]) < 1e-10
        assert (
            comp["paw_onsite_nuclear_local_reference_normalization_mode"]
            == "diag_abs_sqrt"
        )
        assert out["run_meta"]["paw_onsite_e1_delta_from_split_ha"] == pytest.approx(
            out["run_meta"]["paw_onsite_double_counting_delta_ev"] * EV_TO_HA,
            abs=1e-10,
        )
        assert out["run_meta"]["paw_onsite_e1_delta_runtime_raw_ha"] == pytest.approx(
            out["run_meta"]["paw_onsite_energy_correction_raw_ha"],
            abs=1e-12,
        )
        assert out["run_meta"]["paw_onsite_e1_delta_closure_abs_ha"] < 1e-10
        assert out["run_meta"]["paw_onsite_hartree_comp_total_ha"] == pytest.approx(
            out["run_meta"]["paw_onsite_hartree_comp_self_total_ha"]
            + out["run_meta"]["paw_onsite_hartree_comp_cross_total_ha"],
            abs=1e-12,
        )
        assert out["run_meta"]["paw_onsite_hartree_comp_decomp_residual_max_ha"] >= 0.0
        assert abs(out["run_meta"]["paw_onsite_hartree_split_residual_ha"]) < 1e-10
        assert abs(out["run_meta"]["paw_onsite_channel_reconstruct_residual_ha"]) < 1e-10
        assert len(out["run_meta"]["paw_onsite_atom_ps_hartree_base_ha"]) == len(
            out["run_meta"]["paw_onsite_atom_ps_hartree_ha"]
        )
        assert len(out["run_meta"]["paw_onsite_atom_hartree_comp_self_ha"]) == len(
            out["run_meta"]["paw_onsite_atom_ps_hartree_ha"]
        )
        assert len(out["run_meta"]["paw_onsite_atom_ae_nuclear_ha"]) == len(
            out["run_meta"]["paw_onsite_atom_ps_hartree_ha"]
        )
        assert len(out["run_meta"]["paw_onsite_atom_ps_local_potential_ha"]) == len(
            out["run_meta"]["paw_onsite_atom_ps_hartree_ha"]
        )
        assert len(out["run_meta"]["paw_onsite_atom_ref_norm_ratio"]) == len(
            out["run_meta"]["paw_onsite_atom_ps_hartree_ha"]
        )
        assert len(out["run_meta"]["paw_onsite_atom_ref_norm_scale"]) == len(
            out["run_meta"]["paw_onsite_atom_ps_hartree_ha"]
        )
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in out["run_meta"]["paw_onsite_atom_ref_norm_ratio"])
        assert all(math.isfinite(float(v)) and float(v) >= 0.0 for v in out["run_meta"]["paw_onsite_atom_ref_norm_scale"])
        assert len(out["run_meta"]["paw_onsite_atom_comp_charge"]) == len(
            out["run_meta"]["paw_onsite_atom_q_contract_total"]
        )
        assert any("PAW runtime is experimental" in warning for warning in out["output"]["warnings"])


def test_cpp_core_execute_materializes_initial_atomic_paw_state(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = (
        Path(__file__).resolve().parents[2]
        / "potpaw_PBE.64_extracted"
        / "H"
        / "POTCAR"
    )
    if not potcar_path.exists():
        pytest.skip("missing real H POTCAR for PAW initial-state diagnostic")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_initial_atomic_state"
    req["input"]["structure"]["atoms"] = [
        {"element": "H", "position": [0.0, 0.0, 0.0]},
    ]
    req["input"]["potentials"] = [{"element": "H", "potcar_path": str(potcar_path)}]
    req["input"]["settings"]["nelm"] = 5
    req["input"]["settings"]["nelmdl"] = -5
    req["input"]["settings"]["ediff"] = 1e-30
    req["input"]["settings"]["density_symmetry_rotations"] = [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ]
    req["input"]["settings"]["density_symmetry_translations"] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    req["runtime_policy"]["paw_runtime_experimental"] = True
    req["runtime_policy"]["paw_enable_augmentation"] = True

    out = materialdft_cpp_core.execute_case(req)
    run_meta = out["run_meta"]

    assert run_meta["paw_initial_atomic_density_applied"] is True
    assert run_meta["paw_initial_reference_seed_applied"] is False
    initial_aug = float(run_meta["paw_initial_atomic_rho_aug_integral"])
    initial_onsite = float(run_meta["paw_initial_atomic_onsite_total_ha"])
    assert abs(initial_aug) > 1e-14
    assert abs(initial_onsite) > 1e-14
    assert float(run_meta["paw_initial_atomic_aug_matrix_charge"]) == pytest.approx(
        initial_aug,
        abs=1e-10,
    )
    assert abs(float(run_meta["paw_initial_atomic_total_density_closure_error"])) < 1e-10

    rho_aug_history = [float(v) for v in run_meta["paw_rho_aug_integral_history"]]
    onsite_history = [float(v) for v in run_meta["paw_onsite_energy_history_ha"]]
    assert len(rho_aug_history) >= 4
    assert len(onsite_history) >= 4
    assert rho_aug_history[:4] == pytest.approx([initial_aug] * 4, abs=1e-12)
    assert onsite_history[:4] == pytest.approx([initial_onsite] * 4, abs=1e-12)
    assert run_meta["paw_onsite_hamiltonian_matrix_history_scf_steps"][0] == 1
    assert int(run_meta["density_symmetrization_applied_ops"]) == 2
    assert int(run_meta["density_mixed_symmetrization_applied_ops"]) == 0
    assert len(run_meta["paw_compact_lm_mix_mixed_history"]) >= 1
    assert len(run_meta["paw_compact_lm_mix_previous_history"]) == len(
        run_meta["paw_compact_lm_mix_mixed_history"]
    )
    assert len(run_meta["paw_compact_lm_mix_current_history"]) == len(
        run_meta["paw_compact_lm_mix_mixed_history"]
    )


def test_cpp_core_execute_keeps_post_mix_symmetry_outside_paw_pair(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    symmetry_settings = {
        "nelm": 1,
        "NELMDL": -1,
        "ediff": 1e-30,
        "IMIX": 1,
        "AMIX": 0.4,
        "BMIX": 1.0,
        "density_symmetry_rotations": [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
        ],
        "density_symmetry_translations": [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
    }

    nc_req = _request("static", xc="NONE")
    nc_req["case_id"] = "cpp_core_static_nc_post_mix_symmetry"
    nc_req["input"]["settings"].update(symmetry_settings)
    nc_req["input"]["potentials"] = [{"element": "H", "upf_path": str(H_UPF)}]
    nc_req["runtime_policy"]["return_first_step_spectrum_on_nonconvergence"] = True
    nc_out = materialdft_cpp_core.execute_case(nc_req)

    assert nc_out["output"]["status"] == "ok"
    assert nc_out["run_meta"]["potential_mode"] == "NC_PP"
    assert int(nc_out["run_meta"]["density_symmetrization_applied_ops"]) == 2
    assert int(nc_out["run_meta"]["density_mixed_symmetrization_applied_ops"]) == 2

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")
    paw_off_req = _request("static", xc="NONE")
    paw_off_req["case_id"] = "cpp_core_static_paw_aug_off_post_mix_symmetry"
    paw_off_req["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    paw_off_req["input"]["potentials"] = [
        {"element": "Xx", "potcar_path": str(potcar_path)}
    ]
    paw_off_req["input"]["settings"].update(symmetry_settings)
    paw_off_req["runtime_policy"]["paw_runtime_experimental"] = True
    paw_off_req["runtime_policy"]["paw_enable_augmentation"] = False
    paw_off_req["runtime_policy"]["return_first_step_spectrum_on_nonconvergence"] = True
    paw_off_out = materialdft_cpp_core.execute_case(paw_off_req)

    assert paw_off_out["run_meta"]["potential_mode"] == "PAW"
    assert paw_off_out["run_meta"]["paw_enable_augmentation"] is False
    assert int(paw_off_out["run_meta"]["density_symmetrization_applied_ops"]) == 2
    assert int(paw_off_out["run_meta"]["density_mixed_symmetrization_applied_ops"]) == 2


def test_cpp_core_execute_can_return_first_step_spectrum_on_paw_nonconvergence(
    tmp_path: Path,
) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_first_step.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_first_step_spectrum"
    req["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["input"]["settings"]["nelm"] = 1
    req["input"]["settings"]["ediff"] = 1e-30
    req["runtime_policy"]["paw_runtime_experimental"] = True

    out_default = materialdft_cpp_core.execute_case(req)
    assert out_default["output"]["status"] == "error"
    assert out_default["output"]["error"]["type"] == "SCF_NOT_CONVERGED"

    req["runtime_policy"]["return_first_step_spectrum_on_nonconvergence"] = True
    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "ok"
    assert out["output"]["converged_electronic"] is False
    assert out["output"]["first_step_spectrum_only"] is True
    assert out["output"]["scf_steps"] == 1
    assert out["run_meta"]["scf_retry_allowed"] is False
    assert out["run_meta"]["return_first_step_spectrum_on_nonconvergence"] is True
    assert out["run_meta"]["eigensolver"] == "davidson_generalized_matfree"
    assert out["output"]["end_of_step_raw_spectrum_row_count"] > 0
    assert out["output"]["end_of_step_raw_spectrum_units"]["celtot_real"] == "eV"


def test_cpp_core_execute_rejects_non_boolean_first_step_spectrum_flag(
    tmp_path: Path,
) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx_bad_first_step_flag.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["return_first_step_spectrum_on_nonconvergence"] = "true"

    out = materialdft_cpp_core.execute_case(req)

    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "return_first_step_spectrum_on_nonconvergence must be a boolean" in (
        out["output"]["error"]["message"]
    )


def test_cpp_core_execute_paw_bookkeeping_terms_follow_reference_flags(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    eatom_ev = 11.0
    pscenc_ev = 3.0
    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(
        _synthetic_potcar_text_with_reference_terms(eatom_ev=eatom_ev, pscenc_ev=pscenc_ev, dexc_ev=0.5),
        encoding="utf-8",
    )

    req_off = _request("static", xc="NONE")
    req_off["case_id"] = "cpp_core_static_paw_bookkeeping_off"
    req_off["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req_off["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_off["input"]["settings"]["use_nonlocal"] = False
    req_off["runtime_policy"]["paw_runtime_experimental"] = True
    req_off["runtime_policy"]["paw_apply_alpha_z_correction"] = False
    req_off["runtime_policy"]["paw_apply_eatom_reference_shift"] = False

    req_on = _request("static", xc="NONE")
    req_on["case_id"] = "cpp_core_static_paw_bookkeeping_on"
    req_on["input"]["structure"]["atoms"] = req_off["input"]["structure"]["atoms"]
    req_on["input"]["potentials"] = req_off["input"]["potentials"]
    req_on["input"]["settings"]["use_nonlocal"] = False
    req_on["runtime_policy"]["paw_runtime_experimental"] = True
    req_on["runtime_policy"]["paw_apply_alpha_z_correction"] = True
    req_on["runtime_policy"]["paw_apply_eatom_reference_shift"] = True

    out_off = materialdft_cpp_core.execute_case(req_off)
    out_on = materialdft_cpp_core.execute_case(req_on)
    if out_off["output"]["status"] != "ok" or out_on["output"]["status"] != "ok":
        for out in (out_off, out_on):
            assert out["output"]["status"] == "error"
            assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
            assert out["output"]["error"]["stage"] == "SCF"
        pytest.skip("synthetic POTCAR did not converge; bookkeeping delta check requires converged SCF")

    comp_off = out_off["output"]["energy_components_ha"]
    comp_on = out_on["output"]["energy_components_ha"]
    expected_alpha = -pscenc_ev * EV_TO_HA
    expected_eatom_shift = eatom_ev * EV_TO_HA
    expected_total_shift = expected_alpha + expected_eatom_shift

    assert comp_off["e_paw_alpha_z"] == pytest.approx(0.0, abs=1e-12)
    assert comp_off["e_paw_eatom_shift"] == pytest.approx(0.0, abs=1e-12)
    assert comp_off["e_paw_bookkeeping_correction"] == pytest.approx(0.0, abs=1e-12)
    assert comp_on["e_paw_alpha_z"] == pytest.approx(expected_alpha, abs=1e-12)
    assert comp_on["e_paw_eatom_shift"] == pytest.approx(expected_eatom_shift, abs=1e-12)
    assert comp_on["e_paw_bookkeeping_correction"] == pytest.approx(expected_total_shift, abs=1e-12)
    assert comp_on["e_total_path1"] - comp_off["e_total_path1"] == pytest.approx(expected_total_shift, abs=1e-10)


def test_cpp_core_test_potcar_kinetic_error_matches_vasp_internal_sign(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(
        _synthetic_potcar_text_with_kinetic_error_table(
            eatom_ev=11.0,
            pscenc_ev=0.0,
            kinetic_values_ev=[0.5, 0.1],
            step_start_ev=20.0,
            step_factor=2.0,
        ),
        encoding="utf-8",
    )

    parsed = materialdft_cpp_core.test_potcar_kinetic_error(str(potcar_path), 30.0)
    assert parsed["element"] == "Xx"
    assert parsed["has_kinetic_error_table"] is True
    assert parsed["kinetic_error_ndata"] == 2
    assert parsed["kinetic_error_step_start_ev"] == pytest.approx(20.0, abs=1e-12)
    assert parsed["kinetic_error_step_factor"] == pytest.approx(2.0, abs=1e-12)
    assert parsed["eatom_ev"] == pytest.approx(11.0, abs=1e-12)
    assert parsed["kinetic_error_ev"] == pytest.approx(0.3, abs=1e-12)
    assert parsed["eatom_corrected_ev"] == pytest.approx(10.7, abs=1e-12)


def test_cpp_core_potcar_kinetic_error_uses_log_grid_spline_for_vasp_table(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    ag_like_kinetic_values = [
        191.0,
        188.0,
        187.0,
        184.0,
        183.0,
        180.0,
        176.0,
        175.0,
        171.0,
        167.0,
        165.0,
        161.0,
        157.0,
        152.0,
        148.0,
        143.0,
        138.0,
        133.0,
        128.0,
        120.0,
        115.0,
        110.0,
        102.0,
        96.6,
        91.5,
        84.0,
        76.6,
        71.9,
        65.0,
        58.4,
        52.2,
        46.4,
        40.9,
        35.9,
        31.2,
        27.0,
        22.0,
        18.7,
        14.8,
        12.3,
        9.50,
        7.19,
        5.34,
        3.88,
        2.75,
        1.90,
        1.28,
        0.746,
        0.468,
        0.253,
        0.137,
        0.0902,
        0.0641,
        0.0567,
        0.0558,
        0.0548,
        0.0512,
        0.0434,
        0.0337,
        0.0241,
        0.0161,
        0.0106,
        0.00737,
        0.00578,
        0.00546,
        0.00542,
        0.00518,
        0.00453,
        0.00347,
        0.00252,
        0.00169,
        0.00123,
        0.00107,
        0.00105,
        0.00102,
        0.000902,
        0.000699,
        0.000497,
        0.000351,
        0.000301,
        0.000294,
        0.000281,
        0.000239,
        0.000175,
        0.000126,
        0.000106,
        0.000103,
        0.0000966,
        0.0000778,
        0.0000567,
        0.0000445,
        0.0000425,
        0.0000402,
        0.0000327,
        0.0000238,
        0.0000201,
        0.0000196,
        0.0000173,
        0.0000128,
        0.0000104,
    ]
    potcar_path = tmp_path / "Xx_ag_like.POTCAR"
    potcar_path.write_text(
        _synthetic_potcar_text_with_kinetic_error_table(
            eatom_ev=1037.2675,
            pscenc_ev=0.0,
            kinetic_values_ev=ag_like_kinetic_values,
            step_start_ev=20.0,
            step_factor=1.05,
        ),
        encoding="utf-8",
    )

    parsed = materialdft_cpp_core.test_potcar_kinetic_error(str(potcar_path), 520.0)

    assert parsed["kinetic_error_ev"] == pytest.approx(0.004719272447004635, abs=1e-15)
    assert parsed["eatom_corrected_ev"] == pytest.approx(1037.262780727553, abs=1e-12)


def test_cpp_core_execute_paw_kinetic_error_uses_vasp_internal_eatom_sign(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    eatom_ev = 11.0
    kinetic_error_ev = 0.3
    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(
        _synthetic_potcar_text_with_kinetic_error_table(
            eatom_ev=eatom_ev,
            pscenc_ev=0.0,
            kinetic_values_ev=[0.5, 0.1],
            step_start_ev=20.0,
            step_factor=2.0,
        ),
        encoding="utf-8",
    )

    req_off = _request("static", xc="NONE")
    req_off["case_id"] = "cpp_core_static_paw_kinetic_error_off"
    req_off["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req_off["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_off["input"]["settings"]["encut_ev"] = 30.0
    req_off["input"]["settings"]["use_nonlocal"] = False
    req_off["runtime_policy"]["paw_runtime_experimental"] = True
    req_off["runtime_policy"]["paw_apply_alpha_z_correction"] = False
    req_off["runtime_policy"]["paw_apply_eatom_reference_shift"] = False

    req_on = _request("static", xc="NONE")
    req_on["case_id"] = "cpp_core_static_paw_kinetic_error_on"
    req_on["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req_on["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_on["input"]["settings"]["encut_ev"] = 30.0
    req_on["input"]["settings"]["use_nonlocal"] = False
    req_on["runtime_policy"]["paw_runtime_experimental"] = True
    req_on["runtime_policy"]["paw_apply_alpha_z_correction"] = False
    req_on["runtime_policy"]["paw_apply_eatom_reference_shift"] = True

    out_off = materialdft_cpp_core.execute_case(req_off)
    out_on = materialdft_cpp_core.execute_case(req_on)

    expected_corrected_eatom_ev = eatom_ev - kinetic_error_ev
    run_meta_on = out_on["run_meta"]
    run_meta_off = out_off["run_meta"]

    assert run_meta_on["paw_eatom_ev_by_element"]["Xx"] == pytest.approx(eatom_ev, abs=1e-12)
    assert run_meta_on["paw_kinetic_error_ev_by_element"]["Xx"] == pytest.approx(kinetic_error_ev, abs=1e-12)
    assert run_meta_on["paw_eatom_corrected_ev_by_element"]["Xx"] == pytest.approx(
        expected_corrected_eatom_ev,
        abs=1e-12,
    )
    assert run_meta_off["paw_eatom_corrected_ev_by_element"]["Xx"] == pytest.approx(
        expected_corrected_eatom_ev,
        abs=1e-12,
    )

    if out_off["output"]["status"] == "ok" and out_on["output"]["status"] == "ok":
        comp_off = out_off["output"]["energy_components_ha"]
        comp_on = out_on["output"]["energy_components_ha"]
        assert comp_off["e_paw_eatom_shift"] == pytest.approx(0.0, abs=1e-12)
        assert comp_off["e_paw_bookkeeping_correction"] == pytest.approx(0.0, abs=1e-12)
        assert comp_on["e_paw_eatom_sum_raw_ev"] == pytest.approx(eatom_ev, abs=1e-12)
        assert comp_on["e_paw_kinetic_error_sum_raw_ev"] == pytest.approx(kinetic_error_ev, abs=1e-12)
        assert comp_on["e_paw_eatom_sum_corrected_ev"] == pytest.approx(expected_corrected_eatom_ev, abs=1e-12)
        assert comp_on["e_paw_kinetic_error_shift"] == pytest.approx(-kinetic_error_ev * EV_TO_HA, abs=1e-12)
        assert comp_on["e_paw_eatom_shift"] == pytest.approx(expected_corrected_eatom_ev * EV_TO_HA, abs=1e-12)
        assert comp_on["e_paw_bookkeeping_correction"] == pytest.approx(
            expected_corrected_eatom_ev * EV_TO_HA,
            abs=1e-12,
        )
        assert comp_on["e_total_path1"] - comp_off["e_total_path1"] == pytest.approx(
            expected_corrected_eatom_ev * EV_TO_HA,
            abs=1e-10,
        )
    else:
        for out in (out_off, out_on):
            assert out["output"]["status"] == "error"
            assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
            assert out["output"]["error"]["stage"] == "SCF"
def test_cpp_core_execute_paw_runtime_can_disable_augmentation_term(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req_on = _request("static", xc="NONE")
    req_on["case_id"] = "cpp_core_static_paw_aug_on"
    req_on["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req_on["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_on["runtime_policy"]["paw_runtime_experimental"] = True
    req_on["runtime_policy"]["paw_enable_augmentation"] = True

    req_off = _request("static", xc="NONE")
    req_off["case_id"] = "cpp_core_static_paw_aug_off"
    req_off["input"]["structure"]["atoms"] = req_on["input"]["structure"]["atoms"]
    req_off["input"]["potentials"] = req_on["input"]["potentials"]
    req_off["runtime_policy"]["paw_runtime_experimental"] = True
    req_off["runtime_policy"]["paw_enable_augmentation"] = False

    out_on = materialdft_cpp_core.execute_case(req_on)
    out_off = materialdft_cpp_core.execute_case(req_off)

    assert abs(out_off["run_meta"]["paw_rho_aug_abs_max"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_rho_aug_integral"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_energy_ha"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_kinetic_ha"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_hartree_ha"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_xc_ha"]) < 1e-14
    assert out_on["run_meta"]["paw_rho_aug_abs_max"] >= out_off["run_meta"]["paw_rho_aug_abs_max"]
    assert abs(out_on["run_meta"]["paw_onsite_energy_ha"]) >= abs(out_off["run_meta"]["paw_onsite_energy_ha"])
    if out_on["output"]["status"] == "ok" and out_off["output"]["status"] == "ok":
        e_h_on = out_on["output"]["energy_components_ha"]["e_hartree"]
        e_h_off = out_off["output"]["energy_components_ha"]["e_hartree"]
        assert abs(e_h_on - e_h_off) > 1e-12
        e_paw_on = out_on["output"]["energy_components_ha"]["e_paw_onsite_correction"]
        e_paw_off = out_off["output"]["energy_components_ha"]["e_paw_onsite_correction"]
        assert abs(e_paw_on - e_paw_off) > 1e-12


def test_cpp_core_execute_paw_runtime_can_disable_onsite_correction_only(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req_on = _request("static", xc="NONE")
    req_on["case_id"] = "cpp_core_static_paw_onsite_on"
    req_on["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req_on["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_on["runtime_policy"]["paw_runtime_experimental"] = True
    req_on["runtime_policy"]["paw_enable_augmentation"] = True
    req_on["runtime_policy"]["paw_enable_onsite_correction"] = True

    req_off = _request("static", xc="NONE")
    req_off["case_id"] = "cpp_core_static_paw_onsite_off"
    req_off["input"]["structure"]["atoms"] = req_on["input"]["structure"]["atoms"]
    req_off["input"]["potentials"] = req_on["input"]["potentials"]
    req_off["runtime_policy"]["paw_runtime_experimental"] = True
    req_off["runtime_policy"]["paw_enable_augmentation"] = True
    req_off["runtime_policy"]["paw_enable_onsite_correction"] = False

    out_on = materialdft_cpp_core.execute_case(req_on)
    out_off = materialdft_cpp_core.execute_case(req_off)

    assert out_on["run_meta"]["paw_enable_onsite_correction"] is True
    assert out_off["run_meta"]["paw_enable_onsite_correction"] is False
    assert out_off["run_meta"]["paw_rho_aug_abs_max"] > 0.0
    assert abs(out_off["run_meta"]["paw_onsite_energy_ha"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_kinetic_ha"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_hartree_ha"]) < 1e-14
    assert abs(out_off["run_meta"]["paw_onsite_xc_ha"]) < 1e-14

    if out_on["output"]["status"] == "ok" and out_off["output"]["status"] == "ok":
        e_paw_on = out_on["output"]["energy_components_ha"]["e_paw_onsite_correction"]
        e_paw_off = out_off["output"]["energy_components_ha"]["e_paw_onsite_correction"]
        assert abs(e_paw_off) < 1e-14
        assert abs(e_paw_on - e_paw_off) > 1e-12


def test_cpp_core_execute_keeps_onsite_for_forced_ispin1_magnetic_tag_by_default(
    tmp_path: Path,
) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_onsite_auto_disable"
    req["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["paw_runtime_experimental"] = True
    req["runtime_policy"]["paw_enable_augmentation"] = True
    req["runtime_policy"]["paw_enable_onsite_correction"] = True
    req["runtime_policy"]["gate_profile"] = {"force_ispin1": True}
    req["runtime_policy"]["tags"] = ["material_class:metal_magnetic"]

    out = materialdft_cpp_core.execute_case(req)
    assert out["run_meta"]["paw_enable_onsite_correction_requested"] is True
    assert out["run_meta"]["paw_enable_onsite_correction"] is True
    assert out["run_meta"]["paw_auto_disable_onsite_for_forced_ispin1_magnetic"] is False
    assert out["run_meta"]["paw_force_ispin1_profile"] is True
    assert out["run_meta"]["paw_runtime_magnetic_tag"] is True
    assert out["run_meta"]["paw_onsite_auto_disabled_for_forced_ispin1_magnetic"] is False
    assert out["run_meta"]["paw_rho_aug_abs_max"] > 0.0


def test_cpp_core_execute_can_auto_disable_onsite_for_forced_ispin1_magnetic_tag(
    tmp_path: Path,
) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_onsite_auto_disable"
    req["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["paw_runtime_experimental"] = True
    req["runtime_policy"]["paw_enable_augmentation"] = True
    req["runtime_policy"]["paw_enable_onsite_correction"] = True
    req["runtime_policy"]["paw_auto_disable_onsite_for_forced_ispin1_magnetic"] = True
    req["runtime_policy"]["gate_profile"] = {"force_ispin1": True}
    req["runtime_policy"]["tags"] = ["material_class:metal_magnetic"]

    out = materialdft_cpp_core.execute_case(req)
    assert out["run_meta"]["paw_enable_onsite_correction_requested"] is True
    assert out["run_meta"]["paw_enable_onsite_correction"] is False
    assert out["run_meta"]["paw_auto_disable_onsite_for_forced_ispin1_magnetic"] is True
    assert out["run_meta"]["paw_force_ispin1_profile"] is True
    assert out["run_meta"]["paw_runtime_magnetic_tag"] is True
    assert out["run_meta"]["paw_onsite_auto_disabled_for_forced_ispin1_magnetic"] is True
    assert out["run_meta"]["paw_rho_aug_abs_max"] > 0.0
    assert abs(out["run_meta"]["paw_onsite_energy_ha"]) < 1e-14
    assert abs(out["run_meta"]["paw_onsite_kinetic_ha"]) < 1e-14
    assert abs(out["run_meta"]["paw_onsite_hartree_ha"]) < 1e-14
    assert abs(out["run_meta"]["paw_onsite_xc_ha"]) < 1e-14


def test_cpp_core_execute_paw_runtime_overlap_toggle_changes_solver_label(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req_on = _request("static", xc="NONE")
    req_on["case_id"] = "cpp_core_static_paw_overlap_on"
    req_on["input"]["structure"]["atoms"] = [
        {"element": "Xx", "position": [0.0, 0.0, 0.0]},
        {"element": "Xx", "position": [0.5, 0.5, 0.5]},
    ]
    req_on["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_on["runtime_policy"]["paw_runtime_experimental"] = True
    req_on["runtime_policy"]["paw_enable_overlap"] = True

    req_off = _request("static", xc="NONE")
    req_off["case_id"] = "cpp_core_static_paw_overlap_off"
    req_off["input"]["structure"]["atoms"] = req_on["input"]["structure"]["atoms"]
    req_off["input"]["potentials"] = req_on["input"]["potentials"]
    req_off["runtime_policy"]["paw_runtime_experimental"] = True
    req_off["runtime_policy"]["paw_enable_overlap"] = False

    out_on = materialdft_cpp_core.execute_case(req_on)
    out_off = materialdft_cpp_core.execute_case(req_off)

    assert out_on["run_meta"]["paw_enable_overlap"] is True
    assert out_off["run_meta"]["paw_enable_overlap"] is False
    assert out_on["run_meta"]["paw_overlap_residual_max"] >= 0.0
    assert out_off["run_meta"]["paw_overlap_residual_max"] == pytest.approx(0.0, abs=1e-12)
    if out_on["run_meta"]["eigensolver"] == "dense_generalized_overlap":
        assert out_off["run_meta"]["eigensolver"] != "dense_generalized_overlap"


def test_cpp_core_execute_rejects_non_boolean_paw_runtime_experimental(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_experimental_invalid_flag"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["paw_runtime_experimental"] = "yes"

    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "paw_runtime_experimental must be a boolean" in out["output"]["error"]["message"]


def test_cpp_core_execute_rejects_non_boolean_paw_runtime_term_flags(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_paw_invalid_term_flag"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["paw_runtime_experimental"] = True
    req["runtime_policy"]["paw_enable_augmentation"] = "false"

    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "INPUT_INVALID"
    assert "paw_enable_augmentation must be a boolean" in out["output"]["error"]["message"]


def test_cpp_core_execute_rejects_invalid_paw_force_fd_guard_flags(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req_bad_bool = _request("static", xc="NONE")
    req_bad_bool["case_id"] = "cpp_core_static_paw_invalid_force_guard_bool"
    req_bad_bool["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req_bad_bool["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_bad_bool["runtime_policy"]["paw_runtime_experimental"] = True
    req_bad_bool["runtime_policy"]["paw_force_fd_on_overlap_fallback"] = "true"

    out_bad_bool = materialdft_cpp_core.execute_case(req_bad_bool)
    assert out_bad_bool["output"]["status"] == "error"
    assert out_bad_bool["output"]["error"]["type"] == "INPUT_INVALID"
    assert "paw_force_fd_on_overlap_fallback must be a boolean" in out_bad_bool["output"]["error"]["message"]

    req_bad_threshold = _request("static", xc="NONE")
    req_bad_threshold["case_id"] = "cpp_core_static_paw_invalid_force_guard_threshold"
    req_bad_threshold["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req_bad_threshold["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req_bad_threshold["runtime_policy"]["paw_runtime_experimental"] = True
    req_bad_threshold["runtime_policy"]["paw_force_fd_projector_overlap_threshold"] = -1.0

    out_bad_threshold = materialdft_cpp_core.execute_case(req_bad_threshold)
    assert out_bad_threshold["output"]["status"] == "error"
    assert out_bad_threshold["output"]["error"]["type"] == "INPUT_INVALID"
    assert "paw_force_fd_projector_overlap_threshold must be a finite non-negative number" in (
        out_bad_threshold["output"]["error"]["message"]
    )


def test_cpp_core_execute_honors_explicit_nc_pp_override_over_potcar_refs(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar_path = tmp_path / "Xx.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")
    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_nc_override"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": str(potcar_path)}]
    req["runtime_policy"]["potential_mode"] = "NC_PP"

    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "error"
    assert out["output"]["error"]["type"] == "POTENTIAL_MISSING"
    assert "missing UPF for element=Xx" in out["output"]["error"]["message"]
    assert out["run_meta"]["potential_mode"] == "NC_PP"


def test_cpp_core_execute_detects_paw_from_root_set_and_tag_without_potcar_path(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    potcar = tmp_path / "potcars" / "potpaw_PBE.64" / "Xx_pv" / "POTCAR"
    potcar.parent.mkdir(parents=True, exist_ok=True)
    potcar.write_text(_synthetic_potcar_text(), encoding="utf-8")

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_root_set_tag_paw"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "tag": "Xx_pv"}]
    req["runtime_policy"]["potcar_root"] = str(tmp_path / "potcars")
    req["runtime_policy"]["potcar_set"] = "potpaw_PBE.64"

    out = materialdft_cpp_core.execute_case(req)
    if out["output"]["status"] == "ok":
        assert math.isfinite(out["output"]["energy_sigma0_ev"])
    else:
        assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
        assert out["output"]["error"]["stage"] == "SCF"
    assert out["run_meta"]["potential_mode"] == "PAW"
    assert out["run_meta"]["paw_runtime_mode"] == "upf_like_from_potcar"


def test_cpp_core_execute_prefers_source_case_dir_for_relative_potcar_path(tmp_path: Path, monkeypatch) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    source_case_dir = tmp_path / "source_case"
    source_good = source_case_dir / "Xx" / "POTCAR"
    source_good.parent.mkdir(parents=True, exist_ok=True)
    source_good.write_text(_synthetic_potcar_text(), encoding="utf-8")

    cwd_dir = tmp_path / "cwd"
    cwd_bad = cwd_dir / "Xx" / "POTCAR"
    cwd_bad.parent.mkdir(parents=True, exist_ok=True)
    cwd_bad.write_text("invalid potcar text\n", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    req = _request("static", xc="NONE")
    req["case_id"] = "cpp_core_static_relative_potcar_path_order"
    req["input"]["structure"]["atoms"] = [{"element": "Xx", "position": [0.0, 0.0, 0.0]}]
    req["input"]["potentials"] = [{"element": "Xx", "potcar_path": "Xx/POTCAR"}]
    req["runtime_policy"]["source_case_dir"] = str(source_case_dir)

    out = materialdft_cpp_core.execute_case(req)
    if out["output"]["status"] == "ok":
        assert math.isfinite(out["output"]["energy_sigma0_ev"])
    else:
        assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"
        assert out["output"]["error"]["stage"] == "SCF"
    assert out["run_meta"]["potential_mode"] == "PAW"
    assert out["run_meta"]["paw_runtime_mode"] == "upf_like_from_potcar"
