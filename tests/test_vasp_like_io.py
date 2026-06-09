from __future__ import annotations

from pathlib import Path

from materialdft.backends.vasp_like_io import (
    _write_oszicar,
    _write_outcar,
    static_vasp_like_core_output_files,
    write_truncated_paw_json_outputs,
    write_vasp_like_outputs,
)


def test_static_output_contract_lists_documented_core_files() -> None:
    assert static_vasp_like_core_output_files() == [
        {"artifact_key": "vasprun_xml", "filename": "vasprun.xml"},
        {"artifact_key": "CONTCAR", "filename": "CONTCAR"},
        {"artifact_key": "CHGCAR", "filename": "CHGCAR"},
        {"artifact_key": "OUTCAR", "filename": "OUTCAR"},
        {"artifact_key": "OSZICAR", "filename": "OSZICAR"},
        {"artifact_key": "EIGENVAL", "filename": "EIGENVAL"},
        {"artifact_key": "DOSCAR", "filename": "DOSCAR"},
    ]


def test_outcar_uses_iteration_local_energy_terms(tmp_path: Path) -> None:
    outcar = tmp_path / "OUTCAR"
    structure = {
        "lattice": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
    }
    output = {
        "status": "ok",
        "scf_steps": 2,
        "energy_free_ev": -2.0,
        "energy_no_entropy_ev": -1.8,
        "energy_sigma0_ev": -1.9,
        "forces_ev_per_a": [[0.0, 0.0, 0.0]],
        "vasp_energy_terms_ev": {
            "alpha_z_pscenc": 999.0,
            "ewald_tewen": 999.0,
            "hartree_denc": 999.0,
            "exchange_exhf": 0.0,
            "xcenc": 999.0,
            "paw_double_counting_left": 999.0,
            "paw_double_counting_right": 999.0,
            "entropy_t_s_eentro": -0.2,
            "eigenvalues_ebands": 999.0,
            "atomic_energy_eatom": 999.0,
            "solvation_ediel_sol": 0.0,
        },
    }
    diagnostics = {
        "scf": {
            "outcar_energy_rows_ev": [
                {
                    "scf_step": 1,
                    "energy_free_ev": -10.0,
                    "energy_no_entropy_ev": -9.5,
                    "energy_sigma0_ev": -9.75,
                    "entropy_t_s_eentro_ev": -0.5,
                    "eigenvalues_ebands_ev": 101.0,
                    "vasp_energy_terms_ev": {
                        "alpha_z_pscenc": 1.0,
                        "ewald_tewen": 2.0,
                        "hartree_denc": 3.0,
                        "exchange_exhf": 0.0,
                        "xcenc": 11.0,
                        "paw_double_counting_left": 4.0,
                        "paw_double_counting_right": 5.0,
                        "atomic_energy_eatom": 6.0,
                        "solvation_ediel_sol": 0.0,
                    },
                },
                {
                    "scf_step": 2,
                    "energy_free_ev": -20.0,
                    "energy_no_entropy_ev": -19.5,
                    "energy_sigma0_ev": -19.75,
                    "entropy_t_s_eentro_ev": -0.5,
                    "eigenvalues_ebands_ev": 202.0,
                    "vasp_energy_terms_ev": {
                        "alpha_z_pscenc": 7.0,
                        "ewald_tewen": 8.0,
                        "hartree_denc": 9.0,
                        "exchange_exhf": 0.0,
                        "xcenc": 22.0,
                        "paw_double_counting_left": 10.0,
                        "paw_double_counting_right": 12.0,
                        "atomic_energy_eatom": 13.0,
                        "solvation_ediel_sol": 0.0,
                    },
                },
            ]
        }
    }

    _write_outcar(outcar, structure, output, diagnostics, {"n_electrons": 1.0})

    text = outcar.read_text(encoding="utf-8")
    assert "  -V(xc)+E(xc)   XCENC  =        11.00000000" in text
    assert "  -V(xc)+E(xc)   XCENC  =        22.00000000" in text
    assert "  -V(xc)+E(xc)   XCENC  =       999.00000000" not in text
    assert "  PAW double counting   =         4.00000000      5.00000000" in text
    assert "  PAW double counting   =        10.00000000     12.00000000" in text


def test_oszicar_summary_delta_uses_entropy_correction(tmp_path: Path) -> None:
    oszicar = tmp_path / "OSZICAR"
    output = {
        "energy_free_ev": -20.0,
        "energy_no_entropy_ev": -19.5,
        "energy_sigma0_ev": -19.75,
        "scf_steps": 2,
    }
    diagnostics = {
        "scf": {
            "outcar_energy_rows_ev": [
                {"energy_free_ev": -10.0, "eigenvalues_ebands_ev": 1.0},
                {"energy_free_ev": -20.0, "eigenvalues_ebands_ev": 2.0},
            ],
            "residual_history_inf": [1.0, 0.1],
            "ncg_history": [3, 4],
        }
    }

    _write_oszicar(oszicar, output, diagnostics)

    text = oszicar.read_text(encoding="utf-8")
    assert " d E =-.500000E+00" in text


REMOVED_VASP_LIKE_OUTPUTS = {
    "CHGCAR_DENSITY_MIXED",
    "CHGCAR_DENSITY_REBUILD",
    "CHGCAR_DENSITY_REBUILT",
    "CDIJ_ITER",
    "CHGCAR_INIT",
    "CTMP_ITER",
    "CVTOT_ITER",
    "DDOC_ITER",
    "ONSITE_HAMILTONIAN_CORRECTION_ITER",
    "RHO_TOTAL_INPUT_ITER",
    "RHO_TOTAL_MIXED_ITER",
    "RHO_TOTAL_REBUILT_ITER",
    "SV_ITER",
    "VHARR_ITER",
    "VXCR_ITER",
}


def test_write_truncated_outputs_do_not_emit_removed_iter_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True)

    output = {
        "status": "ok",
        "scf_truncated_before_diagonalization": True,
        "scf_steps": 1,
        "paw_onsite_hamiltonian_by_element": {
            "H": [{"atom_index": 0, "matrix": [[3.0]]}],
        },
        "paw_onsite_hamiltonian_ref_by_element": {
            "H": [{"atom_index": 0, "matrix": [[1.0]]}],
        },
        "paw_onsite_hamiltonian_integral_by_element": {
            "H": [{"atom_index": 0, "matrix": [[0.5]]}],
        },
    }

    files = write_truncated_paw_json_outputs(
        run_dir=run_dir,
        artifacts_dir=artifacts_dir,
        output=output,
    )

    assert files == {}
    assert files.keys().isdisjoint(REMOVED_VASP_LIKE_OUTPUTS)
    assert not (artifacts_dir / "CDIJ_ITER").exists()
    assert not (artifacts_dir / "CTMP_ITER").exists()


def test_write_vasp_like_outputs_do_not_emit_removed_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True)

    structure = {
        "lattice": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        "coordinate_mode": "Direct",
        "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
    }
    output = {
        "status": "ok",
        "scf_steps": 1,
        "fft_size": [2, 2, 1],
        "fft_size_soft": [2, 2, 1],
        "rho_r": [1.0, 2.0, 3.0, 4.0],
        "rho_density_rebuilt_r": [1.0, 2.0, 3.0, 4.0],
        "rho_density_mixed_r": [1.0, 2.0, 3.0, 4.0],
        "rho_density_input_snapshot_r": [1.0, 2.0, 3.0, 4.0],
        "v_eff_r": [1.0, 2.0, 3.0, 4.0],
        "v_eff_wave_r": [1.0, 2.0, 3.0, 4.0],
        "v_xc_r": [1.0, 2.0, 3.0, 4.0],
        "v_h_r": [1.0, 2.0, 3.0, 4.0],
        "paw_onsite_hamiltonian_by_element": {
            "H": [{"atom_index": 0, "matrix": [[3.0]]}],
        },
        "paw_onsite_hamiltonian_integral_by_element": {
            "H": [{"atom_index": 0, "matrix": [[0.5]]}],
        },
        "energy_free_ev": -1.0,
        "energy_no_entropy_ev": -1.0,
        "energy_sigma0_ev": -1.0,
        "forces_ev_per_a": [[0.0, 0.0, 0.0]],
        "eigenvalues_ha": [[-0.1]],
        "occupations": [[1.0]],
        "kpoints_frac": [[0.0, 0.0, 0.0]],
        "kpoint_weights": [1.0],
    }

    files = write_vasp_like_outputs(
        run_dir=run_dir,
        artifacts_dir=artifacts_dir,
        spec_input={"structure": structure, "settings": {}},
        output=output,
        diagnostics={"scf": {"residual_history_inf": [0.0]}},
        run_meta={"case_id": "removed_outputs", "n_electrons": 1, "n_kpoints": 1, "nbands": 1},
    )

    assert files.keys().isdisjoint(REMOVED_VASP_LIKE_OUTPUTS)
    for name in REMOVED_VASP_LIKE_OUTPUTS:
        parent = run_dir if name.startswith("CHGCAR_DENSITY_") else artifacts_dir
        assert not (parent / name).exists()
