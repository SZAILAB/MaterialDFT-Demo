"""Tests for Step 20: Matrix-free RMM-DIIS eigensolver."""
from __future__ import annotations

from pathlib import Path

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)

HA_TO_EV = 27.211386245988
SI_A_ANG = 5.43
AL_FCC_A_ANG = 4.05
NA_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "dojo_nc_pbe" / "Na.upf"


def _si_request(
    *,
    algo: str,
    ecut_ha: float = 20.0,
    nbands: int = 8,
    nelm: int = 200,
    rho_tol_inf: float = 1e-6,
) -> dict:
    return {
        "case_id": f"step20_{algo}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [0.0, SI_A_ANG / 2.0, SI_A_ANG / 2.0],
                    [SI_A_ANG / 2.0, 0.0, SI_A_ANG / 2.0],
                    [SI_A_ANG / 2.0, SI_A_ANG / 2.0, 0.0],
                ],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": [0.25, 0.25, 0.25]},
                ],
            },
            "settings": {
                "xc": "LDA",
                "encut_ev": ecut_ha * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": nelm,
                "mix_beta": 0.3,
                "rho_tol_inf": rho_tol_inf,
                "sigma_ha": 1e-3,
                "use_nonlocal": True,
                "use_anderson": True,
                "algo": algo,
                "nbands": nbands,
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


def _na_fcc_metal_proxy_request(
    *,
    algo: str,
    ecut_ha: float = 20.0,
    nbands: int = 12,
    nelm: int = 120,
    rho_tol_inf: float = 1e-6,
) -> dict:
    # Step 20 roadmap asks for Al-fcc smearing reference.
    # Repository currently lacks Al UPF, so this uses the same fcc geometry
    # with available Na UPF as a metallic smearing proxy.
    return {
        "case_id": f"step20_na_fcc_{algo}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [0.0, AL_FCC_A_ANG / 2.0, AL_FCC_A_ANG / 2.0],
                    [AL_FCC_A_ANG / 2.0, 0.0, AL_FCC_A_ANG / 2.0],
                    [AL_FCC_A_ANG / 2.0, AL_FCC_A_ANG / 2.0, 0.0],
                ],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Na", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": ecut_ha * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": nelm,
                "mix_beta": 0.3,
                "rho_tol_inf": rho_tol_inf,
                "sigma_ev": 0.2,
                "ismear": 1,
                "use_nonlocal": True,
                "use_anderson": True,
                "algo": algo,
                "nbands": nbands,
            },
            "potentials": [{"element": "Na", "upf_path": str(NA_UPF)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def _run_cpp(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out["output"].get("error", out)
    return out


def test_matfree_rmm_diis_random_matrix() -> None:
    result = materialdft_cpp_core.test_matfree_rmm_diis_vs_dense(n=48, n_roots=12, seed=13)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled"))
    assert result["method"].startswith("rmm_diis")
    assert result["converged"] is True
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-8


def test_matfree_rmm_diis_larger_matrix() -> None:
    result = materialdft_cpp_core.test_matfree_rmm_diis_vs_dense(n=64, n_roots=16, seed=17)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled"))
    assert result["converged"] is True
    assert result["max_abs_err"] < 1e-8


def test_algo_veryfast_uses_rmm_for_large_pw() -> None:
    out = _run_cpp(_si_request(algo="VeryFast"))
    assert out["run_meta"]["n_pw"] > 500
    assert "rmm" in out["diagnostics"]["scf"]["eigensolver"]


def test_algo_fast_switches_to_rmm_after_bootstrap() -> None:
    out = _run_cpp(_si_request(algo="Fast"))
    # With this case, SCF should need more than 2 iterations so Fast reaches RMM-DIIS stage.
    assert out["output"]["scf_steps"] > 2
    assert "rmm" in out["diagnostics"]["scf"]["eigensolver"]


def test_rmm_diis_metal_smearing_reference_proxy_vs_davidson() -> None:
    out_normal = _run_cpp(_na_fcc_metal_proxy_request(algo="Normal"))
    out_veryfast = _run_cpp(_na_fcc_metal_proxy_request(algo="VeryFast"))

    assert out_normal["output"]["converged_electronic"] is True
    assert out_veryfast["output"]["converged_electronic"] is True
    assert out_normal["run_meta"]["n_pw"] > 500
    assert "davidson" in out_normal["diagnostics"]["scf"]["eigensolver"]
    assert "rmm" in out_veryfast["diagnostics"]["scf"]["eigensolver"]

    eig_normal = out_normal["diagnostics"]["scf"]["eigenvalues_head_ha"]
    eig_veryfast = out_veryfast["diagnostics"]["scf"]["eigenvalues_head_ha"]
    n_cmp = min(len(eig_normal), len(eig_veryfast), 8)
    assert n_cmp > 0
    max_eig_err = max(abs(eig_normal[i] - eig_veryfast[i]) for i in range(n_cmp))
    assert max_eig_err < 1e-8

    steps_normal = out_normal["output"]["scf_steps"]
    steps_veryfast = out_veryfast["output"]["scf_steps"]
    assert abs(steps_veryfast - steps_normal) <= 2
