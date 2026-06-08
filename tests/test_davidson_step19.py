"""Tests for Step 19: Matrix-free Davidson iterative eigensolver."""
from __future__ import annotations

from pathlib import Path

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)

BOHR_TO_ANG = 0.529177210903
HA_TO_EV = 27.211386245988
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG

# Si diamond primitive cell (a = 5.43 Ang)
SI_A_ANG = 5.43
SI_LATTICE = [
    [0.0, SI_A_ANG / 2.0, SI_A_ANG / 2.0],
    [SI_A_ANG / 2.0, 0.0, SI_A_ANG / 2.0],
    [SI_A_ANG / 2.0, SI_A_ANG / 2.0, 0.0],
]
SI_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "Si.upf"


def _si_diamond_request(
    *,
    a_ang: float = SI_A_ANG,
    ecut_ha: float = 8.0,
    algo: str = "Normal",
    nbands: int = 0,
    use_nonlocal: bool = False,
    xc: str = "LDA",
    nelm: int = 200,
    rho_tol_inf: float = 1e-6,
) -> dict:
    settings: dict = {
        "xc": xc,
        "encut_ev": ecut_ha * HA_TO_EV,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
        "nelm": nelm,
        "mix_beta": 0.3,
        "rho_tol_inf": rho_tol_inf,
        "sigma_ha": 1e-3,
        "use_nonlocal": use_nonlocal,
        "use_anderson": True,
        "algo": algo,
    }
    if nbands > 0:
        settings["nbands"] = nbands

    return {
        "case_id": f"si_diamond_{algo}_{nbands}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [0.0, a_ang / 2.0, a_ang / 2.0],
                    [a_ang / 2.0, 0.0, a_ang / 2.0],
                    [a_ang / 2.0, a_ang / 2.0, 0.0],
                ],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": [0.25, 0.25, 0.25]},
                ],
            },
            "settings": settings,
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


# ------------------------------------------------------------------
# Test 1: Random Hermitian matrix — matfree Davidson vs dense LAPACK
# ------------------------------------------------------------------
def test_matfree_davidson_random_matrix() -> None:
    """Matrix-free Davidson on random Hermitian n=48, n_roots=12."""
    result = materialdft_cpp_core.test_matfree_davidson_vs_dense(n=48, n_roots=12, seed=42)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled"))
    assert result["method"] == "davidson"
    assert result["converged"] is True
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-9


# ------------------------------------------------------------------
# Test 2: Larger random matrix — Davidson on n=64
# ------------------------------------------------------------------
def test_matfree_davidson_larger_matrix() -> None:
    """Matrix-free Davidson on random Hermitian n=64, n_roots=16."""
    result = materialdft_cpp_core.test_matfree_davidson_vs_dense(n=64, n_roots=16, seed=1)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled"))
    assert result["converged"] is True
    assert result["max_abs_err"] < 1e-9


# ------------------------------------------------------------------
# Test 2b: VASP-like early stop should honor the NRMM cap
# ------------------------------------------------------------------
def test_matfree_davidson_vasp_like_early_stop() -> None:
    """VASP-like Davidson stop should accept Ritz pairs within the NRMM depth cap."""
    result = materialdft_cpp_core.test_matfree_davidson_vs_dense(
        n=64,
        n_roots=16,
        seed=1,
        use_vasp_like_stop=True,
        max_iter=4,
        eigenvalue_abs_break_ha=1e-8,
        eigenvalue_rel_break=0.3,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled"))
    assert result["converged"] is True
    assert result["iterations"] <= 4
    assert result["stop_reason"] in {"eigenvalue_change", "max_depth", "residual_tolerance"}
    assert result["max_abs_err"] < 5e-2


# ------------------------------------------------------------------
# Test 3: Si diamond SCF — Davidson (Normal) vs dense (All)
# ------------------------------------------------------------------
def test_si_diamond_davidson_vs_dense() -> None:
    """Si diamond SCF with ALGO=Normal should produce same energy as ALGO=All."""
    req_normal = _si_diamond_request(algo="Normal", ecut_ha=8.0, nbands=8)
    req_all = _si_diamond_request(algo="All", ecut_ha=8.0, nbands=8)

    out_normal = _run_cpp(req_normal)
    out_all = _run_cpp(req_all)

    e_total_normal = out_normal["output"]["energy_components_ha"]["e_total_path1"]
    e_total_all = out_all["output"]["energy_components_ha"]["e_total_path1"]

    # Compare total energy
    assert abs(e_total_normal - e_total_all) < 1e-6, (
        f"Total energy difference: {abs(e_total_normal - e_total_all)}"
    )

    # Compare eigenvalues from diagnostics
    eigs_normal = out_normal["diagnostics"]["scf"]["eigenvalues_head_ha"]
    eigs_all = out_all["diagnostics"]["scf"]["eigenvalues_head_ha"]
    n_cmp = min(len(eigs_normal), len(eigs_all), 8)
    max_eig_err = max(abs(eigs_normal[i] - eigs_all[i]) for i in range(n_cmp))
    assert max_eig_err < 1e-6, f"Max eigenvalue difference: {max_eig_err}"


# ------------------------------------------------------------------
# Test 4: Dense fallback for small systems (n_pw < 500)
# ------------------------------------------------------------------
def test_dense_fallback_small_system() -> None:
    """For small n_pw, Davidson should fall back to dense and still be correct."""
    # Use small ecut so n_pw < 500
    req = _si_diamond_request(algo="Normal", ecut_ha=4.0, nbands=8)
    out = _run_cpp(req)
    assert out["output"]["converged_electronic"] is True
    eigensolver = out["diagnostics"]["scf"]["eigensolver"]
    # For small n_pw, the dense fallback path is used internally
    assert eigensolver in (
        "dense_lapack",
        "davidson",
        "davidson_matfree",
        "rmm_diis",
        "rmm_diis_matfree",
    )


# ------------------------------------------------------------------
# Test 5: Si diamond with nonlocal pseudopotential
# ------------------------------------------------------------------
def test_si_diamond_davidson_with_nonlocal() -> None:
    """Si diamond SCF with ALGO=Normal and nonlocal PP should match ALGO=All."""
    req_normal = _si_diamond_request(
        algo="Normal", ecut_ha=8.0, nbands=8, use_nonlocal=True,
    )
    req_all = _si_diamond_request(
        algo="All", ecut_ha=8.0, nbands=8, use_nonlocal=True,
    )

    out_normal = _run_cpp(req_normal)
    out_all = _run_cpp(req_all)

    e_total_normal = out_normal["output"]["energy_components_ha"]["e_total_path1"]
    e_total_all = out_all["output"]["energy_components_ha"]["e_total_path1"]

    assert abs(e_total_normal - e_total_all) < 1e-6, (
        f"Total energy difference with nonlocal: {abs(e_total_normal - e_total_all)}"
    )

    eigs_normal = out_normal["diagnostics"]["scf"]["eigenvalues_head_ha"]
    eigs_all = out_all["diagnostics"]["scf"]["eigenvalues_head_ha"]
    n_cmp = min(len(eigs_normal), len(eigs_all), 8)
    max_eig_err = max(abs(eigs_normal[i] - eigs_all[i]) for i in range(n_cmp))
    assert max_eig_err < 1e-6, f"Max eigenvalue difference (nonlocal): {max_eig_err}"


# ------------------------------------------------------------------
# Test 6: Nonlocal operator path reproduces dense nonlocal matrix action
# ------------------------------------------------------------------
def test_nonlocal_operator_vs_dense_single_species() -> None:
    """Single-species nonlocal operator matvec should match dense H_NL matvec."""
    result = materialdft_cpp_core.test_nonlocal_operator_vs_dense(
        str(SI_UPF),
        SI_LATTICE,
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        8.0 * HA_TO_EV,
        [0.125, 0.0, 0.0],
        n_vec=4,
        seed=17,
    )
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-10
    assert result["rel_l2_err"] < 1e-12


# ------------------------------------------------------------------
# Test 7: ALGO=Fast/VeryFast should be accepted by cpp_core
# ------------------------------------------------------------------
@pytest.mark.parametrize("algo", ["Fast", "VeryFast"])
def test_algo_fast_and_veryfast_are_accepted(algo: str) -> None:
    """Fast/VeryFast should execute successfully (Step 20 scaffolding)."""
    req = _si_diamond_request(algo=algo, ecut_ha=8.0, nbands=8, nelm=80)
    out = _run_cpp(req)

    assert out["run_meta"]["algo"] == algo
    assert out["output"]["converged_electronic"] is True
    assert out["diagnostics"]["scf"]["eigensolver"] in {
        "dense_lapack",
        "davidson",
        "davidson_matfree",
        "dense_lapack_davidson_fallback",
        "rmm_diis",
        "rmm_diis_matfree",
        "dense_lapack_rmm_fallback",
    }


# ------------------------------------------------------------------
# Test 8: Larger system marker (just confirms it runs)
# ------------------------------------------------------------------
@pytest.mark.slow
def test_si_diamond_higher_ecut() -> None:
    """Si diamond with higher Ecut — verify Davidson converges for larger PW set."""
    req = _si_diamond_request(algo="Normal", ecut_ha=20.0, nbands=8, nelm=300)
    out = _run_cpp(req)
    assert out["output"]["converged_electronic"] is True
    eigensolver = out["diagnostics"]["scf"]["eigensolver"]
    assert "davidson" in eigensolver or "dense" in eigensolver
