from __future__ import annotations

from typing import Any

import pytest

import materialdft_cpp_core


pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
SC_A_ANG = 10.0 * BOHR_TO_ANG
SC_LATTICE = [
    [SC_A_ANG, 0.0, 0.0],
    [0.0, SC_A_ANG, 0.0],
    [0.0, 0.0, SC_A_ANG],
]


def _legacy_select_effective_nbands(
    n_pw: int,
    n_electrons: int,
    user_nbands_setting: int,
) -> int:
    # Legacy formula before refactor (kept here as parity reference).
    min_bands_required = (n_electrons + 1) // 2
    n_bands = n_pw
    if user_nbands_setting > 0:
        n_bands = min(user_nbands_setting, n_pw)
    elif n_pw > 500:
        buffer = max(8, min_bands_required // 4)
        n_bands = min(n_pw, min_bands_required + buffer)
    n_bands = max(min_bands_required, n_bands)
    if n_bands > n_pw:
        n_bands = n_pw
    if n_bands < min_bands_required:
        raise ValueError("legacy policy produced invalid nbands")
    return n_bands


def _legacy_retry_max_iter(base_iter: int, aggressive: bool, residual_ratio: float) -> int:
    # Legacy retry policy before refactor (kept here as parity reference).
    iter_multiplier = 2 if aggressive else 1
    if aggressive:
        if residual_ratio > 50.0:
            iter_multiplier = 4
        elif residual_ratio > 10.0:
            iter_multiplier = 3
    elif residual_ratio > 20.0:
        iter_multiplier = 2

    min_extra_iter = 40 if aggressive else (90 if base_iter <= 40 else 20)
    hard_retry_cap = 1600 if aggressive else max(base_iter + 120, 320)
    return min(hard_retry_cap, max(base_iter + min_extra_iter, base_iter * iter_multiplier))


def _run_cpp(req: dict[str, Any]) -> dict[str, Any]:
    return materialdft_cpp_core.execute_case(req)


def _h_spin2_return_density_request() -> dict[str, Any]:
    return {
        "case_id": "refactor_parity_spin2",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 4.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 80,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ev": 0.05,
                "ismear": -1,
                "ispin": 2,
                "magmom": [1.0],
                "use_nonlocal": True,
                "use_anderson": True,
                "return_density": True,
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


def _h_retry_stress_request() -> dict[str, Any]:
    # Deliberately hard tolerance + tiny NELM to force retry branch and hit retry max-iter cap.
    return {
        "case_id": "refactor_parity_retry",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 8.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 1,
                "mix_beta": 0.05,
                "rho_tol_inf": 1e-20,
                "sigma_ev": 0.001,
                "ismear": -1,
                "ispin": 1,
                "use_nonlocal": True,
                "use_anderson": False,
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


def _kpoint_parallel_parity_request(*, omp_threads: int) -> dict[str, Any]:
    req = {
        "case_id": f"refactor_parity_kpoint_omp{omp_threads}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": SC_LATTICE,
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Monkhorst-Pack", "grid": [2, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-8,
                "ismear": 0,
                "nelm": 40,
                "mix_beta": 0.4,
                "return_density": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {"omp_num_threads": int(omp_threads)},
        "runtime_policy": {},
    }
    return req


def _spin2_kpoint_parallel_parity_request(*, omp_threads: int) -> dict[str, Any]:
    return {
        "case_id": f"refactor_parity_spin2_kpoint_omp{omp_threads}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": SC_LATTICE,
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Monkhorst-Pack", "grid": [2, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-8,
                "ismear": 0,
                "ispin": 2,
                "magmom": [1.0, -1.0],
                "nelm": 40,
                "mix_beta": 0.4,
                "return_density": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {"omp_num_threads": int(omp_threads)},
        "runtime_policy": {},
    }


def _kpoint_parallel_anderson_parity_request(*, omp_threads: int) -> dict[str, Any]:
    return {
        "case_id": f"refactor_parity_anderson_kpoint_omp{omp_threads}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": SC_LATTICE,
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Monkhorst-Pack", "grid": [2, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-8,
                "ismear": 0,
                "nelm": 50,
                "mix_beta": 0.3,
                "use_anderson": True,
                "return_density": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {"omp_num_threads": int(omp_threads)},
        "runtime_policy": {},
    }


def _flatten_numbers(obj: Any) -> list[float]:
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, list):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_numbers(item))
        return out
    raise TypeError(f"unsupported nested type for numeric flatten: {type(obj)!r}")


def _max_abs_diff_nested(lhs: Any, rhs: Any) -> float:
    left = _flatten_numbers(lhs)
    right = _flatten_numbers(rhs)
    assert len(left) == len(right)
    return max(abs(a - b) for a, b in zip(left, right)) if left else 0.0


def test_refactor_parity_nbands_policy_matches_legacy_formula() -> None:
    # n_pw <= 500 branch
    low = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        4.0 * HA_TO_EV,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        1,
        1e-12,
        0.5,
        0.0,
    )
    if not low["available"]:
        pytest.skip(low.get("reason", "LAPACK disabled at build time"))

    # n_pw > 500 branch
    high = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        5.0 * HA_TO_EV,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        1,
        1e-12,
        0.5,
        0.0,
    )

    assert low["n_bands"] == _legacy_select_effective_nbands(low["n_pw"], 2, 0)
    assert high["n_bands"] == _legacy_select_effective_nbands(high["n_pw"], 2, 0)


def test_refactor_parity_spin_density_and_magnetization_match_legacy_assembly() -> None:
    out = _run_cpp(_h_spin2_return_density_request())
    assert out["output"]["status"] == "ok", out

    rho_r = [float(x) for x in out["output"]["rho_r"]]
    rho_tilde_r = [float(x) for x in out["output"]["rho_tilde_r"]]
    rho_aug_r = [float(x) for x in out["output"]["rho_aug_r"]]
    rho_up_r = [float(x) for x in out["output"]["rho_up_r"]]
    rho_dn_r = [float(x) for x in out["output"]["rho_dn_r"]]

    assert len(rho_r) == len(rho_tilde_r) == len(rho_aug_r) == len(rho_up_r) == len(rho_dn_r)

    # Legacy formulas before refactor:
    # rho_tilde = rho_up + rho_dn
    # rho_total = rho_tilde + rho_aug
    for i in range(len(rho_r)):
        rho_tilde_legacy = rho_up_r[i] + rho_dn_r[i]
        rho_total_legacy = rho_tilde_legacy + rho_aug_r[i]
        assert rho_tilde_r[i] == pytest.approx(rho_tilde_legacy, abs=1e-11)
        assert rho_r[i] == pytest.approx(rho_total_legacy, abs=1e-11)

    electron_count = float(out["diagnostics"]["scf"]["electron_count"])
    sum_rho = sum(rho_r)
    assert sum_rho > 0.0
    dv = electron_count / sum_rho

    magnetization_legacy = 0.0
    for i in range(len(rho_r)):
        magnetization_legacy += (rho_up_r[i] - rho_dn_r[i]) * dv
    assert float(out["output"]["magnetization_mu_b"]) == pytest.approx(magnetization_legacy, abs=1e-10)


def test_refactor_parity_retry_cap_matches_legacy_policy_when_nelm_is_one() -> None:
    out = _run_cpp(_h_retry_stress_request())

    # This case is expected to remain unconverged, but still must go through retry path.
    assert out["run_meta"]["scf_retry_allowed"] is True
    assert out["run_meta"]["scf_retry_used"] is False

    steps = int(out["diagnostics"]["scf"]["steps"])

    # For base_iter=1 and aggressive retry, legacy policy always gives 41,
    # independent of residual ratio branch.
    expected_steps = _legacy_retry_max_iter(base_iter=1, aggressive=True, residual_ratio=0.0)
    assert expected_steps == _legacy_retry_max_iter(base_iter=1, aggressive=True, residual_ratio=1e9)
    assert expected_steps == 41
    assert steps == expected_steps


def test_refactor_parity_solve_kpoint_eigensystem_serial_vs_parallel() -> None:
    serial = _run_cpp(_kpoint_parallel_parity_request(omp_threads=1))
    assert serial["output"]["status"] == "ok", serial
    assert int(serial["run_meta"]["n_kpoints"]) == 2
    assert int(serial["run_meta"]["omp_num_threads_actual"]) == 1

    parallel = _run_cpp(_kpoint_parallel_parity_request(omp_threads=2))
    assert parallel["output"]["status"] == "ok", parallel
    if int(parallel["run_meta"]["omp_num_threads_actual"]) <= 1:
        pytest.skip("OpenMP parallel path unavailable in this build/runtime")

    # Compare solve_kpoint_eigensystem outputs across serial vs parallel k-point solve path.
    assert parallel["output"]["energy_sigma0_ev"] == pytest.approx(
        serial["output"]["energy_sigma0_ev"], abs=1e-9
    )
    assert parallel["diagnostics"]["scf"]["electron_count"] == pytest.approx(
        serial["diagnostics"]["scf"]["electron_count"], abs=1e-10
    )
    assert _max_abs_diff_nested(
        parallel["output"]["eigenvalues_by_k_ha"],
        serial["output"]["eigenvalues_by_k_ha"],
    ) <= 1e-9
    assert _max_abs_diff_nested(
        parallel["output"]["occupations_by_k"],
        serial["output"]["occupations_by_k"],
    ) <= 1e-10
    assert _max_abs_diff_nested(
        parallel["output"]["rho_r"],
        serial["output"]["rho_r"],
    ) <= 1e-8


def test_refactor_parity_spin2_serial_vs_parallel_for_split_helpers() -> None:
    serial = _run_cpp(_spin2_kpoint_parallel_parity_request(omp_threads=1))
    assert serial["output"]["status"] == "ok", serial
    assert int(serial["run_meta"]["n_kpoints"]) == 2
    assert int(serial["run_meta"]["omp_num_threads_actual"]) == 1

    parallel = _run_cpp(_spin2_kpoint_parallel_parity_request(omp_threads=2))
    assert parallel["output"]["status"] == "ok", parallel
    if int(parallel["run_meta"]["omp_num_threads_actual"]) <= 1:
        pytest.skip("OpenMP parallel path unavailable in this build/runtime")

    assert parallel["output"]["energy_sigma0_ev"] == pytest.approx(serial["output"]["energy_sigma0_ev"], abs=1e-9)
    assert parallel["output"]["magnetization_mu_b"] == pytest.approx(serial["output"]["magnetization_mu_b"], abs=1e-9)
    assert parallel["output"]["fermi_level_ha"] == pytest.approx(serial["output"]["fermi_level_ha"], abs=1e-10)
    assert _max_abs_diff_nested(
        parallel["output"]["eigenvalues_up_by_k_ha"],
        serial["output"]["eigenvalues_up_by_k_ha"],
    ) <= 1e-9
    assert _max_abs_diff_nested(
        parallel["output"]["eigenvalues_dn_by_k_ha"],
        serial["output"]["eigenvalues_dn_by_k_ha"],
    ) <= 1e-9
    assert _max_abs_diff_nested(
        parallel["output"]["occupations_up_by_k"],
        serial["output"]["occupations_up_by_k"],
    ) <= 1e-10
    assert _max_abs_diff_nested(
        parallel["output"]["occupations_dn_by_k"],
        serial["output"]["occupations_dn_by_k"],
    ) <= 1e-10
    assert _max_abs_diff_nested(
        parallel["output"]["rho_up_r"],
        serial["output"]["rho_up_r"],
    ) <= 1e-8
    assert _max_abs_diff_nested(
        parallel["output"]["rho_dn_r"],
        serial["output"]["rho_dn_r"],
    ) <= 1e-8
    assert _max_abs_diff_nested(
        parallel["output"]["rho_r"],
        serial["output"]["rho_r"],
    ) <= 1e-8


def test_refactor_parity_anderson_single_channel_serial_vs_parallel() -> None:
    serial = _run_cpp(_kpoint_parallel_anderson_parity_request(omp_threads=1))
    assert serial["output"]["status"] == "ok", serial
    assert int(serial["run_meta"]["n_kpoints"]) == 2
    assert int(serial["run_meta"]["omp_num_threads_actual"]) == 1
    assert serial["diagnostics"]["scf"]["mixing_scheme"] == "anderson"

    parallel = _run_cpp(_kpoint_parallel_anderson_parity_request(omp_threads=2))
    assert parallel["output"]["status"] == "ok", parallel
    if int(parallel["run_meta"]["omp_num_threads_actual"]) <= 1:
        pytest.skip("OpenMP parallel path unavailable in this build/runtime")
    assert parallel["diagnostics"]["scf"]["mixing_scheme"] == "anderson"

    assert parallel["output"]["energy_sigma0_ev"] == pytest.approx(serial["output"]["energy_sigma0_ev"], abs=1e-9)
    assert parallel["output"]["fermi_level_ha"] == pytest.approx(serial["output"]["fermi_level_ha"], abs=1e-10)
    assert int(parallel["diagnostics"]["scf"]["anderson_steps"]) == int(serial["diagnostics"]["scf"]["anderson_steps"])
    assert _max_abs_diff_nested(
        parallel["output"]["eigenvalues_by_k_ha"],
        serial["output"]["eigenvalues_by_k_ha"],
    ) <= 1e-9
    assert _max_abs_diff_nested(
        parallel["output"]["occupations_by_k"],
        serial["output"]["occupations_by_k"],
    ) <= 1e-10
    assert _max_abs_diff_nested(
        parallel["output"]["rho_r"],
        serial["output"]["rho_r"],
    ) <= 1e-8


def test_refactor_parity_overlap_solver_metrics_consistent_unpolarized() -> None:
    out = _run_cpp(_kpoint_parallel_parity_request(omp_threads=1))
    assert out["output"]["status"] == "ok", out

    scf = out["diagnostics"]["scf"]
    overlap_history = [float(x) for x in scf["paw_overlap_residual_history"]]
    fallback_events = [int(x) for x in scf["paw_overlap_fallback_event_iterations"]]
    steps = int(scf["steps"])

    assert len(overlap_history) == steps
    assert int(scf["paw_overlap_fallback_count"]) == len(fallback_events)
    assert all(1 <= it <= steps for it in fallback_events)
    if overlap_history:
        assert float(scf["paw_overlap_residual_max"]) == pytest.approx(max(overlap_history), abs=1e-12)


def test_refactor_parity_overlap_solver_metrics_consistent_spin2() -> None:
    out = _run_cpp(_spin2_kpoint_parallel_parity_request(omp_threads=1))
    assert out["output"]["status"] == "ok", out

    scf = out["diagnostics"]["scf"]
    overlap_history = [float(x) for x in scf["paw_overlap_residual_history"]]
    fallback_events = [int(x) for x in scf["paw_overlap_fallback_event_iterations"]]
    steps = int(scf["steps"])

    assert len(overlap_history) == steps
    assert int(scf["paw_overlap_fallback_count"]) == len(fallback_events)
    assert all(1 <= it <= steps for it in fallback_events)
    if overlap_history:
        assert float(scf["paw_overlap_residual_max"]) == pytest.approx(max(overlap_history), abs=1e-12)
