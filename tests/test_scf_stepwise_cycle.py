from __future__ import annotations

import math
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


def _run_cpp(req: dict[str, Any]) -> dict[str, Any]:
    return materialdft_cpp_core.execute_case(req)


def _stepwise_unpolarized_request() -> dict[str, Any]:
    return {
        "case_id": "scf_stepwise_unpolarized",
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
                "nelm": 60,
                "mix_beta": 0.4,
                "use_anderson": True,
                "use_nonlocal": True,
                "return_density": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {"omp_num_threads": 1},
        "runtime_policy": {},
    }


def _stepwise_spin2_request() -> dict[str, Any]:
    return {
        "case_id": "scf_stepwise_spin2",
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
                "nelm": 70,
                "mix_beta": 0.4,
                "use_anderson": True,
                "use_nonlocal": True,
                "return_density": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {"omp_num_threads": 1},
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


def _sum_nested(obj: Any) -> float:
    return float(sum(_flatten_numbers(obj)))


@pytest.fixture(scope="module")
def step_unpolarized_case() -> dict[str, Any]:
    out = _run_cpp(_stepwise_unpolarized_request())
    assert out["output"]["status"] == "ok", out
    return out


@pytest.fixture(scope="module")
def step_spin2_case() -> dict[str, Any]:
    out = _run_cpp(_stepwise_spin2_request())
    assert out["output"]["status"] == "ok", out
    return out


# Step 2: solve Kohn-Sham eigenproblem.
def test_step2_eigensolver_shapes_unpolarized(step_unpolarized_case: dict[str, Any]) -> None:
    evals_by_k = step_unpolarized_case["output"]["eigenvalues_by_k_ha"]
    occ_by_k = step_unpolarized_case["output"]["occupations_by_k"]
    assert len(evals_by_k) == len(occ_by_k) > 0

    for evals_k, occ_k in zip(evals_by_k, occ_by_k):
        assert len(evals_k) == len(occ_k) > 0
        assert all(math.isfinite(float(x)) for x in evals_k)
        assert all(float(evals_k[i]) <= float(evals_k[i + 1]) + 1e-12 for i in range(len(evals_k) - 1))


# Step 2: spin-polarized channels are solved separately but must stay shape-consistent.
def test_step2_eigensolver_shapes_spin2(step_spin2_case: dict[str, Any]) -> None:
    evals_up = step_spin2_case["output"]["eigenvalues_up_by_k_ha"]
    evals_dn = step_spin2_case["output"]["eigenvalues_dn_by_k_ha"]
    occ_up = step_spin2_case["output"]["occupations_up_by_k"]
    occ_dn = step_spin2_case["output"]["occupations_dn_by_k"]

    assert len(evals_up) == len(evals_dn) == len(occ_up) == len(occ_dn) > 0
    for eu, ed, ou, od in zip(evals_up, evals_dn, occ_up, occ_dn):
        assert len(eu) == len(ed) == len(ou) == len(od) > 0
        assert all(math.isfinite(float(x)) for x in eu)
        assert all(math.isfinite(float(x)) for x in ed)


# Step 3: occupations/fermi-level fill should conserve requested electrons.
def test_step3_occupation_electron_conservation_unpolarized(step_unpolarized_case: dict[str, Any]) -> None:
    scf = step_unpolarized_case["diagnostics"]["scf"]
    occ_total = _sum_nested(step_unpolarized_case["output"]["occupations_by_k"])
    electron_count = float(scf["electron_count"])

    assert occ_total == pytest.approx(electron_count, abs=1e-8)
    assert occ_total == pytest.approx(float(step_unpolarized_case["run_meta"]["n_electrons"]), abs=1e-8)
    assert all(x >= -1e-12 for x in _flatten_numbers(step_unpolarized_case["output"]["occupations_by_k"]))


# Step 3: spin channels occupation sums must match total electrons.
def test_step3_occupation_electron_conservation_spin2(step_spin2_case: dict[str, Any]) -> None:
    scf = step_spin2_case["diagnostics"]["scf"]
    occ_up_total = _sum_nested(step_spin2_case["output"]["occupations_up_by_k"])
    occ_dn_total = _sum_nested(step_spin2_case["output"]["occupations_dn_by_k"])
    occ_total = occ_up_total + occ_dn_total
    electron_count = float(scf["electron_count"])

    assert occ_total == pytest.approx(electron_count, abs=1e-8)
    assert occ_total == pytest.approx(float(step_spin2_case["run_meta"]["n_electrons"]), abs=1e-8)


# Step 4: density reconstruction rho = rho_tilde + rho_aug.
def test_step4_density_reconstruction_unpolarized(step_unpolarized_case: dict[str, Any]) -> None:
    rho = [float(x) for x in step_unpolarized_case["output"]["rho_r"]]
    rho_tilde = [float(x) for x in step_unpolarized_case["output"]["rho_tilde_r"]]
    rho_aug = [float(x) for x in step_unpolarized_case["output"]["rho_aug_r"]]

    assert len(rho) == len(rho_tilde) == len(rho_aug)
    for i in range(len(rho)):
        assert rho[i] == pytest.approx(rho_tilde[i] + rho_aug[i], abs=1e-11)


# Step 4: spin total density assembly and spin-tilde identity.
def test_step4_density_reconstruction_spin2(step_spin2_case: dict[str, Any]) -> None:
    rho = [float(x) for x in step_spin2_case["output"]["rho_r"]]
    rho_tilde = [float(x) for x in step_spin2_case["output"]["rho_tilde_r"]]
    rho_aug = [float(x) for x in step_spin2_case["output"]["rho_aug_r"]]
    rho_up = [float(x) for x in step_spin2_case["output"]["rho_up_r"]]
    rho_dn = [float(x) for x in step_spin2_case["output"]["rho_dn_r"]]

    assert len(rho) == len(rho_tilde) == len(rho_aug) == len(rho_up) == len(rho_dn)
    for i in range(len(rho)):
        assert rho_tilde[i] == pytest.approx(rho_up[i] + rho_dn[i], abs=1e-11)
        assert rho[i] == pytest.approx(rho_tilde[i] + rho_aug[i], abs=1e-11)


# Step 5: free/total energy formulas and closure identities.
@pytest.mark.parametrize("fixture_name", ["step_unpolarized_case", "step_spin2_case"])
def test_step5_energy_identities(request: pytest.FixtureRequest, fixture_name: str) -> None:
    out = request.getfixturevalue(fixture_name)
    comps = out["output"]["energy_components_ha"]

    assert float(out["output"]["energy_no_entropy_ev"]) == pytest.approx(float(comps["e_total_path1"]) * HA_TO_EV, abs=1e-8)
    assert float(out["output"]["energy_free_ev"]) == pytest.approx(float(comps["e_total_free"]) * HA_TO_EV, abs=1e-8)
    assert float(comps["e_total_path1"]) - float(comps["e_entropy"]) == pytest.approx(float(comps["e_total_free"]), abs=1e-10)
    assert float(comps["e_total_path1"]) - float(comps["e_total_path2"]) == pytest.approx(float(comps["e_closure_diff"]), abs=1e-12)
    assert float(comps["e_total_path1"]) - float(comps["e_total_components_sum"]) == pytest.approx(
        float(comps["e_component_sum_diff"]), abs=1e-12
    )


# Step 6: mixing bookkeeping consistency (history lengths and mixer counters).
def test_step6_mixing_bookkeeping_and_mode(step_unpolarized_case: dict[str, Any]) -> None:
    scf = step_unpolarized_case["diagnostics"]["scf"]
    steps = int(scf["steps"])

    assert scf["mixing_scheme"] == "anderson"
    assert 0 <= int(scf["anderson_steps"]) <= steps
    if steps > 1:
        assert int(scf["anderson_steps"]) > 0

    assert len(scf["residual_history_inf"]) == steps
    assert len(scf["paw_overlap_residual_history"]) == steps
    assert len(scf["paw_rho_aug_integral_history"]) == steps
    assert len(scf["paw_onsite_energy_history_ha"]) == steps


# Step 6: dedicated smoke check for linear vs anderson mode labels in direct SCF API.
def test_step6_mixing_mode_linear_vs_anderson_smoke() -> None:
    linear = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        4.0 * HA_TO_EV,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        15,
        1e-6,
        0.5,
        0.0,
        False,
        False,
    )
    if not linear["available"]:
        pytest.skip(linear.get("reason", "LAPACK disabled at build time"))

    anderson = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        4.0 * HA_TO_EV,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        15,
        1e-6,
        0.5,
        0.0,
        False,
        True,
    )

    assert linear["mixing_scheme"] == "linear"
    assert int(linear["anderson_steps"]) == 0
    assert anderson["mixing_scheme"] == "anderson"
    assert int(anderson["anderson_steps"]) >= 0


# Step 7: SCF convergence stop condition and residual trace consistency.
@pytest.mark.parametrize("fixture_name", ["step_unpolarized_case", "step_spin2_case"])
def test_step7_convergence_trace_consistency(request: pytest.FixtureRequest, fixture_name: str) -> None:
    out = request.getfixturevalue(fixture_name)
    scf = out["diagnostics"]["scf"]

    assert bool(scf["converged"]) is True
    assert scf["stop_reason"] == "ediff_reached"

    residual_history = [float(x) for x in scf["residual_history_inf"]]
    assert len(residual_history) == int(scf["steps"])
    assert residual_history
    assert float(scf["residual_inf"]) == pytest.approx(residual_history[-1], abs=1e-12)
    assert max(residual_history) >= residual_history[-1]
