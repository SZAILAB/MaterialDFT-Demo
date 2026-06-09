from __future__ import annotations

import math

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
FORCE_HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG


def _si_request(second_atom: list[float], *, compute_stress: bool, use_nonlocal: bool = True) -> dict:
    a = 5.43
    return {
        "case_id": "step11_nonlocal_force_stress",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[0.0, a / 2.0, a / 2.0], [a / 2.0, 0.0, a / 2.0], [a / 2.0, a / 2.0, 0.0]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": second_atom},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 10.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 80,
                "mix_beta": 0.2,
                "rho_tol_inf": 0.05,
                "sigma_ha": 1e-3,
                "use_nonlocal": use_nonlocal,
                "compute_stress": compute_stress,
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


def _run(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def test_step11_total_force_matches_energy_fd_with_nonlocal() -> None:
    base = [0.25, 0.25, 0.25]
    a_bohr = 5.43 * ANG_TO_BOHR
    delta_bohr = 1e-3
    delta_frac = [-delta_bohr / a_bohr, delta_bohr / a_bohr, delta_bohr / a_bohr]

    out0 = _run(_si_request(base, compute_stress=False))
    f_model = out0["output"]["forces_ev_per_a"][1][0] / FORCE_HA_PER_BOHR_TO_EV_PER_ANG

    plus = [base[i] + delta_frac[i] for i in range(3)]
    minus = [base[i] - delta_frac[i] for i in range(3)]
    e_plus = _run(_si_request(plus, compute_stress=False))["output"]["energy_components_ha"]["e_total_path1"]
    e_minus = _run(_si_request(minus, compute_stress=False))["output"]["energy_components_ha"]["e_total_path1"]
    f_fd = -(e_plus - e_minus) / (2.0 * delta_bohr)

    assert math.isfinite(f_model)
    assert f_model == pytest.approx(f_fd, abs=5e-5)


def test_step11_total_stress_matches_energy_strain_fd() -> None:
    base = _si_request([0.25, 0.25, 0.25], compute_stress=True)
    out = _run(base)
    stress_kbar = out["output"]["stress_kbar"]
    sigma_xx_model = stress_kbar[0][0]

    delta = 1e-3
    a = 5.43
    lattice0 = [[0.0, a / 2.0, a / 2.0], [a / 2.0, 0.0, a / 2.0], [a / 2.0, a / 2.0, 0.0]]

    def strain_lattice(sign: float) -> list[list[float]]:
        lat = [[x for x in row] for row in lattice0]
        for col in range(3):
            lat[0][col] = lattice0[0][col] * (1.0 + sign * delta)
        return lat

    req_plus = _si_request([0.25, 0.25, 0.25], compute_stress=False)
    req_minus = _si_request([0.25, 0.25, 0.25], compute_stress=False)
    req_plus["input"]["structure"]["lattice"] = strain_lattice(+1.0)
    req_minus["input"]["structure"]["lattice"] = strain_lattice(-1.0)
    e_plus = _run(req_plus)["output"]["energy_components_ha"]["e_total_path1"]
    e_minus = _run(req_minus)["output"]["energy_components_ha"]["e_total_path1"]

    # Primitive fcc volume a^3/4 (Bohr^3).
    a_bohr = a * ANG_TO_BOHR
    volume = (a_bohr**3) / 4.0
    sigma_xx_fd_ha_per_bohr3 = (e_plus - e_minus) / (2.0 * delta * volume)
    sigma_xx_fd_kbar = sigma_xx_fd_ha_per_bohr3 * 29421.02648438959

    assert math.isfinite(sigma_xx_model)
    assert abs(sigma_xx_model - sigma_xx_fd_kbar) < 0.5


def test_step11_nonlocal_stress_component_is_reported_and_toggleable() -> None:
    with_nl = _run(_si_request([0.25, 0.25, 0.25], compute_stress=True, use_nonlocal=True))
    sigma_nl = with_nl["output"]["stress_components_kbar"]["nonlocal"]
    assert len(sigma_nl) == 3 and all(len(row) == 3 for row in sigma_nl)
    for i in range(3):
        for j in range(3):
            assert math.isfinite(sigma_nl[i][j])
            assert sigma_nl[i][j] == pytest.approx(sigma_nl[j][i], abs=1e-9)
    assert max(abs(sigma_nl[i][j]) for i in range(3) for j in range(3)) > 1e-6

    without_nl = _run(_si_request([0.25, 0.25, 0.25], compute_stress=True, use_nonlocal=False))
    sigma_nl_off = without_nl["output"]["stress_components_kbar"]["nonlocal"]
    assert max(abs(sigma_nl_off[i][j]) for i in range(3) for j in range(3)) < 1e-12
