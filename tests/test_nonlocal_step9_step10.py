from __future__ import annotations

import math
from pathlib import Path

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15"


def _run_case(*, element: str, lattice: list[list[float]], atoms: list[list[float]], settings: dict) -> dict:
    req = {
        "case_id": "step9_10_nonlocal",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": lattice,
                "coordinate_mode": "Direct",
                "atoms": [{"element": element, "position": p} for p in atoms],
            },
            "settings": {"ediff": 1e-6, **settings},
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def test_step9_upf_nonlocal_parser_si_and_h() -> None:
    si_upf = DATA_ROOT / "Si.upf"
    h_upf = DATA_ROOT / "H.upf"
    si = materialdft_cpp_core.test_upf_parse(str(si_upf))
    h = materialdft_cpp_core.test_upf_parse(str(h_upf))

    si_beta_count = sum(1 for line in si_upf.read_text().splitlines() if "<PP_BETA." in line)
    h_beta_count = sum(1 for line in h_upf.read_text().splitlines() if "<PP_BETA." in line)
    assert si["n_projectors"] == si_beta_count
    assert h["n_projectors"] == h_beta_count

    assert si["dij_symmetric"] is True
    assert h["dij_symmetric"] is True
    assert set(si["projector_l"]) == {0, 1}
    assert set(h["projector_l"]) == {0}


def test_step10_nonlocal_energy_is_finite_and_changes_si_total_energy() -> None:
    a = 5.43
    lattice = [[0.0, a / 2.0, a / 2.0], [a / 2.0, 0.0, a / 2.0], [a / 2.0, a / 2.0, 0.0]]
    atoms = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    base_settings = {
        "xc": "NONE",
        "encut_ev": 10.0 * HA_TO_EV,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
        "nelm": 80,
        "mix_beta": 0.2,
        "rho_tol_inf": 0.05,
        "sigma_ha": 1e-3,
    }

    local = _run_case(
        element="Si",
        lattice=lattice,
        atoms=atoms,
        settings=base_settings,
    )
    nl_out = _run_case(
        element="Si",
        lattice=lattice,
        atoms=atoms,
        settings={**base_settings, "use_nonlocal": True},
    )
    comp = nl_out["output"]["energy_components_ha"]
    e_local = local["output"]["energy_components_ha"]["e_total_path1"]
    e_nonlocal = comp["e_total_path1"]
    delta_per_atom = abs(e_nonlocal - e_local) / 2.0

    assert math.isfinite(comp["e_nonlocal"])
    assert abs(comp["e_nonlocal"]) > 1e-6
    assert delta_per_atom > 0.1


def test_step10_potcar_projector_lagrange_surface_reproduces_cubic() -> None:
    out = materialdft_cpp_core.test_potcar_projector_cubic_lagrange_surface()
    assert out["helper_value_max_abs_err"] < 1e-12
    assert out["helper_derivative_max_abs_err"] < 1e-12
    assert out["dispatch_value_max_abs_err"] < 1e-12
    assert out["dispatch_derivative_max_abs_err"] < 1e-12
    assert out["uniform_grid_accepted"] is True
    assert out["uniform_dq_bohr_inv"] == pytest.approx(0.4)
    assert out["perturbed_grid_rejected"] is True


def test_step10_potcar_projector_tables_use_generic_q_grid_interpolation() -> None:
    beta_q = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    l = 1
    dq = 0.2
    q_samples = [0.0, 0.25 * dq, 1.5 * dq, 3.0 * dq]

    def lagrange(q: float, idx: tuple[int, int, int, int]) -> float:
        value = 0.0
        for i in idx:
            x_i = dq * i
            basis = 1.0
            for j in idx:
                if i == j:
                    continue
                basis *= (q - dq * j) / (x_i - dq * j)
            value += beta_q[i] * basis
        return value

    def expected(q: float) -> float:
        if q <= dq:
            return lagrange(q, (0, 1, 2, 3))
        if q >= dq * (len(beta_q) - 2):
            return lagrange(q, (2, 3, 4, 5))
        hi_mid = math.ceil(q / dq)
        return lagrange(q, (hi_mid - 2, hi_mid - 1, hi_mid, hi_mid + 1))

    out = materialdft_cpp_core.test_nonlocal_potcar_projector_interpolation(
        beta_q=beta_q,
        l=l,
        dq_bohr_inv=dq,
        q_samples_bohr_inv=q_samples,
    )
    assert out["potcar_values"] == pytest.approx([expected(q) for q in q_samples], abs=1e-12)
    assert out["generic_values"] == pytest.approx(out["potcar_values"], abs=1e-12)


def test_step10_nonlocal_h2_box_energy_is_finite() -> None:
    a_ang = 10.0 * BOHR_TO_ANG
    out = _run_case(
        element="H",
        lattice=[[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
        atoms=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        settings={
            "xc": "NONE",
            "encut_ev": 6.0 * HA_TO_EV,
            "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
            "nelm": 80,
            "mix_beta": 0.3,
            "rho_tol_inf": 1e-6,
            "sigma_ha": 1e-3,
            "use_nonlocal": True,
        },
    )
    comp = out["output"]["energy_components_ha"]
    assert math.isfinite(comp["e_total_path1"])
    assert math.isfinite(comp["e_nonlocal"])


def test_step10_nonlocal_h_atom_odd_electron_is_supported() -> None:
    a_ang = 10.0 * BOHR_TO_ANG
    out = _run_case(
        element="H",
        lattice=[[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
        atoms=[[0.0, 0.0, 0.0]],
        settings={
            "xc": "LDA",
            "encut_ev": 6.0 * HA_TO_EV,
            "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
            "nelm": 120,
            "mix_beta": 0.3,
            "rho_tol_inf": 1e-7,
            "sigma_ha": 1e-3,
            "use_nonlocal": True,
        },
    )
    comp = out["output"]["energy_components_ha"]
    assert math.isfinite(comp["e_total_path1"])
    assert math.isfinite(comp["e_nonlocal"])
    assert abs(comp["e_nonlocal"]) > 1e-8
