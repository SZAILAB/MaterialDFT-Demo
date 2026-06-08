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


def _run_case(*, element: str, lattice: list[list[float]], atoms: list[list[float]], settings: dict) -> dict:
    req = {
        "case_id": "step8_energy_closure",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": lattice,
                "coordinate_mode": "Direct",
                "atoms": [{"element": element, "position": p} for p in atoms],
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
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def test_step8_energy_closure_local_path_is_exact() -> None:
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
        },
    )
    comp = out["output"]["energy_components_ha"]
    assert math.isfinite(comp["e_total_path1"])
    assert math.isfinite(comp["e_total_path2"])
    assert abs(comp["e_closure_diff"]) < 1e-6
    assert comp["e_total_path1"] == pytest.approx(comp["e_total_path2"], abs=1e-6)


def test_step8_energy_closure_nonlocal_path_is_exact() -> None:
    a_ang = 10.0 * BOHR_TO_ANG
    out = _run_case(
        element="H",
        lattice=[[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
        atoms=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        settings={
            "xc": "NONE",
            "encut_ev": 6.0 * HA_TO_EV,
            "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
            "nelm": 120,
            "mix_beta": 0.3,
            "rho_tol_inf": 1e-7,
            "use_nonlocal": True,
        },
    )
    comp = out["output"]["energy_components_ha"]
    assert math.isfinite(comp["e_nonlocal"])
    assert abs(comp["e_nonlocal"]) > 1e-6
    assert abs(comp["e_closure_diff"]) < 1e-8
    assert comp["e_total_path1"] == pytest.approx(comp["e_total_path2"], abs=1e-8)
