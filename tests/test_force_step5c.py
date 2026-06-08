from __future__ import annotations

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


BOHR_TO_ANG = 0.529177210903
SC_A_ANG = 10.0 * BOHR_TO_ANG
SC_LATTICE = [
    [SC_A_ANG, 0.0, 0.0],
    [0.0, SC_A_ANG, 0.0],
    [0.0, 0.0, SC_A_ANG],
]


def _request(second_atom_frac: list[float]) -> dict:
    return {
        "case_id": "cpp_core_force_step5c",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": SC_LATTICE,
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": second_atom_frac},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * 27.211386245988,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "ismear": 0,
                "nelm": 30,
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


def _run(second_atom_frac: list[float]) -> dict:
    out = materialdft_cpp_core.execute_case(_request(second_atom_frac))
    assert out["output"]["status"] == "ok", out
    return out


def test_step5c_force_matches_finite_difference_on_small_cell() -> None:
    base_pos = [0.3, 0.2, 0.1]
    delta_frac = 1e-3

    base = _run(base_pos)
    f0 = base["output"]["forces_ev_per_a"][0]
    f1 = base["output"]["forces_ev_per_a"][1]
    for i in range(3):
        assert f0[i] == pytest.approx(-f1[i], abs=1e-8)

    plus_pos = base_pos.copy()
    plus_pos[0] += delta_frac
    minus_pos = base_pos.copy()
    minus_pos[0] -= delta_frac

    e_plus = _run(plus_pos)["output"]["energy_sigma0_ev"]
    e_minus = _run(minus_pos)["output"]["energy_sigma0_ev"]
    delta_x_ang = delta_frac * SC_A_ANG
    fx_fd = -(e_plus - e_minus) / (2.0 * delta_x_ang)

    fx_model = f1[0]
    assert fx_model == pytest.approx(fx_fd, rel=5e-3, abs=5e-5)


def test_step5c_stress_is_reported_as_explicitly_unsupported() -> None:
    out = _run([0.3, 0.2, 0.1])
    output = out["output"]
    warnings = output.get("warnings", [])

    assert "stress_kbar" not in output
    assert any("stress calculation is not implemented" in w for w in warnings)
    assert out["diagnostics"]["stress"]["available"] is False
    assert out["diagnostics"]["stress"]["reason"] == "not_implemented"
