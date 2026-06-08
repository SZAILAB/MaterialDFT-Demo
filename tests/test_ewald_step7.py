from __future__ import annotations

import math

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


BOHR_TO_ANG = 0.529177210903
Madelung_NaCl = 1.747564594633182


def _fcc_lattice_ang(a_bohr: float) -> list[list[float]]:
    a_ang = a_bohr * BOHR_TO_ANG
    return [
        [0.0, a_ang / 2.0, a_ang / 2.0],
        [a_ang / 2.0, 0.0, a_ang / 2.0],
        [a_ang / 2.0, a_ang / 2.0, 0.0],
    ]


def test_step7_ewald_energy_matches_nacl_madelung_constant() -> None:
    a_bohr = 10.0
    out = materialdft_cpp_core.test_ewald_ion_ion(
        _fcc_lattice_ang(a_bohr),
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        [1.0, -1.0],
        compute_stress=False,
    )
    # Primitive fcc NaCl cell with one +1/-1 pair: E = -2*M/a (Ha).
    expected = -2.0 * Madelung_NaCl / a_bohr
    assert out["energy_ha"] == pytest.approx(expected, abs=1e-6)


def test_step7_ewald_force_matches_finite_difference() -> None:
    a_bohr = 9.5
    lattice = _fcc_lattice_ang(a_bohr)
    base = [0.22, 0.31, 0.17]
    delta = 1e-3

    def run(atom2: list[float]) -> dict:
        return materialdft_cpp_core.test_ewald_ion_ion(
            lattice,
            [[0.0, 0.0, 0.0], atom2],
            [1.0, -1.0],
            compute_stress=False,
        )

    out0 = run(base)
    fx = out0["forces_ha_per_bohr"][1][0]
    plus = base.copy()
    minus = base.copy()
    # Displace atom 2 along x by +/- 0.001 Bohr in Cartesian coordinates.
    plus[0] += -delta / a_bohr
    plus[1] += delta / a_bohr
    plus[2] += delta / a_bohr
    minus[0] -= -delta / a_bohr
    minus[1] -= delta / a_bohr
    minus[2] -= delta / a_bohr
    e_plus = run(plus)["energy_ha"]
    e_minus = run(minus)["energy_ha"]
    fx_fd = -(e_plus - e_minus) / (2.0 * delta)
    assert fx == pytest.approx(fx_fd, abs=1e-6)


def test_step7_ewald_stress_matches_energy_strain_fd() -> None:
    a_bohr = 10.5
    lattice = _fcc_lattice_ang(a_bohr)
    atoms = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    charges = [1.0, -1.0]
    delta = 1e-3

    out = materialdft_cpp_core.test_ewald_ion_ion(
        lattice,
        atoms,
        charges,
        compute_stress=True,
    )
    sigma_xx = out["stress_ha_per_bohr3"][0][0]

    def strained_lattice(sign: float) -> list[list[float]]:
        strained = [[x for x in row] for row in lattice]
        # epsilon_xx: row 0 scaled by (1 +/- delta)
        for col in range(3):
            strained[0][col] = lattice[0][col] * (1.0 + sign * delta)
        return strained

    e_plus = materialdft_cpp_core.test_ewald_ion_ion(
        strained_lattice(+1.0),
        atoms,
        charges,
        compute_stress=False,
    )["energy_ha"]
    e_minus = materialdft_cpp_core.test_ewald_ion_ion(
        strained_lattice(-1.0),
        atoms,
        charges,
        compute_stress=False,
    )["energy_ha"]

    # Volume from fcc primitive cell: a^3 / 4.
    vol = (a_bohr**3) / 4.0
    sigma_fd = (e_plus - e_minus) / (2.0 * delta * vol)
    assert math.isfinite(sigma_xx)
    assert sigma_xx == pytest.approx(sigma_fd, abs=1e-6)

