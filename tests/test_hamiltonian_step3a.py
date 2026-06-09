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


def _probe_gvecs() -> list[list[int]]:
    ecut_ev = 8.0 * 27.211386245988
    pw = materialdft_cpp_core.test_pw_basis(SC_LATTICE, ecut_ev)
    sample = pw["gvecs_sample"]
    assert len(sample) >= 3
    return [[int(g[0]), int(g[1]), int(g[2])] for g in sample[:3]]


def test_hamiltonian_t_local_reduces_to_kinetic_when_v0_is_zero() -> None:
    ecut_ev = 8.0 * 27.211386245988
    probes = _probe_gvecs()
    result = materialdft_cpp_core.test_hamiltonian_t_local_constant_diag(
        SC_LATTICE,
        ecut_ev,
        0.0,
        probes,
    )
    assert result["n_probes"] == len(probes)
    assert result["passed"] is True
    assert result["max_error"] < 1e-10


def test_hamiltonian_t_local_constant_shift_keeps_diagonal_form() -> None:
    ecut_ev = 8.0 * 27.211386245988
    probes = _probe_gvecs()
    result = materialdft_cpp_core.test_hamiltonian_t_local_constant_diag(
        SC_LATTICE,
        ecut_ev,
        0.125,
        probes,
    )
    assert result["n_probes"] == len(probes)
    assert result["passed"] is True
    assert result["max_error"] < 1e-10

