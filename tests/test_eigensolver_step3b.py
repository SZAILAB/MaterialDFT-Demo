from __future__ import annotations

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


BOHR_TO_ANG = 0.529177210903
HA_TO_EV = 27.211386245988
SC_A_ANG = 10.0 * BOHR_TO_ANG
SC_LATTICE = [
    [SC_A_ANG, 0.0, 0.0],
    [0.0, SC_A_ANG, 0.0],
    [0.0, 0.0, SC_A_ANG],
]


def test_eigensolver_free_electron_spectrum_matches_kinetic() -> None:
    ecut_ev = 6.0 * 27.211386245988
    result = materialdft_cpp_core.test_eigensolver_free_electron(SC_LATTICE, ecut_ev, 12)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["n_pw"] > 0
    assert result["n_compared"] == 12
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-10


def test_eigensolver_davidson_matches_dense_reference() -> None:
    result = materialdft_cpp_core.test_eigensolver_davidson_vs_dense(n=48, n_roots=12, seed=11)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["converged"] is True
    assert result["converged_roots"] == 12
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-9


def test_eigensolver_generalized_davidson_matches_dense_reference() -> None:
    result = materialdft_cpp_core.test_eigensolver_generalized_davidson_vs_dense(
        n=48, n_roots=12, seed=19
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["converged"] is True
    assert result["converged_roots"] == 12
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-9
    assert result["max_generalized_residual_norm"] < 1e-8
    assert result["max_s_orthonormality_err"] < 1e-8


def test_matfree_generalized_davidson_matches_dense_reference() -> None:
    result = materialdft_cpp_core.test_matfree_generalized_davidson_vs_dense(
        n=48, n_roots=12, seed=23
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["converged"] is True
    assert result["method"] == "generalized_davidson"
    assert result["passed"] is True
    assert result["max_abs_err"] < 1e-8
    assert result["max_generalized_residual_norm"] < 1e-8
    assert result["max_s_orthonormality_err"] < 1e-8


def test_vasp_blocked_generalized_initial_subspaces_are_s_orthonormalized() -> None:
    result = materialdft_cpp_core.test_vasp_blocked_generalized_initial_subspace(
        n=16, n_roots=4, seed=31
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["supplied_raw_s_orthonormality_err"] > 1e-4
    assert result["generated_raw_s_orthonormality_err"] > 1e-4
    assert result["supplied_prepared_vector_count"] == 4
    assert result["generated_prepared_vector_count"] == 4
    assert result["supplied_used_supplied_subspace"] is True
    assert result["generated_used_supplied_subspace"] is False
    assert result["supplied_prepared_s_orthonormality_err"] < 1e-8
    assert result["generated_prepared_s_orthonormality_err"] < 1e-8
    assert result["passed"] is True


def test_vasp_blocked_davidson_preconditioned_residual_correction() -> None:
    result = materialdft_cpp_core.test_vasp_blocked_davidson_correction_vector_surface(n=12)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["max_residual_err"] < 1e-14
    assert result["max_correction_err"] < 1e-14
    assert result["residual_norm"] == pytest.approx(
        result["expected_residual_norm"], abs=1e-14
    )
    assert result["correction_norm"] == pytest.approx(
        result["expected_correction_norm"], abs=1e-14
    )
    assert result["passed"] is True


def test_kpoint_scf_exports_end_of_step_raw_spectrum_surface() -> None:
    result = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        6.0 * HA_TO_EV,
        2,
        [2, 2, 2],
        [0.0, 0.0, 0.0],
        10,
        1e-8,
        0.5,
        0.0,
        False,
        False,
        5,
        1e-10,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    rows = result["end_of_step_raw_spectrum_rows"]
    assert rows
    assert len(rows) == result["n_kpoints"] * result["n_bands"]
    assert "raw_occupations_by_k" in result
    first = rows[0]
    assert set(first) == {"isp", "kpoint", "band", "celtot_real", "celtot_imag", "fertot"}


def test_kpoint_scf_constant_external_potential_uses_hartree_units() -> None:
    baseline = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        6.0 * HA_TO_EV,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        1,
        1e-12,
        0.5,
        0.0,
        False,
        False,
        5,
        1e-10,
    )
    shifted = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        6.0 * HA_TO_EV,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        1,
        1e-12,
        0.5,
        0.25,
        False,
        False,
        5,
        1e-10,
    )
    if not baseline["available"] or not shifted["available"]:
        pytest.skip("LAPACK disabled at build time")

    base_rows = baseline["end_of_step_raw_spectrum_rows"]
    shifted_rows = shifted["end_of_step_raw_spectrum_rows"]
    assert base_rows
    assert len(base_rows) == len(shifted_rows)
    for base_row, shifted_row in zip(base_rows, shifted_rows):
        assert shifted_row["celtot_real"] - base_row["celtot_real"] == pytest.approx(
            0.25 * HA_TO_EV,
            abs=1e-4,
        )
