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


def test_scf_gamma_hartree_two_electrons_converges_and_preserves_charge() -> None:
    ecut_ev = 6.0 * 27.211386245988
    result = materialdft_cpp_core.test_scf_gamma_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        max_iter=8,
        rho_tol_inf=1e-12,
        mix_beta=0.5,
        v_ext_const_ha=0.0,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["n_pw"] > 0
    assert result["converged"] is True
    assert result["iterations"] == 1
    assert result["residual_inf"] < 1e-12
    assert result["electron_count"] == pytest.approx(2.0, abs=1e-10)
    assert result["occupations"][0] == pytest.approx(2.0)
    assert result["eigensolver"] in {
        "dense_lapack",
        "davidson",
        "dense_lapack_davidson_fallback",
        "davidson_matfree",
        "rmm_diis",
        "rmm_diis_matfree",
        "dense_lapack_rmm_fallback",
    }


def test_scf_gamma_hartree_constant_potential_shifts_eigenvalues() -> None:
    ecut_ev = 6.0 * 27.211386245988
    base = materialdft_cpp_core.test_scf_gamma_hartree(SC_LATTICE, ecut_ev, 2)
    if not base["available"]:
        pytest.skip(base.get("reason", "LAPACK disabled at build time"))

    shift = 0.2
    shifted = materialdft_cpp_core.test_scf_gamma_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        v_ext_const_ha=shift,
    )
    assert shifted["converged"] is True
    assert shifted["eigenvalues_ha_head"][0] - base["eigenvalues_ha_head"][0] == pytest.approx(
        shift, abs=1e-10
    )


def test_scf_gamma_hartree_rejects_electron_count_beyond_closed_shell_capacity() -> None:
    ecut_ev = 2.0 * 27.211386245988
    probe = materialdft_cpp_core.test_scf_gamma_hartree(SC_LATTICE, ecut_ev, 2)
    if not probe["available"]:
        pytest.skip(probe.get("reason", "LAPACK disabled at build time"))

    pw = materialdft_cpp_core.test_pw_basis(SC_LATTICE, ecut_ev)
    too_many = 2 * int(pw["n_pw"]) + 1

    with pytest.raises(Exception):
        materialdft_cpp_core.test_scf_gamma_hartree(
            SC_LATTICE,
            ecut_ev,
            too_many,
        )


def test_scf_gamma_hartree_rejects_odd_electron_count_for_closed_shell() -> None:
    ecut_ev = 6.0 * 27.211386245988
    probe = materialdft_cpp_core.test_scf_gamma_hartree(SC_LATTICE, ecut_ev, 2)
    if not probe["available"]:
        pytest.skip(probe.get("reason", "LAPACK disabled at build time"))

    with pytest.raises(Exception):
        materialdft_cpp_core.test_scf_gamma_hartree(
            SC_LATTICE,
            ecut_ev,
            3,
        )


def test_scf_gamma_hartree_with_lda_xc_reports_functional_when_enabled() -> None:
    ecut_ev = 6.0 * 27.211386245988
    probe = materialdft_cpp_core.test_scf_gamma_hartree(SC_LATTICE, ecut_ev, 2)
    if not probe["available"]:
        pytest.skip(probe.get("reason", "LAPACK disabled at build time"))
    if not probe["libxc_available"]:
        pytest.skip("Libxc disabled at build time")

    result_no_xc = materialdft_cpp_core.test_scf_gamma_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        use_lda_xc=False,
    )
    result = materialdft_cpp_core.test_scf_gamma_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        use_lda_xc=True,
    )
    assert result_no_xc["converged"] is True
    assert result["converged"] is True
    assert result["xc_used"] is True
    assert result["xc_functional"].startswith("LDA_X+")
    assert result["eigenvalues_ha_head"][0] < result_no_xc["eigenvalues_ha_head"][0]


def test_scf_gamma_hartree_rejects_lda_xc_request_when_libxc_unavailable() -> None:
    ecut_ev = 6.0 * 27.211386245988
    probe = materialdft_cpp_core.test_scf_gamma_hartree(SC_LATTICE, ecut_ev, 2)
    if not probe["available"]:
        pytest.skip(probe.get("reason", "LAPACK disabled at build time"))
    if probe["libxc_available"]:
        pytest.skip("Libxc enabled in this build; unavailable-path test not applicable")

    with pytest.raises(Exception):
        materialdft_cpp_core.test_scf_gamma_hartree(
            SC_LATTICE,
            ecut_ev,
            2,
            use_lda_xc=True,
        )


def test_scf_gamma_hartree_rejects_invalid_anderson_memory() -> None:
    ecut_ev = 6.0 * 27.211386245988
    probe = materialdft_cpp_core.test_scf_gamma_hartree(SC_LATTICE, ecut_ev, 2)
    if not probe["available"]:
        pytest.skip(probe.get("reason", "LAPACK disabled at build time"))

    with pytest.raises(Exception):
        materialdft_cpp_core.test_scf_gamma_hartree(
            SC_LATTICE,
            ecut_ev,
            2,
            use_anderson=True,
            anderson_memory=0,
        )
