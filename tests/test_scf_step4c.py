from __future__ import annotations

from pathlib import Path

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
H_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "H.upf"


def test_scf_gamma_local_pseudo_single_species_smoke() -> None:
    result = materialdft_cpp_core.test_scf_gamma_local_pseudo_single_species(
        str(H_UPF),
        SC_LATTICE,
        [[0.0, 0.0, 0.0]],
        6.0 * 27.211386245988,
        2,
        max_iter=8,
        rho_tol_inf=1e-8,
        mix_beta=0.4,
        use_lda_xc=False,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["element"] == "H"
    assert result["n_atoms"] == 1
    assert result["n_pw"] > 0
    assert result["v_ext_min_ha"] < result["v_ext_max_ha"]
    assert result["iterations"] >= 1
    assert result["residual_inf"] >= 0.0
    assert len(result["eigenvalues_ha_head"]) > 0
    assert result["electron_count"] == pytest.approx(2.0, abs=1e-8)


def test_scf_gamma_local_pseudo_translation_invariance_first_iter() -> None:
    ecut_ev = 6.0 * 27.211386245988
    base = materialdft_cpp_core.test_scf_gamma_local_pseudo_single_species(
        str(H_UPF),
        SC_LATTICE,
        [[0.0, 0.0, 0.0]],
        ecut_ev,
        2,
        max_iter=1,
        rho_tol_inf=1e-12,
        mix_beta=0.5,
        use_lda_xc=False,
    )
    if not base["available"]:
        pytest.skip(base.get("reason", "LAPACK disabled at build time"))

    shifted = materialdft_cpp_core.test_scf_gamma_local_pseudo_single_species(
        str(H_UPF),
        SC_LATTICE,
        [[0.31, 0.17, 0.23]],
        ecut_ev,
        2,
        max_iter=1,
        rho_tol_inf=1e-12,
        mix_beta=0.5,
        use_lda_xc=False,
    )

    assert shifted["eigenvalues_ha_head"][0] == pytest.approx(
        base["eigenvalues_ha_head"][0], abs=1e-9
    )


def test_scf_gamma_local_pseudo_anderson_mixing_is_exercised() -> None:
    ecut_ev = 6.0 * 27.211386245988
    result = materialdft_cpp_core.test_scf_gamma_local_pseudo_single_species(
        str(H_UPF),
        SC_LATTICE,
        [[0.0, 0.0, 0.0]],
        ecut_ev,
        2,
        max_iter=8,
        rho_tol_inf=1e-12,
        mix_beta=0.4,
        use_lda_xc=False,
        use_anderson=True,
        anderson_memory=4,
        anderson_regularization=1e-10,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["mixing_scheme"] == "anderson"
    assert result["anderson_steps"] >= 1
    assert result["electron_count"] == pytest.approx(2.0, abs=1e-8)
