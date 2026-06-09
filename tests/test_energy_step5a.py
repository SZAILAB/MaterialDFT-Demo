from __future__ import annotations

import math
from pathlib import Path

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


BOHR_TO_ANG = 0.529177210903
HA_TO_EV = 27.211652
SC_A_ANG = 10.0 * BOHR_TO_ANG
SC_LATTICE = [
    [SC_A_ANG, 0.0, 0.0],
    [0.0, SC_A_ANG, 0.0],
    [0.0, 0.0, SC_A_ANG],
]
H_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "H.upf"


def _run_local_pseudo_scf(*, use_lda_xc: bool) -> dict:
    return materialdft_cpp_core.test_scf_gamma_local_pseudo_single_species(
        str(H_UPF),
        SC_LATTICE,
        [[0.0, 0.0, 0.0]],
        6.0 * 27.211386245988,
        2,
        max_iter=8,
        rho_tol_inf=1e-8,
        mix_beta=0.4,
        use_lda_xc=use_lda_xc,
    )


def test_step5a_energy_components_are_finite_and_total_is_consistent() -> None:
    result = _run_local_pseudo_scf(use_lda_xc=False)
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    components = (
        result["e_kin_ha"],
        result["e_ext_ev"] / HA_TO_EV,    # e_ext_ev is in eV; convert to Ha
        result["e_hartree_ev"] / HA_TO_EV, # e_hartree_ev is in eV; convert to Ha
        result["e_xc_ha"],
    )
    assert all(math.isfinite(value) for value in components)
    assert math.isfinite(result["e_total_ha"])
    assert result["e_total_ha"] == pytest.approx(sum(components), abs=1e-10)
    assert result["e_xc_ha"] == pytest.approx(0.0, abs=1e-12)


def test_step5a_energy_total_changes_when_lda_xc_is_enabled() -> None:
    no_xc = _run_local_pseudo_scf(use_lda_xc=False)
    if not no_xc["available"]:
        pytest.skip(no_xc.get("reason", "LAPACK disabled at build time"))
    if not no_xc["libxc_available"]:
        pytest.skip("Libxc disabled at build time")

    with_xc = _run_local_pseudo_scf(use_lda_xc=True)

    assert with_xc["xc_used"] is True
    assert with_xc["e_total_ha"] != pytest.approx(no_xc["e_total_ha"], abs=1e-6)

