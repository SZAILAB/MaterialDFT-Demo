from __future__ import annotations

import math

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


def test_step6_scf_kpoints_reduces_to_gamma_for_1x1x1() -> None:
    ecut_ev = 6.0 * 27.211386245988
    gamma = materialdft_cpp_core.test_scf_gamma_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        max_iter=8,
        rho_tol_inf=1e-12,
        mix_beta=0.5,
        v_ext_const_ha=0.0,
    )
    if not gamma["available"]:
        pytest.skip(gamma.get("reason", "LAPACK disabled at build time"))

    kscf = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        [1, 1, 1],
        [0.0, 0.0, 0.0],
        max_iter=8,
        rho_tol_inf=1e-12,
        mix_beta=0.5,
        v_ext_const_ha=0.0,
    )

    assert kscf["n_kpoints"] == 1
    assert kscf["kpoint_has_gamma"] is True
    assert kscf["kpoint_weight_sum"] == pytest.approx(1.0, abs=1e-12)
    assert kscf["converged"] is True
    assert kscf["electron_count"] == pytest.approx(2.0, abs=1e-10)

    assert kscf["e_kin_ha"] == pytest.approx(gamma["e_kin_ha"], abs=1e-10)
    assert kscf["e_ext_ev"] == pytest.approx(gamma["e_ext_ev"], abs=1e-10)
    assert kscf["e_hartree_ev"] == pytest.approx(gamma["e_hartree_ev"], abs=1e-10)
    assert kscf["e_xc_ha"] == pytest.approx(gamma["e_xc_ha"], abs=1e-10)
    assert kscf["e_total_ha"] == pytest.approx(gamma["e_total_ha"], abs=1e-10)


def test_step6_scf_kpoints_multik_charge_and_weights() -> None:
    ecut_ev = 6.0 * 27.211386245988
    result = materialdft_cpp_core.test_scf_kpoints_hartree(
        SC_LATTICE,
        ecut_ev,
        2,
        [2, 1, 1],
        [0.0, 0.0, 0.0],
        max_iter=10,
        rho_tol_inf=1e-10,
        mix_beta=0.5,
        v_ext_const_ha=0.0,
    )
    if not result["available"]:
        pytest.skip(result.get("reason", "LAPACK disabled at build time"))

    assert result["n_kpoints"] == 2
    assert result["kpoint_has_gamma"] is False
    assert result["kpoint_weight_sum"] == pytest.approx(1.0, abs=1e-12)
    assert result["converged"] is True
    assert result["iterations"] >= 1
    assert result["electron_count"] == pytest.approx(2.0, abs=1e-8)

    components = (
        result["e_kin_ha"],
        result["e_ext_ev"] / HA_TO_EV,    # e_ext_ev is in eV; convert to Ha
        result["e_hartree_ev"] / HA_TO_EV, # e_hartree_ev is in eV; convert to Ha
        result["e_xc_ha"],
    )
    assert all(math.isfinite(value) for value in components)
    assert result["e_total_ha"] == pytest.approx(sum(components), abs=1e-10)
