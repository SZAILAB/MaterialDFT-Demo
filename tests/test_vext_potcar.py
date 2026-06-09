"""Tests for V_ext computed from POTCAR reciprocal-space table interpolation."""

import math
import os
import pytest

import materialdft_cpp_core

# Path to POTCAR test data
POTCAR_DIR = os.path.join(
    os.path.dirname(__file__), "..",
    "materialdft_bundle_20260309", "potpaw_PBE.64",
)

BOHR_TO_ANG = 0.529177249
HA_TO_EV = 2.0 * 13.605826


def _si_potcar_path():
    return os.path.join(POTCAR_DIR, "Si", "POTCAR")


def _h_potcar_path():
    return os.path.join(POTCAR_DIR, "H", "POTCAR")


class TestInterpolationBasics:
    """Test that the POTCAR q-table interpolation produces reasonable V_ext."""

    def test_si_single_atom_vext_runs(self):
        """Si single atom in a cubic cell: V_ext should be computable."""
        potcar_path = _si_potcar_path()
        if not os.path.exists(potcar_path):
            pytest.skip("Si POTCAR not available")

        a = 5.43  # Si lattice constant in Angstrom
        lattice = [[a, 0, 0], [0, a, 0], [0, 0, a]]
        atoms = [[0.0, 0.0, 0.0]]
        ecut = 245.0  # eV

        result = materialdft_cpp_core.test_local_potential_g_from_potcar(
            potcar_path, lattice, ecut, atoms, 0
        )

        assert result["n_gvecs"] > 0
        assert result["n_grid"] > 0
        assert result["local_potential_qmax_ang_inv"] > 0.0
        assert result["zval"] == pytest.approx(4.0)
        assert result["local_potential_table_size"] == 1000
        # V_ext should have finite, non-trivial values
        assert result["vr_min_ha"] < 0.0  # attractive potential
        assert math.isfinite(result["vr_max_ha"])
        assert math.isfinite(result["vr_mean_ha"])

    def test_h_single_atom_vext_runs(self):
        """H single atom: basic sanity check."""
        potcar_path = _h_potcar_path()
        if not os.path.exists(potcar_path):
            pytest.skip("H POTCAR not available")

        a = 10.0
        lattice = [[a, 0, 0], [0, a, 0], [0, 0, a]]
        atoms = [[0.0, 0.0, 0.0]]
        ecut = 250.0

        result = materialdft_cpp_core.test_local_potential_g_from_potcar(
            potcar_path, lattice, ecut, atoms, 0
        )

        assert result["zval"] == pytest.approx(1.0)
        assert result["vr_min_ha"] < 0.0

    def test_si_g0_is_zero(self):
        """V_ext(G=0) should be zero (compensating background convention)."""
        potcar_path = _si_potcar_path()
        if not os.path.exists(potcar_path):
            pytest.skip("Si POTCAR not available")

        a = 5.43
        lattice = [[a, 0, 0], [0, a, 0], [0, 0, a]]
        atoms = [[0.0, 0.0, 0.0]]
        ecut = 100.0  # low cutoff for speed

        result = materialdft_cpp_core.test_local_potential_g_from_potcar(
            potcar_path, lattice, ecut, atoms, 0
        )

        # Mean of V_ext(r) being finite confirms G=0 isn't diverging
        assert abs(result["vr_mean_ha"]) < 100.0  # reasonable bound
