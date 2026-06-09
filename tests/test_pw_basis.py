"""Tests for plane-wave basis, FFT round-trip, and lattice construction.

Validates the C++ core implementations of:
  - Lattice construction and reciprocal lattice orthogonality
  - Plane-wave G-vector enumeration with Ecut cutoff
  - FFT3D forward/backward round-trip precision
"""
from __future__ import annotations

import math

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)

# ---------------------------------------------------------------------------
# Si diamond lattice (a = 5.43 Angstrom, FCC conventional cell)
# ---------------------------------------------------------------------------
SI_A = 5.43  # Angstrom
SI_LATTICE = [
    [0.0,       SI_A / 2.0, SI_A / 2.0],
    [SI_A / 2.0, 0.0,       SI_A / 2.0],
    [SI_A / 2.0, SI_A / 2.0, 0.0],
]

# Simple cubic lattice (10 Bohr ≈ 5.29 Angstrom)
SC_A = 10.0 * 0.529177210903  # Angstrom
SC_LATTICE = [
    [SC_A, 0.0, 0.0],
    [0.0, SC_A, 0.0],
    [0.0, 0.0, SC_A],
]

AL_A = 4.0095
AL_LATTICE = [
    [AL_A, 0.0, 0.0],
    [0.0, AL_A, 0.0],
    [0.0, 0.0, AL_A],
]


class TestLattice:
    def test_si_volume(self) -> None:
        """Si FCC primitive cell volume should be a^3/4."""
        result = materialdft_cpp_core.test_lattice(SI_LATTICE)
        expected_vol = SI_A**3 / 4.0  # Angstrom^3
        assert abs(result["volume_ang3"] - expected_vol) / expected_vol < 1e-10

    def test_simple_cubic_volume(self) -> None:
        result = materialdft_cpp_core.test_lattice(SC_LATTICE)
        expected_vol = SC_A**3
        assert abs(result["volume_ang3"] - expected_vol) / expected_vol < 1e-10

    def test_reciprocal_lattice_orthogonality(self) -> None:
        """R^T . G = 2π I must hold to machine precision."""
        result = materialdft_cpp_core.test_lattice(SI_LATTICE)
        assert result["ortho_passed"] is True
        assert result["ortho_error"] < 1e-12

    def test_simple_cubic_orthogonality(self) -> None:
        result = materialdft_cpp_core.test_lattice(SC_LATTICE)
        assert result["ortho_passed"] is True
        assert result["ortho_error"] < 1e-12

    def test_singular_lattice_raises(self) -> None:
        """Singular lattice (det=0) must raise, not return nan/inf."""
        singular = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        with pytest.raises(Exception):
            materialdft_cpp_core.test_lattice(singular)

    def test_zero_lattice_raises(self) -> None:
        """All-zero lattice must raise."""
        zero = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        with pytest.raises(Exception):
            materialdft_cpp_core.test_lattice(zero)


class TestPlaneWaveBasis:
    def test_si_gvec_count_20ha(self) -> None:
        """Si at Ecut=20 Ha ≈ 544 eV: expect ~thousand G-vectors."""
        ecut_ev = 20.0 * 27.211386245988  # 20 Ha in eV
        result = materialdft_cpp_core.test_pw_basis(SI_LATTICE, ecut_ev)
        n_pw = result["n_pw"]
        # For Si FCC primitive cell at 20 Ha, expect roughly 1000-5000 G-vectors
        assert 500 < n_pw < 10000, f"n_pw={n_pw} out of expected range"

    def test_si_gvec_count_10ha(self) -> None:
        """Lower cutoff should give fewer G-vectors."""
        ecut_10 = 10.0 * 27.211386245988
        ecut_20 = 20.0 * 27.211386245988
        r10 = materialdft_cpp_core.test_pw_basis(SI_LATTICE, ecut_10)
        r20 = materialdft_cpp_core.test_pw_basis(SI_LATTICE, ecut_20)
        assert r10["n_pw"] < r20["n_pw"]

    def test_fft_grid_smooth(self) -> None:
        """Soft/fine FFT grid dimensions should be products of {2,3,5,7}."""
        ecut_ev = 20.0 * 27.211386245988
        result = materialdft_cpp_core.test_pw_basis(SI_LATTICE, ecut_ev)
        for grid_name in ("fft_size_soft", "fft_size_fine", "fft_size"):
            for dim in result[grid_name]:
                n = dim
                while n % 2 == 0:
                    n //= 2
                while n % 3 == 0:
                    n //= 3
                while n % 5 == 0:
                    n //= 5
                while n % 7 == 0:
                    n //= 7
                assert n == 1, f"{grid_name} dim {dim} is not a product of {{2,3,5,7}}"

    def test_al_dual_fft_grid_matches_vasp_style_sizes(self) -> None:
        result = materialdft_cpp_core.test_pw_basis(AL_LATTICE, 520.0)
        assert tuple(result["fft_size_soft"]) == (24, 24, 24)
        assert tuple(result["fft_size_fine"]) == (48, 48, 48)
        assert tuple(result["fft_size"]) == tuple(result["fft_size_fine"])

    def test_fe_bcc_dual_fft_grid_matches_vasp_style_sizes(self) -> None:
        fe_a = 2.8413
        fe_lattice = [
            [fe_a, 0.0, 0.0],
            [0.0, fe_a, 0.0],
            [0.0, 0.0, fe_a],
        ]
        result = materialdft_cpp_core.test_pw_basis(fe_lattice, 520.0)
        assert tuple(result["fft_size_soft"]) == (16, 16, 16)
        assert tuple(result["fft_size_fine"]) == (32, 32, 32)
        assert tuple(result["fft_size"]) == tuple(result["fft_size_fine"])

    def test_simple_cubic_gvec_sphere(self) -> None:
        """For simple cubic, G-vectors form a sphere in reciprocal space."""
        # 10 Bohr simple cubic, Ecut = 5 Ha (low cutoff for speed)
        ecut_ev = 5.0 * 27.211386245988
        result = materialdft_cpp_core.test_pw_basis(SC_LATTICE, ecut_ev)
        # G = (2π/L) * (n1, n2, n3) with ½|G|² ≤ Ecut
        # |G|² ≤ 2*Ecut = 10 Ha
        # (2π/10)² * (n1²+n2²+n3²) ≤ 10
        # n1²+n2²+n3² ≤ 10 / (2π/10)² = 10 / 0.3948 ≈ 25.33
        # So max n²_sum = 25
        n_pw = result["n_pw"]
        assert n_pw > 0
        # Count manually: number of integer triples with n1²+n2²+n3² ≤ 25
        count = 0
        for i in range(-5, 6):
            for j in range(-5, 6):
                for k in range(-5, 6):
                    if i * i + j * j + k * k <= 25:
                        count += 1
        # Allow small tolerance due to floating point boundary
        assert abs(n_pw - count) <= 10, f"n_pw={n_pw}, expected≈{count}"

    def test_negative_ecut_raises(self) -> None:
        """Negative Ecut must raise, not silently produce garbage."""
        with pytest.raises(Exception):
            materialdft_cpp_core.test_pw_basis(SC_LATTICE, -100.0)

    def test_zero_ecut_raises(self) -> None:
        """Zero Ecut must raise."""
        with pytest.raises(Exception):
            materialdft_cpp_core.test_pw_basis(SC_LATTICE, 0.0)

    def test_gamma_origin_included(self) -> None:
        """G=(0,0,0) must always be in the plane-wave basis."""
        ecut_ev = 5.0 * 27.211386245988
        result = materialdft_cpp_core.test_pw_basis(SC_LATTICE, ecut_ev)
        assert result["has_gamma"] is True

    def test_gamma_origin_included_si(self) -> None:
        """G=(0,0,0) must be present for Si lattice too."""
        ecut_ev = 10.0 * 27.211386245988
        result = materialdft_cpp_core.test_pw_basis(SI_LATTICE, ecut_ev)
        assert result["has_gamma"] is True


class TestFFTRoundTrip:
    @pytest.mark.parametrize(
        "nx,ny,nz",
        [(8, 8, 8), (16, 16, 16), (10, 12, 15), (30, 30, 30)],
    )
    def test_roundtrip_precision(self, nx: int, ny: int, nz: int) -> None:
        """FFT → IFFT should recover original data to machine precision."""
        result = materialdft_cpp_core.test_fft_roundtrip(nx, ny, nz)
        assert result["passed"] is True, f"max_error={result['max_error']}"
        assert result["max_error"] < 1e-12

    def test_small_grid(self) -> None:
        result = materialdft_cpp_core.test_fft_roundtrip(2, 2, 2)
        assert result["passed"] is True
        assert result["n_total"] == 8
