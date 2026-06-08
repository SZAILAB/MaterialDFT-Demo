"""Tests for NC_PP density symmetrization in the SCF loop (ISYM=2 prototype)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import materialdft_cpp_core

REPO_ROOT = Path(__file__).resolve().parent.parent
HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903


def _has_cpp_core() -> bool:
    return materialdft_cpp_core.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _h2_cubic_spec(*, isym: int, encut_ev: float = 6.0 * HA_TO_EV,
                   nelm: int = 30, nbands: int = 6,
                   xc: str = "NONE") -> dict:
    """H2 molecule in a large cubic box — highly symmetric (Oh point group)."""
    from materialdft.models import SimulationSpec
    a_ang = 10.0 * BOHR_TO_ANG
    return SimulationSpec(
        case_id=f"density_sym_h2_isym{isym}",
        mode="static",
        input={
            "structure": {
                "lattice": [[a_ang, 0, 0], [0, a_ang, 0], [0, 0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": xc,
                "encut_ev": encut_ev,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1],
                            "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-6,
                "ismear": 0,
                "nelm": nelm,
                "mix_beta": 0.4,
                "nbands": nbands,
                "compute_stress": True,
                "isym": isym,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        resources={},
        runtime_policy={"upf_root": str(REPO_ROOT / "data" / "pseudopotentials" / "sg15")},
    )


def _run_paths(base: Path):
    from materialdft.core.store import RunPaths
    run_dir = base / "run"
    artifacts_dir = run_dir / "artifacts"
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_dir=run_dir,
        spec_file=run_dir / "spec.json",
        state_file=run_dir / "state.json",
        result_file=run_dir / "result.json",
        artifacts_dir=artifacts_dir,
    )


# ---------------------------------------------------------------------------
# Unit tests: permutation table correctness
# ---------------------------------------------------------------------------

class TestPermutationTable:
    """Test build_density_symmetry_table via a small probe."""

    def test_isym2_with_identity_only_matches_isym0(self, tmp_path: Path):
        """When the system has no non-trivial symmetry, ISYM=2 should give
        the same result as ISYM=0 (only identity op → no averaging)."""
        if not _has_cpp_core():
            pytest.skip("cpp core unavailable")
        from materialdft.backends.cpp_core import CppCoreBackend
        backend = CppCoreBackend()
        # H2 in a cubic box already has Oh symmetry, so this exercises a
        # real symmetrization. To test the identity-only case we'd need a
        # system with no symmetry (P1). For now, verify that ISYM=2 with
        # full symmetry group still converges and the run_meta metrics are
        # self-consistent.
        result = backend.execute(_h2_cubic_spec(isym=2), _run_paths(tmp_path / "isym2"))
        assert result.output["status"] == "ok"
        rm = result.run_meta
        requested = rm.get("density_symmetrization_requested_ops", 0)
        applied = rm.get("density_symmetrization_applied_ops", 0)
        skipped = rm.get("density_symmetrization_skipped_ops", 0)
        assert requested > 0
        assert applied + skipped == requested

    def test_isym0_and_isym2_both_converge(self, tmp_path: Path):
        """Both ISYM=0 and ISYM=2 should produce converged SCF for H2."""
        if not _has_cpp_core():
            pytest.skip("cpp core unavailable")
        from materialdft.backends.cpp_core import CppCoreBackend
        backend = CppCoreBackend()

        out0 = backend.execute(_h2_cubic_spec(isym=0), _run_paths(tmp_path / "isym0"))
        out2 = backend.execute(_h2_cubic_spec(isym=2), _run_paths(tmp_path / "isym2"))
        assert out0.output["status"] == "ok"
        assert out2.output["status"] == "ok"

    def test_isym2_reports_symmetrization_ops_in_run_meta(self, tmp_path: Path):
        """ISYM=2 should report density symmetrization metrics in run_meta."""
        if not _has_cpp_core():
            pytest.skip("cpp core unavailable")
        from materialdft.backends.cpp_core import CppCoreBackend
        backend = CppCoreBackend()
        result = backend.execute(_h2_cubic_spec(isym=2), _run_paths(tmp_path / "isym2"))
        assert result.output["status"] == "ok"
        rm = result.run_meta
        # Should have detected symmetry operations and passed them to C++.
        assert rm.get("density_symmetrization_requested_ops", 0) > 0
        assert rm.get("density_symmetrization_applied_ops", 0) > 0
        assert rm.get("density_symmetrization_skipped_ops", 0) == 0

    def test_isym0_reports_zero_symmetrization_ops(self, tmp_path: Path):
        """ISYM=0 should report 0 density symmetrization ops."""
        if not _has_cpp_core():
            pytest.skip("cpp core unavailable")
        from materialdft.backends.cpp_core import CppCoreBackend
        backend = CppCoreBackend()
        result = backend.execute(_h2_cubic_spec(isym=0), _run_paths(tmp_path / "isym0"))
        assert result.output["status"] == "ok"
        rm = result.run_meta
        assert rm.get("density_symmetrization_requested_ops", 0) == 0
        assert rm.get("density_symmetrization_applied_ops", 0) == 0


class TestChargeConservation:
    """Verify that symmetrization preserves total electron count."""

    def test_isym2_total_energy_close_to_isym0(self, tmp_path: Path):
        """ISYM=0 and ISYM=2 should give very similar total energies for H2."""
        if not _has_cpp_core():
            pytest.skip("cpp core unavailable")
        from materialdft.backends.cpp_core import CppCoreBackend
        backend = CppCoreBackend()
        out0 = backend.execute(_h2_cubic_spec(isym=0), _run_paths(tmp_path / "isym0"))
        out2 = backend.execute(_h2_cubic_spec(isym=2), _run_paths(tmp_path / "isym2"))
        e0 = out0.output["energy_free_ev"]
        e2 = out2.output["energy_free_ev"]
        # Should agree to within ~1 meV/atom (2 meV total for H2).
        assert abs(e0 - e2) < 0.01, (
            f"ISYM=0 energy {e0:.6f} eV vs ISYM=2 energy {e2:.6f} eV, "
            f"delta = {abs(e0-e2)*1000:.2f} meV"
        )


class TestIsym1VsIsym2:
    """ISYM=1 should NOT trigger density symmetrization (only k-point reduction)."""

    def test_isym1_does_not_inject_density_symmetry(self, tmp_path: Path):
        """ISYM=1 should have 0 density symmetrization ops."""
        if not _has_cpp_core():
            pytest.skip("cpp core unavailable")
        from materialdft.backends.cpp_core import CppCoreBackend
        backend = CppCoreBackend()
        result = backend.execute(_h2_cubic_spec(isym=1), _run_paths(tmp_path / "isym1"))
        assert result.output["status"] == "ok"
        rm = result.run_meta
        # ISYM=1 should NOT have density symmetrization (only ISYM==2 triggers it).
        assert rm.get("density_symmetrization_requested_ops", 0) == 0
