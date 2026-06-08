from __future__ import annotations

from pathlib import Path

import pytest

import materialdft_cpp_core
from materialdft.backends.cpp_core import CppCoreBackend
from materialdft.backends.symmetry import (
    detect_symmetry_operations,
    monkhorst_pack_grid,
    reduce_kmesh_to_ibz,
    symmetrize_forces,
)
from materialdft.core.store import RunPaths
from materialdft.models import SimulationSpec


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
REPO_ROOT = Path(__file__).resolve().parents[1]


def _si_diamond_primitive() -> tuple[list[list[float]], list[str], list[list[float]]]:
    a = 5.43
    lattice = [
        [0.0, a / 2.0, a / 2.0],
        [a / 2.0, 0.0, a / 2.0],
        [a / 2.0, a / 2.0, 0.0],
    ]
    elements = ["Si", "Si"]
    frac = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
    return lattice, elements, frac


def _al_simple_cubic() -> tuple[list[list[float]], list[str], list[list[float]]]:
    a = 4.0095
    lattice = [
        [a, 0.0, 0.0],
        [0.0, a, 0.0],
        [0.0, 0.0, a],
    ]
    elements = ["Al"]
    frac = [[0.0, 0.0, 0.0]]
    return lattice, elements, frac


def _al_fcc_primitive() -> tuple[list[list[float]], list[str], list[list[float]]]:
    a2 = 2.025
    lattice = [
        [0.0, a2, a2],
        [a2, 0.0, a2],
        [a2, a2, 0.0],
    ]
    return lattice, ["Al"], [[0.0, 0.0, 0.0]]


def _bn_zincblende_primitive() -> tuple[list[list[float]], list[str], list[list[float]]]:
    a2 = 1.8075
    lattice = [
        [0.0, a2, a2],
        [a2, 0.0, a2],
        [a2, a2, 0.0],
    ]
    return lattice, ["B", "N"], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]


def test_step27_ibz_count_matches_vasp_reference_within_one_and_force_symmetry() -> None:
    lattice, elements, frac = _si_diamond_primitive()
    sym = detect_symmetry_operations(lattice, elements, frac)

    k_full, w_full = monkhorst_pack_grid([4, 4, 4], [0.0, 0.0, 0.0])
    ibz = reduce_kmesh_to_ibz(k_full, w_full, sym.operations, include_time_reversal=True)

    # Primitive Si diamond 4x4x4 MP expected IBZ count under this symmetry convention.
    vasp_reference = 6
    assert abs(len(ibz.ibz_points) - vasp_reference) <= 1
    assert abs(sum(ibz.ibz_weights) - 1.0) < 1.0e-12

    # Two atoms are symmetry equivalent in primitive Si diamond.
    groups = [g for g in sym.equivalent_groups if len(g) > 1]
    assert groups

    # Use a deliberately symmetry-broken force pair and verify symmetrization restores equivalence.
    forces = [[1.0, -2.0, 0.5], [3.0, 1.2, -0.7]]
    fs = symmetrize_forces(forces, sym.operations)
    for group in groups:
        ref = fs[group[0]]
        for idx in group[1:]:
            assert max(abs(ref[0] - fs[idx][0]), abs(ref[1] - fs[idx][1]), abs(ref[2] - fs[idx][2])) < 1.0e-12


def test_step27_monkhorst_pack_ibz_order_matches_vasp_style_for_simple_cubic() -> None:
    lattice, elements, frac = _al_simple_cubic()
    sym = detect_symmetry_operations(lattice, elements, frac)

    k_full, w_full = monkhorst_pack_grid([6, 6, 6], [0.0, 0.0, 0.0])
    ibz = reduce_kmesh_to_ibz(k_full, w_full, sym.operations, include_time_reversal=True)

    expected = [
        [1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0],
        [1.0 / 4.0, 1.0 / 12.0, 1.0 / 12.0],
        [5.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0],
        [1.0 / 4.0, 1.0 / 4.0, 1.0 / 12.0],
        [5.0 / 12.0, 1.0 / 4.0, 1.0 / 12.0],
        [5.0 / 12.0, 5.0 / 12.0, 1.0 / 12.0],
        [1.0 / 4.0, 1.0 / 4.0, 1.0 / 4.0],
        [5.0 / 12.0, 1.0 / 4.0, 1.0 / 4.0],
        [5.0 / 12.0, 5.0 / 12.0, 1.0 / 4.0],
        [5.0 / 12.0, 5.0 / 12.0, 5.0 / 12.0],
    ]
    weights = [8, 24, 24, 24, 48, 24, 8, 24, 24, 8]

    assert len(ibz.ibz_points) == len(expected)
    assert len(ibz.ibz_weights) == len(weights)
    for got, ref in zip(ibz.ibz_points, expected):
        assert got == pytest.approx(ref, abs=1.0e-12)
    for got, ref in zip(ibz.ibz_weights, weights):
        assert got * 216.0 == pytest.approx(ref, abs=1.0e-12)


def test_step27_cpp_core_ibz_order_matches_vasp_style_for_simple_cubic() -> None:
    if not materialdft_cpp_core.is_available() or not hasattr(materialdft_cpp_core, "test_reduce_to_ibz"):
        pytest.skip("materialdft_cpp_core test_reduce_to_ibz is unavailable in this environment")

    lattice, elements, frac = _al_simple_cubic()
    full = materialdft_cpp_core.test_kpoint_monkhorst_pack([6, 6, 6], [0.0, 0.0, 0.0])
    reduced = materialdft_cpp_core.test_reduce_to_ibz(
        lattice,
        elements,
        frac,
        full["points_frac"],
        full["weights"],
        True,
        [6, 6, 6],
        "Monkhorst-Pack",
        [0.0, 0.0, 0.0],
    )

    expected = [
        (1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0),
        (1.0 / 4.0, 1.0 / 12.0, 1.0 / 12.0),
        (5.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0),
        (1.0 / 4.0, 1.0 / 4.0, 1.0 / 12.0),
        (5.0 / 12.0, 1.0 / 4.0, 1.0 / 12.0),
        (5.0 / 12.0, 5.0 / 12.0, 1.0 / 12.0),
        (1.0 / 4.0, 1.0 / 4.0, 1.0 / 4.0),
        (5.0 / 12.0, 1.0 / 4.0, 1.0 / 4.0),
        (5.0 / 12.0, 5.0 / 12.0, 1.0 / 4.0),
        (5.0 / 12.0, 5.0 / 12.0, 5.0 / 12.0),
    ]

    assert reduced["n_ibz"] == len(expected)
    for got, ref in zip(reduced["ibz_points"], expected):
        assert tuple(got) == pytest.approx(ref, abs=1.0e-12)


def test_step27_shifted_fcc_mp_ibz_matches_vasp_reference() -> None:
    lattice, elements, frac = _al_fcc_primitive()
    sym = detect_symmetry_operations(lattice, elements, frac)

    k_full, w_full = monkhorst_pack_grid([10, 10, 10], [0.5, 0.5, 0.5])
    ibz = reduce_kmesh_to_ibz(k_full, w_full, sym.operations, include_time_reversal=True)

    assert len(sym.operations) == 48
    assert len(ibz.ibz_points) == 47
    assert abs(sum(ibz.ibz_weights) - 1.0) < 1.0e-12
    assert ibz.ibz_points[0] == pytest.approx([0.0, 0.0, 0.0], abs=1.0e-12)
    assert ibz.ibz_weights[0] * 1000.0 == pytest.approx(1.0, abs=1.0e-12)


def test_step27_zincblende_half_shift_ibz_matches_vasp_reference() -> None:
    lattice, elements, frac = _bn_zincblende_primitive()
    sym = detect_symmetry_operations(lattice, elements, frac)

    k_full, w_full = monkhorst_pack_grid([10, 10, 10], [0.0, 0.5, 0.5])
    ibz = reduce_kmesh_to_ibz(k_full, w_full, sym.operations, include_time_reversal=True)

    assert len(sym.operations) == 24
    assert len(ibz.ibz_points) == 110
    assert abs(sum(ibz.ibz_weights) - 1.0) < 1.0e-12
    assert ibz.ibz_points[0] == pytest.approx([0.05, 0.0, 0.0], abs=1.0e-12)
    assert ibz.ibz_weights[0] * 1000.0 == pytest.approx(2.0, abs=1.0e-12)


def test_step27_cpp_core_zincblende_half_shift_ibz_matches_vasp_reference() -> None:
    if not materialdft_cpp_core.is_available() or not hasattr(materialdft_cpp_core, "test_reduce_to_ibz"):
        pytest.skip("materialdft_cpp_core test_reduce_to_ibz is unavailable in this environment")

    lattice, elements, frac = _bn_zincblende_primitive()
    full = materialdft_cpp_core.test_kpoint_monkhorst_pack([10, 10, 10], [0.0, 0.5, 0.5])
    reduced = materialdft_cpp_core.test_reduce_to_ibz(
        lattice,
        elements,
        frac,
        full["points_frac"],
        full["weights"],
        True,
        [10, 10, 10],
        "Monkhorst-Pack",
        [0.0, 0.5, 0.5],
    )

    assert reduced["n_operations"] == 24
    assert reduced["n_ibz"] == 110
    assert reduced["ibz_points"][0] == pytest.approx([0.05, 0.0, 0.0], abs=1.0e-12)
    assert reduced["ibz_weights"][0] * 1000.0 == pytest.approx(2.0, abs=1.0e-12)


def _paths(tmp_path: Path) -> RunPaths:
    run_dir = tmp_path / "run"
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


def _h2_spec(*, isym: int) -> SimulationSpec:
    a_ang = 10.0 * BOHR_TO_ANG
    return SimulationSpec(
        case_id=f"step27_h2_isym_{isym}",
        mode="static",
        input={
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1.0e-6,
                "ismear": 0,
                "nelm": 40,
                "mix_beta": 0.4,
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


def test_step27_isym0_vs_isym1_energy_delta_below_001_mha_per_atom(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    backend = CppCoreBackend()
    out0 = backend.execute(_h2_spec(isym=0), _paths(tmp_path / "isym0"))
    out1 = backend.execute(_h2_spec(isym=1), _paths(tmp_path / "isym1"))

    assert out0.output["status"] == "ok"
    assert out1.output["status"] == "ok"
    n_atoms = 2
    de_per_atom_ha = abs(out0.output["energy_free_ev"] - out1.output["energy_free_ev"]) / (HA_TO_EV * n_atoms)
    assert de_per_atom_ha < 1.0e-5  # 0.01 mHa / atom
