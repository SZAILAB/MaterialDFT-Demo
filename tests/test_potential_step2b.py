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
SC_A_ANG = 10.0 * BOHR_TO_ANG
SC_LATTICE = [
    [SC_A_ANG, 0.0, 0.0],
    [0.0, SC_A_ANG, 0.0],
    [0.0, 0.0, SC_A_ANG],
]
H_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "H.upf"


def _as_complex_list(result: dict) -> list[complex]:
    return [complex(v) for v in result["values"]]


def _assert_complex_close(v: complex, expected: complex, tol: float = 1e-9) -> None:
    assert v.real == pytest.approx(expected.real, abs=tol)
    assert v.imag == pytest.approx(expected.imag, abs=tol)


def test_local_potential_structure_factor_cancellation() -> None:
    gvecs = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    single = materialdft_cpp_core.test_local_potential_g(
        str(H_UPF), SC_LATTICE, [[0.0, 0.0, 0.0]], gvecs
    )
    pair = materialdft_cpp_core.test_local_potential_g(
        str(H_UPF), SC_LATTICE, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], gvecs
    )

    v_single = _as_complex_list(single)
    v_pair = _as_complex_list(pair)

    # G=0: structure factor doubles.
    _assert_complex_close(v_pair[0], 2.0 * v_single[0], tol=1e-8)
    # G=(1,0,0): phases are 1 and -1, should cancel.
    assert abs(v_pair[1]) < 1e-8 * max(1.0, abs(v_single[0]))
    # G=(2,0,0): phases are 1 and 1, doubles again.
    _assert_complex_close(v_pair[2], 2.0 * v_single[2], tol=1e-8)


def test_local_potential_global_translation_phase_factor() -> None:
    gvecs = [[0, 0, 0], [1, 2, 0], [-2, 1, 1]]
    shift = [0.23, 0.17, 0.31]
    base = materialdft_cpp_core.test_local_potential_g(
        str(H_UPF), SC_LATTICE, [[0.0, 0.0, 0.0]], gvecs
    )
    shifted = materialdft_cpp_core.test_local_potential_g(
        str(H_UPF), SC_LATTICE, [shift], gvecs
    )

    v_base = _as_complex_list(base)
    v_shifted = _as_complex_list(shifted)
    for i, g in enumerate(gvecs):
        phase = 2.0 * math.pi * (g[0] * shift[0] + g[1] * shift[1] + g[2] * shift[2])
        expected = v_base[i] * complex(math.cos(phase), -math.sin(phase))
        _assert_complex_close(v_shifted[i], expected, tol=1e-8)
        assert abs(v_shifted[i]) == pytest.approx(abs(v_base[i]), rel=1e-10, abs=1e-10)


def test_local_potential_empty_atoms_raises() -> None:
    with pytest.raises(Exception):
        materialdft_cpp_core.test_local_potential_g(
            str(H_UPF), SC_LATTICE, [], [[0, 0, 0]]
        )

