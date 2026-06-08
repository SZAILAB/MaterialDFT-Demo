from __future__ import annotations

import math

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


def _wrap_to_first_bz(x: float) -> float:
    return x - math.floor(x + 0.5)


def _canon_triplet(values: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(round(_wrap_to_first_bz(v), 12) for v in values)


def test_step6_monkhorst_pack_count_and_weight_sum() -> None:
    result = materialdft_cpp_core.test_kpoint_monkhorst_pack([2, 3, 4], [0.0, 0.0, 0.0])

    assert result["n_kpoints"] == 24
    assert len(result["points_frac"]) == 24
    assert len(result["weights"]) == 24
    assert result["weight_sum"] == pytest.approx(1.0, abs=1e-12)
    assert result["weights"][0] == pytest.approx(1.0 / 24.0, abs=1e-12)
    assert result["has_gamma"] is False


def test_step6_monkhorst_pack_shift_is_in_mesh_numerator() -> None:
    result = materialdft_cpp_core.test_kpoint_monkhorst_pack([10, 10, 10], [0.5, 0.5, 0.5])

    values = sorted({round(p[0], 12) for p in result["points_frac"]})
    assert values == pytest.approx(
        [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        abs=1.0e-12,
    )
    assert result["has_gamma"] is True


def test_step6_monkhorst_pack_gamma_equivalence_for_1x1x1() -> None:
    result = materialdft_cpp_core.test_kpoint_monkhorst_pack([1, 1, 1], [0.0, 0.0, 0.0])

    assert result["n_kpoints"] == 1
    assert result["has_gamma"] is True
    k0 = result["points_frac"][0]
    assert k0[0] == pytest.approx(0.0, abs=1e-14)
    assert k0[1] == pytest.approx(0.0, abs=1e-14)
    assert k0[2] == pytest.approx(0.0, abs=1e-14)
    assert result["weights"][0] == pytest.approx(1.0, abs=1e-14)


def test_step6_monkhorst_pack_unshifted_inversion_symmetry() -> None:
    result = materialdft_cpp_core.test_kpoint_monkhorst_pack([3, 3, 3], [0.0, 0.0, 0.0])

    points = {_canon_triplet(tuple(p)) for p in result["points_frac"]}
    assert len(points) == result["n_kpoints"]

    for p in points:
        opposite = _canon_triplet((-p[0], -p[1], -p[2]))
        assert opposite in points


def test_step6_monkhorst_pack_rejects_invalid_grid() -> None:
    with pytest.raises(Exception):
        materialdft_cpp_core.test_kpoint_monkhorst_pack([0, 1, 1], [0.0, 0.0, 0.0])
    with pytest.raises(Exception):
        materialdft_cpp_core.test_kpoint_monkhorst_pack([1, -2, 1], [0.0, 0.0, 0.0])
