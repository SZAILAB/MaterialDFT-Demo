from __future__ import annotations

import math
from pathlib import Path
import re

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15"


def _assert_complex_close(value: complex, expected: complex, tol: float = 1e-12) -> None:
    assert abs(value.real - expected.real) < tol
    assert abs(value.imag - expected.imag) < tol


def _extract_pp_local_ry_values(path: Path) -> list[float]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"<PP_LOCAL[^>]*>(.*?)</PP_LOCAL>", text, flags=re.DOTALL)
    if match is None:
        raise AssertionError(f"PP_LOCAL not found in {path}")
    return [float(x) for x in match.group(1).split()]


def test_upf_parse_si_and_h() -> None:
    si_path = DATA_DIR / "Si.upf"
    h_path = DATA_DIR / "H.upf"
    si = materialdft_cpp_core.test_upf_parse(str(si_path))
    h = materialdft_cpp_core.test_upf_parse(str(h_path))

    assert si["element"] == "Si"
    assert h["element"] == "H"
    assert si["mesh_size"] == si["r_size"] == si["v_local_size"]
    assert h["mesh_size"] == h["r_size"] == h["v_local_size"]
    assert si["r_nondecreasing"] is True
    assert h["r_nondecreasing"] is True
    assert si["r_min_bohr"] >= 0.0
    assert h["r_min_bohr"] >= 0.0
    assert si["r_max_bohr"] > si["r_min_bohr"]
    assert h["r_max_bohr"] > h["r_min_bohr"]

    # UPF stores PP_LOCAL in Rydberg; parser converts to Hartree.
    si_local_ry = _extract_pp_local_ry_values(si_path)
    h_local_ry = _extract_pp_local_ry_values(h_path)
    assert si["v_local_min_ha"] == pytest.approx(min(si_local_ry) * 0.5, rel=1e-12, abs=1e-12)
    assert si["v_local_max_ha"] == pytest.approx(max(si_local_ry) * 0.5, rel=1e-12, abs=1e-12)
    assert h["v_local_min_ha"] == pytest.approx(min(h_local_ry) * 0.5, rel=1e-12, abs=1e-12)
    assert h["v_local_max_ha"] == pytest.approx(max(h_local_ry) * 0.5, rel=1e-12, abs=1e-12)


def test_upf_parse_missing_file_raises() -> None:
    with pytest.raises(Exception):
        materialdft_cpp_core.test_upf_parse(str(DATA_DIR / "missing_file.upf"))


def test_hartree_kernel_formula_and_g0_rule() -> None:
    rho_g = [1.5 + 0.5j, -2.0 + 1.0j, 0.25 - 0.75j]
    g2 = [0.0, 4.0, 9.0]

    result = materialdft_cpp_core.test_hartree_kernel(rho_g, g2)
    assert result["g0_zeroed"] is True

    v_h = result["v_h_g"]
    _assert_complex_close(v_h[0], 0.0 + 0.0j)
    HA_TO_EV = 2.0 * 13.605826
    _assert_complex_close(v_h[1], (4.0 * math.pi * HA_TO_EV / g2[1]) * rho_g[1])
    _assert_complex_close(v_h[2], (4.0 * math.pi * HA_TO_EV / g2[2]) * rho_g[2])


def test_hartree_kernel_invalid_input_raises() -> None:
    with pytest.raises(Exception):
        materialdft_cpp_core.test_hartree_kernel([1.0 + 0.0j, 2.0 + 0.0j], [1.0])
    with pytest.raises(Exception):
        materialdft_cpp_core.test_hartree_kernel([1.0 + 0.0j], [-0.1])


def test_libxc_lda_probe() -> None:
    result = materialdft_cpp_core.test_libxc_lda([0.01, 0.05, 0.10, 0.25])
    if not result["available"]:
        pytest.skip(result.get("reason", "Libxc disabled at build time"))

    assert result["functional"].startswith("LDA_X+")
    assert result["all_finite"] is True
    assert result["n_points"] == 4
    assert len(result["eps_xc_ha"]) == 4
    assert len(result["v_xc_ha"]) == 4


def test_libxc_lda_negative_density_raises_when_enabled() -> None:
    probe = materialdft_cpp_core.test_libxc_lda([0.05])
    if not probe["available"]:
        pytest.skip("Libxc disabled at build time")

    with pytest.raises(Exception):
        materialdft_cpp_core.test_libxc_lda([-0.01, 0.05])
