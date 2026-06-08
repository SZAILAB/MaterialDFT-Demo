"""Tests for Step 21: Pulay/Broyden mixing with Kerker preconditioning."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

import materialdft_cpp_core

pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)

HA_TO_EV = 27.211386245988
AL_FCC_A_ANG = 4.05
SI_A_ANG = 5.43
NA_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "dojo_nc_pbe" / "Na.upf"
SI_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "Si.upf"


def _run_cpp(req: dict[str, Any], *, allow_error: bool = False) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    out = materialdft_cpp_core.execute_case(req)
    elapsed = time.perf_counter() - t0
    if not allow_error:
        assert out["output"]["status"] == "ok", out["output"].get("error", out)
    return out, elapsed


def _na_fcc_metal_proxy_request(
    *,
    imix: int,
    amix: float,
    bmix: float,
    algo: str = "VeryFast",
    nelm: int = 120,
    rho_tol_inf: float = 1e-6,
) -> dict[str, Any]:
    # Roadmap asks for Al-fcc metallic reference, but this repository does not
    # provide Al UPF in-tree. Use Na on the same fcc geometry as metallic proxy.
    return {
        "case_id": f"step21_na_fcc_imix{imix}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [0.0, AL_FCC_A_ANG / 2.0, AL_FCC_A_ANG / 2.0],
                    [AL_FCC_A_ANG / 2.0, 0.0, AL_FCC_A_ANG / 2.0],
                    [AL_FCC_A_ANG / 2.0, AL_FCC_A_ANG / 2.0, 0.0],
                ],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Na", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 20.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": nelm,
                "ediff": 1e-6,
                "rho_tol_inf": rho_tol_inf,
                "sigma_ev": 0.2,
                "ismear": 1,
                "use_nonlocal": True,
                "algo": algo,
                "nbands": 12,
                "IMIX": imix,
                "AMIX": amix,
                "BMIX": bmix,
            },
            "potentials": [{"element": "Na", "upf_path": str(NA_UPF)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def _si_slab_proxy_request(
    *,
    imix: int,
    bmix: float,
    amix: float = 0.2,
    nelm: int = 80,
    rho_tol_inf: float = 1e-3,
) -> dict[str, Any]:
    # Slab-like elongated cell proxy to stress long-wavelength charge modes.
    c_vac = 12.0
    return {
        "case_id": f"step21_si_slab_bmix{bmix}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [SI_A_ANG, 0.0, 0.0],
                    [0.0, SI_A_ANG, 0.0],
                    [0.0, 0.0, c_vac],
                ],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.00, 0.00, 0.25]},
                    {"element": "Si", "position": [0.50, 0.50, 0.75]},
                ],
            },
            "settings": {
                "xc": "LDA",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": nelm,
                "ediff": 1e-6,
                "rho_tol_inf": rho_tol_inf,
                "sigma_ha": 1e-3,
                "use_nonlocal": True,
                "algo": "Fast",
                "nbands": 6,
                "IMIX": imix,
                "AMIX": amix,
                "BMIX": bmix,
            },
            "potentials": [{"element": "Si", "upf_path": str(SI_UPF)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def test_step21_wires_imix_amix_bmix_and_selects_mixer() -> None:
    imix4_out, _ = _run_cpp(_na_fcc_metal_proxy_request(imix=4, amix=0.3, bmix=1.5))
    scf_diag = imix4_out["diagnostics"]["scf"]
    assert scf_diag["mixing_scheme"] == "broyden2"
    assert scf_diag["imix"] == 4
    assert scf_diag["amix"] == pytest.approx(0.3, abs=1e-12)
    assert scf_diag["bmix_ang_inv"] == pytest.approx(1.5, abs=1e-12)
    assert scf_diag["kerker_enabled"] is True

    broyden_out, _ = _run_cpp(
        _na_fcc_metal_proxy_request(
            imix=2,
            amix=0.3,
            bmix=1.5,
            nelm=20,
            rho_tol_inf=0.3,
        )
    )
    scf_diag_b2 = broyden_out["diagnostics"]["scf"]
    assert scf_diag_b2["mixing_scheme"] == "broyden2"
    assert scf_diag_b2["imix"] == 2
    assert broyden_out["output"]["converged_electronic"] is True


def test_step21_paw_side_brpre_metric_inverse_kerker_surface() -> None:
    result = materialdft_cpp_core.test_paw_side_brpre_metric_surface(
        [
            [4.2, 0.0, 0.0],
            [0.0, 4.7, 0.0],
            [0.0, 0.0, 5.1],
        ],
        ecut_ev=300.0,
        mix_grid=(5, 4, 6),
        n_paw=3,
        bmix_ang_inv=1.2,
        metric_cap=50.0,
    )

    assert result["status"] == "implemented"
    assert result["scope"] == "A.2 Kerker / PAW-side BRPRE metric"
    assert "Clean-room Kerker metric" in result["note"]

    q02 = float(result["q0_bohr_inv"]) ** 2
    floor = float(result["positive_g2_floor"])
    charge_points = list(result["charge_points"])
    assert charge_points
    for item in charge_points:
        g2 = float(item["g2_bohr_inv_sq"])
        pre = float(item["preconditioner"])
        metric = float(item["metric"])
        if g2 <= 1.0e-14:
            assert pre == pytest.approx(1.0, abs=1e-15)
            assert metric == pytest.approx(1.0, abs=1e-15)
        else:
            assert pre == pytest.approx(g2 / (g2 + q02), abs=1e-12)
            expected_metric = min(50.0, (max(g2, floor) + q02) / max(g2, floor))
            assert metric == pytest.approx(expected_metric, abs=1e-12)
            assert metric >= 1.0
    assert list(result["paw_tail_metric"]) == pytest.approx([1.0, 1.0, 1.0], abs=1e-15)


def test_step21_broyden_wc_policy_surface() -> None:
    result = materialdft_cpp_core.test_broyden_wc_policy_surface()

    assert result["status"] == "implemented"
    assert result["scope"] == "A.1 Broyden runtime update"
    assert "clean-room finite-history" in result["note"]
    assert "PAW compact one-center variables" in result["note"]


def test_step21_pulay_kerker_metal_proxy_beats_linear() -> None:
    linear_out, linear_t = _run_cpp(
        _na_fcc_metal_proxy_request(imix=0, amix=0.2, bmix=0.0, nelm=140),
        allow_error=True,
    )
    pulay_out, pulay_t = _run_cpp(_na_fcc_metal_proxy_request(imix=4, amix=0.2, bmix=1.5, nelm=140))

    if linear_out["output"]["status"] == "error":
        assert linear_out["output"]["error"]["type"] in {"SCF_NOT_CONVERGED", "RUNTIME_ERROR"}
        return

    n_linear = linear_out["output"]["scf_steps"]
    n_pulay = pulay_out["output"]["scf_steps"]
    assert n_pulay < n_linear
    assert (n_pulay < 0.7 * n_linear) or (pulay_t < 0.8 * linear_t)


def test_step21_kerker_on_stabilizes_slab_proxy() -> None:
    on_out, _ = _run_cpp(_si_slab_proxy_request(imix=4, bmix=0.3))
    assert on_out["output"]["converged_electronic"] is True
    on_steps = on_out["output"]["scf_steps"]

    off_out, _ = _run_cpp(_si_slab_proxy_request(imix=0, bmix=0.0), allow_error=True)
    if off_out["output"]["status"] == "error":
        assert off_out["output"]["error"]["type"] in {"SCF_NOT_CONVERGED", "RUNTIME_ERROR"}
        return

    off_steps = off_out["output"]["scf_steps"]
    assert off_steps > 1.5 * on_steps
