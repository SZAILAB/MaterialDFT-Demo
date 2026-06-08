from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import materialdft_cpp_core


pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


HA_TO_EV = 27.211386245988
DFTK_PROJECT = (
    Path(os.environ["MaterialDFT_DFTK_PROJECT"]).expanduser().resolve()
    if os.environ.get("MaterialDFT_DFTK_PROJECT")
    else None
)
JULIA_CANDIDATES = [
    os.environ.get("MaterialDFT_JULIA_BIN"),
    shutil.which("julia"),
]

NA_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "dojo_nc_pbe" / "Na.upf"


def _find_julia() -> str | None:
    for candidate in JULIA_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _run_cpp(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def _run_surface_probe(*, ismear: int, sigma_ev: float) -> dict:
    return materialdft_cpp_core.test_compute_raw_spectrum_surface(
        [
            [-1.0, -0.20, 0.05, 0.40],
            [-0.9, -0.10, 0.10, 0.60],
        ],
        [0.5, 0.5],
        4.0,
        sigma_ev,
        ismear,
        2.0,
    )


def _na_smearing_request(*, ismear: int, sigma_ev: float, ecut_ha: float = 10.0) -> dict:
    return {
        "case_id": f"step16_na_ismear{ismear}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Na", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": ecut_ha * HA_TO_EV,
                "kpoints": {"scheme": "Monkhorst-Pack", "grid": [3, 3, 3], "shift": [0.0, 0.0, 0.0]},
                "nelm": 80,
                "ediff": 1e-6,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ev": sigma_ev,
                "ismear": ismear,
                "use_nonlocal": True,
                "use_anderson": True,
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


def _si_gaussian_request() -> dict:
    a = 5.43
    return {
        "case_id": "step16_si_gaussian",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[0.0, a / 2.0, a / 2.0], [a / 2.0, 0.0, a / 2.0], [a / 2.0, a / 2.0, 0.0]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": [0.25, 0.25, 0.25]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 8.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 120,
                "ediff": 1e-6,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ev": 0.05,
                "ismear": 0,
                "use_nonlocal": True,
                "use_anderson": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def _run_dftk_na_fermi_ha(*, julia_bin: str, dftk_project: Path, sigma_ev: float) -> float:
    script = f"""
using DFTK

a = 2.0 / 0.529177210903
lattice = [a 0 0; 0 a 0; 0 0 a]
psp = load_psp(\"{NA_UPF}\")
Na = ElementPsp(:Na, psp)
model = model_DFT(lattice, [Na], [[0.0, 0.0, 0.0]];
                  functionals=[],
                  temperature={sigma_ev} / 27.211386245988,
                  symmetries=false)
basis = PlaneWaveBasis(model; Ecut=10.0, kgrid=[3, 3, 3])
scfres = self_consistent_field(basis;
                               tol=1e-8,
                               maxiter=80,
                               mixing=SimpleMixing(),
                               damping=0.3)
println(\"FERMI_HA=\", scfres.εF)
"""
    proc = subprocess.run(
        [julia_bin, f"--project={dftk_project}", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"FERMI_HA=([-+0-9.eE]+)", proc.stdout)
    if not match:
        raise AssertionError(f"failed to parse DFTK Fermi level:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


def test_step16_mp1_proxy_has_fractional_occupations_and_positive_entropy() -> None:
    out = _run_surface_probe(ismear=1, sigma_ev=0.2)
    occ_by_k = out["raw_occupations_by_k"]
    fractional_count = 0
    for occs in occ_by_k:
        for frac in occs:
            if 1e-6 < frac < 1.0 - 1e-6:
                fractional_count += 1
    assert fractional_count > 0
    assert out["electronic_entropy_ha"] > 0.0


def test_step16_raw_occupations_match_weighted_surface() -> None:
    out = _run_surface_probe(ismear=1, sigma_ev=0.2)
    raw_occ_by_k = out["raw_occupations_by_k"]
    occ_by_k = out["occupations_by_k"]
    weights = [0.5, 0.5]
    rows = out["end_of_step_raw_spectrum_rows"]

    assert len(rows) == sum(len(occ_k) for occ_k in raw_occ_by_k)
    for wk, raw_k, occ_k in zip(weights, raw_occ_by_k, occ_by_k):
        assert len(raw_k) == len(occ_k)
        cap = 2.0 * wk
        for raw_occ, occ in zip(raw_k, occ_k):
            assert occ == pytest.approx(cap * raw_occ, abs=1e-12)


def test_step16_bloechl_tetra_insulator_occupies_complete_valence_band() -> None:
    out = materialdft_cpp_core.test_compute_raw_spectrum_surface(
        [
            [-2.0, 1.0],
            [-1.8, 1.2],
            [-1.7, 1.1],
            [-1.9, 1.3],
            [-1.6, 1.4],
            [-1.5, 1.5],
            [-1.4, 1.6],
            [-1.3, 1.7],
        ],
        [0.125] * 8,
        2.0,
        0.05,
        -5,
        2.0,
        [2, 2, 2],
    )
    assert out["electron_count"] == pytest.approx(2.0, abs=1e-10)
    for raw_k in out["raw_occupations_by_k"]:
        assert raw_k[0] == pytest.approx(1.0, abs=1e-10)
        assert raw_k[1] == pytest.approx(0.0, abs=1e-10)
    assert out["electronic_entropy_ha"] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.dftk
def test_step16_fermi_dirac_fermi_level_matches_dftk_proxy() -> None:
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    sigma_ev = 0.2
    out = _run_cpp(_na_smearing_request(ismear=-1, sigma_ev=sigma_ev))
    ef_cpp = out["output"]["fermi_level_ha"]
    ef_dftk = _run_dftk_na_fermi_ha(julia_bin=julia_bin, dftk_project=DFTK_PROJECT, sigma_ev=sigma_ev)
    assert abs(ef_cpp - ef_dftk) < 5e-3


def test_step16_gaussian_si_proxy_has_near_integer_occupations_and_tiny_entropy() -> None:
    out = _run_cpp(_si_gaussian_request())
    occs = out["output"]["occupations_by_k"][0]
    for occ in occs:
        assert min(abs(occ), abs(occ - 2.0)) < 1e-6
    assert out["output"]["electronic_entropy_ha"] < 1e-6
