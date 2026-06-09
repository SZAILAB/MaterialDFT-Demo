from __future__ import annotations

import math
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
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
FORCE_HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG
SIH4_A_ANG = 2.7
BINARY_BULK_A_ANG = 3.0

DFTK_PROJECT = (
    Path(os.environ["MaterialDFT_DFTK_PROJECT"]).expanduser().resolve()
    if os.environ.get("MaterialDFT_DFTK_PROJECT")
    else None
)
SI_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "Si.upf"
H_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "H.upf"

JULIA_CANDIDATES = [
    os.environ.get("MaterialDFT_JULIA_BIN"),
    shutil.which("julia"),
]


def _find_julia() -> str | None:
    for candidate in JULIA_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _libxc_available() -> bool:
    probe = materialdft_cpp_core.test_libxc_lda([0.05])
    return bool(probe.get("available", False))


def _run_cpp(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def _sih4_positions(delta_frac: float, displacement_bohr: float = 0.0) -> list[list[float]]:
    box_bohr = SIH4_A_ANG * ANG_TO_BOHR
    disp_frac = displacement_bohr / box_bohr
    return [
        [0.5, 0.5, 0.5],  # Si
        [0.5 + delta_frac + disp_frac, 0.5 + delta_frac, 0.5 + delta_frac],  # H (for FD)
        [0.5 - delta_frac, 0.5 - delta_frac, 0.5 + delta_frac],
        [0.5 - delta_frac, 0.5 + delta_frac, 0.5 - delta_frac],
        [0.5 + delta_frac, 0.5 - delta_frac, 0.5 - delta_frac],
    ]


def _sih4_request(displacement_bohr: float = 0.0) -> dict:
    a_ang = SIH4_A_ANG
    delta_frac = 0.20
    positions = _sih4_positions(delta_frac, displacement_bohr=displacement_bohr)
    return {
        "case_id": "step12_step13_sih4",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": positions[0]},
                    {"element": "H", "position": positions[1]},
                    {"element": "H", "position": positions[2]},
                    {"element": "H", "position": positions[3]},
                    {"element": "H", "position": positions[4]},
                ],
            },
            "settings": {
                "xc": "LDA",
                "encut_ev": 20.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 200,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ha": 1e-3,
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


def _binary_bulk_request() -> dict:
    a_ang = BINARY_BULK_A_ANG
    return {
        "case_id": "step13_multispecies_bulk",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[0.0, a_ang / 2.0, a_ang / 2.0], [a_ang / 2.0, 0.0, a_ang / 2.0], [a_ang / 2.0, a_ang / 2.0, 0.0]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "LDA",
                "encut_ev": 10.0 * HA_TO_EV,
                "kpoints": {"scheme": "Monkhorst-Pack", "grid": [2, 2, 2], "shift": [0.0, 0.0, 0.0]},
                "nelm": 200,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ha": 1e-3,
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


def _run_dftk_sih4_total_energy_ha(julia_bin: str, dftk_project: Path, displacement_bohr: float = 0.0) -> float:
    delta_frac = 0.20
    positions = _sih4_positions(delta_frac, displacement_bohr=displacement_bohr)
    script = f"""
using LinearAlgebra
using DFTK

lattice = {SIH4_A_ANG} / 0.529177210903 * Matrix{{Float64}}(I, 3, 3)
psp_si = load_psp(\"{SI_UPF}\")
psp_h = load_psp(\"{H_UPF}\")
Si = ElementPsp(:Si, psp_si)
H = ElementPsp(:H, psp_h)
atoms = [Si, H, H, H, H]
positions = [
    [{positions[0][0]}, {positions[0][1]}, {positions[0][2]}],
    [{positions[1][0]}, {positions[1][1]}, {positions[1][2]}],
    [{positions[2][0]}, {positions[2][1]}, {positions[2][2]}],
    [{positions[3][0]}, {positions[3][1]}, {positions[3][2]}],
    [{positions[4][0]}, {positions[4][1]}, {positions[4][2]}]
]
model = model_DFT(lattice, atoms, positions;
                  functionals=LDA(),
                  temperature=1e-3,
                  symmetries=false)
basis = PlaneWaveBasis(model; Ecut=20.0, kgrid=[1, 1, 1])
scfres = self_consistent_field(basis;
                               tol=1e-8,
                               maxiter=200,
                               mixing=SimpleMixing(),
                               damping=0.3)
println(\"E_TOTAL_HA=\", scfres.energies.total)
"""
    proc = subprocess.run(
        [julia_bin, f"--project={dftk_project}", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"E_TOTAL_HA=([-+0-9.eE]+)", proc.stdout)
    if not match:
        raise AssertionError(f"failed to parse DFTK SiH4 energy output:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


def _run_dftk_binary_bulk_total_energy_ha(julia_bin: str, dftk_project: Path) -> float:
    script = f"""
using DFTK

a = {BINARY_BULK_A_ANG} / 0.529177210903
lattice = [0 a/2 a/2; a/2 0 a/2; a/2 a/2 0]
psp_si = load_psp(\"{SI_UPF}\")
psp_h = load_psp(\"{H_UPF}\")
Si = ElementPsp(:Si, psp_si)
H = ElementPsp(:H, psp_h)
atoms = [Si, H]
positions = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
model = model_DFT(lattice, atoms, positions;
                  functionals=LDA(),
                  temperature=1e-3,
                  symmetries=false)
basis = PlaneWaveBasis(model; Ecut=10.0, kgrid=[2, 2, 2])
scfres = self_consistent_field(basis;
                               tol=1e-8,
                               maxiter=200,
                               mixing=SimpleMixing(),
                               damping=0.3)
println(\"E_TOTAL_HA=\", scfres.energies.total)
"""
    proc = subprocess.run(
        [julia_bin, f"--project={dftk_project}", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r"E_TOTAL_HA=([-+0-9.eE]+)", proc.stdout)
    if not match:
        raise AssertionError(f"failed to parse DFTK multispecies bulk energy output:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


def test_step12_sih4_accepts_multispecies_and_projector_counts_match_upf() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")

    out = _run_cpp(_sih4_request())
    run_meta = out["run_meta"]
    assert run_meta["n_species"] == 2
    assert set(run_meta["species_order"]) == {"Si", "H"}

    si_parse = materialdft_cpp_core.test_upf_parse(str(SI_UPF))
    h_parse = materialdft_cpp_core.test_upf_parse(str(H_UPF))
    nproj = run_meta["n_projectors_by_species"]
    assert nproj["Si"] == si_parse["n_projectors"]
    assert nproj["H"] == h_parse["n_projectors"]


@pytest.mark.dftk
def test_step13_sih4_scf_energy_and_force_fd() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    out0 = _run_cpp(_sih4_request())
    assert out0["output"]["scf_steps"] < 60

    cpp_total = out0["output"]["energy_components_ha"]["e_total_path1"]
    dftk_total = _run_dftk_sih4_total_energy_ha(julia_bin, DFTK_PROJECT, displacement_bohr=0.0)
    assert abs(cpp_total - dftk_total) < 2e-3

    force_x = out0["output"]["forces_ev_per_a"][0][0] / FORCE_HA_PER_BOHR_TO_EV_PER_ANG
    delta_bohr = 1e-3
    delta_frac = delta_bohr / (SIH4_A_ANG * ANG_TO_BOHR)
    req_plus = _sih4_request()
    req_minus = _sih4_request()
    req_plus["input"]["structure"]["atoms"][0]["position"][0] += delta_frac
    req_minus["input"]["structure"]["atoms"][0]["position"][0] -= delta_frac
    e_plus = _run_cpp(req_plus)["output"]["energy_components_ha"]["e_total_path1"]
    e_minus = _run_cpp(req_minus)["output"]["energy_components_ha"]["e_total_path1"]
    fd_force_x = -(e_plus - e_minus) / (2.0 * delta_bohr)
    assert abs(force_x - fd_force_x) < 5e-5


@pytest.mark.dftk
def test_step13_multispecies_kpoint_scf_energy_matches_dftk() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    cpp_out = _run_cpp(_binary_bulk_request())
    cpp_total = cpp_out["output"]["energy_components_ha"]["e_total_path1"]
    dftk_total = _run_dftk_binary_bulk_total_energy_ha(julia_bin, DFTK_PROJECT)
    delta_per_atom = abs(cpp_total - dftk_total) / 2.0
    assert delta_per_atom < 1e-2
