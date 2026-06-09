from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import materialdft_cpp_core


pytestmark = [
    pytest.mark.skipif(
        not materialdft_cpp_core.is_available(),
        reason="materialdft_cpp_core binary module is unavailable",
    ),
    pytest.mark.dftk,
]


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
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


def _run_cpp_si_total_energy(ecut_ha: float) -> float:
    a = 5.43
    req = {
        "case_id": f"dftk_ref_si_{ecut_ha}",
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
                "xc": "LDA",
                "encut_ev": ecut_ha * HA_TO_EV,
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
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out["output"]["energy_components_ha"]["e_total_path1"]


def _run_cpp_h_total_energy(ecut_ha: float, box_bohr: float) -> float:
    a_ang = box_bohr * BOHR_TO_ANG
    req = {
        "case_id": f"dftk_ref_h_{ecut_ha}_{box_bohr}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "LDA",
                "encut_ev": ecut_ha * HA_TO_EV,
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
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out["output"]["energy_components_ha"]["e_total_path1"]


def _run_dftk_si_total_energy(julia_bin: str, dftk_project: Path, ecut_ha: float) -> float:
    script = f"""
using DFTK

a = 5.43 / 0.529177210903
lattice = [0 a/2 a/2; a/2 0 a/2; a/2 a/2 0]
psp = load_psp(\"{SI_UPF}\")
Si = ElementPsp(:Si, psp)
atoms = [Si, Si]
positions = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
model = model_DFT(lattice, atoms, positions;
                  functionals=LDA(),
                  temperature=1e-3,
                  symmetries=false)
basis = PlaneWaveBasis(model; Ecut={ecut_ha}, kgrid=[1, 1, 1])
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
        raise AssertionError(f"failed to parse DFTK energy output:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


def _run_dftk_h_total_and_entropy_ha(
    julia_bin: str,
    dftk_project: Path,
    ecut_ha: float,
    box_bohr: float,
) -> tuple[float, float]:
    script = f"""
using LinearAlgebra
using DFTK

psp = load_psp(\"{H_UPF}\")
H = ElementPsp(:H, psp)
lattice = {box_bohr} * Matrix{{Float64}}(I, 3, 3)
atoms = [H]
positions = [[0.0, 0.0, 0.0]]
model = model_DFT(lattice, atoms, positions;
                  functionals=LDA(),
                  temperature=1e-3,
                  symmetries=false)
basis = PlaneWaveBasis(model; Ecut={ecut_ha}, kgrid=[1, 1, 1])
scfres = self_consistent_field(basis;
                               tol=1e-8,
                               maxiter=200,
                               mixing=SimpleMixing(),
                               damping=0.3)
e = scfres.energies
println(\"E_TOTAL_HA=\", e.total)
println(\"E_ENTROPY_HA=\", e[\"Entropy\"])
"""
    proc = subprocess.run(
        [julia_bin, f"--project={dftk_project}", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    match_total = re.search(r"E_TOTAL_HA=([-+0-9.eE]+)", proc.stdout)
    match_entropy = re.search(r"E_ENTROPY_HA=([-+0-9.eE]+)", proc.stdout)
    if not match_total or not match_entropy:
        raise AssertionError(f"failed to parse DFTK H-energy output:\n{proc.stdout}\n{proc.stderr}")
    return float(match_total.group(1)), float(match_entropy.group(1))


@pytest.mark.parametrize("ecut_ha", [15.0, 20.0])
def test_step8_step10_si_total_energy_matches_dftk_within_1mha_per_atom(ecut_ha: float) -> None:
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    cpp_total = _run_cpp_si_total_energy(ecut_ha)
    dftk_total = _run_dftk_si_total_energy(julia_bin, DFTK_PROJECT, ecut_ha)
    delta_per_atom = abs(cpp_total - dftk_total) / 2.0

    assert delta_per_atom < 1e-3


def test_step10_h_atom_energy_matches_dftk_within_1mha() -> None:
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    ecut_ha = 6.0
    box_bohr = 10.0
    cpp_total = _run_cpp_h_total_energy(ecut_ha=ecut_ha, box_bohr=box_bohr)
    dftk_total, dftk_entropy = _run_dftk_h_total_and_entropy_ha(
        julia_bin,
        DFTK_PROJECT,
        ecut_ha=ecut_ha,
        box_bohr=box_bohr,
    )
    # Odd-electron finite-T reference: compare against internal energy
    # to remove the explicit entropy contribution (-T*S).
    dftk_internal = dftk_total - dftk_entropy
    delta = abs(cpp_total - dftk_internal)
    assert delta < 1e-3
