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
BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
FORCE_HA_PER_BOHR_TO_EV_PER_ANG = HA_TO_EV / BOHR_TO_ANG
DFTK_PROJECT = (
    Path(os.environ["MaterialDFT_DFTK_PROJECT"]).expanduser().resolve()
    if os.environ.get("MaterialDFT_DFTK_PROJECT")
    else None
)
SI_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "Si.upf"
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


def _si_diamond_request(
    *,
    a_ang: float,
    xc: str,
    displaced_bohr: float = 0.0,
    compute_stress: bool = False,
) -> dict:
    atom2 = [0.25, 0.25, 0.25]
    if displaced_bohr != 0.0:
        a_bohr = a_ang * ANG_TO_BOHR
        delta = displaced_bohr / a_bohr
        # Primitive fcc direct-coordinate displacement corresponding to Cartesian +x.
        atom2 = [atom2[0] - delta, atom2[1] + delta, atom2[2] + delta]

    return {
        "case_id": f"gga_{xc}_{a_ang}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[0.0, a_ang / 2.0, a_ang / 2.0], [a_ang / 2.0, 0.0, a_ang / 2.0], [a_ang / 2.0, a_ang / 2.0, 0.0]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": atom2},
                ],
            },
            "settings": {
                "xc": xc,
                "encut_ev": 8.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 120,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ha": 1e-3,
                "use_nonlocal": True,
                "use_anderson": True,
                "compute_stress": compute_stress,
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


def _si_cubic_request(*, a_ang: float, xc: str) -> dict:
    return {
        "case_id": f"gga_cubic_{xc}_{a_ang}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Si", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": xc,
                "encut_ev": 8.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "nelm": 120,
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


def _run_cpp(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def _run_dftk_si_diamond_total_energy_ha(*, julia_bin: str, dftk_project: Path, a_ang: float, xc: str) -> float:
    if xc == "LDA":
        dftk_xc = "LDA()"
    elif xc == "PBE":
        dftk_xc = "PBE()"
    elif xc == "PBESOL":
        dftk_xc = "PBEsol()"
    else:
        raise ValueError(f"unsupported xc label: {xc}")

    script = f"""
using DFTK

a = {a_ang} / 0.529177210903
lattice = [0 a/2 a/2; a/2 0 a/2; a/2 a/2 0]
psp = load_psp(\"{SI_UPF}\")
Si = ElementPsp(:Si, psp)
atoms = [Si, Si]
positions = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
model = model_DFT(lattice, atoms, positions;
                  functionals={dftk_xc},
                  temperature=1e-3,
                  symmetries=false)
basis = PlaneWaveBasis(model; Ecut=8.0, kgrid=[1, 1, 1])
scfres = self_consistent_field(basis;
                               tol=1e-8,
                               maxiter=120,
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
        raise AssertionError(f"failed to parse DFTK Si energy output:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


@pytest.mark.dftk
def test_step14_pbe_energy_matches_dftk_within_1mha_per_atom() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    a_ang = 3.0
    cpp_total = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBE"))["output"]["energy_components_ha"]["e_total_path1"]
    dftk_total = _run_dftk_si_diamond_total_energy_ha(
        julia_bin=julia_bin,
        dftk_project=DFTK_PROJECT,
        a_ang=a_ang,
        xc="PBE",
    )
    delta_per_atom = abs(cpp_total - dftk_total) / 2.0
    assert delta_per_atom < 1e-3


def test_step14_pbe_shows_larger_equilibrium_tendency_than_lda() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")

    a_ang = 3.4
    out_lda = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="LDA", compute_stress=True))
    out_pbe = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBE", compute_stress=True))
    stress_lda = out_lda["output"]["stress_kbar"]
    stress_pbe = out_pbe["output"]["stress_kbar"]
    p_lda = (stress_lda[0][0] + stress_lda[1][1] + stress_lda[2][2]) / 3.0
    p_pbe = (stress_pbe[0][0] + stress_pbe[1][1] + stress_pbe[2][2]) / 3.0
    # At the same lattice, PBE should be less compressive than LDA,
    # indicating a larger equilibrium lattice constant trend.
    assert p_pbe > p_lda


def test_step14_pbe_force_matches_fd_for_displaced_si() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")

    a_ang = 3.0
    out0 = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBE", displaced_bohr=0.0))
    force_x = out0["output"]["forces_ev_per_a"][1][0] / FORCE_HA_PER_BOHR_TO_EV_PER_ANG
    delta_bohr = 1e-3
    e_plus = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBE", displaced_bohr=+delta_bohr))["output"]["energy_components_ha"]["e_total_path1"]
    e_minus = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBE", displaced_bohr=-delta_bohr))["output"]["energy_components_ha"]["e_total_path1"]
    fd_force_x = -(e_plus - e_minus) / (2.0 * delta_bohr)
    assert abs(force_x - fd_force_x) < 5e-5


def test_step15_pbesol_energy_differs_from_pbe_by_over_10mha() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled at build time")

    a_ang = 3.0
    e_pbe = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBE"))["output"]["energy_components_ha"]["e_total_path1"]
    e_pbesol = _run_cpp(_si_diamond_request(a_ang=a_ang, xc="PBESOL"))["output"]["energy_components_ha"]["e_total_path1"]
    assert abs(e_pbesol - e_pbe) > 1e-2
