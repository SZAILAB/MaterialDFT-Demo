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

SI_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "Si.upf"
FE_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "dojo_nc_pbe" / "Fe.upf"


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


def _h_atom_spin_request() -> dict:
    return {
        "case_id": "step17_h_atom_spin2",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 4.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "nelm": 80,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ev": 0.05,
                "ismear": -1,
                "ispin": 2,
                "magmom": [1.0],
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


def _si_request(*, ispin: int) -> dict:
    a = 5.43
    return {
        "case_id": f"step17_si_ispin{ispin}",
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
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "nelm": 80,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ev": 0.05,
                "ismear": -1,
                "ispin": ispin,
                "magmom": [1.0, -1.0],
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


def _fe_reduced_spin_request() -> dict:
    a = 2.87
    return {
        "case_id": "step17_fe_bcc_reduced_spin2",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [-a / 2.0, a / 2.0, a / 2.0],
                    [a / 2.0, -a / 2.0, a / 2.0],
                    [a / 2.0, a / 2.0, -a / 2.0],
                ],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Fe", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "PBE",
                "encut_ev": 8.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "nelm": 300,
                "mix_beta": 0.01,
                "rho_tol_inf": 5e-4,
                "sigma_ev": 0.5,
                "ismear": 1,
                "ispin": 2,
                "magmom": [3.0],
                "use_nonlocal": True,
                "use_anderson": False,
            },
            "potentials": [{"element": "Fe", "upf_path": str(FE_UPF)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def _fe_dense_spin_request() -> dict:
    a = 2.87
    return {
        "case_id": "step17_fe_bcc_dense_spin2",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [
                    [-a / 2.0, a / 2.0, a / 2.0],
                    [a / 2.0, -a / 2.0, a / 2.0],
                    [a / 2.0, a / 2.0, -a / 2.0],
                ],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Fe", "position": [0.0, 0.0, 0.0]}],
            },
            "settings": {
                "xc": "PBE",
                "encut_ev": 15.0 * HA_TO_EV,
                "kpoints": {"scheme": "Monkhorst-Pack", "grid": [4, 4, 4], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-6,
                "nelm": 120,
                "mix_beta": 0.02,
                "rho_tol_inf": 2e-4,
                "sigma_ev": 0.3,
                "ismear": 1,
                "ispin": 2,
                "magmom": [3.0],
                "use_nonlocal": True,
                "use_anderson": False,
            },
            "potentials": [{"element": "Fe", "upf_path": str(FE_UPF)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def _run_dftk_si_spin_total_energy_ha(*, julia_bin: str, dftk_project: Path) -> float:
    script = f"""
using DFTK

a = 5.43 / 0.529177210903
lattice = [0 a/2 a/2; a/2 0 a/2; a/2 a/2 0]
psp = load_psp(\"{SI_UPF}\")
Si = ElementPsp(:Si, psp)
model = model_DFT(lattice, [Si, Si], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
                  functionals=[],
                  temperature=0.05 / 27.211386245988,
                  symmetries=false,
                  spin_polarization=:collinear)
basis = PlaneWaveBasis(model; Ecut=6.0, kgrid=[1, 1, 1])
scfres = self_consistent_field(basis;
                               tol=1e-8,
                               maxiter=80,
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
        raise AssertionError(f"failed to parse DFTK spin energy:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


def test_step17_ispin2_allows_odd_electron_count_proxy() -> None:
    out = _run_cpp(_h_atom_spin_request())
    assert out["output"]["ispin"] == 2
    assert "occupations_up_by_k" in out["output"]
    assert "occupations_dn_by_k" in out["output"]
    assert out["diagnostics"]["scf"]["electron_count"] == pytest.approx(1.0, abs=1e-8)


def test_step17_si_ispin2_matches_ispin1_energy_and_zero_magnetization_proxy() -> None:
    out_spin1 = _run_cpp(_si_request(ispin=1))
    out_spin2 = _run_cpp(_si_request(ispin=2))
    e1_ha = out_spin1["output"]["energy_no_entropy_ev"] / HA_TO_EV
    e2_ha = out_spin2["output"]["energy_no_entropy_ev"] / HA_TO_EV
    assert abs(e1_ha - e2_ha) < 1e-5
    assert abs(out_spin2["output"]["magnetization_mu_b"]) < 1e-6


@pytest.mark.dftk
def test_step17_si_ispin2_energy_matches_dftk_proxy() -> None:
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    out = _run_cpp(_si_request(ispin=2))
    cpp_ha = out["output"]["energy_no_entropy_ev"] / HA_TO_EV
    dftk_ha = _run_dftk_si_spin_total_energy_ha(julia_bin=julia_bin, dftk_project=DFTK_PROJECT)
    assert abs(cpp_ha - dftk_ha) < 2e-3


def test_step17_high_spin_moment_proxy_requires_libxc() -> None:
    if not _libxc_available():
        pytest.skip("Libxc disabled; spin-broken high-moment reference requires spin-dependent XC")

    req = _h_atom_spin_request()
    req["case_id"] = "step17_high_moment_libxc"
    req["input"]["settings"]["xc"] = "LDA"
    req["input"]["settings"]["ispin"] = 2
    req["input"]["settings"]["magmom"] = [3.0]
    out = _run_cpp(req)
    assert out["output"]["magnetization_mu_b"] > 0.5


@pytest.mark.heavy
def test_step17_fe_reduced_spin_shows_high_magnetization_when_enabled() -> None:
    if os.environ.get("MaterialDFT_RUN_HEAVY_SPIN", "0") != "1":
        pytest.skip("set MaterialDFT_RUN_HEAVY_SPIN=1 to run reduced Fe spin diagnostic")
    if not FE_UPF.is_file():
        pytest.skip("Fe pseudopotential is unavailable")
    if not _libxc_available():
        pytest.skip("Libxc disabled; Fe PBE spin diagnostic requires Libxc")

    out = _run_cpp(_fe_reduced_spin_request())
    assert out["output"]["ispin"] == 2
    assert out["output"]["magnetization_mu_b"] > 2.0


@pytest.mark.heavy
def test_step17_fe_bcc_dense_spin_shows_high_magnetization_when_enabled() -> None:
    if os.environ.get("MaterialDFT_RUN_HEAVY_SPIN", "0") != "1":
        pytest.skip("set MaterialDFT_RUN_HEAVY_SPIN=1 to run reduced Fe spin diagnostic")
    if os.environ.get("MaterialDFT_RUN_HEAVY_SPIN_DENSE", "0") != "1":
        pytest.skip("set MaterialDFT_RUN_HEAVY_SPIN_DENSE=1 to run denser Fe bcc spin diagnostic")
    if not FE_UPF.is_file():
        pytest.skip("Fe pseudopotential is unavailable")
    if not _libxc_available():
        pytest.skip("Libxc disabled; Fe PBE spin diagnostic requires Libxc")

    out = _run_cpp(_fe_dense_spin_request())
    assert out["output"]["ispin"] == 2
    assert out["output"]["magnetization_mu_b"] > 2.0
