from __future__ import annotations

import json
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
STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959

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


def _find_julia() -> str | None:
    for candidate in JULIA_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _run_cpp(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def _dftk_mp_kshift(kgrid: tuple[int, int, int]) -> tuple[float, float, float]:
    # cpp_core Monkhorst-Pack convention maps to half-grid shift on even grids.
    return tuple(0.5 if (n % 2 == 0) else 0.0 for n in kgrid)


def _si_request(*, compute_stress: bool, pstress_kbar: float = 0.0, a_ang: float = 5.43) -> dict:
    settings = {
        "xc": "NONE",
        "encut_ev": 6.0 * HA_TO_EV,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
        "nelm": 80,
        "mix_beta": 0.3,
        "rho_tol_inf": 1e-8,
        "sigma_ev": 0.05,
        "ismear": 0,
        "use_nonlocal": True,
        "use_anderson": True,
        "compute_stress": compute_stress,
    }
    if abs(pstress_kbar) > 0.0:
        settings["pstress_kbar"] = pstress_kbar

    return {
        "case_id": "step18_si_stress_proxy",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[0.0, a_ang / 2.0, a_ang / 2.0], [a_ang / 2.0, 0.0, a_ang / 2.0], [a_ang / 2.0, a_ang / 2.0, 0.0]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": [0.25, 0.25, 0.25]},
                ],
            },
            "settings": settings,
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }


def _si_request_high_accuracy_for_fd(
    *,
    lattice_ang: list[list[float]],
    xc: str = "PBE",
    ecut_ha: float = 15.0,
    kgrid: tuple[int, int, int] = (2, 2, 2),
) -> dict:
    return {
        "case_id": "step18_si_high_accuracy_fd",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": lattice_ang,
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "Si", "position": [0.0, 0.0, 0.0]},
                    {"element": "Si", "position": [0.25, 0.25, 0.25]},
                ],
            },
            "settings": {
                "xc": xc,
                "encut_ev": ecut_ha * HA_TO_EV,
                "kpoints": {
                    "scheme": "Monkhorst-Pack",
                    "grid": [kgrid[0], kgrid[1], kgrid[2]],
                    "shift": [0.0, 0.0, 0.0],
                },
                "nelm": 80,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-7,
                "sigma_ha": 1e-3,
                "ismear": -1,
                "use_nonlocal": True,
                "use_anderson": True,
                "compute_stress": False,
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


def _strained_lattice_xx(a_ang: float, sign: float, delta: float) -> list[list[float]]:
    lattice = [[0.0, a_ang / 2.0, a_ang / 2.0], [a_ang / 2.0, 0.0, a_ang / 2.0], [a_ang / 2.0, a_ang / 2.0, 0.0]]
    for c in range(3):
        lattice[0][c] *= 1.0 + sign * delta
    return lattice


def _sigma_from_fd(e_plus: float, e_minus: float, a_ang: float, strain_delta: float) -> float:
    volume_bohr3 = ((a_ang * ANG_TO_BOHR) ** 3) / 4.0
    sigma_xx_ha_per_bohr3 = (e_plus - e_minus) / (2.0 * strain_delta * volume_bohr3)
    return sigma_xx_ha_per_bohr3 * STRESS_HA_PER_BOHR3_TO_KBAR


def _run_cpp_component_stress_fd_kbar(
    *,
    a_ang: float,
    strain_delta: float,
    xc: str,
    ecut_ha: float,
    kgrid: tuple[int, int, int],
) -> dict[str, float]:
    req_plus = _si_request_high_accuracy_for_fd(
        lattice_ang=_strained_lattice_xx(a_ang, +1.0, strain_delta), xc=xc, ecut_ha=ecut_ha, kgrid=kgrid
    )
    req_minus = _si_request_high_accuracy_for_fd(
        lattice_ang=_strained_lattice_xx(a_ang, -1.0, strain_delta), xc=xc, ecut_ha=ecut_ha, kgrid=kgrid
    )
    e_plus = _run_cpp(req_plus)["output"]["energy_components_ha"]
    e_minus = _run_cpp(req_minus)["output"]["energy_components_ha"]

    return {
        "kinetic": _sigma_from_fd(e_plus["e_kin"], e_minus["e_kin"], a_ang, strain_delta),
        "local": _sigma_from_fd(
            e_plus["e_ext"] + e_plus["e_psp_correction"],
            e_minus["e_ext"] + e_minus["e_psp_correction"],
            a_ang,
            strain_delta,
        ),
        "nonlocal": _sigma_from_fd(e_plus["e_nonlocal"], e_minus["e_nonlocal"], a_ang, strain_delta),
        "hartree": _sigma_from_fd(e_plus["e_hartree"], e_minus["e_hartree"], a_ang, strain_delta),
        "xc": _sigma_from_fd(e_plus["e_xc"], e_minus["e_xc"], a_ang, strain_delta),
        "ewald": _sigma_from_fd(e_plus["e_ewald"], e_minus["e_ewald"], a_ang, strain_delta),
        "total": _sigma_from_fd(e_plus["e_total_path1"], e_minus["e_total_path1"], a_ang, strain_delta),
    }


def _run_dftk_component_stress_fd_kbar(
    *,
    julia_bin: str,
    dftk_project: Path,
    a_ang: float,
    strain_delta: float,
    ecut_ha: float,
    kgrid: tuple[int, int, int],
) -> dict[str, float]:
    kshift = _dftk_mp_kshift(kgrid)
    script = f"""
using DFTK

a = {a_ang} / 0.529177210903
d = {strain_delta}

function energies(sign)
    lattice = [0 a/2 a/2; a/2 0 a/2; a/2 a/2 0]
    for c in 1:3
        lattice[1, c] *= (1 + sign * d)
    end
    psp = load_psp(\"{SI_UPF}\")
    Si = ElementPsp(:Si, psp)
    model = model_DFT(lattice, [Si, Si], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
                      functionals=PBE(),
                      temperature=1e-3,
                      symmetries=false)
    basis = PlaneWaveBasis(model;
                           Ecut={ecut_ha},
                           kgrid=[{kgrid[0]}, {kgrid[1]}, {kgrid[2]}],
                           kshift=[{kshift[0]}, {kshift[1]}, {kshift[2]}])
    scfres = self_consistent_field(basis;
                                   tol=1e-7,
                                   maxiter=80,
                                   mixing=SimpleMixing(),
                                   damping=0.3)
    e = scfres.energies
    println(\"E \", sign, \" \", e.Kinetic, \" \", e.AtomicLocal, \" \", e.AtomicNonlocal, \" \",
            e.Hartree, \" \", e.Xc, \" \", e.Ewald, \" \", e.PspCorrection, \" \", e.total)
end

energies(+1.0)
energies(-1.0)
"""
    proc = subprocess.run(
        [julia_bin, f"--project={dftk_project}", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [line.strip().split() for line in proc.stdout.splitlines() if line.startswith("E ")]
    if len(rows) != 2:
        raise AssertionError(f"failed to parse DFTK component energies:\n{proc.stdout}\n{proc.stderr}")
    energy_by_sign = {
        float(row[1]): {
            "kinetic": float(row[2]),
            "atomic_local": float(row[3]),
            "nonlocal": float(row[4]),
            "hartree": float(row[5]),
            "xc": float(row[6]),
            "ewald": float(row[7]),
            "psp_correction": float(row[8]),
            "total": float(row[9]),
        }
        for row in rows
    }
    e_plus = energy_by_sign[1.0]
    e_minus = energy_by_sign[-1.0]
    return {
        "kinetic": _sigma_from_fd(e_plus["kinetic"], e_minus["kinetic"], a_ang, strain_delta),
        "local": _sigma_from_fd(
            e_plus["atomic_local"] + e_plus["psp_correction"],
            e_minus["atomic_local"] + e_minus["psp_correction"],
            a_ang,
            strain_delta,
        ),
        "nonlocal": _sigma_from_fd(e_plus["nonlocal"], e_minus["nonlocal"], a_ang, strain_delta),
        "hartree": _sigma_from_fd(e_plus["hartree"], e_minus["hartree"], a_ang, strain_delta),
        "xc": _sigma_from_fd(e_plus["xc"], e_minus["xc"], a_ang, strain_delta),
        "ewald": _sigma_from_fd(e_plus["ewald"], e_minus["ewald"], a_ang, strain_delta),
        "total": _sigma_from_fd(e_plus["total"], e_minus["total"], a_ang, strain_delta),
    }


def _run_dftk_sigma_xx_kbar(*, julia_bin: str, dftk_project: Path, a_ang: float, strain_delta: float) -> float:
    script = f"""
using DFTK

a = {a_ang} / 0.529177210903
d = {strain_delta}
function strained_energy(sign)
    lattice = [0 a/2 a/2; a/2 0 a/2; a/2 a/2 0]
    for c in 1:3
        lattice[1, c] *= (1 + sign * d)
    end
    psp = load_psp(\"{SI_UPF}\")
    Si = ElementPsp(:Si, psp)
    model = model_DFT(lattice, [Si, Si], [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]];
                      functionals=[],
                      temperature=0.05 / 27.211386245988,
                      symmetries=false)
    basis = PlaneWaveBasis(model; Ecut=6.0, kgrid=[1, 1, 1])
    scfres = self_consistent_field(basis;
                                   tol=1e-8,
                                   maxiter=80,
                                   mixing=SimpleMixing(),
                                   damping=0.3)
    return scfres.energies.total
end

println(\"EPLUS=\", strained_energy(+1.0))
println(\"EMINUS=\", strained_energy(-1.0))
"""
    proc = subprocess.run(
        [julia_bin, f"--project={dftk_project}", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    m_plus = re.search(r"EPLUS=([-+0-9.eE]+)", proc.stdout)
    m_minus = re.search(r"EMINUS=([-+0-9.eE]+)", proc.stdout)
    if not m_plus or not m_minus:
        raise AssertionError(f"failed to parse DFTK FD energies:\n{proc.stdout}\n{proc.stderr}")
    e_plus = float(m_plus.group(1))
    e_minus = float(m_minus.group(1))
    volume_bohr3 = ((a_ang * ANG_TO_BOHR) ** 3) / 4.0
    sigma_xx_ha_per_bohr3 = (e_plus - e_minus) / (2.0 * strain_delta * volume_bohr3)
    return sigma_xx_ha_per_bohr3 * STRESS_HA_PER_BOHR3_TO_KBAR


def test_step18_stress_components_are_symmetric_and_include_pulay() -> None:
    out = _run_cpp(_si_request(compute_stress=True))
    stress = out["output"]["stress_kbar"]
    for i in range(3):
        for j in range(3):
            assert stress[i][j] == pytest.approx(stress[j][i], abs=1e-9)

    comp = out["output"]["stress_components_kbar"]
    required = {
        "total",
        "total_no_pulay",
        "kinetic",
        "local",
        "nonlocal",
        "hartree",
        "xc",
        "ewald",
        "pulay",
        "pstress_offset",
    }
    assert required.issubset(set(comp.keys()))
    pulay_max = max(abs(comp["pulay"][i][j]) for i in range(3) for j in range(3))
    assert pulay_max > 1e-6


def test_step18_total_no_pulay_matches_energy_strain_fd_xx() -> None:
    out = _run_cpp(_si_request(compute_stress=True))
    sigma_xx_model = out["output"]["stress_components_kbar"]["total_no_pulay"][0][0]

    delta = 1e-3
    lattice_ref = _si_request(compute_stress=False)["input"]["structure"]["lattice"]

    def _strained_lattice(sign: float) -> list[list[float]]:
        lat = [[value for value in row] for row in lattice_ref]
        for c in range(3):
            lat[0][c] = lattice_ref[0][c] * (1.0 + sign * delta)
        return lat

    req_plus = json.loads(json.dumps(_si_request(compute_stress=False)))
    req_minus = json.loads(json.dumps(_si_request(compute_stress=False)))
    req_plus["input"]["structure"]["lattice"] = _strained_lattice(+1.0)
    req_minus["input"]["structure"]["lattice"] = _strained_lattice(-1.0)
    e_plus = _run_cpp(req_plus)["output"]["energy_components_ha"]["e_total_path1"]
    e_minus = _run_cpp(req_minus)["output"]["energy_components_ha"]["e_total_path1"]

    a_ang = 5.43
    volume_bohr3 = ((a_ang * ANG_TO_BOHR) ** 3) / 4.0
    sigma_xx_fd = (e_plus - e_minus) / (2.0 * delta * volume_bohr3) * STRESS_HA_PER_BOHR3_TO_KBAR
    assert abs(sigma_xx_model - sigma_xx_fd) < 0.5


def test_step18_pstress_shifts_diagonal_components() -> None:
    out0 = _run_cpp(_si_request(compute_stress=True, pstress_kbar=0.0))
    out50 = _run_cpp(_si_request(compute_stress=True, pstress_kbar=50.0))
    s0 = out0["output"]["stress_kbar"]
    s50 = out50["output"]["stress_kbar"]
    for i in range(3):
        assert (s50[i][i] - s0[i][i]) == pytest.approx(-50.0, abs=1e-6)


@pytest.mark.dftk
def test_step18_total_no_pulay_matches_dftk_fd_sigma_xx_proxy() -> None:
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    out = _run_cpp(_si_request(compute_stress=True))
    sigma_cpp = out["output"]["stress_components_kbar"]["total_no_pulay"][0][0]
    sigma_dftk = _run_dftk_sigma_xx_kbar(julia_bin=julia_bin, dftk_project=DFTK_PROJECT, a_ang=5.43, strain_delta=1e-3)
    assert abs(sigma_cpp - sigma_dftk) < 0.5


@pytest.mark.dftk
@pytest.mark.heavy
def test_step18_high_accuracy_component_fd_vs_dftk_identifies_main_mismatch_terms() -> None:
    if os.environ.get("MaterialDFT_RUN_HEAVY_STRESS", "0") != "1":
        pytest.skip("set MaterialDFT_RUN_HEAVY_STRESS=1 to run high-accuracy stress diagnostic")
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if DFTK_PROJECT is None or not DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")
    if not materialdft_cpp_core.test_libxc_lda([0.05]).get("available", False):
        pytest.skip("Libxc disabled; high-accuracy PBE stress diagnostic requires Libxc")

    a_ang = 5.43
    strain_delta = 1e-3
    ecut_ha = 15.0
    kgrid = (2, 2, 2)

    cpp = _run_cpp_component_stress_fd_kbar(
        a_ang=a_ang,
        strain_delta=strain_delta,
        xc="PBE",
        ecut_ha=ecut_ha,
        kgrid=kgrid,
    )
    dftk = _run_dftk_component_stress_fd_kbar(
        julia_bin=julia_bin,
        dftk_project=DFTK_PROJECT,
        a_ang=a_ang,
        strain_delta=strain_delta,
        ecut_ha=ecut_ha,
        kgrid=kgrid,
    )
    delta = {key: cpp[key] - dftk[key] for key in cpp}

    # With even-grid Monkhorst-Pack k-shift aligned, the residual mismatch is
    # dominated by kinetic/local cancellation while Ewald remains near-identical.
    assert abs(delta["ewald"]) < 1e-3
    assert abs(delta["kinetic"]) > 10.0
    assert abs(delta["local"]) > 10.0
    assert abs(delta["total"]) < 3.0


@pytest.mark.heavy
def test_step18_si_equilibrium_pressure_high_accuracy_is_small() -> None:
    if os.environ.get("MaterialDFT_RUN_HEAVY_STRESS", "0") != "1":
        pytest.skip("set MaterialDFT_RUN_HEAVY_STRESS=1 to run high-accuracy stress diagnostic")
    if os.environ.get("MaterialDFT_RUN_HEAVY_STRESS_EQ", "0") != "1":
        pytest.skip("set MaterialDFT_RUN_HEAVY_STRESS_EQ=1 to run equilibrium-pressure heavy diagnostic")
    if not materialdft_cpp_core.test_libxc_lda([0.05]).get("available", False):
        pytest.skip("Libxc disabled; high-accuracy PBE stress diagnostic requires Libxc")

    req = _si_request(compute_stress=True, a_ang=5.47)
    req["case_id"] = "step18_si_eq_pressure_highacc"
    req["input"]["settings"]["xc"] = "PBE"
    req["input"]["settings"]["encut_ev"] = 20.0 * HA_TO_EV
    req["input"]["settings"]["kpoints"] = {
        "scheme": "Monkhorst-Pack",
        "grid": [2, 2, 2],
        "shift": [0.0, 0.0, 0.0],
    }
    req["input"]["settings"]["sigma_ha"] = 1e-3
    req["input"]["settings"]["ismear"] = -1
    req["input"]["settings"]["rho_tol_inf"] = 1e-7

    out = _run_cpp(req)
    total = out["output"]["stress_kbar"]
    pressure_kbar = -(total[0][0] + total[1][1] + total[2][2]) / 3.0
    assert abs(pressure_kbar) < 1.0
