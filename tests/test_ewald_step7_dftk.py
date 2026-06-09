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


_DFTK_PROJECT = (
    Path(os.environ["MaterialDFT_DFTK_PROJECT"]).expanduser().resolve()
    if os.environ.get("MaterialDFT_DFTK_PROJECT")
    else None
)
_JULIA_CANDIDATES = [os.environ.get("MaterialDFT_JULIA_BIN"), shutil.which("julia")]
_SI_UPF = Path(__file__).resolve().parents[1] / "data" / "pseudopotentials" / "sg15" / "Si.upf"


def _find_julia() -> str | None:
    for candidate in _JULIA_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _dftk_si_ewald_ha(julia_bin: str) -> float:
    script = f"""
using DFTK
const BOHR_PER_ANG = 1.0 / 0.529177210903
a_ang = 5.43
lattice = BOHR_PER_ANG .* [0.0 a_ang/2 a_ang/2; a_ang/2 0.0 a_ang/2; a_ang/2 a_ang/2 0.0]
psp = load_psp("{_SI_UPF}")
Si = ElementPsp(:Si, psp)
atoms = [Si, Si]
positions = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
charges = charge_ionic.(atoms)
e = DFTK.energy_forces_ewald(lattice, charges, positions).energy
println("SI_EWALD=", e)
"""
    proc = subprocess.run(
        [julia_bin, f"--project={_DFTK_PROJECT}", "-e", script],
        check=True,
        text=True,
        capture_output=True,
    )
    match = re.search(r"SI_EWALD=([-+0-9.eE]+)", proc.stdout)
    if not match:
        raise AssertionError(f"failed to parse DFTK Ewald output:\n{proc.stdout}\n{proc.stderr}")
    return float(match.group(1))


def test_step7_si_ewald_matches_dftk() -> None:
    julia_bin = _find_julia()
    if julia_bin is None:
        pytest.skip("julia is unavailable; set MaterialDFT_JULIA_BIN or install julia in PATH")
    if _DFTK_PROJECT is None or not _DFTK_PROJECT.is_dir():
        pytest.skip("DFTK.jl project is unavailable; set MaterialDFT_DFTK_PROJECT")

    cpp = materialdft_cpp_core.test_ewald_ion_ion(
        [[0.0, 5.43 / 2.0, 5.43 / 2.0], [5.43 / 2.0, 0.0, 5.43 / 2.0], [5.43 / 2.0, 5.43 / 2.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        [4.0, 4.0],
        compute_stress=False,
    )["energy_ha"]
    dftk = _dftk_si_ewald_ha(julia_bin)

    assert abs(cpp - dftk) < 1e-10
