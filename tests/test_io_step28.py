from __future__ import annotations

from pathlib import Path

import pytest

import materialdft_cpp_core
from materialdft.backends.cpp_core import CppCoreBackend
from materialdft.core.store import RunPaths
from materialdft.models import SimulationSpec
from materialdft.parsers.vasprun import parse_vasprun_output


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903
REPO_ROOT = Path(__file__).resolve().parents[1]


def _paths(tmp_path: Path) -> RunPaths:
    run_dir = tmp_path / "run"
    artifacts_dir = run_dir / "artifacts"
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_dir=run_dir,
        spec_file=run_dir / "spec.json",
        state_file=run_dir / "state.json",
        result_file=run_dir / "result.json",
        artifacts_dir=artifacts_dir,
    )


def _spec(*, ediff: float = 1.0e-6, rho_tol_inf: float | None = None, isym: int | None = 1) -> SimulationSpec:
    a_ang = 10.0 * BOHR_TO_ANG
    settings = {
        "xc": "NONE",
        "encut_ev": 6.0 * HA_TO_EV,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
        "ediff": ediff,
        "ismear": 0,
        "nelm": 30,
        "mix_beta": 0.4,
        "nbands": 6,
        "compute_stress": True,
    }
    if isym is not None:
        settings["isym"] = isym
    if rho_tol_inf is not None:
        settings["rho_tol_inf"] = rho_tol_inf
    return SimulationSpec(
        case_id="step28_static_h2",
        mode="static",
        input={
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": "H", "position": [0.0, 0.0, 0.0]},
                    {"element": "H", "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": settings,
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        resources={},
        runtime_policy={"upf_root": str(REPO_ROOT / "data" / "pseudopotentials" / "sg15")},
    )


def _parse_contcar(path: Path) -> tuple[list[list[float]], list[list[float]]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scale = float(lines[1].split()[0])
    lattice = [[float(x) * scale for x in lines[2 + i].split()[:3]] for i in range(3)]
    counts = [int(x) for x in lines[6].split()]
    n_atoms = sum(counts)
    pos_start = 8
    positions = [[float(x) for x in lines[pos_start + i].split()[:3]] for i in range(n_atoms)]
    return lattice, positions


def _parse_eigenval_counts(path: Path) -> tuple[int, int, int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    tokens = lines[5].split()
    return int(tokens[0]), int(tokens[1]), int(tokens[2])


def _parse_outcar_positions(path: Path, n_atoms: int) -> list[list[float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    marker = "POSITION                                       TOTAL-FORCE (eV/Angst)"
    start = -1
    for idx, line in enumerate(lines):
        if marker in line:
            start = idx + 2
            break
    if start < 0:
        raise AssertionError("OUTCAR missing POSITION/TOTAL-FORCE section")
    positions: list[list[float]] = []
    for i in range(n_atoms):
        tokens = lines[start + i].split()
        if len(tokens) < 6:
            raise AssertionError("OUTCAR POSITION line is malformed")
        positions.append([float(tokens[0]), float(tokens[1]), float(tokens[2])])
    return positions


def _parse_chgcar_grid_and_values(path: Path, n_atoms: int) -> tuple[list[int], list[float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    grid_index = 8 + n_atoms + 1
    grid = [int(x) for x in lines[grid_index].split()[:3]]
    n_grid = grid[0] * grid[1] * grid[2]
    values: list[float] = []
    for line in lines[grid_index + 1 :]:
        for token in line.split():
            values.append(float(token))
            if len(values) == n_grid:
                return grid, values
    return grid, values


def test_step28_io_roundtrip_and_band_count(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    backend = CppCoreBackend()
    paths = _paths(tmp_path)
    spec = _spec()
    result = backend.execute(spec, paths)
    assert result.output["status"] == "ok"

    artifacts = paths.artifacts_dir
    expected = ["vasprun.xml", "CONTCAR", "CHGCAR", "OUTCAR", "OSZICAR", "EIGENVAL", "DOSCAR"]
    for name in expected:
        p = artifacts / name
        assert p.exists(), f"missing output file: {name}"
        assert p.stat().st_size > 0

    parsed = parse_vasprun_output(
        vasprun_path=artifacts / "vasprun.xml",
        mode=spec.mode,
        settings=spec.input["settings"],
        atom_count=len(spec.input["structure"]["atoms"]),
    )
    assert parsed["status"] == "ok"
    assert parsed["energy_free_ev"] == pytest.approx(result.output["energy_free_ev"], abs=1.0e-6)
    assert parsed["scf_steps"] == result.output["scf_steps"]
    assert len(parsed["forces_ev_per_a"]) == len(spec.input["structure"]["atoms"])
    vasprun_text = (artifacts / "vasprun.xml").read_text(encoding="utf-8")
    assert '<i name="MaterialDFT_CONVERGED_ELECTRONIC" type="logical"> T </i>' in vasprun_text
    assert '<i name="MaterialDFT_ELECTRONIC_STOP_REASON" type="string">ediff_reached</i>' in vasprun_text
    assert '<i name="PREC" type="string">Normal</i>' in vasprun_text
    assert '<i name="LREAL" type="logical"> F </i>' in vasprun_text
    outcar_text = (artifacts / "OUTCAR").read_text(encoding="utf-8")
    assert "PREC  = Normal" in outcar_text
    assert "LREAL = False" in outcar_text
    assert outcar_text.count("Free energy of the ion-electron system") == result.output["scf_steps"]
    outcar_rows = result.diagnostics["scf"].get("outcar_energy_rows_ev")
    assert isinstance(outcar_rows, list)
    assert len(outcar_rows) == result.output["scf_steps"]
    oszicar_lines = (artifacts / "OSZICAR").read_text(encoding="utf-8").splitlines()
    assert oszicar_lines[0] == "       N       E                     dE             d eps       ncg     rms          rms(c)"
    assert oszicar_lines[1].startswith("DAV:")
    assert oszicar_lines[-1].lstrip().startswith("1 F=")

    contcar_lattice, contcar_positions = _parse_contcar(artifacts / "CONTCAR")
    src_lattice = spec.input["structure"]["lattice"]
    for i in range(3):
        for j in range(3):
            assert contcar_lattice[i][j] == pytest.approx(src_lattice[i][j], abs=1.0e-10)
    assert len(contcar_positions) == len(spec.input["structure"]["atoms"])

    _nelect, _nk, nbands = _parse_eigenval_counts(artifacts / "EIGENVAL")
    assert nbands == int(spec.input["settings"]["nbands"])

    outcar_positions = _parse_outcar_positions(artifacts / "OUTCAR", len(spec.input["structure"]["atoms"]))
    lattice = spec.input["structure"]["lattice"]
    frac_positions = [atom["position"] for atom in spec.input["structure"]["atoms"]]
    expected_cart: list[list[float]] = []
    for frac in frac_positions:
        expected_cart.append(
            [
                lattice[0][0] * frac[0] + lattice[1][0] * frac[1] + lattice[2][0] * frac[2],
                lattice[0][1] * frac[0] + lattice[1][1] * frac[1] + lattice[2][1] * frac[2],
                lattice[0][2] * frac[0] + lattice[1][2] * frac[1] + lattice[2][2] * frac[2],
            ]
        )
    for p_out, p_ref in zip(outcar_positions, expected_cart):
        assert p_out[0] == pytest.approx(p_ref[0], abs=1.0e-8)
        assert p_out[1] == pytest.approx(p_ref[1], abs=1.0e-8)
        assert p_out[2] == pytest.approx(p_ref[2], abs=1.0e-8)

    chgcar_grid, chgcar_values = _parse_chgcar_grid_and_values(
        artifacts / "CHGCAR",
        len(spec.input["structure"]["atoms"]),
    )
    assert chgcar_grid == list(result.run_meta["fft_size_fine"])
    assert len(chgcar_values) == chgcar_grid[0] * chgcar_grid[1] * chgcar_grid[2]
    assert sum(chgcar_values) / len(chgcar_values) == pytest.approx(
        float(result.run_meta["n_electrons"]),
        abs=1.0e-6,
    )


def test_step28_io_roundtrip_preserves_non_ediff_stop_reason(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    backend = CppCoreBackend()
    paths = _paths(tmp_path)
    spec = _spec(ediff=1.0e-12, rho_tol_inf=1.0e-6)
    result = backend.execute(spec, paths)
    assert result.output["status"] == "ok"
    assert result.output["electronic_stop_reason"] == "other"

    parsed = parse_vasprun_output(
        vasprun_path=paths.artifacts_dir / "vasprun.xml",
        mode=spec.mode,
        settings=spec.input["settings"],
        atom_count=len(spec.input["structure"]["atoms"]),
    )
    assert parsed["status"] == "ok"
    assert parsed["converged_electronic"] is True
    assert parsed["electronic_stop_reason"] == "other"
    vasprun_text = (paths.artifacts_dir / "vasprun.xml").read_text(encoding="utf-8")
    assert '<i name="MaterialDFT_ELECTRONIC_STOP_REASON" type="string">other</i>' in vasprun_text


def test_step28_io_roundtrip_defaults_missing_isym_to_vasp_semantics(tmp_path: Path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    backend = CppCoreBackend()
    paths = _paths(tmp_path)
    spec = _spec(isym=None)
    result = backend.execute(spec, paths)
    assert result.output["status"] == "ok"
    assert result.run_meta["isym"] == 2

    vasprun_text = (paths.artifacts_dir / "vasprun.xml").read_text(encoding="utf-8")
    assert '<i name="ISYM" type="int">2</i>' in vasprun_text
    outcar_text = (paths.artifacts_dir / "OUTCAR").read_text(encoding="utf-8")
    assert "ISYM  =      2" in outcar_text
