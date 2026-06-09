from __future__ import annotations

from pathlib import Path

import pytest

import materialdft_cpp_core

from test_cpp_core import _synthetic_potcar_text


pytestmark = pytest.mark.skipif(
    not materialdft_cpp_core.is_available(),
    reason="materialdft_cpp_core binary module is unavailable",
)


HA_TO_EV = 27.211386245988


def _run_cpp(req: dict) -> dict:
    out = materialdft_cpp_core.execute_case(req)
    assert out["output"]["status"] == "ok", out
    return out


def _spin_seed_request(
    magmom: list[float],
    *,
    element: str = "H",
    potcar_path: str | None = None,
) -> dict:
    req = {
        "case_id": f"magmom_seed_{element}_{'_'.join(str(x) for x in magmom)}",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": element, "position": [0.125, 0.125, 0.125]},
                    {"element": element, "position": [0.375, 0.375, 0.125]},
                    {"element": element, "position": [0.625, 0.125, 0.625]},
                    {"element": element, "position": [0.875, 0.875, 0.625]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "nelm": 1,
                "mix_beta": 0.3,
                "rho_tol_inf": 1e-8,
                "sigma_ev": 0.05,
                "ismear": -1,
                "ispin": 2,
                "magmom": magmom,
                "use_nonlocal": False,
                "skip_scf": True,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {},
    }
    if potcar_path is not None:
        req["input"]["potentials"] = [{"element": element, "potcar_path": potcar_path}]
        req["runtime_policy"]["paw_runtime_experimental"] = True
    return req


def _magnetization_density(out: dict) -> list[float]:
    rho_up = [float(x) for x in out["output"]["rho_up_r"]]
    rho_dn = [float(x) for x in out["output"]["rho_dn_r"]]
    return [up - dn for up, dn in zip(rho_up, rho_dn)]


def _site_magnetization(out: dict, frac_position: list[float]) -> float:
    fft = tuple(int(x) for x in out["output"]["fft_size"])
    ny, nz = fft[1], fft[2]
    ix = round(frac_position[0] * fft[0]) % fft[0]
    iy = round(frac_position[1] * fft[1]) % fft[1]
    iz = round(frac_position[2] * fft[2]) % fft[2]
    flat_idx = ix * ny * nz + iy * nz + iz
    magnetization = _magnetization_density(out)
    return magnetization[flat_idx]


def test_magmom_seed_skip_scf_spin_path_returns_initial_spin_density() -> None:
    out = _run_cpp(_spin_seed_request([0.5, 0.5, 0.5, 0.5]))

    assert out["run_meta"]["scf_stop_reason_internal"] == "skip_scf"
    assert out["output"]["scf_steps"] == 0
    assert out["run_meta"]["initial_spin_density_generated"] is True
    assert out["run_meta"]["initial_spin_seed_mode"] == "atomwise_magmom_seed_uniform_total_density"
    assert out["run_meta"]["initial_magmom_by_atom"] == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-12)
    assert len(out["output"]["rho_up_r"]) == len(out["output"]["rho_dn_r"]) > 0


def test_magmom_seed_same_total_different_distribution_changes_initial_spin_density() -> None:
    out_uniform = _run_cpp(_spin_seed_request([0.5, 0.5, 0.5, 0.5]))
    out_clustered = _run_cpp(_spin_seed_request([2.0, 0.0, 0.0, 0.0]))

    magnetization_uniform = _magnetization_density(out_uniform)
    magnetization_clustered = _magnetization_density(out_clustered)
    max_diff = max(abs(a - b) for a, b in zip(magnetization_uniform, magnetization_clustered))

    assert out_uniform["output"]["magnetization_mu_b"] == pytest.approx(2.0, abs=1e-6)
    assert out_clustered["output"]["magnetization_mu_b"] == pytest.approx(2.0, abs=1e-6)
    assert max_diff > 1e-4


def test_magmom_seed_afm_has_local_sign_change_and_nonnegative_channels() -> None:
    out = _run_cpp(_spin_seed_request([2.0, -2.0, 2.0, -2.0]))

    assert out["output"]["magnetization_mu_b"] == pytest.approx(0.0, abs=1e-6)
    assert _site_magnetization(out, [0.125, 0.125, 0.125]) > 0.0
    assert _site_magnetization(out, [0.375, 0.375, 0.125]) < 0.0
    assert _site_magnetization(out, [0.625, 0.125, 0.625]) > 0.0
    assert _site_magnetization(out, [0.875, 0.875, 0.625]) < 0.0

    rho_up = [float(x) for x in out["output"]["rho_up_r"]]
    rho_dn = [float(x) for x in out["output"]["rho_dn_r"]]
    assert min(rho_up) >= -1e-12
    assert min(rho_dn) >= -1e-12


def test_magmom_seed_paw_prefers_atomic_rho_localization(tmp_path: Path) -> None:
    potcar_path = tmp_path / "Xx_magmom_seed.POTCAR"
    potcar_path.write_text(_synthetic_potcar_text(), encoding="utf-8")

    out = _run_cpp(_spin_seed_request([0.5, 0.5, 0.5, 0.5], element="Xx", potcar_path=str(potcar_path)))

    assert out["run_meta"]["potential_mode"] == "PAW"
    assert out["run_meta"]["initial_spin_seed_localization"] == "potcar_atomic_rho"
