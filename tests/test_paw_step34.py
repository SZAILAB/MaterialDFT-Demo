from __future__ import annotations

from pathlib import Path

import pytest

import materialdft_cpp_core
from materialdft.backends.cpp_core import CppCoreBackend
from materialdft.models import SimulationSpec


HA_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step34_paw_initial_atomic_density_formula_surface() -> None:
    out = materialdft_cpp_core.test_paw_initial_atomic_density_formula_surface()

    assert out["n_atoms"] == 2
    assert out["n_projectors"] == 2
    assert out["atomic_superposition_integral"] == pytest.approx(
        out["atomic_superposition_expected_integral"],
        abs=1e-12,
    )
    assert out["atomic_superposition_integral_abs"] == pytest.approx(0.0, abs=1e-12)
    assert out["atomic_superposition_linearity_abs"] == pytest.approx(0.0, abs=1e-12)
    assert out["reference_density_symmetry_abs"] == pytest.approx(0.0, abs=1e-15)
    assert out["reference_matrix_charge"] != pytest.approx(0.0, abs=1e-14)
    assert out["reference_matrix_charge_formula_abs"] == pytest.approx(0.0, abs=1e-14)
    assert out["augmentation_charge_closure_abs"] == pytest.approx(0.0, abs=1e-12)
    assert out["onsite_energy_split_abs"] == pytest.approx(0.0, abs=1e-14)


def _spec(
    *,
    element: str = "Si",
    potentials: list[dict] | None = None,
    runtime_policy: dict | None = None,
) -> SimulationSpec:
    a_ang = 10.0 * BOHR_TO_ANG
    return SimulationSpec(
        case_id="step34_case",
        mode="static",
        input={
            "structure": {
                "lattice": [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]],
                "coordinate_mode": "Direct",
                "atoms": [
                    {"element": element, "position": [0.0, 0.0, 0.0]},
                    {"element": element, "position": [0.5, 0.5, 0.5]},
                ],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * HA_TO_EV,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1.0e-6,
                "ismear": 0,
                "nelm": 40,
                "mix_beta": 0.4,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
            "potentials": potentials or [],
        },
        resources={},
        runtime_policy=runtime_policy or {},
    )


def test_step34_resolve_potcar_by_element_from_root_set_and_tag(tmp_path: Path) -> None:
    potcar = tmp_path / "potcars" / "potpaw_PBE.64" / "Si_pv" / "POTCAR"
    potcar.parent.mkdir(parents=True, exist_ok=True)
    potcar.write_text("synthetic POTCAR\n", encoding="utf-8")

    spec = _spec(
        potentials=[{"element": "Si", "tag": "Si_pv"}],
        runtime_policy={"potcar_root": str(tmp_path / "potcars"), "potcar_set": "potpaw_PBE.64"},
    )
    backend = CppCoreBackend()
    resolved = backend._resolve_paw_potcar_by_element(spec)

    assert resolved == {"Si": str(potcar.resolve())}


def test_step34_relative_potcar_path_enables_paw_mode_and_resource_map(tmp_path: Path) -> None:
    source_case_dir = tmp_path / "case"
    potcar = source_case_dir / "Si" / "POTCAR"
    potcar.parent.mkdir(parents=True, exist_ok=True)
    potcar.write_text("synthetic POTCAR\n", encoding="utf-8")

    spec = _spec(
        potentials=[{"element": "Si", "potcar_path": "Si/POTCAR"}],
        runtime_policy={"source_case_dir": str(source_case_dir)},
    )
    backend = CppCoreBackend()
    overrides = backend._build_potential_overrides(spec)

    assert overrides["runtime_policy"]["potential_mode"] == "PAW"
    assert overrides["resources"]["potential_mode"] == "PAW"
    assert overrides["resources"]["potcar_by_element"]["Si"] == str(potcar.resolve())


def test_step34_upf_only_keeps_nc_pp_mode() -> None:
    spec = _spec(
        potentials=[{"element": "Si", "upf_path": "/tmp/Si.upf"}],
        runtime_policy={},
    )
    backend = CppCoreBackend()
    overrides = backend._build_potential_overrides(spec)

    assert overrides["runtime_policy"]["potential_mode"] == "NC_PP"
    assert overrides["resources"]["potential_mode"] == "NC_PP"
    assert "potcar_by_element" not in overrides["resources"]


def test_step34_upf_reference_wins_over_potcar_root_hint(tmp_path: Path) -> None:
    spec = _spec(
        potentials=[{"element": "Si", "upf_path": "/tmp/Si.upf"}],
        runtime_policy={"potcar_root": str(tmp_path / "potcars"), "potcar_set": "potpaw_PBE.64"},
    )
    backend = CppCoreBackend()
    assert backend._detect_potential_mode(spec) == "NC_PP"


def test_step34_explicit_nc_pp_override_wins_over_potcar_path(tmp_path: Path) -> None:
    potcar = tmp_path / "Si" / "POTCAR"
    potcar.parent.mkdir(parents=True, exist_ok=True)
    potcar.write_text("synthetic POTCAR\n", encoding="utf-8")
    spec = _spec(
        potentials=[{"element": "Si", "potcar_path": str(potcar)}],
        runtime_policy={"potential_mode": "NC_PP"},
    )
    backend = CppCoreBackend()
    assert backend._detect_potential_mode(spec) == "NC_PP"


class _LibxcUnavailableStubModule:
    def __init__(self) -> None:
        self.requested_xc: list[str] = []

    def test_libxc_lda(self, _rho: list[float]) -> dict[str, bool]:
        return {"available": False}

    def execute_case(self, request: dict) -> dict:
        settings = request.get("input", {}).get("settings", {})
        xc = str(settings.get("xc", "")).strip().upper()
        self.requested_xc.append(xc)
        if xc in {"PBE", "PBESOL"}:
            return {
                "output": {
                    "status": "error",
                    "error": {
                        "type": "RUNTIME_ERROR",
                        "stage": "PREPARE",
                        "message": "XC requested but cpp_core was built without Libxc support",
                    },
                    "warnings": [],
                },
                "diagnostics": {},
                "run_meta": {},
            }
        return {
            "output": {"status": "ok", "warnings": []},
            "diagnostics": {},
            "run_meta": {},
        }


def _xc_request(*, xc: str, allow_xc_fallback: bool) -> dict:
    return {
        "case_id": "step34_xc_fallback",
        "mode": "static",
        "input": {"settings": {"xc": xc}},
        "resources": {},
        "runtime_policy": {"allow_xc_fallback": allow_xc_fallback},
    }


def test_step34_libxc_missing_downgrades_pbe_to_none_when_fallback_enabled() -> None:
    backend = CppCoreBackend()
    module = _LibxcUnavailableStubModule()

    payload = backend._invoke_cpp(module, _xc_request(xc="PBE", allow_xc_fallback=True))

    assert module.requested_xc == ["NONE"]
    assert payload["output"]["status"] == "ok"
    warnings_obj = payload["output"]["warnings"]
    assert any("downgraded xc=PBE to NONE" in item for item in warnings_obj)
    assert payload["run_meta"]["xc_fallback_applied"] is True
    assert payload["run_meta"]["xc_requested_original"] == "PBE"
    assert payload["run_meta"]["xc_fallback_target"] == "NONE"


def test_step34_libxc_missing_keeps_error_when_fallback_disabled() -> None:
    backend = CppCoreBackend()
    module = _LibxcUnavailableStubModule()

    payload = backend._invoke_cpp(module, _xc_request(xc="PBE", allow_xc_fallback=False))

    assert module.requested_xc == ["PBE"]
    assert payload["output"]["status"] == "error"
    assert payload["output"]["error"]["stage"] == "PREPARE"
    assert "Libxc" in payload["output"]["error"]["message"]
