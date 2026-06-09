from __future__ import annotations

import copy

import pytest

from materialdft.backends.cpp_core import CppCoreBackend
from materialdft.backends.types import BackendExecutionError
from materialdft.models import SimulationSpec


def _frac_to_cart(frac: list[float], lattice: list[list[float]]) -> list[float]:
    return [
        lattice[0][0] * frac[0] + lattice[1][0] * frac[1] + lattice[2][0] * frac[2],
        lattice[0][1] * frac[0] + lattice[1][1] * frac[1] + lattice[2][1] * frac[2],
        lattice[0][2] * frac[0] + lattice[1][2] * frac[1] + lattice[2][2] * frac[2],
    ]


def _lattice_volume(lattice: list[list[float]]) -> float:
    a = [
        [lattice[0][0], lattice[1][0], lattice[2][0]],
        [lattice[0][1], lattice[1][1], lattice[2][1]],
        [lattice[0][2], lattice[1][2], lattice[2][2]],
    ]
    return (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )


def _base_spec(
    *,
    atoms: list[dict],
    lattice: list[list[float]],
    settings_updates: dict,
) -> SimulationSpec:
    settings = {
        "xc": "NONE",
        "encut_ev": 200.0,
        "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
        "ediff": 1e-6,
        "ismear": 0,
        "nelm": 20,
        "mix_beta": 0.4,
        "ibrion": 2,
        "isif": 2,
        "ediffg": -0.2,
        "nsw": 60,
        "potim": 0.5,
    }
    settings.update(settings_updates)
    return SimulationSpec(
        case_id="relax_mock",
        mode="relax",
        input={
            "structure": {
                "lattice": copy.deepcopy(lattice),
                "coordinate_mode": "Direct",
                "atoms": copy.deepcopy(atoms),
            },
            "settings": settings,
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        resources={},
        runtime_policy={},
    )


def _harmonic_stub(
    *,
    eq_cart_by_atom: list[list[float]],
    k_diag_by_atom: list[list[float]] | None = None,
    volume_ref: float | None = None,
    bulk_kbar: float = 0.0,
):
    if k_diag_by_atom is None:
        k_diag_by_atom = [[1.0, 1.0, 1.0] for _ in eq_cart_by_atom]

    def _invoke(request: dict) -> dict:
        structure = request["input"]["structure"]
        settings = request["input"]["settings"]
        lattice = [[float(x) for x in row] for row in structure["lattice"]]
        atoms = structure["atoms"]

        energy = 0.0
        forces: list[list[float]] = []
        for idx, atom in enumerate(atoms):
            frac = [float(atom["position"][0]), float(atom["position"][1]), float(atom["position"][2])]
            cart = _frac_to_cart(frac, lattice)
            eq_cart = eq_cart_by_atom[idx]
            k_diag = k_diag_by_atom[idx]
            dx = [cart[0] - eq_cart[0], cart[1] - eq_cart[1], cart[2] - eq_cart[2]]
            energy += 0.5 * (
                k_diag[0] * dx[0] * dx[0]
                + k_diag[1] * dx[1] * dx[1]
                + k_diag[2] * dx[2] * dx[2]
            )
            forces.append(
                [
                    -k_diag[0] * dx[0],
                    -k_diag[1] * dx[1],
                    -k_diag[2] * dx[2],
                ]
            )

        stress_kbar = None
        if settings.get("compute_stress") and volume_ref is not None:
            v = _lattice_volume(lattice)
            hydro = bulk_kbar * ((v / volume_ref) - 1.0)
            energy += 0.5 * bulk_kbar * ((v / volume_ref) - 1.0) ** 2
            stress_kbar = [[hydro, 0.0, 0.0], [0.0, hydro, 0.0], [0.0, 0.0, hydro]]

        output = {
            "status": "ok",
            "converged_electronic": True,
            "electronic_stop_reason": "ediff_reached",
            "energy_free_ev": energy,
            "energy_no_entropy_ev": energy,
            "energy_sigma0_ev": energy,
            "energy_per_atom_ev": energy / max(1, len(atoms)),
            "energy_per_atom_kind": "sigma0",
            "forces_ev_per_a": forces,
            "forces_semantics": "raw_physical_pre_constraint_projection",
            "scf_steps": 3,
            "warnings": [],
        }
        if stress_kbar is not None:
            output["stress_kbar"] = stress_kbar

        return {
            "output": output,
            "diagnostics": {
                "scf": {"steps": 3, "converged": True, "stop_reason": "ediff_reached"},
                "errors": [],
            },
            "run_meta": {},
        }

    return _invoke


def _run_relax(spec: SimulationSpec, stub_invoke) -> dict:
    backend = CppCoreBackend()
    backend._module = object()
    backend._invoke_cpp = lambda module, request: stub_invoke(request)
    return backend._execute_relax(backend._module, spec)


def test_step22_relax_internal_static_point_preserves_explicit_low_nelm_without_gate_profile() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [{"element": "H", "position": [0.0, 0.0, 0.0]}]
    spec = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.2, "nsw": 1, "potim": 0.5, "nelm": 8},
    )

    seen_settings: list[dict] = []

    def _stub(request: dict) -> dict:
        seen_settings.append(copy.deepcopy(request["input"]["settings"]))
        return {
            "output": {
                "status": "ok",
                "converged_electronic": True,
                "electronic_stop_reason": "ediff_reached",
                "energy_free_ev": 0.0,
                "energy_no_entropy_ev": 0.0,
                "energy_sigma0_ev": 0.0,
                "energy_per_atom_ev": 0.0,
                "energy_per_atom_kind": "sigma0",
                "forces_ev_per_a": [[0.0, 0.0, 0.0]],
                "forces_semantics": "raw_physical_pre_constraint_projection",
                "scf_steps": 1,
                "warnings": [],
            },
            "diagnostics": {
                "scf": {"steps": 1, "converged": True, "stop_reason": "ediff_reached"},
                "errors": [],
            },
            "run_meta": {},
        }

    out = _run_relax(spec, _stub)["output"]

    assert out["status"] == "ok"
    assert seen_settings
    assert seen_settings[0]["nelm"] == 8


def test_step22_relax_internal_static_point_clamps_low_nelm_only_when_gate_profile_requests_it() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [{"element": "H", "position": [0.0, 0.0, 0.0]}]
    spec = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.2, "nsw": 1, "potim": 0.5, "nelm": 8},
    )
    spec.runtime_policy = {"gate_profile": {"name": "bounded", "min_nelm": 60}}

    seen_settings: list[dict] = []

    def _stub(request: dict) -> dict:
        seen_settings.append(copy.deepcopy(request["input"]["settings"]))
        return {
            "output": {
                "status": "ok",
                "converged_electronic": True,
                "electronic_stop_reason": "ediff_reached",
                "energy_free_ev": 0.0,
                "energy_no_entropy_ev": 0.0,
                "energy_sigma0_ev": 0.0,
                "energy_per_atom_ev": 0.0,
                "energy_per_atom_kind": "sigma0",
                "forces_ev_per_a": [[0.0, 0.0, 0.0]],
                "forces_semantics": "raw_physical_pre_constraint_projection",
                "scf_steps": 1,
                "warnings": [],
            },
            "diagnostics": {
                "scf": {"steps": 1, "converged": True, "stop_reason": "ediff_reached"},
                "errors": [],
            },
            "run_meta": {},
        }

    out = _run_relax(spec, _stub)["output"]

    assert out["status"] == "ok"
    assert seen_settings
    assert seen_settings[0]["nelm"] == 60


def test_step22_cg_converges_under_force_threshold() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [{"element": "H", "position": [0.0, 0.0, 0.0]}]
    spec = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.2, "nsw": 30, "potim": 0.5},
    )
    stub = _harmonic_stub(eq_cart_by_atom=[[2.0, 2.0, 2.0]])

    result = _run_relax(spec, stub)
    out = result["output"]

    assert out["status"] == "ok"
    assert out["converged_ionic"] is True
    assert out["ionic_stop_reason"] == "force_threshold"
    assert out["ionic_steps"] < 10
    assert len(out["ionic_trajectory"]) == out["ionic_steps"]

    final_frac = out["final_structure"]["atoms"][0]["position"]
    final_cart = _frac_to_cart(final_frac, out["final_structure"]["lattice"])
    assert abs(final_cart[0] - 2.0) < 0.1
    assert abs(final_cart[1] - 2.0) < 0.1
    assert abs(final_cart[2] - 2.0) < 0.1


def test_step22_reuses_density_guess_between_ionic_steps() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [{"element": "H", "position": [0.0, 0.0, 0.0]}]
    spec = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.2, "nsw": 5, "potim": 0.3},
    )

    seen_settings: list[dict] = []
    call_idx = {"n": 0}
    rho_step1 = [0.1, 0.2, 0.3]
    rho_step2 = [0.4, 0.5, 0.6]

    def _stub(request: dict) -> dict:
        call_idx["n"] += 1
        settings = copy.deepcopy(request["input"]["settings"])
        seen_settings.append(settings)
        if call_idx["n"] == 1:
            forces = [[1.0, 0.0, 0.0]]
            rho = rho_step1
            energy = 1.0
        else:
            forces = [[0.0, 0.0, 0.0]]
            rho = rho_step2
            energy = 0.0
        output = {
            "status": "ok",
            "converged_electronic": True,
            "electronic_stop_reason": "ediff_reached",
            "energy_free_ev": energy,
            "energy_no_entropy_ev": energy,
            "energy_sigma0_ev": energy,
            "energy_per_atom_ev": energy,
            "energy_per_atom_kind": "sigma0",
            "forces_ev_per_a": forces,
            "forces_semantics": "raw_physical_pre_constraint_projection",
            "scf_steps": 3,
            "rho_r": rho,
            "warnings": [],
        }
        return {
            "output": output,
            "diagnostics": {
                "scf": {"steps": 3, "converged": True, "stop_reason": "ediff_reached"},
                "errors": [],
            },
            "run_meta": {},
        }

    out = _run_relax(spec, _stub)["output"]
    assert out["status"] == "ok"
    assert out["converged_ionic"] is True
    assert len(seen_settings) >= 2
    assert seen_settings[0].get("return_density") is True
    assert "initial_rho_r" not in seen_settings[0]
    assert seen_settings[1].get("initial_rho_r") == rho_step1


def test_step22_negative_nelmdl_only_applies_to_first_ionic_step() -> None:
    backend = CppCoreBackend()
    first_step = {"NELMDL": -2}
    second_step = {"NELMDL": -2}
    positive = {"NELMDL": 2}

    backend._apply_relax_nelmdl_ionic_step(first_step, 1)
    backend._apply_relax_nelmdl_ionic_step(second_step, 2)
    backend._apply_relax_nelmdl_ionic_step(positive, 2)

    assert first_step == {"NELMDL": -2}
    assert second_step["NELMDL"] == -2
    assert second_step["nelmdl"] == 0
    assert positive == {"NELMDL": 2}


def test_step23_lbfgs_not_worse_than_cg() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [{"element": "Si", "position": [0.0, 0.0, 0.0]}]
    stub = _harmonic_stub(
        eq_cart_by_atom=[[2.0, 2.0, 2.0]],
        k_diag_by_atom=[[1.0, 2.0, 3.0]],
    )

    spec_cg = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.08, "nsw": 80, "potim": 0.4},
    )
    spec_lbfgs = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 1, "isif": 2, "ediffg": -0.08, "nsw": 80, "potim": 0.4},
    )

    cg = _run_relax(spec_cg, stub)
    lb = _run_relax(spec_lbfgs, stub)

    assert cg["output"]["status"] == "ok"
    assert lb["output"]["status"] == "ok"

    n_cg = int(cg["output"]["ionic_steps"])
    n_lb = int(lb["output"]["ionic_steps"])

    scf_cg = int(cg["run_meta"].get("scf_evaluations", n_cg))
    scf_lb = int(lb["run_meta"].get("scf_evaluations", n_lb))
    # CG now performs line-search evaluations, so SCF work is the primary
    # "not worse than CG" metric when ionic step counts are not directly comparable.
    assert (n_lb <= n_cg) or (scf_lb < scf_cg)
    assert (n_lb < 0.8 * n_cg) or (scf_lb <= scf_cg)

    # 0.1 mHa ~= 0.00272 eV
    assert abs(float(lb["output"]["energy_free_ev"]) - float(cg["output"]["energy_free_ev"])) < 0.0028


def test_step24_isif2_keeps_lattice_and_isif3_relaxes_volume() -> None:
    v_ref = 6.0 * 6.0 * 6.0
    scale = (1.05) ** (1.0 / 3.0)
    lattice_expanded = [[6.0 * scale, 0.0, 0.0], [0.0, 6.0 * scale, 0.0], [0.0, 0.0, 6.0 * scale]]
    atoms = [{"element": "Si", "position": [0.0, 0.0, 0.0]}]
    stub = _harmonic_stub(
        eq_cart_by_atom=[[0.0, 0.0, 0.0]],
        k_diag_by_atom=[[0.0, 0.0, 0.0]],
        volume_ref=v_ref,
        bulk_kbar=200.0,
    )

    spec_isif2 = _base_spec(
        atoms=atoms,
        lattice=lattice_expanded,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.01, "nsw": 20, "potim": 0.3},
    )
    out_isif2 = _run_relax(spec_isif2, stub)["output"]
    assert out_isif2["status"] == "ok"
    assert out_isif2["final_structure"]["lattice"] == lattice_expanded

    spec_isif3 = _base_spec(
        atoms=atoms,
        lattice=lattice_expanded,
        settings_updates={"ibrion": 2, "isif": 3, "ediffg": -0.01, "nsw": 120, "potim": 0.3},
    )
    out_isif3 = _run_relax(spec_isif3, stub)["output"]
    assert out_isif3["status"] == "ok"
    assert out_isif3["converged_ionic"] is True

    final_vol = _lattice_volume(out_isif3["final_structure"]["lattice"])
    assert abs(final_vol / v_ref - 1.0) < 0.01

    final_metric = float(out_isif3["ionic_trajectory"][-1]["cell_metric_kbar"])
    assert final_metric < 1.05


def test_step25_selective_dynamics_freezes_frozen_atoms_exactly() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [
        {"element": "Si", "position": [0.0, 0.0, 0.0], "selective_dynamics": [False, False, False]},
        {"element": "Si", "position": [0.0, 0.0, 0.0], "selective_dynamics": [True, True, True]},
    ]
    spec = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 2, "isif": 2, "ediffg": -0.2, "nsw": 80, "potim": 0.5},
    )
    stub = _harmonic_stub(eq_cart_by_atom=[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])

    out = _run_relax(spec, stub)["output"]
    assert out["status"] == "ok"

    frozen = out["final_structure"]["atoms"][0]["position"]
    free = out["final_structure"]["atoms"][1]["position"]
    assert frozen == [0.0, 0.0, 0.0]
    assert free != [0.0, 0.0, 0.0]


def test_step26_relax_trace_and_invalid_isif_error() -> None:
    lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
    atoms = [{"element": "H", "position": [0.0, 0.0, 0.0]}]
    stub = _harmonic_stub(eq_cart_by_atom=[[2.0, 2.0, 2.0]])

    spec_ok = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"ibrion": 1, "isif": 2, "ediffg": -0.2, "nsw": 30, "potim": 0.5},
    )
    payload = _run_relax(spec_ok, stub)
    assert payload["output"]["status"] == "ok"
    assert "ionic_trajectory" in payload["output"]
    assert payload["diagnostics"]["ionic"]["trace"] == payload["output"]["ionic_trajectory"]

    spec_bad_isif = _base_spec(
        atoms=atoms,
        lattice=lattice,
        settings_updates={"isif": 6},
    )
    with pytest.raises(BackendExecutionError, match="supported values are 2, 3, 4, 7"):
        _run_relax(spec_bad_isif, stub)
