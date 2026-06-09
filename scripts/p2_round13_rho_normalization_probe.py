#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
from pathlib import Path
from typing import Any

import materialdft_cpp_core


HA_TO_EV = 27.211386245988


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _last_pair(text: str, pattern: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing pair pattern: {pattern}")
    a, b = matches[-1]
    return float(a), float(b)


def _parse_outcar_paw_dc_sum(path: Path) -> float:
    text = path.read_text(encoding="utf-8", errors="ignore")
    ps, ae = _last_pair(
        text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
    )
    return ps + ae


def _prepare_input(manifest: dict[str, Any]) -> dict[str, Any]:
    inp = copy.deepcopy(manifest["input"])
    settings = inp["settings"]
    settings["compute_stress"] = True
    settings["encut_ev"] = min(float(settings.get("encut_ev", 80.0)), 80.0)
    settings["ediff"] = max(float(settings.get("ediff", 5e-3)), 5e-3)
    settings["nelm"] = max(int(settings.get("nelm", 0) or 0), 60)
    settings.setdefault("mix_beta", 0.35)
    settings.setdefault("isym", 2)
    kpoints = settings.get("kpoints")
    if isinstance(kpoints, dict) and str(kpoints.get("scheme")) == "Monkhorst-Pack":
        kpoints["grid"] = [1, 1, 1]
    return inp


def _runtime_policy(case_dir: Path, potcar_root: Path) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": True,
        "paw_use_radial_onsite_energy_model": False,
        "paw_apply_alpha_z_correction": True,
        "paw_apply_eatom_reference_shift": True,
        "potcar_root": str(potcar_root),
        "gate_profile": {"name": "bounded", "force_ispin1": False},
    }


def _execute_case(case_dir: Path, potcar_root: Path) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    req = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _runtime_policy(case_dir, potcar_root),
    }
    out = materialdft_cpp_core.execute_case(req)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _reshape_square(flat: list[float], n: int) -> list[list[float]]:
    if n <= 0:
        raise ValueError("n must be positive")
    if len(flat) != n * n:
        raise ValueError(f"flat size mismatch: expected {n*n}, got {len(flat)}")
    out: list[list[float]] = []
    for i in range(n):
        out.append(flat[i * n : (i + 1) * n])
    return out


def _scale_matrix(mat: list[list[float]], scale: float) -> list[list[float]]:
    return [[scale * v for v in row] for row in mat]


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-13 S01 rho_ij normalization probe")
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("runs/eval_bridge_paw_p2_round2_20260304/common16_cases"),
    )
    parser.add_argument("--case-id", default="S01_static_metal_bulk_mp_001")
    parser.add_argument("--potcar-root", type=Path, default=Path("/tmp/potpaw_PBE.64_extract"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p2_round13_rho_normalization_probe_20260304"),
    )
    args = parser.parse_args()

    case_dir = (args.cases_root / args.case_id).resolve()
    potcar_root = args.potcar_root.resolve()
    out_dir = args.out_dir.resolve()
    if not case_dir.exists():
        raise RuntimeError(f"case not found: {case_dir}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")

    manifest = _load_json(case_dir / "manifest.json")
    atoms = manifest["input"]["structure"]["atoms"]
    elements = sorted({str(atom["element"]) for atom in atoms})
    if len(elements) != 1:
        raise RuntimeError(f"expected one element in S01, got {elements}")
    element = elements[0]
    potcar_path = (potcar_root / element / "POTCAR").resolve()
    if not potcar_path.exists():
        raise RuntimeError(f"POTCAR not found: {potcar_path}")

    vasp_dc_sum_ev = _parse_outcar_paw_dc_sum(case_dir / "oracle" / "OUTCAR")

    sq = _execute_case(case_dir, potcar_root)
    sq_ec = sq["output"]["energy_components_ha"]
    sq_rm = sq["run_meta"]
    n_atoms = len(sq["output"]["forces_ev_per_a"])
    if n_atoms <= 0:
        raise RuntimeError("empty atom list in output")

    runtime_dc_sum_ev = float(sq_ec["e_paw_onsite_double_counting_delta"]) * HA_TO_EV
    runtime_dc_per_atom_ev = runtime_dc_sum_ev / float(n_atoms)
    vasp_dc_per_atom_ev = vasp_dc_sum_ev / float(n_atoms)
    target_scale = vasp_dc_per_atom_ev / runtime_dc_per_atom_ev

    atom0_nproj = int(sq_rm["paw_onsite_atom_nproj"][0])
    atom0_rho_flat = [float(v) for v in sq_rm["paw_onsite_atom_rho_matrix_with_ref_flat"][0]]
    atom0_rho = _reshape_square(atom0_rho_flat, atom0_nproj)
    atom0_rho_trace = sum(atom0_rho[i][i] for i in range(atom0_nproj))
    atom0_rho_diag0 = atom0_rho[0][0]
    zval_hint = 3.0  # S01 uses Al PAW_PBE (ZVAL=3)
    trace_scale_to_zval = zval_hint / atom0_rho_trace

    scales = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, target_scale, trace_scale_to_zval]

    rows: list[dict[str, Any]] = []
    for scale in scales:
        rho_scaled = _scale_matrix(atom0_rho, float(scale))
        ham = materialdft_cpp_core.test_paw_hamiltonian_energy(
            str(potcar_path),
            dataset_index=0,
            n_atoms_reference=2,
            rho_ij_override=rho_scaled,
        )
        nref = float(ham["n_atoms_reference"])
        dc_per_atom_ev = float(ham["e1_delta_from_split_ha"]) * HA_TO_EV / nref
        rows.append(
            {
                "scale": scale,
                "ham_dc_per_atom_ev": dc_per_atom_ev,
                "gap_to_vasp_ev_per_atom": dc_per_atom_ev - vasp_dc_per_atom_ev,
                "rho_trace_atom0_scaled": atom0_rho_trace * scale,
                "rho_diag0_atom0_scaled": atom0_rho_diag0 * scale,
                "ham_rho_q_single": float(ham["rho_q_single"]),
                "ham_rho_ij_trace": float(ham["rho_ij_trace"]),
            }
        )

    _write_csv(
        out_dir / "s01_round13_rho_scale_probe.csv",
        rows,
        list(rows[0].keys()),
    )

    summary = {
        "case_id": args.case_id,
        "element": element,
        "n_atoms": n_atoms,
        "runtime_dc_per_atom_ev": runtime_dc_per_atom_ev,
        "vasp_dc_per_atom_ev": vasp_dc_per_atom_ev,
        "runtime_gap_to_vasp_ev_per_atom": runtime_dc_per_atom_ev - vasp_dc_per_atom_ev,
        "target_scale_from_dc_ratio": target_scale,
        "atom0_rho_trace_baseline": atom0_rho_trace,
        "atom0_rho_diag0_baseline": atom0_rho_diag0,
        "trace_scale_to_zval3": trace_scale_to_zval,
    }
    _write_csv(out_dir / "s01_round13_rho_scale_summary.csv", [summary], list(summary.keys()))

    info = [
        "# Round 13 Rho-Normalization Probe (S01)",
        "",
        f"- case: {args.case_id}",
        f"- element: {element}",
        f"- runtime PAW DC (eV/atom): {runtime_dc_per_atom_ev:.6f}",
        f"- VASP PAW DC (eV/atom): {vasp_dc_per_atom_ev:.6f}",
        f"- runtime - VASP (eV/atom): {runtime_dc_per_atom_ev - vasp_dc_per_atom_ev:.6f}",
        f"- scale needed by DC ratio: {target_scale:.6f}",
        f"- atom0 rho trace baseline: {atom0_rho_trace:.6f}",
        f"- atom0 rho diag0 baseline: {atom0_rho_diag0:.6f}",
        f"- scale to force trace->ZVAL(3): {trace_scale_to_zval:.6f}",
        "",
        "Interpretation aids:",
        "- If scale=2 is still far from VASP DC, a simple factor-of-2 normalization fix is unlikely.",
        "- If scale needed is ~10+, the gap is not a mild occupancy normalization issue.",
        "",
        "Artifacts:",
        f"- {out_dir / 's01_round13_rho_scale_summary.csv'}",
        f"- {out_dir / 's01_round13_rho_scale_probe.csv'}",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
