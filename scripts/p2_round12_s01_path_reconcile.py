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


def _last_float(text: str, pattern: str) -> float:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing OUTCAR term for pattern: {pattern}")
    return float(matches[-1])


def _last_pair(text: str, pattern: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing OUTCAR term for pattern: {pattern}")
    left, right = matches[-1]
    return float(left), float(right)


def _parse_outcar_terms(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paw_ae_ev, paw_ps_ev = _last_pair(
        text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
    )
    return {
        "paw_dc_ae_ev": paw_ae_ev,
        "paw_dc_ps_ev": paw_ps_ev,
        "paw_dc_sum_ev": paw_ae_ev + paw_ps_ev,
        "sigma0_ev": _last_float(
            text,
            r"energy\(sigma->0\)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
    }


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
    request = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _runtime_policy(case_dir, potcar_root),
    }
    out = materialdft_cpp_core.execute_case(request)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-12 S01 path-reconcile diagnostic")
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
        default=Path("runs/step35_p2_round12_s01_path_reconcile_20260304"),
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

    oracle = _parse_outcar_terms(case_dir / "oracle" / "OUTCAR")
    sq = _execute_case(case_dir, potcar_root)
    sq_out = sq["output"]
    sq_ec = sq_out["energy_components_ha"]
    sq_rm = sq["run_meta"]

    ham_syn = materialdft_cpp_core.test_paw_hamiltonian_energy(
        str(potcar_path),
        dataset_index=0,
        n_atoms_reference=2,
    )

    atom0_nproj = int(sq_rm["paw_onsite_atom_nproj"][0])
    atom0_rho_with_ref_flat = [float(v) for v in sq_rm["paw_onsite_atom_rho_matrix_with_ref_flat"][0]]
    if atom0_nproj <= 0:
        raise RuntimeError(f"invalid atom0 nproj: {atom0_nproj}")
    if len(atom0_rho_with_ref_flat) != atom0_nproj * atom0_nproj:
        raise RuntimeError(
            "atom0 rho matrix size mismatch: "
            f"expected {atom0_nproj * atom0_nproj}, got {len(atom0_rho_with_ref_flat)}"
        )
    atom0_rho_with_ref = []
    for i in range(atom0_nproj):
        row = atom0_rho_with_ref_flat[i * atom0_nproj : (i + 1) * atom0_nproj]
        atom0_rho_with_ref.append(row)

    ham_runtime_rho = materialdft_cpp_core.test_paw_hamiltonian_energy(
        str(potcar_path),
        dataset_index=0,
        n_atoms_reference=2,
        rho_ij_override=atom0_rho_with_ref,
    )

    runtime_q_contract_sum = sum(float(v) for v in sq_rm["paw_onsite_atom_q_contract_total"])
    runtime_rho_trace_sum = sum(float(v) for v in sq_rm["paw_onsite_atom_rho_trace"])
    n_atoms = len(sq_out["forces_ev_per_a"])
    sigma0_delta_mev_per_atom = (
        (float(sq_out["energy_sigma0_ev"]) - oracle["sigma0_ev"]) * 1000.0 / float(n_atoms)
    )
    runtime_paw_dc_sum_ev = float(sq_ec["e_paw_onsite_double_counting_delta"]) * HA_TO_EV
    runtime_paw_dc_per_atom_ev = runtime_paw_dc_sum_ev / float(n_atoms)
    ham_syn_dc_sum_ev = float(ham_syn["e1_delta_from_split_ha"]) * HA_TO_EV
    ham_syn_dc_per_atom_ev = ham_syn_dc_sum_ev / float(ham_syn["n_atoms_reference"])
    ham_runtime_rho_dc_sum_ev = float(ham_runtime_rho["e1_delta_from_split_ha"]) * HA_TO_EV
    ham_runtime_rho_dc_per_atom_ev = ham_runtime_rho_dc_sum_ev / float(ham_runtime_rho["n_atoms_reference"])

    summary = {
        "case_id": args.case_id,
        "element": element,
        "n_atoms": n_atoms,
        "sigma0_oracle_ev": oracle["sigma0_ev"],
        "sigma0_materialdft_ev": float(sq_out["energy_sigma0_ev"]),
        "sigma0_delta_mev_per_atom": sigma0_delta_mev_per_atom,
        "oracle_paw_dc_sum_ev": oracle["paw_dc_sum_ev"],
        "runtime_paw_dc_sum_ev": runtime_paw_dc_sum_ev,
        "runtime_paw_dc_per_atom_ev": runtime_paw_dc_per_atom_ev,
        "runtime_paw_dc_ae_ev": float(sq_ec["e_paw_onsite_ae_total"]) * HA_TO_EV,
        "runtime_paw_dc_ps_ev": float(sq_ec["e_paw_onsite_ps_total"]) * HA_TO_EV,
        "runtime_q_contract_sum": runtime_q_contract_sum,
        "runtime_rho_trace_sum": runtime_rho_trace_sum,
        "ham_syn_one_center_ev": float(ham_syn["one_center_correction_ha"]) * HA_TO_EV,
        "ham_syn_e1_delta_ev": ham_syn_dc_sum_ev,
        "ham_syn_dc_per_atom_ev": ham_syn_dc_per_atom_ev,
        "ham_syn_e1_ae_total_ev": float(ham_syn["e1_ae_total_ha"]) * HA_TO_EV,
        "ham_syn_e1_ps_total_ev": float(ham_syn["e1_ps_total_ha"]) * HA_TO_EV,
        "ham_syn_rho_q_single": float(ham_syn["rho_q_single"]),
        "ham_syn_rho_ij_trace": float(ham_syn["rho_ij_trace"]),
        "ham_syn_rho_ij_diag0": float(ham_syn["rho_ij_diag0"]),
        "ham_syn_rho_ij_diag1": float(ham_syn["rho_ij_diag1"]),
        "ham_syn_rho_ij_synthetic": bool(ham_syn["rho_ij_synthetic"]),
        "ham_syn_rho_ij_override_used": bool(ham_syn["rho_ij_override_used"]),
        "ham_runtime_rho_one_center_ev": float(ham_runtime_rho["one_center_correction_ha"]) * HA_TO_EV,
        "ham_runtime_rho_e1_delta_ev": ham_runtime_rho_dc_sum_ev,
        "ham_runtime_rho_dc_per_atom_ev": ham_runtime_rho_dc_per_atom_ev,
        "ham_runtime_rho_e1_ae_total_ev": float(ham_runtime_rho["e1_ae_total_ha"]) * HA_TO_EV,
        "ham_runtime_rho_e1_ps_total_ev": float(ham_runtime_rho["e1_ps_total_ha"]) * HA_TO_EV,
        "ham_runtime_rho_q_single": float(ham_runtime_rho["rho_q_single"]),
        "ham_runtime_rho_ij_trace": float(ham_runtime_rho["rho_ij_trace"]),
        "ham_runtime_rho_ij_diag0": float(ham_runtime_rho["rho_ij_diag0"]),
        "ham_runtime_rho_ij_diag1": float(ham_runtime_rho["rho_ij_diag1"]),
        "ham_runtime_rho_ij_synthetic": bool(ham_runtime_rho["rho_ij_synthetic"]),
        "ham_runtime_rho_ij_override_used": bool(ham_runtime_rho["rho_ij_override_used"]),
        "runtime_vs_ham_syn_dc_delta_ev_per_atom": runtime_paw_dc_per_atom_ev - ham_syn_dc_per_atom_ev,
        "runtime_vs_ham_runtime_rho_dc_delta_ev_per_atom": runtime_paw_dc_per_atom_ev - ham_runtime_rho_dc_per_atom_ev,
    }

    _write_csv(out_dir / "s01_round12_summary.csv", [summary], list(summary.keys()))

    runtime_atom_rows: list[dict[str, Any]] = []
    for item in sq_rm["paw_onsite_per_atom"]:
        runtime_atom_rows.append(
            {
                "atom_index": int(item["atom_index"]),
                "element": str(item["element"]),
                "ae_kinetic_ha": float(item["ae_kinetic_ha"]),
                "ps_kinetic_ha": float(item["ps_kinetic_ha"]),
                "ae_hartree_ha": float(item["ae_hartree_ha"]),
                "ps_hartree_ha": float(item["ps_hartree_ha"]),
                "ae_xc_ha": float(item["ae_xc_ha"]),
                "ps_xc_ha": float(item["ps_xc_ha"]),
                "ae_total_ha": float(item["ae_total_ha"]),
                "ps_total_ha": float(item["ps_total_ha"]),
                "delta_ha": float(item["delta_ha"]),
                "q_contract_total": float(item["q_contract_total"]),
                "q_contract_active": float(item["q_contract_active"]),
                "rho_diag0": float(item["rho_diag0"]),
                "rho_trace": float(item["rho_trace"]),
            }
        )
    _write_csv(
        out_dir / "s01_round12_runtime_atom_channels.csv",
        runtime_atom_rows,
        [
            "atom_index",
            "element",
            "ae_kinetic_ha",
            "ps_kinetic_ha",
            "ae_hartree_ha",
            "ps_hartree_ha",
            "ae_xc_ha",
            "ps_xc_ha",
            "ae_total_ha",
            "ps_total_ha",
            "delta_ha",
            "q_contract_total",
            "q_contract_active",
            "rho_diag0",
            "rho_trace",
        ],
    )

    species_row = {
        "element": element,
        "t_ae_diag0_ha": float(sq_rm["paw_onsite_t_ae_diag0_ha_by_element"][element]),
        "t_ps_diag0_ha": float(sq_rm["paw_onsite_t_ps_diag0_ha_by_element"][element]),
        "qij_diag0": float(sq_rm["paw_onsite_qij_diag0_by_element"][element]),
        "lambda_h_ae": float(sq_rm["paw_onsite_lambda_h_ae_by_element"][element]),
        "lambda_h_ps": float(sq_rm["paw_onsite_lambda_h_ps_by_element"][element]),
        "lambda_xc_ae": float(sq_rm["paw_onsite_lambda_xc_ae_by_element"][element]),
        "lambda_xc_ps": float(sq_rm["paw_onsite_lambda_xc_ps_by_element"][element]),
        "n_active": int(sq_rm["paw_onsite_n_active_by_element"][element]),
        "ham_t_ae_diag0_ha": float(ham_syn["t_ae_diag0_ha"]),
        "ham_t_ps_diag0_ha": float(ham_syn["t_ps_diag0_ha"]),
        "ham_v_h_ae_diag0_ha": float(ham_syn["v_h_ae_diag0_ha"]),
        "ham_v_h_ps_diag0_ha": float(ham_syn["v_h_ps_diag0_ha"]),
        "ham_v_xc_ae_diag0_ha": float(ham_syn["v_xc_ae_diag0_ha"]),
        "ham_v_xc_ps_diag0_ha": float(ham_syn["v_xc_ps_diag0_ha"]),
    }
    _write_csv(out_dir / "s01_round12_species_matrix_diag.csv", [species_row], list(species_row.keys()))

    rho_rows = []
    for i in range(atom0_nproj):
        row = {"row": i}
        for j in range(atom0_nproj):
            row[f"c{j:02d}"] = atom0_rho_with_ref[i][j]
        rho_rows.append(row)
    _write_csv(
        out_dir / "s01_round12_runtime_rho_atom0.csv",
        rho_rows,
        ["row"] + [f"c{j:02d}" for j in range(atom0_nproj)],
    )

    info = [
        "# Round 12 S01 Path Reconcile",
        "",
        f"- case: {args.case_id}",
        f"- element: {element}",
        f"- sigma0 delta (meV/atom): {summary['sigma0_delta_mev_per_atom']:.6f}",
        f"- runtime PAW DC sum (eV): {summary['runtime_paw_dc_sum_ev']:.6f}",
        f"- runtime PAW DC per-atom (eV): {summary['runtime_paw_dc_per_atom_ev']:.6f}",
        f"- oracle PAW DC sum (eV): {summary['oracle_paw_dc_sum_ev']:.6f}",
        f"- hamiltonian one-center (synthetic rho) (eV): {summary['ham_syn_one_center_ev']:.6f}",
        f"- hamiltonian one-center (runtime rho override) (eV): {summary['ham_runtime_rho_one_center_ev']:.6f}",
        f"- runtime-ham per-atom delta (synthetic) (eV): {summary['runtime_vs_ham_syn_dc_delta_ev_per_atom']:.6f}",
        f"- runtime-ham per-atom delta (runtime rho) (eV): {summary['runtime_vs_ham_runtime_rho_dc_delta_ev_per_atom']:.6f}",
        "",
        "Divergence indicators:",
        f"- runtime q_contract sum: {summary['runtime_q_contract_sum']:.12e}",
        f"- hamiltonian rho:Q (synthetic): {summary['ham_syn_rho_q_single']:.12e}",
        f"- hamiltonian rho:Q (runtime override): {summary['ham_runtime_rho_q_single']:.12e}",
        f"- hamiltonian rho_ij synthetic flag (synthetic): {summary['ham_syn_rho_ij_synthetic']}",
        f"- hamiltonian rho_ij synthetic flag (runtime override): {summary['ham_runtime_rho_ij_synthetic']}",
        f"- hamiltonian rho_ij trace (synthetic): {summary['ham_syn_rho_ij_trace']:.12e}",
        f"- hamiltonian rho_ij trace (runtime override): {summary['ham_runtime_rho_ij_trace']:.12e}",
        "",
        "Artifacts:",
        f"- {out_dir / 's01_round12_summary.csv'}",
        f"- {out_dir / 's01_round12_runtime_atom_channels.csv'}",
        f"- {out_dir / 's01_round12_species_matrix_diag.csv'}",
        f"- {out_dir / 's01_round12_runtime_rho_atom0.csv'}",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
