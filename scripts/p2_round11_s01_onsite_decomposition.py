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
        "alpha_z_pscenc_ev": _last_float(
            text,
            r"alpha Z\s+PSCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "paw_dc_ae_ev": paw_ae_ev,
        "paw_dc_ps_ev": paw_ps_ev,
        "paw_dc_sum_ev": paw_ae_ev + paw_ps_ev,
        "atomic_eatom_ev": _last_float(
            text,
            r"atomic energy\s+EATOM\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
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
    parser = argparse.ArgumentParser(description="Round-11 S01 one-center decomposition diagnostic")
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
        default=Path("runs/step35_p2_round11_s01_onsite_decomposition_20260304"),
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
    sq_out = _execute_case(case_dir, potcar_root)
    sq_ec = sq_out["output"]["energy_components_ha"]
    sq_rm = sq_out["run_meta"]
    sq_sigma0 = float(sq_out["output"]["energy_sigma0_ev"])
    n_atoms = len(sq_out["output"]["forces_ev_per_a"])

    ham = materialdft_cpp_core.test_paw_hamiltonian_energy(str(potcar_path), dataset_index=0, n_atoms_reference=2)

    summary_row = {
        "case_id": args.case_id,
        "element": element,
        "n_atoms": n_atoms,
        "sigma0_oracle_ev": oracle["sigma0_ev"],
        "sigma0_materialdft_ev": sq_sigma0,
        "sigma0_delta_mev_per_atom": (sq_sigma0 - oracle["sigma0_ev"]) * 1000.0 / float(n_atoms),
        "paw_dc_ae_oracle_ev": oracle["paw_dc_ae_ev"],
        "paw_dc_ps_oracle_ev": oracle["paw_dc_ps_ev"],
        "paw_dc_sum_oracle_ev": oracle["paw_dc_sum_ev"],
        "paw_dc_ae_sq_ev": float(sq_ec["e_paw_onsite_ae_total"]) * HA_TO_EV,
        "paw_dc_ps_sq_ev": float(sq_ec["e_paw_onsite_ps_total"]) * HA_TO_EV,
        "paw_dc_sum_sq_ev": float(sq_ec["e_paw_onsite_double_counting_delta"]) * HA_TO_EV,
        "alpha_z_oracle_ev": oracle["alpha_z_pscenc_ev"],
        "alpha_z_sq_ev": float(sq_ec["e_paw_alpha_z_raw"]) * HA_TO_EV,
        "eatom_oracle_ev": oracle["atomic_eatom_ev"],
        "eatom_sq_ev": float(sq_ec["e_paw_eatom_sum_raw"]) * HA_TO_EV,
        "run_meta_onsite_ae_kin_ev": float(sq_rm["paw_onsite_ae_kinetic_ha"]) * HA_TO_EV,
        "run_meta_onsite_ps_kin_ev": float(sq_rm["paw_onsite_ps_kinetic_ha"]) * HA_TO_EV,
        "run_meta_onsite_ae_h_ev": float(sq_rm["paw_onsite_ae_hartree_ha"]) * HA_TO_EV,
        "run_meta_onsite_ps_h_ev": float(sq_rm["paw_onsite_ps_hartree_ha"]) * HA_TO_EV,
        "run_meta_onsite_ae_xc_ev": float(sq_rm["paw_onsite_ae_xc_ha"]) * HA_TO_EV,
        "run_meta_onsite_ps_xc_ev": float(sq_rm["paw_onsite_ps_xc_ha"]) * HA_TO_EV,
        "ham_e1_ae_kin_ev": float(ham["e1_ae_kin_ha"]) * HA_TO_EV,
        "ham_e1_ps_kin_ev": float(ham["e1_ps_kin_ha"]) * HA_TO_EV,
        "ham_e1_ae_h_ev": float(ham["e1_ae_hartree_ha"]) * HA_TO_EV,
        "ham_e1_ps_h_ev": float(ham["e1_ps_hartree_ha"]) * HA_TO_EV,
        "ham_e1_ae_xc_ev": float(ham["e1_ae_xc_ha"]) * HA_TO_EV,
        "ham_e1_ps_xc_ev": float(ham["e1_ps_xc_ha"]) * HA_TO_EV,
        "ham_e1_ae_total_ev": float(ham["e1_ae_total_ha"]) * HA_TO_EV,
        "ham_e1_ps_total_ev": float(ham["e1_ps_total_ha"]) * HA_TO_EV,
        "ham_e1_delta_ev": float(ham["e1_delta_from_split_ha"]) * HA_TO_EV,
        "ham_one_center_ev": float(ham["one_center_correction_ha"]) * HA_TO_EV,
        "ham_t_ae_diag0_ha": float(ham["t_ae_diag0_ha"]),
        "ham_t_ps_diag0_ha": float(ham["t_ps_diag0_ha"]),
        "ham_v_h_ae_diag0_ha": float(ham["v_h_ae_diag0_ha"]),
        "ham_v_h_ps_diag0_ha": float(ham["v_h_ps_diag0_ha"]),
        "ham_v_xc_ae_diag0_ha": float(ham["v_xc_ae_diag0_ha"]),
        "ham_v_xc_ps_diag0_ha": float(ham["v_xc_ps_diag0_ha"]),
    }

    _write_csv(out_dir / "s01_round11_summary.csv", [summary_row], list(summary_row.keys()))

    info = [
        "# Round 11 S01 Onsite Decomposition",
        "",
        f"- case: {args.case_id}",
        f"- element: {element}",
        f"- sigma0 delta (meV/atom): {summary_row['sigma0_delta_mev_per_atom']:.6f}",
        f"- PAW DC oracle sum (eV): {summary_row['paw_dc_sum_oracle_ev']:.6f}",
        f"- PAW DC materialdft sum (eV): {summary_row['paw_dc_sum_sq_ev']:.6f}",
        "",
        "First-projector channel (hamiltonian diagnostic, Ha):",
        f"- T_ae[0,0]: {summary_row['ham_t_ae_diag0_ha']:.12e}",
        f"- T_ps[0,0]: {summary_row['ham_t_ps_diag0_ha']:.12e}",
        f"- V_H_ae[0,0]: {summary_row['ham_v_h_ae_diag0_ha']:.12e}",
        f"- V_H_ps[0,0]: {summary_row['ham_v_h_ps_diag0_ha']:.12e}",
        f"- V_XC_ae[0,0]: {summary_row['ham_v_xc_ae_diag0_ha']:.12e}",
        f"- V_XC_ps[0,0]: {summary_row['ham_v_xc_ps_diag0_ha']:.12e}",
        "",
        "Artifact:",
        f"- {out_dir / 's01_round11_summary.csv'}",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
