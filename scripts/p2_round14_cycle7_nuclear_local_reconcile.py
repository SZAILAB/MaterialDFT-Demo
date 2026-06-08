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
        raise RuntimeError(f"missing pattern: {pattern}")
    left, right = matches[-1]
    return float(left), float(right)


def _parse_oracle_paw_dc_sum_ev(case_dir: Path) -> float:
    outcar_text = (case_dir / "oracle" / "OUTCAR").read_text(encoding="utf-8", errors="ignore")
    ae_ev, ps_ev = _last_pair(
        outcar_text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
    )
    return ae_ev + ps_ev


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


def _runtime_policy(
    *,
    case_dir: Path,
    potcar_root: Path,
    apply_nloc: bool,
    local_subtract_z: bool,
    ref_scale: float,
) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": True,
        "paw_use_radial_onsite_energy_model": True,
        "paw_radial_onsite_core_mode": "hartree_and_xc",
        "paw_radial_onsite_hartree_ps_use_ae_core": True,
        "paw_apply_onsite_nuclear_local_terms": apply_nloc,
        "paw_radial_onsite_local_subtract_z_over_r": local_subtract_z,
        "paw_onsite_nuclear_local_reference_subtraction_scale": ref_scale,
        "paw_apply_alpha_z_correction": True,
        "paw_apply_eatom_reference_shift": True,
        "potcar_root": str(potcar_root),
        "gate_profile": {"name": "bounded", "force_ispin1": False},
    }


def _execute_case(
    *,
    case_dir: Path,
    potcar_root: Path,
    apply_nloc: bool,
    local_subtract_z: bool,
    ref_scale: float,
) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    req = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _runtime_policy(
            case_dir=case_dir,
            potcar_root=potcar_root,
            apply_nloc=apply_nloc,
            local_subtract_z=local_subtract_z,
            ref_scale=ref_scale,
        ),
    }
    out = materialdft_cpp_core.execute_case(req)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def _element_scalar(meta: dict[str, Any], key: str) -> float:
    raw = meta.get(key)
    if not isinstance(raw, dict) or not raw:
        return 0.0
    try:
        return float(next(iter(raw.values())))
    except (TypeError, ValueError):
        return 0.0


def _to_per_atom_ev(total_ha: float, n_atoms: int) -> float:
    return total_ha * HA_TO_EV / float(n_atoms)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle-7 nuclear/local reference-subtraction reconciliation sweep."
    )
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("runs/eval_bridge_paw_p2_round2_20260304/common16_cases"),
    )
    parser.add_argument(
        "--potcar-root",
        type=Path,
        default=Path("/tmp/potpaw_PBE.64_extract"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p25_cycle7_nlocal_reference_reconcile_20260305"),
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=["S01_static_metal_bulk_mp_001", "S07_static_semiconductor_bulk_gauss_001"],
    )
    args = parser.parse_args()

    cases_root = args.cases_root.resolve()
    potcar_root = args.potcar_root.resolve()
    out_dir = args.out_dir.resolve()
    if not cases_root.exists():
        raise RuntimeError(f"cases root not found: {cases_root}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")

    modes = [
        {
            "mode_name": "hx_ref0_diag",
            "apply_nloc": False,
            "local_subtract_z": True,
            "ref_scale": 0.0,
        },
        {
            "mode_name": "hx_ref1_diag",
            "apply_nloc": False,
            "local_subtract_z": True,
            "ref_scale": 1.0,
        },
        {
            "mode_name": "hx_ref1_apply",
            "apply_nloc": True,
            "local_subtract_z": True,
            "ref_scale": 1.0,
        },
        {
            "mode_name": "hx_ref1_diag_local_raw",
            "apply_nloc": False,
            "local_subtract_z": False,
            "ref_scale": 1.0,
        },
    ]

    rows: list[dict[str, Any]] = []
    s01_budget_rows: list[dict[str, Any]] = []

    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")
        manifest = _load_json(case_dir / "manifest.json")
        n_atoms = len(manifest["input"]["structure"]["atoms"])
        oracle_paw_dc_sum_ev = _parse_oracle_paw_dc_sum_ev(case_dir)
        oracle_paw_dc_sum_ev_per_atom = oracle_paw_dc_sum_ev / float(n_atoms)

        for mode in modes:
            out = _execute_case(
                case_dir=case_dir,
                potcar_root=potcar_root,
                apply_nloc=bool(mode["apply_nloc"]),
                local_subtract_z=bool(mode["local_subtract_z"]),
                ref_scale=float(mode["ref_scale"]),
            )
            ec = out["output"]["energy_components_ha"]
            rm = out["run_meta"]

            sq_paw_dc_ev = float(ec["e_paw_onsite_double_counting_delta"]) * HA_TO_EV
            sq_paw_dc_ev_per_atom = sq_paw_dc_ev / float(n_atoms)
            gap_ev_per_atom = sq_paw_dc_ev_per_atom - oracle_paw_dc_sum_ev_per_atom

            d_k_ev_per_atom = _to_per_atom_ev(
                float(ec["e_paw_onsite_ae_kinetic"]) - float(ec["e_paw_onsite_ps_kinetic"]),
                n_atoms,
            )
            d_h_ev_per_atom = _to_per_atom_ev(
                float(ec["e_paw_onsite_ae_hartree"]) - float(ec["e_paw_onsite_ps_hartree"]),
                n_atoms,
            )
            d_xc_ev_per_atom = _to_per_atom_ev(
                float(ec["e_paw_onsite_ae_xc"]) - float(ec["e_paw_onsite_ps_xc"]),
                n_atoms,
            )
            d_nloc_ev_per_atom = _to_per_atom_ev(
                float(ec["e_paw_onsite_ae_nuclear"]) - float(ec["e_paw_onsite_ps_local_potential"]),
                n_atoms,
            )
            budget_terms_sum = d_k_ev_per_atom + d_h_ev_per_atom + d_xc_ev_per_atom + d_nloc_ev_per_atom
            missing_ev_per_atom = gap_ev_per_atom - budget_terms_sum

            row = {
                "case_id": case_id,
                "mode_name": mode["mode_name"],
                "n_atoms": n_atoms,
                "apply_nloc": int(bool(mode["apply_nloc"])),
                "local_subtract_z": int(bool(mode["local_subtract_z"])),
                "ref_scale": float(mode["ref_scale"]),
                "oracle_paw_dc_sum_ev_per_atom": oracle_paw_dc_sum_ev_per_atom,
                "sq_paw_dc_sum_ev_per_atom": sq_paw_dc_ev_per_atom,
                "gap_ev_per_atom": gap_ev_per_atom,
                "dK_ev_per_atom": d_k_ev_per_atom,
                "dH_ev_per_atom": d_h_ev_per_atom,
                "dXC_ev_per_atom": d_xc_ev_per_atom,
                "dNloc_ev_per_atom": d_nloc_ev_per_atom,
                "missing_ev_per_atom": missing_ev_per_atom,
                "ae_nuclear_ev_per_atom": _to_per_atom_ev(float(ec["e_paw_onsite_ae_nuclear"]), n_atoms),
                "ae_nuclear_ref_shift_ev_per_atom": _to_per_atom_ev(
                    float(ec["e_paw_onsite_ae_nuclear_ref_shift"]), n_atoms
                ),
                "ps_local_base_ev_per_atom": _to_per_atom_ev(
                    float(ec["e_paw_onsite_ps_local_potential_base"]), n_atoms
                ),
                "ps_local_comp_ev_per_atom": _to_per_atom_ev(
                    float(ec["e_paw_onsite_ps_local_potential_comp"]), n_atoms
                ),
                "ps_local_ref_shift_ev_per_atom": _to_per_atom_ev(
                    float(ec["e_paw_onsite_ps_local_ref_shift"]), n_atoms
                ),
                "ps_local_total_ev_per_atom": _to_per_atom_ev(
                    float(ec["e_paw_onsite_ps_local_potential"]), n_atoms
                ),
                "ps_use_ae_core": int(bool(rm.get("paw_radial_onsite_hartree_ps_use_ae_core", False))),
                "core_ps_hartree_source": str(
                    next(iter((rm.get("paw_core_ps_hartree_source_by_element") or {}).values()), "")
                ),
                "core_nuclear_ae_ev": _element_scalar(rm, "paw_core_nuclear_ae_ha_by_element") * HA_TO_EV,
                "core_local_ps_ev": _element_scalar(rm, "paw_core_local_ps_ha_by_element") * HA_TO_EV,
                "nuclear_charge": _element_scalar(rm, "paw_nuclear_charge_by_element"),
                "ref_charge_ae": _element_scalar(rm, "paw_ref_charge_ae_by_element"),
                "ref_charge_ps": _element_scalar(rm, "paw_ref_charge_ps_by_element"),
                "mean_atom_q_contract_total": _mean(
                    [float(v) for v in rm.get("paw_onsite_atom_q_contract_total", [])]
                ),
                "mean_atom_q_contract_active": _mean(
                    [float(v) for v in rm.get("paw_onsite_atom_q_contract_active", [])]
                ),
                "mean_atom_charge_ae": _mean(
                    [float(v) for v in rm.get("paw_onsite_atom_valence_charge_ae", [])]
                ),
                "mean_atom_charge_ps": _mean(
                    [float(v) for v in rm.get("paw_onsite_atom_valence_charge_ps", [])]
                ),
            }
            rows.append(row)

            if case_id == "S01_static_metal_bulk_mp_001":
                s01_budget_rows.extend(
                    [
                        {"mode_name": mode["mode_name"], "term": "gap", "ev_per_atom": gap_ev_per_atom},
                        {"mode_name": mode["mode_name"], "term": "dK", "ev_per_atom": d_k_ev_per_atom},
                        {"mode_name": mode["mode_name"], "term": "dH", "ev_per_atom": d_h_ev_per_atom},
                        {"mode_name": mode["mode_name"], "term": "dXC", "ev_per_atom": d_xc_ev_per_atom},
                        {"mode_name": mode["mode_name"], "term": "dNloc", "ev_per_atom": d_nloc_ev_per_atom},
                        {"mode_name": mode["mode_name"], "term": "missing", "ev_per_atom": missing_ev_per_atom},
                    ]
                )

    rows.sort(key=lambda r: (r["case_id"], r["mode_name"]))
    s01_budget_rows.sort(key=lambda r: (r["mode_name"], r["term"]))

    budget_csv = out_dir / "channel_budget_cycle7.csv"
    s01_budget_csv = out_dir / "s01_cycle7_budget.csv"
    _write_csv(budget_csv, rows, list(rows[0].keys()))
    _write_csv(s01_budget_csv, s01_budget_rows, list(s01_budget_rows[0].keys()))

    by_key = {(r["case_id"], r["mode_name"]): r for r in rows}
    info_lines = [
        "# Cycle7 Nuclear/Local Reference Reconciliation",
        "",
        "## Key Findings",
    ]
    for case_id in args.case_ids:
        base = by_key[(case_id, "hx_ref0_diag")]
        ref1 = by_key[(case_id, "hx_ref1_diag")]
        injected = by_key[(case_id, "hx_ref1_apply")]
        info_lines.append(
            "- "
            f"{case_id}: dNloc ref0={base['dNloc_ev_per_atom']:.6f} -> "
            f"ref1={ref1['dNloc_ev_per_atom']:.6f} eV/atom; "
            f"gap(ref0)={base['gap_ev_per_atom']:.6f}, gap(ref1)={ref1['gap_ev_per_atom']:.6f}, "
            f"gap(ref1+apply)={injected['gap_ev_per_atom']:.6f}"
        )
    info_lines.extend(
        [
            "",
            "## S01 Budget Identity",
            "- `gap = dK + dH + dXC + dNloc + missing` exported in `s01_cycle7_budget.csv`.",
            "",
            "Artifacts:",
            f"- {budget_csv}",
            f"- {s01_budget_csv}",
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info_lines) + "\n", encoding="utf-8")
    print(f"Wrote Cycle-7 artifacts under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

