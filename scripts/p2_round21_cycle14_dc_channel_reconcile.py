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


def _last_pair(text: str, pattern: str, label: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing OUTCAR pair term: {label}")
    left, right = matches[-1]
    return float(left), float(right)


def _parse_outcar_paw_dc_sum_ev(case_dir: Path) -> float:
    outcar_text = (case_dir / "oracle" / "OUTCAR").read_text(encoding="utf-8", errors="ignore")
    paw_ae_ev, paw_ps_ev = _last_pair(
        outcar_text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "PAW double counting",
    )
    return paw_ae_ev + paw_ps_ev


def _prepare_input(manifest: dict[str, Any]) -> dict[str, Any]:
    inp = copy.deepcopy(manifest["input"])
    settings = inp["settings"]
    settings["xc"] = "NONE"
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


def _runtime_policy(*, case_dir: Path, potcar_root: Path) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": True,
        "paw_use_radial_onsite_energy_model": True,
        "paw_radial_onsite_core_mode": "hartree_and_xc",
        "paw_radial_onsite_hartree_ps_use_ae_core": True,
        "paw_apply_onsite_nuclear_local_terms": True,
        "paw_apply_onsite_ebar_compensation_term": True,
        "paw_radial_onsite_local_subtract_z_over_r": True,
        "paw_onsite_nuclear_local_reference_subtraction_scale": 1.0,
        "paw_apply_alpha_z_correction": True,
        "paw_apply_eatom_reference_shift": True,
        "potcar_root": str(potcar_root),
        "gate_profile": {"name": "bounded", "force_ispin1": False},
    }


def _execute_case(*, case_dir: Path, potcar_root: Path) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    req = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _runtime_policy(case_dir=case_dir, potcar_root=potcar_root),
    }
    out = materialdft_cpp_core.execute_case(req)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _to_per_atom_ev(total_ha: float, n_atoms: int) -> float:
    return total_ha * HA_TO_EV / float(n_atoms)


def _ec_value(ec: dict[str, Any], key: str) -> float:
    if key not in ec:
        available = ", ".join(sorted(ec.keys()))
        raise RuntimeError(f"energy component '{key}' missing; available keys: {available}")
    return float(ec[key])


def _pct_abs_reduction(before: float, after: float) -> float:
    denom = abs(before)
    if denom <= 1e-14:
        return 0.0
    return (abs(before) - abs(after)) / denom * 100.0


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_cycle13_missing(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[row["case_id"]] = float(row["missing_ev_per_atom"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle-14 DC channel reconciliation on single authoritative S01/S07 path"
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
        "--cycle13-csv",
        type=Path,
        default=Path("runs/step35_p25_cycle13_tewen_reconcile_20260305/cycle13_tewen_reconcile.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p25_cycle14_dc_channel_reconcile_20260305"),
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=["S01_static_metal_bulk_mp_001", "S07_static_semiconductor_bulk_gauss_001"],
    )
    args = parser.parse_args()

    cases_root = args.cases_root.resolve()
    potcar_root = args.potcar_root.resolve()
    cycle13_csv = args.cycle13_csv.resolve()
    out_dir = args.out_dir.resolve()

    if not cases_root.exists():
        raise RuntimeError(f"cases root not found: {cases_root}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")
    if not cycle13_csv.exists():
        raise RuntimeError(f"cycle13 csv not found: {cycle13_csv}")

    cycle13_missing = _read_cycle13_missing(cycle13_csv)
    rows: list[dict[str, Any]] = []

    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")

        manifest = _load_json(case_dir / "manifest.json")
        n_atoms = len(manifest["input"]["structure"]["atoms"])
        oracle_paw_dc_sum_ev_per_atom = _parse_outcar_paw_dc_sum_ev(case_dir) / float(n_atoms)

        out = _execute_case(case_dir=case_dir, potcar_root=potcar_root)
        ec = out["output"]["energy_components_ha"]
        rm = out["run_meta"]

        sq_paw_dc_sum_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_double_counting_delta"),
            n_atoms,
        )
        gap_ev_per_atom = sq_paw_dc_sum_ev_per_atom - oracle_paw_dc_sum_ev_per_atom

        d_k_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_kinetic") - _ec_value(ec, "e_paw_onsite_ps_kinetic"),
            n_atoms,
        )
        d_h_total_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_hartree") - _ec_value(ec, "e_paw_onsite_ps_hartree"),
            n_atoms,
        )
        d_h_elec_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_hartree_elec_delta"),
            n_atoms,
        )
        d_xc_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_xc") - _ec_value(ec, "e_paw_onsite_ps_xc"),
            n_atoms,
        )
        d_nloc_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_nuclear_local_delta"),
            n_atoms,
        )
        d_ebar_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ebar_compensation"),
            n_atoms,
        )
        d_h_split_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_hartree_split_residual"),
            n_atoms,
        )
        dc_channel_reconstruct_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_channel_reconstruct_residual"),
            n_atoms,
        )

        # Legacy Cycle-13 "missing" metric (contains channel-overlap artifact).
        legacy_missing_ev_per_atom = gap_ev_per_atom - (
            d_k_ev_per_atom + d_h_total_ev_per_atom + d_xc_ev_per_atom + d_nloc_ev_per_atom
        )
        legacy_identity_rhs_ev_per_atom = -oracle_paw_dc_sum_ev_per_atom - d_nloc_ev_per_atom
        legacy_identity_residual_ev_per_atom = (
            legacy_missing_ev_per_atom - legacy_identity_rhs_ev_per_atom
        )

        cycle13_missing_ev = cycle13_missing.get(case_id, 0.0)

        rows.append(
            {
                "case_id": case_id,
                "n_atoms": n_atoms,
                "oracle_paw_dc_sum_ev_per_atom": oracle_paw_dc_sum_ev_per_atom,
                "sq_paw_dc_sum_ev_per_atom": sq_paw_dc_sum_ev_per_atom,
                "gap_ev_per_atom": gap_ev_per_atom,
                "dK_ev_per_atom": d_k_ev_per_atom,
                "dH_total_ev_per_atom": d_h_total_ev_per_atom,
                "dH_elec_ev_per_atom": d_h_elec_ev_per_atom,
                "dXC_ev_per_atom": d_xc_ev_per_atom,
                "dNloc_ev_per_atom": d_nloc_ev_per_atom,
                "dEbar_ev_per_atom": d_ebar_ev_per_atom,
                "legacy_missing_ev_per_atom": legacy_missing_ev_per_atom,
                "legacy_missing_identity_rhs_ev_per_atom": legacy_identity_rhs_ev_per_atom,
                "legacy_missing_identity_residual_ev_per_atom": legacy_identity_residual_ev_per_atom,
                "dc_channel_reconstruct_residual_ev_per_atom": dc_channel_reconstruct_residual_ev_per_atom,
                "dH_split_residual_ev_per_atom": d_h_split_residual_ev_per_atom,
                "legacy_missing_cycle13_ev_per_atom": cycle13_missing_ev,
                "legacy_missing_abs_change_vs_cycle13_pct": _pct_abs_reduction(
                    cycle13_missing_ev, legacy_missing_ev_per_atom
                ),
                "reconciled_missing_abs_reduction_vs_legacy_pct": _pct_abs_reduction(
                    legacy_missing_ev_per_atom, dc_channel_reconstruct_residual_ev_per_atom
                ),
                "pscenc_residual_ev_per_atom": _to_per_atom_ev(
                    _ec_value(ec, "e_paw_outcar_pscenc_residual"), n_atoms
                ),
                "tewen_residual_ev_per_atom": _to_per_atom_ev(
                    _ec_value(ec, "e_paw_outcar_tewen_residual"), n_atoms
                ),
                "denc_residual_ev_per_atom": _to_per_atom_ev(
                    _ec_value(ec, "e_paw_outcar_denc_residual"), n_atoms
                ),
                "hartree_comp_self_ev_per_atom": _to_per_atom_ev(
                    _ec_value(ec, "e_paw_onsite_hartree_comp_self"), n_atoms
                ),
                "hartree_comp_cross_ev_per_atom": _to_per_atom_ev(
                    _ec_value(ec, "e_paw_onsite_hartree_comp_cross"), n_atoms
                ),
                "ps_local_comp_ev_per_atom": _to_per_atom_ev(
                    _ec_value(ec, "e_paw_onsite_ps_local_potential_comp"), n_atoms
                ),
                "runmeta_ref_runtime_scaling_enabled": int(
                    bool(rm.get("paw_onsite_nuclear_local_reference_runtime_scaling_enabled", False))
                ),
            }
        )

    rows.sort(key=lambda r: str(r["case_id"]))
    csv_path = out_dir / "cycle14_dc_channel_reconcile.csv"
    _write_csv(csv_path, rows, fieldnames=list(rows[0].keys()))

    summary_lines: list[str] = [
        "# Cycle-14 DC Channel Reconciliation",
        "",
        "Authoritative path (single mode):",
        "- `hartree_and_xc`, nuclear/local on, ebar on",
        "- fixed POTCAR-only reference law (no runtime occupancy scaling)",
        "",
        "Mapping used:",
        "- `dH_total = dH_elec + dNloc`",
        "- `legacy_missing = gap - (dK + dH_total + dXC + dNloc)`",
        "- identity: `legacy_missing == -oracle_dc - dNloc` (algebraic overlap artifact)",
        "- reconciled missing: `dc_channel_reconstruct_residual = sq_dc - (dK + dH_elec + dXC + dNloc)`",
        "",
    ]
    for row in rows:
        summary_lines.extend(
            [
                f"## {row['case_id']}",
                (
                    f"- gap: {row['gap_ev_per_atom']:.6f} eV/atom"
                ),
                (
                    f"- channels: dK={row['dK_ev_per_atom']:.6f}, "
                    f"dH_total={row['dH_total_ev_per_atom']:.6f}, "
                    f"dH_elec={row['dH_elec_ev_per_atom']:.6f}, "
                    f"dNloc={row['dNloc_ev_per_atom']:.6f}, "
                    f"dXC={row['dXC_ev_per_atom']:.6f}, dEbar={row['dEbar_ev_per_atom']:.6f} eV/atom"
                ),
                (
                    f"- legacy missing (Cycle-13 style): {row['legacy_missing_ev_per_atom']:.6f} eV/atom "
                    f"(identity residual {row['legacy_missing_identity_residual_ev_per_atom']:.3e})"
                ),
                (
                    f"- reconciled missing (runtime closure): "
                    f"{row['dc_channel_reconstruct_residual_ev_per_atom']:.6e} eV/atom "
                    f"(abs reduction vs legacy {row['reconciled_missing_abs_reduction_vs_legacy_pct']:.2f}%)"
                ),
                (
                    f"- hartree split residual: {row['dH_split_residual_ev_per_atom']:.6e} eV/atom"
                ),
                (
                    f"- PSCENC/TEWEN/DENC residuals: "
                    f"{row['pscenc_residual_ev_per_atom']:.6f}, "
                    f"{row['tewen_residual_ev_per_atom']:.6f}, "
                    f"{row['denc_residual_ev_per_atom']:.6f} eV/atom"
                ),
                (
                    f"- comp terms: H_self={row['hartree_comp_self_ev_per_atom']:.6f}, "
                    f"H_cross={row['hartree_comp_cross_ev_per_atom']:.6f}, "
                    f"Vloc_comp={row['ps_local_comp_ev_per_atom']:.6f} eV/atom"
                ),
                "",
            ]
        )

    md_path = out_dir / "cycle14_dc_channel_reconcile_summary.md"
    md_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
