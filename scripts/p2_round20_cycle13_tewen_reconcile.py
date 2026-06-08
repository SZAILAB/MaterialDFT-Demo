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


def _last_float(text: str, pattern: str, label: str) -> float:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing OUTCAR term: {label}")
    return float(matches[-1])


def _last_pair(text: str, pattern: str, label: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing OUTCAR pair term: {label}")
    left, right = matches[-1]
    return float(left), float(right)


def _parse_outcar_reference_terms(case_dir: Path) -> dict[str, float]:
    outcar_text = (case_dir / "oracle" / "OUTCAR").read_text(encoding="utf-8", errors="ignore")
    pscenc_ev = _last_float(
        outcar_text,
        r"alpha Z\s+PSCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "PSCENC",
    )
    tewen_ev = _last_float(
        outcar_text,
        r"Ewald energy\s+TEWEN\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "TEWEN",
    )
    denc_ev = _last_float(
        outcar_text,
        r"-Hartree energ\s+DENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "DENC",
    )
    paw_ae_ev, paw_ps_ev = _last_pair(
        outcar_text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "PAW double counting",
    )
    return {
        "pscenc_ev": pscenc_ev,
        "tewen_ev": tewen_ev,
        "denc_ev": denc_ev,
        "paw_dc_sum_ev": paw_ae_ev + paw_ps_ev,
    }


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
    # Single authoritative path for Cycle-13 (no mode sweep).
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


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_cycle12_baseline(path: Path) -> dict[str, dict[str, float]]:
    baseline: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["mode_name"] != "apply_ref1_ebar_on":
                continue
            baseline[row["case_id"]] = {
                "gap_ev_per_atom": float(row["gap_ev_per_atom"]),
                "tewen_residual_ev_per_atom": float(row["tewen_residual_ev_per_atom"]),
                "denc_residual_ev_per_atom": float(row["denc_residual_ev_per_atom"]),
            }
    return baseline


def _pct_abs_reduction(before: float, after: float) -> float:
    denom = abs(before)
    if denom <= 1e-12:
        return 0.0
    return (abs(before) - abs(after)) / denom * 100.0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle-13 TEWEN/DENC reconciliation spot-check (single authoritative path)"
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
        "--cycle12-csv",
        type=Path,
        default=Path("runs/step35_p25_cycle12_ebar_spotcheck_20260305/cycle12_ebar_spotcheck.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p25_cycle13_tewen_reconcile_20260305"),
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=["S01_static_metal_bulk_mp_001", "S07_static_semiconductor_bulk_gauss_001"],
    )
    args = parser.parse_args()

    cases_root = args.cases_root.resolve()
    potcar_root = args.potcar_root.resolve()
    cycle12_csv = args.cycle12_csv.resolve()
    out_dir = args.out_dir.resolve()

    if not cases_root.exists():
        raise RuntimeError(f"cases root not found: {cases_root}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")
    if not cycle12_csv.exists():
        raise RuntimeError(f"cycle12 csv not found: {cycle12_csv}")

    cycle12_baseline = _read_cycle12_baseline(cycle12_csv)

    rows: list[dict[str, Any]] = []
    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")

        manifest = _load_json(case_dir / "manifest.json")
        n_atoms = len(manifest["input"]["structure"]["atoms"])
        outcar_terms = _parse_outcar_reference_terms(case_dir)
        oracle_paw_dc_sum_ev_per_atom = outcar_terms["paw_dc_sum_ev"] / float(n_atoms)

        out = _execute_case(case_dir=case_dir, potcar_root=potcar_root)
        ec = out["output"]["energy_components_ha"]
        rm = out["run_meta"]

        sq_paw_dc_sum_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_double_counting_delta"), n_atoms
        )
        gap_ev_per_atom = sq_paw_dc_sum_ev_per_atom - oracle_paw_dc_sum_ev_per_atom
        d_k_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_kinetic") - _ec_value(ec, "e_paw_onsite_ps_kinetic"), n_atoms
        )
        d_h_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_hartree") - _ec_value(ec, "e_paw_onsite_ps_hartree"), n_atoms
        )
        d_xc_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_xc") - _ec_value(ec, "e_paw_onsite_ps_xc"), n_atoms
        )
        d_nloc_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_nuclear") - _ec_value(ec, "e_paw_onsite_ps_local_potential"), n_atoms
        )
        d_ebar_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ebar_compensation"), n_atoms
        )
        missing_ev_per_atom = gap_ev_per_atom - (
            d_k_ev_per_atom + d_h_ev_per_atom + d_xc_ev_per_atom + d_nloc_ev_per_atom
        )
        tewen_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_outcar_tewen_residual"), n_atoms
        )
        denc_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_outcar_denc_residual"), n_atoms
        )
        pscenc_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_outcar_pscenc_residual"), n_atoms
        )

        baseline = cycle12_baseline.get(case_id, {})
        baseline_gap = float(baseline.get("gap_ev_per_atom", 0.0))
        baseline_tewen = float(baseline.get("tewen_residual_ev_per_atom", 0.0))
        baseline_denc = float(baseline.get("denc_residual_ev_per_atom", 0.0))

        rows.append(
            {
                "case_id": case_id,
                "n_atoms": n_atoms,
                "oracle_paw_dc_sum_ev_per_atom": oracle_paw_dc_sum_ev_per_atom,
                "sq_paw_dc_sum_ev_per_atom": sq_paw_dc_sum_ev_per_atom,
                "gap_ev_per_atom": gap_ev_per_atom,
                "dK_ev_per_atom": d_k_ev_per_atom,
                "dH_ev_per_atom": d_h_ev_per_atom,
                "dXC_ev_per_atom": d_xc_ev_per_atom,
                "dNloc_ev_per_atom": d_nloc_ev_per_atom,
                "dEbar_ev_per_atom": d_ebar_ev_per_atom,
                "missing_ev_per_atom": missing_ev_per_atom,
                "tewen_residual_ev_per_atom": tewen_residual_ev_per_atom,
                "denc_residual_ev_per_atom": denc_residual_ev_per_atom,
                "pscenc_residual_ev_per_atom": pscenc_residual_ev_per_atom,
                "baseline_cycle12_gap_ev_per_atom": baseline_gap,
                "baseline_cycle12_tewen_residual_ev_per_atom": baseline_tewen,
                "baseline_cycle12_denc_residual_ev_per_atom": baseline_denc,
                "tewen_abs_reduction_vs_cycle12_pct": _pct_abs_reduction(
                    baseline_tewen, tewen_residual_ev_per_atom
                ),
                "denc_abs_reduction_vs_cycle12_pct": _pct_abs_reduction(
                    baseline_denc, denc_residual_ev_per_atom
                ),
                "gap_abs_reduction_vs_cycle12_pct": _pct_abs_reduction(
                    baseline_gap, gap_ev_per_atom
                ),
                "runmeta_ref_runtime_scaling_enabled": int(
                    bool(rm.get("paw_onsite_nuclear_local_reference_runtime_scaling_enabled", False))
                ),
                "runmeta_ref_norm_ratio_mean": sum(float(v) for v in rm["paw_onsite_atom_ref_norm_ratio"])
                / float(len(rm["paw_onsite_atom_ref_norm_ratio"])),
                "runmeta_ref_norm_scale_mean": sum(float(v) for v in rm["paw_onsite_atom_ref_norm_scale"])
                / float(len(rm["paw_onsite_atom_ref_norm_scale"])),
            }
        )

    rows.sort(key=lambda r: str(r["case_id"]))
    csv_path = out_dir / "cycle13_tewen_reconcile.csv"
    _write_csv(csv_path, rows, fieldnames=list(rows[0].keys()))

    summary_lines: list[str] = [
        "# Cycle-13 TEWEN/DENC Reconciliation",
        "",
        "Authoritative path:",
        "- one single mode, no mode sweeps",
        "- nuclear/local reference subtraction uses POTCAR-only fixed scaling law",
        "- runtime `rho_ij` normalization ratio is disabled for reference subtraction",
        "",
    ]
    for row in rows:
        summary_lines.extend(
            [
                f"## {row['case_id']}",
                (
                    f"- PAW DC gap: {row['gap_ev_per_atom']:.6f} eV/atom "
                    f"(Cycle-12 baseline {row['baseline_cycle12_gap_ev_per_atom']:.6f}, "
                    f"abs reduction {row['gap_abs_reduction_vs_cycle12_pct']:.2f}%)"
                ),
                (
                    f"- TEWEN residual: {row['tewen_residual_ev_per_atom']:.6f} eV/atom "
                    f"(Cycle-12 baseline {row['baseline_cycle12_tewen_residual_ev_per_atom']:.6f}, "
                    f"abs reduction {row['tewen_abs_reduction_vs_cycle12_pct']:.2f}%)"
                ),
                (
                    f"- DENC residual: {row['denc_residual_ev_per_atom']:.6f} eV/atom "
                    f"(Cycle-12 baseline {row['baseline_cycle12_denc_residual_ev_per_atom']:.6f}, "
                    f"abs reduction {row['denc_abs_reduction_vs_cycle12_pct']:.2f}%)"
                ),
                (
                    f"- channel budget: dK={row['dK_ev_per_atom']:.6f}, dH={row['dH_ev_per_atom']:.6f}, "
                    f"dXC={row['dXC_ev_per_atom']:.6f}, dNloc={row['dNloc_ev_per_atom']:.6f}, "
                    f"dEbar={row['dEbar_ev_per_atom']:.6f}, missing={row['missing_ev_per_atom']:.6f} eV/atom"
                ),
                (
                    f"- ref scaling diagnostics: runtime_scaling_enabled="
                    f"{int(row['runmeta_ref_runtime_scaling_enabled'])}, "
                    f"mean_ratio={row['runmeta_ref_norm_ratio_mean']:.6f}, "
                    f"mean_scale={row['runmeta_ref_norm_scale_mean']:.6f}"
                ),
                "",
            ]
        )

    md_path = out_dir / "cycle13_tewen_reconcile_summary.md"
    md_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
