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
        # Option A authoritative path: keep full one-center radial model active.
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


def _read_cycle14_gap(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[row["case_id"]] = float(row["gap_ev_per_atom"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle-15 Option A: authoritative radial Hartree+XC one-center path (S01/S07)"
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
        "--cycle14-csv",
        type=Path,
        default=Path("runs/step35_p25_cycle14_dc_channel_reconcile_20260305/cycle14_dc_channel_reconcile.csv"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p25_cycle15_optionA_authoritative_hxc_20260305"),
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

    cycle14_gap = _read_cycle14_gap(args.cycle14_csv.resolve())
    rows: list[dict[str, Any]] = []

    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")

        manifest = _load_json(case_dir / "manifest.json")
        n_atoms = len(manifest["input"]["structure"]["atoms"])
        xc_functional = str(manifest["input"]["settings"].get("xc", ""))
        oracle_paw_dc_sum_ev_per_atom = _parse_outcar_paw_dc_sum_ev(case_dir) / float(n_atoms)

        out = _execute_case(case_dir=case_dir, potcar_root=potcar_root)
        ec = out["output"]["energy_components_ha"]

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
        d_nloc_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_nuclear_local_delta"),
            n_atoms,
        )
        d_xc_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ae_xc") - _ec_value(ec, "e_paw_onsite_ps_xc"),
            n_atoms,
        )
        d_ebar_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_onsite_ebar_compensation"),
            n_atoms,
        )
        tewen_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_outcar_tewen_residual"),
            n_atoms,
        )
        denc_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_outcar_denc_residual"),
            n_atoms,
        )
        pscenc_residual_ev_per_atom = _to_per_atom_ev(
            _ec_value(ec, "e_paw_outcar_pscenc_residual"),
            n_atoms,
        )

        cycle14_gap_ev_per_atom = cycle14_gap.get(case_id, float("nan"))
        gap_delta_vs_cycle14 = (
            gap_ev_per_atom - cycle14_gap_ev_per_atom
            if case_id in cycle14_gap
            else float("nan")
        )
        rows.append(
            {
                "case_id": case_id,
                "n_atoms": n_atoms,
                "xc_functional": xc_functional,
                "oracle_paw_dc_sum_ev_per_atom": oracle_paw_dc_sum_ev_per_atom,
                "sq_paw_dc_sum_ev_per_atom": sq_paw_dc_sum_ev_per_atom,
                "gap_ev_per_atom": gap_ev_per_atom,
                "cycle14_gap_ev_per_atom": cycle14_gap_ev_per_atom,
                "gap_delta_vs_cycle14_ev_per_atom": gap_delta_vs_cycle14,
                "dK_ev_per_atom": d_k_ev_per_atom,
                "dH_total_ev_per_atom": d_h_total_ev_per_atom,
                "dH_elec_ev_per_atom": d_h_elec_ev_per_atom,
                "dNloc_ev_per_atom": d_nloc_ev_per_atom,
                "dXC_ev_per_atom": d_xc_ev_per_atom,
                "dEbar_ev_per_atom": d_ebar_ev_per_atom,
                "pscenc_residual_ev_per_atom": pscenc_residual_ev_per_atom,
                "tewen_residual_ev_per_atom": tewen_residual_ev_per_atom,
                "denc_residual_ev_per_atom": denc_residual_ev_per_atom,
            }
        )

    rows.sort(key=lambda r: str(r["case_id"]))
    csv_path = out_dir / "cycle15_optionA_authoritative_hxc.csv"
    _write_csv(csv_path, rows, fieldnames=list(rows[0].keys()))

    summary_lines: list[str] = [
        "# Cycle-15 Option A Authoritative Hartree+XC Run",
        "",
        "Assumptions:",
        "- choose Option A from escalation: keep radial one-center Hartree+XC enabled on authoritative runtime path",
        "- preserve manifest XC functional (do not force `xc=NONE` in diagnostics)",
        "- keep single authoritative mode (no parameter sweep)",
        "",
    ]
    for row in rows:
        summary_lines.extend(
            [
                f"## {row['case_id']}",
                f"- xc: `{row['xc_functional']}`",
                f"- gap: {row['gap_ev_per_atom']:.6f} eV/atom",
                (
                    f"- gap delta vs cycle14 (xc=NONE diagnostics): "
                    f"{row['gap_delta_vs_cycle14_ev_per_atom']:.6f} eV/atom"
                ),
                (
                    f"- channels: dK={row['dK_ev_per_atom']:.6f}, "
                    f"dH_total={row['dH_total_ev_per_atom']:.6f}, "
                    f"dH_elec={row['dH_elec_ev_per_atom']:.6f}, "
                    f"dNloc={row['dNloc_ev_per_atom']:.6f}, "
                    f"dXC={row['dXC_ev_per_atom']:.6f}, "
                    f"dEbar={row['dEbar_ev_per_atom']:.6f} eV/atom"
                ),
                (
                    f"- OUTCAR residuals: PSCENC={row['pscenc_residual_ev_per_atom']:.6f}, "
                    f"TEWEN={row['tewen_residual_ev_per_atom']:.6f}, "
                    f"DENC={row['denc_residual_ev_per_atom']:.6f} eV/atom"
                ),
                "",
            ]
        )

    md_path = out_dir / "cycle15_optionA_authoritative_hxc_summary.md"
    md_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
