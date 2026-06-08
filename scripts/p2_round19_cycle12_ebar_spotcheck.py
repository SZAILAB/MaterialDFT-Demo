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


def _runtime_policy(
    *,
    case_dir: Path,
    potcar_root: Path,
    apply_nloc: bool,
    ref_scale: float,
    enable_ebar: bool,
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
        "paw_apply_onsite_ebar_compensation_term": enable_ebar,
        "paw_radial_onsite_local_subtract_z_over_r": True,
        "paw_onsite_nuclear_local_reference_subtraction_scale": ref_scale,
        "paw_onsite_nuclear_local_reference_normalization_mode": "diag_abs_linear",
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
    ref_scale: float,
    enable_ebar: bool,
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
            ref_scale=ref_scale,
            enable_ebar=enable_ebar,
        ),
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle-12 S01/S07 spot-check for explicit Ebar compensation term"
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
        default=Path("runs/step35_p25_cycle12_ebar_spotcheck_20260305"),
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
            "mode_name": "diag_ref0_ebar_off",
            "apply_nloc": False,
            "ref_scale": 0.0,
            "enable_ebar": False,
        },
        {
            "mode_name": "apply_ref1_ebar_off",
            "apply_nloc": True,
            "ref_scale": 1.0,
            "enable_ebar": False,
        },
        {
            "mode_name": "apply_ref1_ebar_on",
            "apply_nloc": True,
            "ref_scale": 1.0,
            "enable_ebar": True,
        },
    ]

    rows: list[dict[str, Any]] = []

    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")

        manifest = _load_json(case_dir / "manifest.json")
        n_atoms = len(manifest["input"]["structure"]["atoms"])
        outcar_terms = _parse_outcar_reference_terms(case_dir)
        oracle_paw_dc_sum_ev_per_atom = outcar_terms["paw_dc_sum_ev"] / float(n_atoms)

        for mode in modes:
            out = _execute_case(
                case_dir=case_dir,
                potcar_root=potcar_root,
                apply_nloc=bool(mode["apply_nloc"]),
                ref_scale=float(mode["ref_scale"]),
                enable_ebar=bool(mode["enable_ebar"]),
            )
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
            d_h_ev_per_atom = _to_per_atom_ev(
                _ec_value(ec, "e_paw_onsite_ae_hartree") - _ec_value(ec, "e_paw_onsite_ps_hartree"),
                n_atoms,
            )
            d_xc_ev_per_atom = _to_per_atom_ev(
                _ec_value(ec, "e_paw_onsite_ae_xc") - _ec_value(ec, "e_paw_onsite_ps_xc"),
                n_atoms,
            )
            d_nloc_ev_per_atom = _to_per_atom_ev(
                _ec_value(ec, "e_paw_onsite_ae_nuclear") - _ec_value(ec, "e_paw_onsite_ps_local_potential"),
                n_atoms,
            )
            d_ebar_ev_per_atom = _to_per_atom_ev(
                _ec_value(ec, "e_paw_onsite_ebar_compensation"),
                n_atoms,
            )
            missing_ev_per_atom = gap_ev_per_atom - (
                d_k_ev_per_atom + d_h_ev_per_atom + d_xc_ev_per_atom + d_nloc_ev_per_atom
            )

            rows.append(
                {
                    "case_id": case_id,
                    "mode_name": mode["mode_name"],
                    "apply_nloc": int(bool(mode["apply_nloc"])),
                    "ref_scale": float(mode["ref_scale"]),
                    "enable_ebar": int(bool(mode["enable_ebar"])),
                    "runmeta_enable_ebar": int(bool(rm.get("paw_apply_onsite_ebar_compensation_term", False))),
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
                    "pscenc_like_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_outcar_pscenc_like"), n_atoms
                    ),
                    "tewen_like_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_outcar_tewen_like"), n_atoms
                    ),
                    "denc_like_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_outcar_denc_like"), n_atoms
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
                }
            )

    rows.sort(key=lambda r: (str(r["case_id"]), str(r["mode_name"])))
    csv_path = out_dir / "cycle12_ebar_spotcheck.csv"
    _write_csv(csv_path, rows, fieldnames=list(rows[0].keys()))

    summary_lines: list[str] = [
        "# Cycle-12 Ebar Spotcheck",
        "",
        "Modes:",
        "- diag_ref0_ebar_off: diagnostics baseline (no nuclear/local injection)",
        "- apply_ref1_ebar_off: apply nuclear/local terms without explicit Ebar",
        "- apply_ref1_ebar_on: apply nuclear/local terms with explicit Ebar",
        "",
        f"Rows: {len(rows)}",
        "",
    ]

    for case_id in sorted({str(r["case_id"]) for r in rows}):
        case_rows = [r for r in rows if str(r["case_id"]) == case_id]
        baseline = next(r for r in case_rows if str(r["mode_name"]) == "diag_ref0_ebar_off")
        apply_off = next(r for r in case_rows if str(r["mode_name"]) == "apply_ref1_ebar_off")
        apply_on = next(r for r in case_rows if str(r["mode_name"]) == "apply_ref1_ebar_on")
        best = min(case_rows, key=lambda r: abs(float(r["gap_ev_per_atom"])))

        summary_lines.extend(
            [
                f"## {case_id}",
                (
                    f"- baseline gap: {float(baseline['gap_ev_per_atom']):.6f} eV/atom, "
                    f"SQ={float(baseline['sq_paw_dc_sum_ev_per_atom']):.6f}, "
                    f"VASP={float(baseline['oracle_paw_dc_sum_ev_per_atom']):.6f}"
                ),
                (
                    f"- apply_ref1 ebar_off gap: {float(apply_off['gap_ev_per_atom']):.6f} eV/atom, "
                    f"dEbar={float(apply_off['dEbar_ev_per_atom']):.6f}"
                ),
                (
                    f"- apply_ref1 ebar_on  gap: {float(apply_on['gap_ev_per_atom']):.6f} eV/atom, "
                    f"dEbar={float(apply_on['dEbar_ev_per_atom']):.6f}"
                ),
                (
                    f"- ebar_on - ebar_off gap delta: "
                    f"{float(apply_on['gap_ev_per_atom']) - float(apply_off['gap_ev_per_atom']):.6f} eV/atom"
                ),
                (
                    f"- best mode by |gap|: {best['mode_name']} "
                    f"({float(best['gap_ev_per_atom']):.6f} eV/atom)"
                ),
                (
                    f"- apply_ref1_ebar_on budget: dK={float(apply_on['dK_ev_per_atom']):.6f}, "
                    f"dH={float(apply_on['dH_ev_per_atom']):.6f}, "
                    f"dXC={float(apply_on['dXC_ev_per_atom']):.6f}, "
                    f"dNloc={float(apply_on['dNloc_ev_per_atom']):.6f}, "
                    f"missing={float(apply_on['missing_ev_per_atom']):.6f} eV/atom"
                ),
                (
                    f"- apply_ref1_ebar_on OUTCAR-like residuals: "
                    f"PSCENC={float(apply_on['pscenc_residual_ev_per_atom']):.6f}, "
                    f"TEWEN={float(apply_on['tewen_residual_ev_per_atom']):.6f}, "
                    f"DENC={float(apply_on['denc_residual_ev_per_atom']):.6f} eV/atom"
                ),
                "",
            ]
        )

    md_path = out_dir / "cycle12_ebar_spotcheck_summary.md"
    md_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
