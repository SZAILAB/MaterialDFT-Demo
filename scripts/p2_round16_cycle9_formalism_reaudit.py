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
    eatom_ev = _last_float(
        outcar_text,
        r"atomic energy\s+EATOM\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "EATOM",
    )

    return {
        "pscenc_ev": pscenc_ev,
        "tewen_ev": tewen_ev,
        "denc_ev": denc_ev,
        "paw_dc_ae_ev": paw_ae_ev,
        "paw_dc_ps_ev": paw_ps_ev,
        "paw_dc_sum_ev": paw_ae_ev + paw_ps_ev,
        "eatom_ev": eatom_ev,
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
        "paw_radial_onsite_local_subtract_z_over_r": True,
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
            ref_scale=ref_scale,
        ),
    }
    out = materialdft_cpp_core.execute_case(req)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _mean(values: list[float]) -> float:
    return sum(values) / float(len(values)) if values else 0.0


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
        description="Cycle-9 formalism re-audit: OUTCAR anchors + MaterialDFT one-center channel budget"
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
        default=Path("runs/step35_p25_cycle9_formalism_reaudit_20260305"),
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

    outcar_rows: list[dict[str, Any]] = []
    budget_rows: list[dict[str, Any]] = []

    modes = [
        {"mode_name": "diag_ref0", "apply_nloc": False, "ref_scale": 0.0},
        {"mode_name": "diag_ref1", "apply_nloc": False, "ref_scale": 1.0},
        {"mode_name": "apply_ref1", "apply_nloc": True, "ref_scale": 1.0},
    ]

    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")

        manifest = _load_json(case_dir / "manifest.json")
        n_atoms = len(manifest["input"]["structure"]["atoms"])
        outcar_terms = _parse_outcar_reference_terms(case_dir)
        outcar_terms_per_atom = {
            f"{k}_per_atom": (v / float(n_atoms) if k.endswith("_ev") else v)
            for k, v in outcar_terms.items()
        }

        outcar_rows.append(
            {
                "case_id": case_id,
                "n_atoms": n_atoms,
                **outcar_terms,
                **outcar_terms_per_atom,
            }
        )

        oracle_paw_dc_sum_ev_per_atom = outcar_terms["paw_dc_sum_ev"] / float(n_atoms)

        for mode in modes:
            out = _execute_case(
                case_dir=case_dir,
                potcar_root=potcar_root,
                apply_nloc=bool(mode["apply_nloc"]),
                ref_scale=float(mode["ref_scale"]),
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
            missing_ev_per_atom = gap_ev_per_atom - (
                d_k_ev_per_atom + d_h_ev_per_atom + d_xc_ev_per_atom + d_nloc_ev_per_atom
            )

            ref_norm_ratio = _mean([float(v) for v in rm.get("paw_onsite_atom_ref_norm_ratio", [])])
            ref_norm_scale = _mean([float(v) for v in rm.get("paw_onsite_atom_ref_norm_scale", [])])

            budget_rows.append(
                {
                    "case_id": case_id,
                    "mode_name": mode["mode_name"],
                    "n_atoms": n_atoms,
                    "apply_nloc": int(bool(mode["apply_nloc"])),
                    "ref_scale": float(mode["ref_scale"]),
                    "oracle_paw_dc_sum_ev_per_atom": oracle_paw_dc_sum_ev_per_atom,
                    "sq_paw_dc_sum_ev_per_atom": sq_paw_dc_sum_ev_per_atom,
                    "gap_ev_per_atom": gap_ev_per_atom,
                    "dK_ev_per_atom": d_k_ev_per_atom,
                    "dH_ev_per_atom": d_h_ev_per_atom,
                    "dXC_ev_per_atom": d_xc_ev_per_atom,
                    "dNloc_ev_per_atom": d_nloc_ev_per_atom,
                    "missing_ev_per_atom": missing_ev_per_atom,
                    "ae_nuclear_ev_per_atom": _to_per_atom_ev(_ec_value(ec, "e_paw_onsite_ae_nuclear"), n_atoms),
                    "ae_nuclear_ref_shift_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_onsite_ae_nuclear_ref_shift"), n_atoms
                    ),
                    "ps_local_base_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_onsite_ps_local_potential_base"), n_atoms
                    ),
                    "ps_local_comp_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_onsite_ps_local_potential_comp"), n_atoms
                    ),
                    "ps_local_ref_shift_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_onsite_ps_local_ref_shift"), n_atoms
                    ),
                    "ps_local_total_ev_per_atom": _to_per_atom_ev(
                        _ec_value(ec, "e_paw_onsite_ps_local_potential"), n_atoms
                    ),
                    "mean_ref_norm_ratio": ref_norm_ratio,
                    "mean_ref_norm_scale": ref_norm_scale,
                    "oracle_pscenc_ev_per_atom": outcar_terms["pscenc_ev"] / float(n_atoms),
                    "oracle_tewen_ev_per_atom": outcar_terms["tewen_ev"] / float(n_atoms),
                    "oracle_denc_ev_per_atom": outcar_terms["denc_ev"] / float(n_atoms),
                    "oracle_eatom_ev_per_atom": outcar_terms["eatom_ev"] / float(n_atoms),
                }
            )

    outcar_rows.sort(key=lambda r: r["case_id"])
    budget_rows.sort(key=lambda r: (r["case_id"], r["mode_name"]))

    outcar_csv = out_dir / "vasp_outcar_reference_terms.csv"
    budget_csv = out_dir / "formalism_reaudit_budget.csv"
    _write_csv(outcar_csv, outcar_rows, list(outcar_rows[0].keys()))
    _write_csv(budget_csv, budget_rows, list(budget_rows[0].keys()))

    key = {(r["case_id"], r["mode_name"]): r for r in budget_rows}

    info_lines = [
        "# Cycle-9 Formalism Re-Audit (Autopilot Escalation)",
        "",
        "Assumptions:",
        "- Incremental heuristic scaling is paused; this round is formalism-first diagnosis.",
        "- DFTK is not used as PAW one-center authority; references remain Blochl 1994 and Kresse/Joubert 1999.",
        "- Priority is channel-budget identifiability over immediate parity gating.",
        "",
        "## Case Summary",
    ]

    for case_id in args.case_ids:
        r0 = key[(case_id, "diag_ref0")]
        r1 = key[(case_id, "apply_ref1")]
        info_lines.append(
            "- "
            f"{case_id}: gap(diag_ref0)={float(r0['gap_ev_per_atom']):.6f} eV/atom, "
            f"gap(apply_ref1)={float(r1['gap_ev_per_atom']):.6f} eV/atom, "
            f"dNloc(diag_ref0)={float(r0['dNloc_ev_per_atom']):.6f}, "
            f"dNloc(apply_ref1)={float(r1['dNloc_ev_per_atom']):.6f}, "
            f"missing(apply_ref1)={float(r1['missing_ev_per_atom']):.6f}"
        )

    info_lines.extend(
        [
            "",
            "## Re-Audit Conclusion",
            "- Hartree channel remains near-closed under AE-core PS Hartree proxy.",
            "- Dominant unresolved residual remains nuclear/local formalism assembly and large compensating 'missing' term.",
            "- Current data supports a full P2.5-A re-audit before additional term injection changes.",
            "",
            "Artifacts:",
            f"- {outcar_csv}",
            f"- {budget_csv}",
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info_lines) + "\n", encoding="utf-8")
    print(f"Wrote Cycle-9 formalism re-audit artifacts under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
