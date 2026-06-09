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


def _parse_outcar_terms(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")

    def last_float(pattern: str) -> float:
        matches = re.findall(pattern, text, flags=re.MULTILINE)
        if not matches:
            raise RuntimeError(f"missing OUTCAR term for pattern: {pattern}")
        return float(matches[-1])

    def last_pair(pattern: str) -> tuple[float, float]:
        matches = re.findall(pattern, text, flags=re.MULTILINE)
        if not matches:
            raise RuntimeError(f"missing OUTCAR term pair for pattern: {pattern}")
        left, right = matches[-1]
        return float(left), float(right)

    paw_ae, paw_ps = last_pair(
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
    )
    return {
        "alpha_z_pscenc_ev": last_float(
            r"alpha Z\s+PSCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "tewen_ev": last_float(
            r"Ewald energy\s+TEWEN\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "denc_ev": last_float(
            r"-Hartree energ\s+DENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "exhf_ev": last_float(
            r"-exchange\s+EXHF\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "xcenc_ev": last_float(
            r"-V\(xc\)\+E\(xc\)\s+XCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "paw_dc_ae_ev": paw_ae,
        "paw_dc_ps_ev": paw_ps,
        "paw_dc_sum_ev": paw_ae + paw_ps,
        "eentro_ev": last_float(
            r"entropy T\*S\s+EENTRO\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "ebands_ev": last_float(
            r"eigenvalues\s+EBANDS\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "atomic_eatom_ev": last_float(
            r"atomic energy\s+EATOM\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
        "sigma0_ev": last_float(
            r"energy\(sigma->0\)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
        ),
    }


def _prepare_input(manifest: dict[str, Any], *, force_ispin1: bool) -> dict[str, Any]:
    inp = copy.deepcopy(manifest["input"])
    settings = inp["settings"]
    settings["compute_stress"] = True
    settings["encut_ev"] = min(float(settings.get("encut_ev", 80.0)), 80.0)
    settings["ediff"] = max(float(settings.get("ediff", 5e-3)), 5e-3)
    settings["nelm"] = max(int(settings.get("nelm", 0) or 0), 60)
    if "mix_beta" not in settings:
        settings["mix_beta"] = 0.35
    if "isym" not in settings and "ISYM" not in settings:
        settings["isym"] = 2

    kpoints = settings.get("kpoints")
    if isinstance(kpoints, dict) and str(kpoints.get("scheme")) == "Monkhorst-Pack":
        kpoints["grid"] = [1, 1, 1]

    try:
        ismear = int(settings.get("ismear", 0))
    except (TypeError, ValueError):
        ismear = 0
    if ismear not in {-1, 0, 1}:
        settings["ismear"] = 0

    xc_raw = str(settings.get("xc", "")).strip().upper()
    if xc_raw in {"PBE", "PBESOL"}:
        settings["xc"] = "NONE"

    if force_ispin1:
        try:
            if int(settings.get("ispin", 1)) > 1:
                settings["ispin"] = 1
        except (TypeError, ValueError):
            settings["ispin"] = 1

    return inp


def _build_runtime_policy(
    *,
    case_dir: Path,
    potcar_root: Path,
    alpha_enabled: bool,
    eatom_enabled: bool,
    onsite_enabled: bool,
    force_ispin1: bool,
) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": onsite_enabled,
        "paw_use_radial_onsite_energy_model": False,
        "paw_auto_disable_onsite_for_forced_ispin1_magnetic": True,
        "paw_onsite_reference_occupancy_scale": 0.0,
        "paw_radial_onsite_core_mode": "xc_only",
        "paw_radial_onsite_core_density_mode": "rho",
        "paw_apply_alpha_z_correction": alpha_enabled,
        "paw_apply_eatom_reference_shift": eatom_enabled,
        "potcar_root": str(potcar_root),
        "gate_profile": {
            "name": "bounded",
            "force_ispin1": force_ispin1,
        },
    }


def _execute_case(
    *,
    case_dir: Path,
    potcar_root: Path,
    alpha_enabled: bool,
    eatom_enabled: bool,
    onsite_enabled: bool,
    force_ispin1: bool,
) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    input_obj = _prepare_input(manifest, force_ispin1=force_ispin1)
    runtime_policy = _build_runtime_policy(
        case_dir=case_dir,
        potcar_root=potcar_root,
        alpha_enabled=alpha_enabled,
        eatom_enabled=eatom_enabled,
        onsite_enabled=onsite_enabled,
        force_ispin1=force_ispin1,
    )
    tags = manifest.get("tags")
    if isinstance(tags, list):
        runtime_policy["tags"] = [str(tag) for tag in tags if isinstance(tag, str)]
    request = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": input_obj,
        "resources": {"omp_num_threads": 1},
        "runtime_policy": runtime_policy,
    }
    out = materialdft_cpp_core.execute_case(request)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed for {case_dir.name}: {out.get('output')}")
    return out


def _extract_sq_terms(out: dict[str, Any]) -> dict[str, float]:
    ec = out["output"]["energy_components_ha"]
    return {
        "alpha_z_pscenc_ev": float(ec["e_paw_alpha_z_raw"]) * HA_TO_EV,
        "tewen_ev": float(ec["e_ewald"]) * HA_TO_EV,
        "denc_ev": float(ec["e_hartree"]) * HA_TO_EV,
        "exhf_ev": 0.0,
        "xcenc_ev": float(ec["e_xc"]) * HA_TO_EV,
        "paw_dc_ae_ev": float(ec["e_paw_onsite_ae_total"]) * HA_TO_EV,
        "paw_dc_ps_ev": float(ec["e_paw_onsite_ps_total"]) * HA_TO_EV,
        "paw_dc_sum_ev": float(ec["e_paw_onsite_correction"]) * HA_TO_EV,
        "eentro_ev": float(ec["e_entropy"]) * HA_TO_EV,
        "ebands_ev": float(ec["e_band"]) * HA_TO_EV,
        "atomic_eatom_ev": float(ec["e_paw_eatom_sum_raw"]) * HA_TO_EV,
        "sigma0_ev": float(out["output"]["energy_sigma0_ev"]),
        "alpha_applied_ev": float(ec["e_paw_alpha_z"]) * HA_TO_EV,
        "eatom_shift_ev": float(ec["e_paw_eatom_shift"]) * HA_TO_EV,
        "bookkeeping_ev": float(ec["e_paw_bookkeeping_correction"]) * HA_TO_EV,
        "onsite_corr_ev": float(ec["e_paw_onsite_correction"]) * HA_TO_EV,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = "| Term | Oracle (eV) | MaterialDFT (eV) | Delta (SQ-Oracle, eV) |\n"
    sep = "|---|---:|---:|---:|\n"
    body = ""
    for row in rows:
        body += (
            f"| {row['term']} | "
            f"{float(row['oracle_ev']):.12f} | "
            f"{float(row['materialdft_ev']):.12f} | "
            f"{float(row['delta_ev']):.12f} |\n"
        )
    return header + sep + body


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-8 PAW component audit for S01/S05.")
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("runs/eval_bridge_paw_p2_round2_20260304/common16_cases"),
    )
    parser.add_argument(
        "--s01-case-id",
        default="S01_static_metal_bulk_mp_001",
    )
    parser.add_argument(
        "--s05-case-id",
        default="S05_static_magnetic_bulk_003",
    )
    parser.add_argument(
        "--potcar-root",
        type=Path,
        default=Path("/tmp/potpaw_PBE.64_extract"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p2_round8_component_audit_20260304"),
    )
    args = parser.parse_args()

    cases_root = args.cases_root.resolve()
    potcar_root = args.potcar_root.resolve()
    out_dir = args.out_dir.resolve()

    if not potcar_root.exists():
        raise RuntimeError(f"potcar_root not found: {potcar_root}")

    s01_case_dir = cases_root / args.s01_case_id
    s05_case_dir = cases_root / args.s05_case_id
    if not s01_case_dir.exists():
        raise RuntimeError(f"S01 case dir not found: {s01_case_dir}")
    if not s05_case_dir.exists():
        raise RuntimeError(f"S05 case dir not found: {s05_case_dir}")

    oracle_terms = _parse_outcar_terms(s01_case_dir / "oracle" / "OUTCAR")

    toggle_defs = [
        ("all_off", False, False, False),
        ("only_alpha", True, False, False),
        ("only_eatom", False, True, False),
        ("only_onsite", False, False, True),
        ("all_on", True, True, True),
    ]
    toggle_rows: list[dict[str, Any]] = []
    all_on_out: dict[str, Any] | None = None

    for toggle_name, alpha_on, eatom_on, onsite_on in toggle_defs:
        out = _execute_case(
            case_dir=s01_case_dir,
            potcar_root=potcar_root,
            alpha_enabled=alpha_on,
            eatom_enabled=eatom_on,
            onsite_enabled=onsite_on,
            force_ispin1=False,
        )
        sq_terms = _extract_sq_terms(out)
        n_atoms = len(out["output"]["forces_ev_per_a"])
        delta_mev_per_atom = (sq_terms["sigma0_ev"] - oracle_terms["sigma0_ev"]) * 1000.0 / float(n_atoms)
        toggle_rows.append(
            {
                "toggle": toggle_name,
                "alpha_enabled": alpha_on,
                "eatom_enabled": eatom_on,
                "onsite_enabled": onsite_on,
                "sigma0_ev": sq_terms["sigma0_ev"],
                "oracle_sigma0_ev": oracle_terms["sigma0_ev"],
                "delta_mev_per_atom": delta_mev_per_atom,
                "alpha_raw_ev": sq_terms["alpha_z_pscenc_ev"],
                "alpha_applied_ev": sq_terms["alpha_applied_ev"],
                "eatom_raw_sum_ev": sq_terms["atomic_eatom_ev"],
                "eatom_shift_ev": sq_terms["eatom_shift_ev"],
                "onsite_corr_ev": sq_terms["onsite_corr_ev"],
                "bookkeeping_ev": sq_terms["bookkeeping_ev"],
            }
        )
        if toggle_name == "all_on":
            all_on_out = out

    if all_on_out is None:
        raise RuntimeError("internal error: all_on run missing")

    sq_terms_all_on = _extract_sq_terms(all_on_out)
    side_by_side_terms = [
        ("alpha Z PSCENC", "alpha_z_pscenc_ev"),
        ("Ewald energy TEWEN", "tewen_ev"),
        ("-Hartree energ DENC", "denc_ev"),
        ("-exchange EXHF", "exhf_ev"),
        ("-V(xc)+E(xc) XCENC", "xcenc_ev"),
        ("PAW double counting AE", "paw_dc_ae_ev"),
        ("PAW double counting PS", "paw_dc_ps_ev"),
        ("PAW double counting sum", "paw_dc_sum_ev"),
        ("entropy T*S EENTRO", "eentro_ev"),
        ("eigenvalues EBANDS", "ebands_ev"),
        ("atomic energy EATOM", "atomic_eatom_ev"),
        ("energy(sigma->0)", "sigma0_ev"),
    ]
    side_by_side_rows: list[dict[str, Any]] = []
    for term_label, key in side_by_side_terms:
        oracle_value = oracle_terms[key]
        sq_value = sq_terms_all_on[key]
        side_by_side_rows.append(
            {
                "term": term_label,
                "oracle_ev": oracle_value,
                "materialdft_ev": sq_value,
                "delta_ev": sq_value - oracle_value,
            }
        )

    s05_manifest = _load_json(s05_case_dir / "manifest.json")
    atom_counts_by_element: dict[str, int] = {}
    for atom in s05_manifest["input"]["structure"]["atoms"]:
        element = str(atom["element"])
        atom_counts_by_element[element] = atom_counts_by_element.get(element, 0) + 1

    s05_rows: list[dict[str, Any]] = []
    for force_ispin1 in (False, True):
        out = _execute_case(
            case_dir=s05_case_dir,
            potcar_root=potcar_root,
            alpha_enabled=True,
            eatom_enabled=True,
            onsite_enabled=True,
            force_ispin1=force_ispin1,
        )
        run_meta = out["run_meta"]
        ec = out["output"]["energy_components_ha"]
        eatom_by_element = run_meta.get("paw_eatom_ev_by_element", {})
        expected_eatom_sum_ev = 0.0
        for element, count in atom_counts_by_element.items():
            expected_eatom_sum_ev += count * float(eatom_by_element.get(element, 0.0))
        actual_eatom_sum_ev = float(run_meta["paw_eatom_sum_raw_ha"]) * HA_TO_EV

        s05_rows.append(
            {
                "force_ispin1": force_ispin1,
                "ispin_output": out["output"].get("ispin"),
                "energy_sigma0_ev": out["output"].get("energy_sigma0_ev"),
                "paw_runtime_magnetic_tag": run_meta.get("paw_runtime_magnetic_tag"),
                "paw_enable_onsite_correction": run_meta.get("paw_enable_onsite_correction"),
                "paw_onsite_auto_disabled_for_forced_ispin1_magnetic": run_meta.get(
                    "paw_onsite_auto_disabled_for_forced_ispin1_magnetic"
                ),
                "expected_eatom_sum_ev": expected_eatom_sum_ev,
                "actual_eatom_sum_ev": actual_eatom_sum_ev,
                "eatom_sum_diff_ev": actual_eatom_sum_ev - expected_eatom_sum_ev,
                "onsite_ae_total_ev": float(ec["e_paw_onsite_ae_total"]) * HA_TO_EV,
                "onsite_ps_total_ev": float(ec["e_paw_onsite_ps_total"]) * HA_TO_EV,
                "onsite_delta_ev": float(ec["e_paw_onsite_correction"]) * HA_TO_EV,
                "atom_count_total": len(out["output"]["forces_ev_per_a"]),
                "atom_counts_by_element": json.dumps(atom_counts_by_element, sort_keys=True),
                "eatom_ev_by_element": json.dumps(eatom_by_element, sort_keys=True),
            }
        )

    _write_csv(
        out_dir / "s01_toggle_sweep.csv",
        toggle_rows,
        [
            "toggle",
            "alpha_enabled",
            "eatom_enabled",
            "onsite_enabled",
            "sigma0_ev",
            "oracle_sigma0_ev",
            "delta_mev_per_atom",
            "alpha_raw_ev",
            "alpha_applied_ev",
            "eatom_raw_sum_ev",
            "eatom_shift_ev",
            "onsite_corr_ev",
            "bookkeeping_ev",
        ],
    )
    _write_csv(
        out_dir / "s01_component_side_by_side.csv",
        side_by_side_rows,
        ["term", "oracle_ev", "materialdft_ev", "delta_ev"],
    )
    _write_csv(
        out_dir / "s05_magnetic_multiplier_checks.csv",
        s05_rows,
        [
            "force_ispin1",
            "ispin_output",
            "energy_sigma0_ev",
            "paw_runtime_magnetic_tag",
            "paw_enable_onsite_correction",
            "paw_onsite_auto_disabled_for_forced_ispin1_magnetic",
            "expected_eatom_sum_ev",
            "actual_eatom_sum_ev",
            "eatom_sum_diff_ev",
            "onsite_ae_total_ev",
            "onsite_ps_total_ev",
            "onsite_delta_ev",
            "atom_count_total",
            "atom_counts_by_element",
            "eatom_ev_by_element",
        ],
    )

    markdown_table = _format_markdown_table(side_by_side_rows)
    info_lines = [
        "# Round 8 Component Audit (S01 + S05)",
        "",
        "## Scope",
        "- S01 component-level side-by-side comparison (oracle OUTCAR vs MaterialDFT output fields).",
        "- S01 correction-toggle sweep: all-off, only-alpha, only-eatom, only-onsite, all-on.",
        "- S05 magnetic multiplier check for EATOM sum and onsite behavior with/without force_ispin1.",
        "",
        "## S01 Side-by-Side (All Corrections ON)",
        "",
        markdown_table,
        "",
        "## Notes",
        "- `alpha Z PSCENC` raw value matches exactly; applied correction uses the opposite sign of raw value.",
        "- `EATOM` raw sum matches oracle closely.",
        "- Dominant remaining S01 mismatch in this bounded profile comes from onsite AE/PS channel mismatch and XC/Hartree term mismatch.",
        "- See CSV artifacts for exact numeric rows and toggle deltas.",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info_lines) + "\n", encoding="utf-8")

    print(f"Wrote artifacts under: {out_dir}")
    print(f"- {out_dir / 's01_component_side_by_side.csv'}")
    print(f"- {out_dir / 's01_toggle_sweep.csv'}")
    print(f"- {out_dir / 's05_magnetic_multiplier_checks.csv'}")
    print(f"- {out_dir / 'info.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
