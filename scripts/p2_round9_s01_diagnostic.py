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
        "denc_ev": _last_float(
            text,
            r"-Hartree energ\s+DENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "xcenc_ev": _last_float(
            text,
            r"-V\(xc\)\+E\(xc\)\s+XCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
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


def _build_runtime_policy(
    *,
    case_dir: Path,
    potcar_root: Path,
    radial_onsite: bool,
    apply_core_shift: bool,
) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": True,
        "paw_use_radial_onsite_energy_model": radial_onsite,
        "paw_radial_onsite_core_mode": "xc_only",
        "paw_radial_onsite_core_density_mode": "rho",
        "paw_onsite_reference_occupancy_scale": 0.0,
        "paw_apply_alpha_z_correction": True,
        "paw_apply_eatom_reference_shift": True,
        "paw_apply_onsite_xc_core_shift_correction": apply_core_shift,
        "potcar_root": str(potcar_root),
        "gate_profile": {
            "name": "bounded",
            "force_ispin1": False,
        },
    }


def _execute_case(
    *,
    case_dir: Path,
    potcar_root: Path,
    radial_onsite: bool,
    apply_core_shift: bool,
) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    request = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _build_runtime_policy(
            case_dir=case_dir,
            potcar_root=potcar_root,
            radial_onsite=radial_onsite,
            apply_core_shift=apply_core_shift,
        ),
    }
    out = materialdft_cpp_core.execute_case(request)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _extract_sq_terms(out: dict[str, Any]) -> dict[str, float]:
    ec = out["output"]["energy_components_ha"]
    run_meta = out.get("run_meta", {})
    atom_count_by_species = run_meta.get("atom_count_by_species", {})

    def _weighted_species_sum(key: str) -> float:
        values = run_meta.get(key, {})
        if not isinstance(values, dict) or not isinstance(atom_count_by_species, dict):
            return 0.0
        total = 0.0
        for elem, count in atom_count_by_species.items():
            try:
                n_atoms = float(count)
                term = float(values.get(elem, 0.0))
            except (TypeError, ValueError):
                continue
            total += n_atoms * term
        return total

    return {
        "alpha_z_pscenc_ev": float(ec["e_paw_alpha_z_raw"]) * HA_TO_EV,
        "denc_ev": float(ec["e_denc_like"]) * HA_TO_EV,
        "xcenc_ev": float(ec.get("e_paw_outcar_xcenc_like", ec["e_xcenc_like"])) * HA_TO_EV,
        "paw_dc_ae_ev": float(ec["e_paw_onsite_ae_total"]) * HA_TO_EV,
        "paw_dc_ps_ev": float(ec["e_paw_onsite_ps_total"]) * HA_TO_EV,
        "paw_dc_sum_ev": float(
            ec.get("e_paw_outcar_paw_dc_like", ec["e_paw_onsite_double_counting_delta"])
        ) * HA_TO_EV,
        "atomic_eatom_ev": float(ec["e_paw_eatom_sum_raw"]) * HA_TO_EV,
        "sigma0_ev": float(out["output"]["energy_sigma0_ev"]),
        "xc_core_shift_delta_ev": float(ec["e_paw_onsite_xc_core_shift_delta"]) * HA_TO_EV,
        "xc_core_shift_applied_ev": float(ec["e_paw_onsite_xc_core_shift_applied"]) * HA_TO_EV,
        "hartree_core_shift_delta_ev": float(ec["e_paw_onsite_hartree_core_shift_delta"]) * HA_TO_EV,
        "bookkeeping_ev": float(ec["e_paw_bookkeeping_correction"]) * HA_TO_EV,
        "ref_ae_kinetic_ev": _weighted_species_sum("paw_ref_ae_kinetic_ha_by_element") * HA_TO_EV,
        "ref_ps_kinetic_ev": _weighted_species_sum("paw_ref_ps_kinetic_ha_by_element") * HA_TO_EV,
        "ref_ae_hartree_ev": _weighted_species_sum("paw_ref_ae_hartree_ha_by_element") * HA_TO_EV,
        "ref_ps_hartree_ev": _weighted_species_sum("paw_ref_ps_hartree_ha_by_element") * HA_TO_EV,
        "ref_ae_xc_ev": _weighted_species_sum("paw_ref_ae_xc_ha_by_element") * HA_TO_EV,
        "ref_ps_xc_ev": _weighted_species_sum("paw_ref_ps_xc_ha_by_element") * HA_TO_EV,
        "ref_ae_total_ev": _weighted_species_sum("paw_ref_ae_total_ha_by_element") * HA_TO_EV,
        "ref_ps_total_ev": _weighted_species_sum("paw_ref_ps_total_ha_by_element") * HA_TO_EV,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-9 single-case S01 diagnostic.")
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("runs/eval_bridge_paw_p2_round2_20260304/common16_cases"),
    )
    parser.add_argument("--case-id", default="S01_static_metal_bulk_mp_001")
    parser.add_argument(
        "--potcar-root",
        type=Path,
        default=Path("/tmp/potpaw_PBE.64_extract"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p2_round9_s01_diagnostic_20260304"),
    )
    args = parser.parse_args()

    case_dir = (args.cases_root / args.case_id).resolve()
    potcar_root = args.potcar_root.resolve()
    out_dir = args.out_dir.resolve()
    if not case_dir.exists():
        raise RuntimeError(f"case not found: {case_dir}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")

    oracle_terms = _parse_outcar_terms(case_dir / "oracle" / "OUTCAR")
    variants = [
        ("lambda_baseline", False, False),
        ("radial_no_core_shift", True, False),
        ("radial_with_core_shift", True, True),
    ]

    variant_rows: list[dict[str, Any]] = []
    term_rows: list[dict[str, Any]] = []
    term_keys = [
        ("alpha Z PSCENC", "alpha_z_pscenc_ev"),
        ("-Hartree energ DENC", "denc_ev"),
        ("-V(xc)+E(xc) XCENC", "xcenc_ev"),
        ("PAW double counting AE", "paw_dc_ae_ev"),
        ("PAW double counting PS", "paw_dc_ps_ev"),
        ("PAW double counting sum", "paw_dc_sum_ev"),
        ("atomic energy EATOM", "atomic_eatom_ev"),
        ("energy(sigma->0)", "sigma0_ev"),
    ]

    for name, radial_onsite, apply_core_shift in variants:
        out = _execute_case(
            case_dir=case_dir,
            potcar_root=potcar_root,
            radial_onsite=radial_onsite,
            apply_core_shift=apply_core_shift,
        )
        sq_terms = _extract_sq_terms(out)
        n_atoms = len(out["output"]["forces_ev_per_a"])
        delta_mev_per_atom = (sq_terms["sigma0_ev"] - oracle_terms["sigma0_ev"]) * 1000.0 / float(n_atoms)
        variant_rows.append(
            {
                "variant": name,
                "radial_onsite": radial_onsite,
                "apply_core_shift": apply_core_shift,
                "sigma0_ev": sq_terms["sigma0_ev"],
                "oracle_sigma0_ev": oracle_terms["sigma0_ev"],
                "delta_mev_per_atom": delta_mev_per_atom,
                "xc_core_shift_delta_ev": sq_terms["xc_core_shift_delta_ev"],
                "xc_core_shift_applied_ev": sq_terms["xc_core_shift_applied_ev"],
                "hartree_core_shift_delta_ev": sq_terms["hartree_core_shift_delta_ev"],
                "bookkeeping_ev": sq_terms["bookkeeping_ev"],
                "ref_ae_kinetic_ev": sq_terms["ref_ae_kinetic_ev"],
                "ref_ps_kinetic_ev": sq_terms["ref_ps_kinetic_ev"],
                "ref_ae_hartree_ev": sq_terms["ref_ae_hartree_ev"],
                "ref_ps_hartree_ev": sq_terms["ref_ps_hartree_ev"],
                "ref_ae_xc_ev": sq_terms["ref_ae_xc_ev"],
                "ref_ps_xc_ev": sq_terms["ref_ps_xc_ev"],
                "ref_ae_total_ev": sq_terms["ref_ae_total_ev"],
                "ref_ps_total_ev": sq_terms["ref_ps_total_ev"],
            }
        )
        for term_label, term_key in term_keys:
            oracle_value = oracle_terms[term_key]
            sq_value = sq_terms[term_key]
            term_rows.append(
                {
                    "variant": name,
                    "term": term_label,
                    "oracle_ev": oracle_value,
                    "materialdft_ev": sq_value,
                    "delta_ev": sq_value - oracle_value,
                }
            )

    _write_csv(
        out_dir / "s01_round9_variants.csv",
        variant_rows,
        [
            "variant",
            "radial_onsite",
            "apply_core_shift",
            "sigma0_ev",
            "oracle_sigma0_ev",
            "delta_mev_per_atom",
            "xc_core_shift_delta_ev",
            "xc_core_shift_applied_ev",
            "hartree_core_shift_delta_ev",
            "bookkeeping_ev",
            "ref_ae_kinetic_ev",
            "ref_ps_kinetic_ev",
            "ref_ae_hartree_ev",
            "ref_ps_hartree_ev",
            "ref_ae_xc_ev",
            "ref_ps_xc_ev",
            "ref_ae_total_ev",
            "ref_ps_total_ev",
        ],
    )
    _write_csv(
        out_dir / "s01_round9_components.csv",
        term_rows,
        ["variant", "term", "oracle_ev", "materialdft_ev", "delta_ev"],
    )

    best = min(variant_rows, key=lambda row: abs(float(row["delta_mev_per_atom"])))
    info = [
        "# Round 9 Single-Case Diagnostic (S01)",
        "",
        "## Variants",
        "- lambda_baseline: radial off, core-shift correction off.",
        "- radial_no_core_shift: radial on, core-shift correction off.",
        "- radial_with_core_shift: radial on, core-shift correction on.",
        "",
        "## Best Sigma0 Variant",
        f"- variant: {best['variant']}",
        f"- delta_meV_per_atom: {float(best['delta_mev_per_atom']):.6f}",
        "",
        "Artifacts:",
        f"- {out_dir / 's01_round9_variants.csv'}",
        f"- {out_dir / 's01_round9_components.csv'}",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
