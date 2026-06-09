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


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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


def _parse_oracle_outcar(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paw_ae_ev, paw_ps_ev = _last_pair(
        text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        "PAW double counting",
    )
    return {
        "EBANDS": _last_float(
            text,
            r"eigenvalues\s+EBANDS\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "EBANDS",
        ),
        "TEWEN": _last_float(
            text,
            r"Ewald energy\s+TEWEN\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "TEWEN",
        ),
        "DENC": _last_float(
            text,
            r"-Hartree energ DENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "DENC",
        ),
        "XCENC": _last_float(
            text,
            r"-V\(xc\)\+E\(xc\)\s+XCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "XCENC",
        ),
        "EATOM": _last_float(
            text,
            r"atomic energy\s+EATOM\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "EATOM",
        ),
        "PSCENC": _last_float(
            text,
            r"alpha Z\s+PSCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "PSCENC",
        ),
        "PAW_DC": paw_ae_ev + paw_ps_ev,
        "PAW_DC_AE": paw_ae_ev,
        "PAW_DC_PS": paw_ps_ev,
        "SIGMA0": _last_float(
            text,
            r"energy\(sigma->0\)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
            "energy(sigma->0)",
        ),
    }


def _sq_term_map(energy_components_ha: dict[str, Any]) -> dict[str, float]:
    return {
        "EBANDS": float(energy_components_ha["e_band"]) * HA_TO_EV,
        "TEWEN": float(energy_components_ha["e_paw_outcar_tewen_like"]) * HA_TO_EV,
        "DENC": float(energy_components_ha["e_paw_outcar_denc_like"]) * HA_TO_EV,
        "XCENC": float(
            energy_components_ha.get("e_paw_outcar_xcenc_like", energy_components_ha["e_xcenc_like"])
        ) * HA_TO_EV,
        "EATOM": float(energy_components_ha["e_paw_eatom_sum_raw"]) * HA_TO_EV,
        "PSCENC": float(energy_components_ha["e_paw_outcar_pscenc_like"]) * HA_TO_EV,
        "PAW_DC": float(
            energy_components_ha.get(
                "e_paw_outcar_paw_dc_like",
                energy_components_ha["e_paw_onsite_double_counting_delta"],
            )
        ) * HA_TO_EV,
        "SIGMA0": float(energy_components_ha["e_total_path1"]) * HA_TO_EV,
    }


def _formula_sum_ev(terms_ev: dict[str, float]) -> float:
    return (
        terms_ev["EBANDS"]
        + terms_ev["TEWEN"]
        + terms_ev["DENC"]
        + terms_ev["XCENC"]
        + terms_ev["EATOM"]
        + terms_ev["PSCENC"]
        + terms_ev["PAW_DC"]
    )


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _get_float(src: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = src.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _prepare_runtime_policy(
    *,
    case_dir: Path,
    potcar_root: Path,
    potcar_set: str | None,
    paw_runtime_experimental: bool,
    paw_use_radial_onsite_energy_model: bool,
    paw_apply_onsite_nuclear_local_terms: bool,
    paw_apply_onsite_ebar_compensation_term: bool,
    paw_apply_alpha_z_correction: bool,
    paw_apply_eatom_reference_shift: bool,
    paw_potcar_local_divide_by_r: bool,
    paw_potcar_projector_divide_by_r: bool,
) -> dict[str, Any]:
    policy: dict[str, Any] = {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "potcar_root": str(potcar_root),
        "paw_runtime_experimental": paw_runtime_experimental,
        "paw_use_radial_onsite_energy_model": paw_use_radial_onsite_energy_model,
        "paw_apply_onsite_nuclear_local_terms": paw_apply_onsite_nuclear_local_terms,
        "paw_apply_onsite_ebar_compensation_term": paw_apply_onsite_ebar_compensation_term,
        "paw_apply_alpha_z_correction": paw_apply_alpha_z_correction,
        "paw_apply_eatom_reference_shift": paw_apply_eatom_reference_shift,
        "paw_potcar_local_divide_by_r": paw_potcar_local_divide_by_r,
        "paw_potcar_projector_divide_by_r": paw_potcar_projector_divide_by_r,
    }
    if potcar_set:
        policy["potcar_set"] = potcar_set
    return policy


def _prepare_input(manifest_input: dict[str, Any], *, bounded_profile: bool) -> dict[str, Any]:
    inp = copy.deepcopy(manifest_input)
    if not bounded_profile:
        return inp
    settings = inp.get("settings")
    if not isinstance(settings, dict):
        return inp
    settings["encut_ev"] = min(float(settings.get("encut_ev", 120.0)), 120.0)
    settings["ediff"] = max(float(settings.get("ediff", 5.0e-3)), 5.0e-3)
    settings["nelm"] = max(int(settings.get("nelm", 0) or 0), 60)
    kpoints = settings.get("kpoints")
    if isinstance(kpoints, dict) and str(kpoints.get("scheme", "")) == "Monkhorst-Pack":
        raw_grid = kpoints.get("grid", [1, 1, 1])
        if isinstance(raw_grid, list) and len(raw_grid) == 3:
            kpoints["grid"] = [min(int(v), 2) for v in raw_grid]
    return inp


def _bool_flag(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str) -> None:
    dest = name.replace("-", "_")
    parser.add_argument(f"--{name}", dest=dest, action="store_true", help=help_text)
    parser.add_argument(f"--no-{name}", dest=dest, action="store_false", help=f"Disable {help_text.lower()}")
    parser.set_defaults(**{dest: default})


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run one PAW case and compare MaterialDFT energy decomposition vs oracle OUTCAR terms"
    )
    parser.add_argument("--case-dir", type=Path, required=True, help="Path to case directory containing manifest.json")
    parser.add_argument("--potcar-root", type=Path, required=True, help="POTCAR root directory")
    parser.add_argument("--potcar-set", default="", help="Optional POTCAR set subdirectory (e.g. potpaw_PBE.64)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output artifact directory")
    parser.add_argument("--omp-num-threads", type=int, default=1, help="OMP threads for execute_case")
    _bool_flag(parser, "bounded-profile", False, "Apply bounded diagnostic profile (reduced ENCUT/k-grid)")
    _bool_flag(parser, "paw-runtime-experimental", False, "Enable PAW experimental runtime mode")
    _bool_flag(parser, "paw-use-radial-onsite-energy-model", False, "Enable radial onsite energy model")
    _bool_flag(parser, "paw-apply-onsite-nuclear-local-terms", False, "Enable onsite nuclear/local terms")
    _bool_flag(
        parser,
        "paw-apply-onsite-ebar-compensation-term",
        False,
        "Enable onsite ebar compensation term",
    )
    _bool_flag(parser, "paw-apply-alpha-z-correction", True, "Apply alpha-Z bookkeeping correction")
    _bool_flag(parser, "paw-apply-eatom-reference-shift", True, "Apply EATOM reference shift")
    _bool_flag(
        parser,
        "paw-use-reference-onsite-double-counting",
        False,
        "Use reference PAW double-counting term when available",
    )
    _bool_flag(
        parser,
        "paw-potcar-local-divide-by-r",
        False,
        "Interpret bridged POTCAR local potential values as r*V(r) and divide by r",
    )
    _bool_flag(
        parser,
        "paw-potcar-projector-divide-by-r",
        False,
        "Interpret bridged POTCAR projector values as r*beta(r) and divide by r",
    )
    args = parser.parse_args()

    case_dir = args.case_dir.resolve()
    out_dir = args.out_dir.resolve()
    potcar_root = args.potcar_root.resolve()
    potcar_set = args.potcar_set.strip() or None

    manifest_path = case_dir / "manifest.json"
    oracle_outcar_path = case_dir / "oracle" / "OUTCAR"
    if not manifest_path.exists():
        raise RuntimeError(f"manifest not found: {manifest_path}")
    if not oracle_outcar_path.exists():
        raise RuntimeError(f"oracle OUTCAR not found: {oracle_outcar_path}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")

    manifest = _load_json(manifest_path)
    req = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest["input"], bounded_profile=bool(args.bounded_profile)),
        "resources": {"omp_num_threads": max(1, int(args.omp_num_threads))},
        "runtime_policy": _prepare_runtime_policy(
            case_dir=case_dir,
            potcar_root=potcar_root,
            potcar_set=potcar_set,
            paw_runtime_experimental=bool(args.paw_runtime_experimental),
            paw_use_radial_onsite_energy_model=bool(args.paw_use_radial_onsite_energy_model),
            paw_apply_onsite_nuclear_local_terms=bool(args.paw_apply_onsite_nuclear_local_terms),
            paw_apply_onsite_ebar_compensation_term=bool(args.paw_apply_onsite_ebar_compensation_term),
                paw_apply_alpha_z_correction=bool(args.paw_apply_alpha_z_correction),
                paw_apply_eatom_reference_shift=bool(args.paw_apply_eatom_reference_shift),
                paw_potcar_local_divide_by_r=bool(args.paw_potcar_local_divide_by_r),
                paw_potcar_projector_divide_by_r=bool(args.paw_potcar_projector_divide_by_r),
            ),
    }
    out = materialdft_cpp_core.execute_case(req)
    _dump_json(out_dir / "execute_case_output.json", out)

    output = out.get("output", {})
    if output.get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {output}")

    oracle_terms = _parse_oracle_outcar(oracle_outcar_path)
    sq_terms = _sq_term_map(output["energy_components_ha"])

    n_atoms = len(manifest["input"]["structure"]["atoms"])
    formula_oracle = _formula_sum_ev(oracle_terms)
    formula_sq = _formula_sum_ev(sq_terms)

    term_keys = ["EBANDS", "TEWEN", "DENC", "XCENC", "EATOM", "PSCENC", "PAW_DC", "SIGMA0"]
    term_rows: list[dict[str, Any]] = []
    for key in term_keys:
        delta_ev = sq_terms[key] - oracle_terms[key]
        term_rows.append(
            {
                "term": key,
                "oracle_ev": oracle_terms[key],
                "materialdft_ev": sq_terms[key],
                "delta_ev": delta_ev,
                "delta_mev_per_atom": (delta_ev * 1000.0) / float(n_atoms),
            }
        )
    _write_csv(out_dir / "term_comparison.csv", term_rows, list(term_rows[0].keys()))

    summary = {
        "case_id": req["case_id"],
        "n_atoms": n_atoms,
        "oracle_sigma0_ev": oracle_terms["SIGMA0"],
        "materialdft_sigma0_ev": sq_terms["SIGMA0"],
        "sigma0_delta_ev": sq_terms["SIGMA0"] - oracle_terms["SIGMA0"],
        "sigma0_delta_mev_per_atom": ((sq_terms["SIGMA0"] - oracle_terms["SIGMA0"]) * 1000.0) / float(n_atoms),
        "oracle_formula_sum_ev": formula_oracle,
        "materialdft_formula_sum_ev": formula_sq,
        "oracle_formula_minus_sigma0_ev": formula_oracle - oracle_terms["SIGMA0"],
        "materialdft_formula_minus_sigma0_ev": formula_sq - sq_terms["SIGMA0"],
        "formula_delta_ev": formula_sq - formula_oracle,
    }
    _write_csv(out_dir / "summary.csv", [summary], list(summary.keys()))

    run_meta = out.get("run_meta", {})
    ebands_diag = {
        "case_id": req["case_id"],
        "e_band_raw_ev": _get_float(output["energy_components_ha"], "e_band_raw") * HA_TO_EV,
        "e_band_post_shift_ev": _get_float(output["energy_components_ha"], "e_band") * HA_TO_EV,
        "e_band_xc_shift_ha": _get_float(output["energy_components_ha"], "e_band_xc_shift"),
        "e_band_xc_shift_correction_ev": _get_float(output["energy_components_ha"], "e_band_xc_shift_correction")
        * HA_TO_EV,
        "e_band_occupied_electron_sum": _get_float(output["energy_components_ha"], "e_band_occupied_electron_sum"),
        "paw_overlap_snorm_weighted_sum": _get_float(run_meta, "paw_overlap_snorm_weighted_sum"),
        "paw_overlap_euclid_norm_weighted_sum": _get_float(run_meta, "paw_overlap_euclid_norm_weighted_sum"),
        "paw_overlap_snorm_weighted_delta": _get_float(run_meta, "paw_overlap_snorm_weighted_delta"),
        "paw_overlap_snorm_max_abs_minus_one": _get_float(run_meta, "paw_overlap_snorm_max_abs_minus_one"),
        "paw_overlap_snorm_minus_euclid_max_abs": _get_float(run_meta, "paw_overlap_snorm_minus_euclid_max_abs"),
        "paw_onsite_hamiltonian_trace_d0_total_ha": _get_float(run_meta, "paw_onsite_hamiltonian_trace_d0_total_ha"),
        "paw_onsite_hamiltonian_trace_runtime_total_ha": _get_float(run_meta, "paw_onsite_hamiltonian_trace_runtime_total_ha"),
        "paw_onsite_hamiltonian_trace_delta_total_ha": _get_float(run_meta, "paw_onsite_hamiltonian_trace_delta_total_ha"),
        "paw_onsite_hamiltonian_frob_delta_total_ha": _get_float(run_meta, "paw_onsite_hamiltonian_frob_delta_total_ha"),
        "paw_onsite_hamiltonian_abs_max_delta_ha": _get_float(run_meta, "paw_onsite_hamiltonian_abs_max_delta_ha"),
    }
    _write_csv(out_dir / "ebands_diagnostics.csv", [ebands_diag], list(ebands_diag.keys()))

    sorted_rows = sorted(term_rows, key=lambda row: abs(float(row["delta_ev"])), reverse=True)
    md_lines = [
        "# PAW Energy Bookkeeping Diagnosis",
        "",
        f"- case: `{req['case_id']}`",
        f"- atoms: {n_atoms}",
        f"- sigma0 delta: {summary['sigma0_delta_mev_per_atom']:.6f} meV/atom",
        f"- oracle formula sum minus sigma0: {summary['oracle_formula_minus_sigma0_ev']:.6e} eV",
        f"- materialdft formula sum minus sigma0: {summary['materialdft_formula_minus_sigma0_ev']:.6e} eV",
        f"- bounded profile: `{bool(args.bounded_profile)}`",
        "",
        "Top term deltas (|delta| desc):",
    ]
    for row in sorted_rows:
        md_lines.append(
            f"- {row['term']}: delta={row['delta_ev']:.6f} eV "
            f"({row['delta_mev_per_atom']:.3f} meV/atom)"
        )
    md_lines.extend(
        [
            "",
            "Runtime policy:",
            f"- `paw_runtime_experimental={bool(args.paw_runtime_experimental)}`",
            f"- `paw_use_radial_onsite_energy_model={bool(args.paw_use_radial_onsite_energy_model)}`",
            f"- `paw_apply_onsite_nuclear_local_terms={bool(args.paw_apply_onsite_nuclear_local_terms)}`",
            f"- `paw_apply_onsite_ebar_compensation_term={bool(args.paw_apply_onsite_ebar_compensation_term)}`",
            f"- `paw_apply_alpha_z_correction={bool(args.paw_apply_alpha_z_correction)}`",
            f"- `paw_apply_eatom_reference_shift={bool(args.paw_apply_eatom_reference_shift)}`",
            f"- `paw_potcar_local_divide_by_r={bool(args.paw_potcar_local_divide_by_r)}`",
            f"- `paw_potcar_projector_divide_by_r={bool(args.paw_potcar_projector_divide_by_r)}`",
            "",
            "EBANDS diagnostics:",
            f"- `e_band_raw={ebands_diag['e_band_raw_ev']:.6f} eV`",
            f"- `e_band_post_shift={ebands_diag['e_band_post_shift_ev']:.6f} eV`",
            f"- `e_band_xc_shift={ebands_diag['e_band_xc_shift_ha']:.6f} Ha`",
            f"- `e_band_xc_shift_correction={ebands_diag['e_band_xc_shift_correction_ev']:.6f} eV`",
            f"- `occupied_electron_sum={ebands_diag['e_band_occupied_electron_sum']:.6f}`",
            f"- `paw_overlap_snorm_weighted_delta={ebands_diag['paw_overlap_snorm_weighted_delta']:.6e}`",
            f"- `paw_overlap_snorm_max_abs_minus_one={ebands_diag['paw_overlap_snorm_max_abs_minus_one']:.6e}`",
            f"- `paw_onsite_hamiltonian_trace_delta_total_ha={ebands_diag['paw_onsite_hamiltonian_trace_delta_total_ha']:.6e}`",
            f"- `paw_onsite_hamiltonian_frob_delta_total_ha={ebands_diag['paw_onsite_hamiltonian_frob_delta_total_ha']:.6e}`",
        ]
    )
    (out_dir / "info.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
