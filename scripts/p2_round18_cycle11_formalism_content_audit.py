#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def _line_of(path: Path, needle: str) -> int:
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return idx
    raise RuntimeError(f"needle not found in {path}: {needle}")


def _lines_of(path: Path, needle: str) -> list[int]:
    out: list[int] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            out.append(idx)
    if not out:
        raise RuntimeError(f"needle not found in {path}: {needle}")
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_cycle10_summary(cycle10_csv: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with cycle10_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        all_rows = list(reader)

    case_ids = sorted({r["case_id"] for r in all_rows})
    for case_id in case_ids:
        case_rows = [r for r in all_rows if r["case_id"] == case_id]
        if not case_rows:
            continue
        baseline = next((r for r in case_rows if r["mode_name"].startswith("diag_ref0")), None)
        best = min(case_rows, key=lambda r: abs(float(r["gap_ev_per_atom"])))
        rows.append(
            {
                "case_id": case_id,
                "baseline_mode": baseline["mode_name"] if baseline else "",
                "baseline_gap_ev_per_atom": float(baseline["gap_ev_per_atom"]) if baseline else float("nan"),
                "best_mode_by_abs_gap": best["mode_name"],
                "best_gap_ev_per_atom": float(best["gap_ev_per_atom"]),
                "best_sq_paw_dc_sum_ev_per_atom": float(best["sq_paw_dc_sum_ev_per_atom"]),
                "oracle_paw_dc_sum_ev_per_atom": float(best["oracle_paw_dc_sum_ev_per_atom"]),
                "best_missing_ev_per_atom": float(best["missing_ev_per_atom"]),
                "best_dNloc_ev_per_atom": float(best["dNloc_ev_per_atom"]),
                "best_dH_ev_per_atom": float(best["dH_ev_per_atom"]),
            }
        )
    rows.sort(key=lambda r: r["case_id"])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Cycle-11 formalism-content audit for PAW one-center nuclear/local channel: "
            "term map, DFTK cross-reference, and radial convention consistency tables."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--dftk-root",
        type=Path,
        default=Path("/tmp/DFTK_jl_cycle11"),
    )
    parser.add_argument(
        "--cycle10-csv",
        type=Path,
        default=Path(
            "runs/step35_p25_cycle10_reference_norm_mode_sweep_20260305/reference_normalization_mode_sweep.csv"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p25_cycle11_formalism_content_audit_20260305"),
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    dftk_root = args.dftk_root.resolve()
    cycle10_csv = args.cycle10_csv.resolve()
    out_dir = args.out_dir.resolve()

    module_cpp = repo_root / "cpp_core/src/module.cpp"
    potcar_cpp = repo_root / "cpp_core/src/potcar_parser.cpp"
    dftk_upf = dftk_root / "src/pseudo/PspUpf.jl"
    dftk_psp_corr = dftk_root / "src/terms/psp_correction.jl"

    for path in [module_cpp, potcar_cpp, dftk_upf, dftk_psp_corr, cycle10_csv]:
        if not path.exists():
            raise RuntimeError(f"required path not found: {path}")

    # MaterialDFT code locations used in tables.
    loc = {
        "radial_integral_4pi": _line_of(module_cpp, "double radial_integral_4pi("),
        "nuclear_fn": _line_of(module_cpp, "double nuclear_attraction_energy_spherical("),
        "local_fn": _line_of(module_cpp, "double local_potential_energy_spherical("),
        "density_fn": _line_of(module_cpp, "std::vector<double> build_density_from_partial_waves("),
        "density_divide": _line_of(module_cpp, "u_contract / (4.0 * materialdft::PI * rr * rr);"),
        "hartree_fn": _line_of(module_cpp, "double hartree_energy_spherical("),
        "xc_fn": _line_of(module_cpp, "double xc_energy_spherical("),
        "core_density_mode_default": _line_of(module_cpp, 'std::string paw_radial_onsite_core_density_mode = "rho";'),
        "core_density_mode_parse": _line_of(module_cpp, 'runtime_policy.contains("paw_radial_onsite_core_density_mode")'),
        "core_density_convert": _line_of(module_cpp, "if (core_density_is_4pir2rho) {"),
        "local_subtract": _line_of(module_cpp, "if (local_subtract_z_over_r && std::abs(onsite_nuclear_charge) > 1e-14) {"),
        "qhat_profile": _line_of(module_cpp, "radial_profile_onsite[static_cast<std::size_t>(ir)] +="),
        "qhat_grid_deposit": _lines_of(module_cpp, "deposit_radial_profile_to_grid(")[-1],
        "hartree_comp_self": _lines_of(module_cpp, "atom_hartree_comp_self =")[-1],
        "hartree_comp_cross": _lines_of(module_cpp, "atom_hartree_comp_cross =")[-1],
        "local_comp": _lines_of(module_cpp, "atom_local_ps_comp = atom_local_ps - atom_local_ps_base;")[-1],
        "xc_with_comp": _line_of(module_cpp, "rho_ps_xc[ir] += radial_profile_onsite[ir];"),
        "nloc_ref_scale": _line_of(module_cpp, "const double atom_ref_norm_scale ="),
        "nloc_ref_subtract": _line_of(module_cpp, "atom_nuclear_ae -= atom_nuclear_ae_ref_shift;"),
        "nloc_ref_subtract_ps": _line_of(module_cpp, "atom_local_ps -= atom_local_ps_ref_shift;"),
        "nloc_apply_gate": _line_of(module_cpp, "if (paw_apply_onsite_nuclear_local_terms_capture) {"),
        "potcar_local": _line_of(potcar_cpp, 'if (lower_trimmed == "local part" && local_part_idx == lines.size()) {'),
        "potcar_occ": _line_of(potcar_cpp, '(lower_trimmed == "uccopancies in atom" || lower_trimmed == "occupancies in atom")'),
        "potcar_core_ae": _line_of(potcar_cpp, 'if (lower_trimmed == "core charge-density" && core_charge_idx == lines.size()) {'),
        "potcar_core_ps": _line_of(potcar_cpp, 'if (lower_trimmed == "core charge-density (pseudized)" && core_charge_pseudo_idx == lines.size()) {'),
    }

    term_rows: list[dict[str, Any]] = [
        {
            "term_id": "AE_KINETIC",
            "canonical_channel": "E1_ae",
            "canonical_expression": "T_ae[n_ae]",
            "materialdft_status": "present",
            "materialdft_assembly": "rho_ij contraction with onsite_t_ae_ha",
            "code_locations": f"module.cpp:{5309}",
            "notes": "Direct runtime contraction; no open issue in Cycle-10/11 budgets.",
        },
        {
            "term_id": "PS_KINETIC",
            "canonical_channel": "E1_ps",
            "canonical_expression": "T_ps[n_ps]",
            "materialdft_status": "present",
            "materialdft_assembly": "rho_ij contraction with onsite_t_ps_ha",
            "code_locations": f"module.cpp:{5311}",
            "notes": "Direct runtime contraction; residual contribution is small.",
        },
        {
            "term_id": "AE_HARTREE",
            "canonical_channel": "E1_ae",
            "canonical_expression": "E_H[n_ae + n_core_ae]",
            "materialdft_status": "present",
            "materialdft_assembly": "hartree_energy_spherical(rho_ae + optional core) with core-only offset removal",
            "code_locations": f"module.cpp:{loc['hartree_fn']}; module.cpp:5491",
            "notes": "Hartree channel is near-closed after AE-core proxy on PS side.",
        },
        {
            "term_id": "PS_HARTREE_BASE",
            "canonical_channel": "E1_ps",
            "canonical_expression": "E_H[n_ps + n_core_ps]",
            "materialdft_status": "present",
            "materialdft_assembly": "hartree_energy_spherical(rho_ps + optional core) with core-only offset removal",
            "code_locations": "module.cpp:5496",
            "notes": "Uses `onsite_core_ps_hartree` (can proxy AE core when enabled).",
        },
        {
            "term_id": "PS_HARTREE_COMP_SELF",
            "canonical_channel": "E1_ps",
            "canonical_expression": "E_H[n_hat]",
            "materialdft_status": "present",
            "materialdft_assembly": "explicit compensation self-energy",
            "code_locations": f"module.cpp:{loc['hartree_comp_self']}",
            "notes": "Decomposition residual is logged and near machine precision.",
        },
        {
            "term_id": "PS_HARTREE_COMP_CROSS",
            "canonical_channel": "E1_ps",
            "canonical_expression": "E_H[n_ps+n_core+n_hat]-E_H[n_ps+n_core]-E_H[n_hat]",
            "materialdft_status": "present",
            "materialdft_assembly": "explicit compensation cross term",
            "code_locations": f"module.cpp:{loc['hartree_comp_cross']}",
            "notes": "Term exists and is explicitly emitted.",
        },
        {
            "term_id": "AE_XC",
            "canonical_channel": "E1_ae",
            "canonical_expression": "E_xc[n_ae + n_core_ae]",
            "materialdft_status": "present",
            "materialdft_assembly": "xc_energy_spherical on AE density with optional core",
            "code_locations": f"module.cpp:{loc['xc_fn']}; module.cpp:5596",
            "notes": "Cycle-2 fixed catastrophic drift; now near-zero residual in isolation mode.",
        },
        {
            "term_id": "PS_XC_WITH_COMP",
            "canonical_channel": "E1_ps",
            "canonical_expression": "E_xc[n_ps + n_hat + n_core_ps]",
            "materialdft_status": "present",
            "materialdft_assembly": "xc_energy_spherical on PS density + compensation + optional core",
            "code_locations": f"module.cpp:{loc['xc_with_comp']}; module.cpp:5603",
            "notes": "Compensation inclusion is explicit.",
        },
        {
            "term_id": "AE_NUCLEAR",
            "canonical_channel": "E1_ae",
            "canonical_expression": "-Z * integral((n_ae+n_core_ae)/r d^3r)",
            "materialdft_status": "present_partial",
            "materialdft_assembly": "nuclear_attraction_energy_spherical with atomic-number-derived Z",
            "code_locations": f"module.cpp:{loc['nuclear_fn']}; module.cpp:5515",
            "notes": "Implemented, but cancellation with PS local remains the dominant unresolved residual.",
        },
        {
            "term_id": "PS_LOCAL_BASE",
            "canonical_channel": "E1_ps",
            "canonical_expression": "integral(v_loc * (n_ps+n_core_ps) d^3r)",
            "materialdft_status": "present_partial",
            "materialdft_assembly": "local_potential_energy_spherical on PS base density",
            "code_locations": f"module.cpp:{loc['local_fn']}; module.cpp:5533",
            "notes": "Large cancellation-sensitive term; depends on `v_loc` convention and `-Z/r` handling.",
        },
        {
            "term_id": "PS_LOCAL_COMP",
            "canonical_channel": "E1_ps",
            "canonical_expression": "integral(v_loc * n_hat d^3r)",
            "materialdft_status": "present",
            "materialdft_assembly": "computed as local total minus local base",
            "code_locations": f"module.cpp:{loc['local_comp']}",
            "notes": "Compensation coupling to local potential exists in onsite branch.",
        },
        {
            "term_id": "NLOCAL_REFERENCE_SUBTRACTION",
            "canonical_channel": "E1_ae/E1_ps",
            "canonical_expression": "Subtract reference-atom nuclear/local one-center constants",
            "materialdft_status": "present_partial",
            "materialdft_assembly": "atom_ref_norm_scale * ref_{nuclear/local}, then subtracted",
            "code_locations": (
                f"module.cpp:{loc['nloc_ref_scale']}; "
                f"module.cpp:{loc['nloc_ref_subtract']}; module.cpp:{loc['nloc_ref_subtract_ps']}"
            ),
            "notes": "Implemented with runtime normalization modes and `/4pi` scale factor; remains non-VASP-matched.",
        },
        {
            "term_id": "COMPENSATION_TO_PW_HARTREE",
            "canonical_channel": "global + one-center coupling",
            "canonical_expression": "Coupling of n_hat electrostatics with smooth PW Hartree potential",
            "materialdft_status": "partial",
            "materialdft_assembly": "n_hat profile deposited to FFT grid; onsite decomposition tracks only radial branch",
            "code_locations": f"module.cpp:{loc['qhat_grid_deposit']}",
            "notes": "Coupling exists implicitly in global SCF path, but no explicit one-center budget term to reconcile with VASP DENC/TEWEN anchors.",
        },
        {
            "term_id": "EBAR_COMPENSATION",
            "canonical_channel": "formal PAW compensation electrostatics",
            "canonical_expression": "Compensation-background electrostatic correction term (Blöchl/Kresse Ebar-style content)",
            "materialdft_status": "absent_or_unresolved",
            "materialdft_assembly": "No dedicated runtime field or explicit emitted term",
            "code_locations": "module.cpp: no dedicated symbol",
            "notes": "Likely contributor to the large signed `missing` residual after dK/dH/dXC/dNloc accounting.",
        },
        {
            "term_id": "OUTCAR_ANCHOR_ALIGNMENT",
            "canonical_channel": "diagnostic decomposition",
            "canonical_expression": "Direct alignment against PSCENC/TEWEN/DENC decomposition",
            "materialdft_status": "partial",
            "materialdft_assembly": "OUTCAR terms parsed in cycle scripts, but not yet structurally tied to runtime one-center assembly",
            "code_locations": "scripts/p2_round16_cycle9_formalism_reaudit.py",
            "notes": "Needs explicit mapping layer before further physics injection.",
        },
    ]

    dftk_rows = [
        {
            "reference_item": "DFTK UPF parser support for PAW",
            "dftk_status": "not_supported",
            "dftk_location": f"PspUpf.jl:{_line_of(dftk_upf, 'pseudo.header.pseudo_type == "PAW"  && push!(unsupported, "projector-augmented wave")')}",
            "materialdft_implication": "DFTK cannot serve as authoritative PAW one-center runtime reference.",
            "notes": "DFTK throws on PAW pseudo_type in UPF loading path.",
        },
        {
            "reference_item": "DFTK pseudopotential correction routine",
            "dftk_status": "available_non_paw",
            "dftk_location": f"psp_correction.jl:{_line_of(dftk_psp_corr, 'function energy_psp_correction(model::Model)')}",
            "materialdft_implication": "Useful only as NC pseudopotential background correction analogy, not PAW E1_ae/E1_ps split.",
            "notes": "No AE/PS one-center projector augmentation decomposition in this routine.",
        },
        {
            "reference_item": "DFTK local potential ingestion",
            "dftk_status": "available_non_paw",
            "dftk_location": f"PspUpf.jl:{_line_of(dftk_upf, 'vloc        = pseudo.local_ ./ 2  # (Ry -> Ha)')}",
            "materialdft_implication": "Confirms UPF local-potential conventions for NC path only.",
            "notes": "Does not provide PAW-specific nuclear/local cancellation reference.",
        },
    ]

    radial_rows = [
        {
            "component": "partial-wave density reconstruction",
            "input_convention": "u_i(r)=r*phi_i(r), rho_ij on projector channels",
            "code_convention": "rho(r) = u_contract / (4*pi*r^2)",
            "integration_measure": "Later integrals use 4*pi*r^2 dr",
            "location": f"module.cpp:{loc['density_fn']}; module.cpp:{loc['density_divide']}",
            "status": "consistent_if_u_convention_holds",
            "risk_note": "Any mismatch in wavefunction radial convention maps directly to large electrostatic errors.",
        },
        {
            "component": "generic spherical scalar integral",
            "input_convention": "f(r) interpreted as volumetric density-like quantity",
            "code_convention": "radial_integral_4pi multiplies by 4*pi*r^2",
            "integration_measure": "trapezoid over r",
            "location": f"module.cpp:{loc['radial_integral_4pi']}",
            "status": "consistent",
            "risk_note": "No adaptive quadrature; sensitive to radial-grid truncation and interpolation quality.",
        },
        {
            "component": "Hartree spherical kernel",
            "input_convention": "rho(r)",
            "code_convention": "Poisson-style cumulative q_prefix/s_suffix then 0.5*int rho*v_H",
            "integration_measure": "4*pi*r^2 in integrand",
            "location": f"module.cpp:{loc['hartree_fn']}",
            "status": "consistent",
            "risk_note": "Kernel appears formally correct for spherical l=0 density.",
        },
        {
            "component": "XC spherical integral",
            "input_convention": "rho(r)",
            "code_convention": "int rho*eps_xc(rho) d^3r via radial_integral_4pi",
            "integration_measure": "4*pi*r^2 dr",
            "location": f"module.cpp:{loc['xc_fn']}",
            "status": "consistent",
            "risk_note": "Cycle-2 evidence indicates major XC convention bug already removed.",
        },
        {
            "component": "AE nuclear attraction",
            "input_convention": "rho(r)",
            "code_convention": "-Z * int rho(r)/r d^3r",
            "integration_measure": "4*pi*r^2 dr",
            "location": f"module.cpp:{loc['nuclear_fn']}",
            "status": "consistent_but_cancellation_sensitive",
            "risk_note": "Requires strict convention match to PS local potential branch.",
        },
        {
            "component": "PS local potential integral",
            "input_convention": "rho_ps(+core,+nhat) and v_loc(r)",
            "code_convention": "int rho(r)*v_loc(r) d^3r",
            "integration_measure": "4*pi*r^2 dr",
            "location": f"module.cpp:{loc['local_fn']}",
            "status": "consistent_but_vloc_convention_sensitive",
            "risk_note": "`v_loc` storage and optional `-Z/r` subtraction drive large signed residuals.",
        },
        {
            "component": "core-density input convention switch",
            "input_convention": "rho or 4*pi*r^2*rho",
            "code_convention": "runtime switch `paw_radial_onsite_core_density_mode`",
            "integration_measure": "convert_4pir2rho_to_rho before channel integrals",
            "location": (
                f"module.cpp:{loc['core_density_mode_default']}; "
                f"module.cpp:{loc['core_density_mode_parse']}; module.cpp:{loc['core_density_convert']}"
            ),
            "status": "configurable_high_risk",
            "risk_note": "Wrong mode introduces order-10 to order-100 eV/atom biases.",
        },
        {
            "component": "local potential Z/r treatment",
            "input_convention": "POTCAR local part may carry long-range tail convention",
            "code_convention": "optional `v_loc <- v_loc - Z/r` preprocessing",
            "integration_measure": "applies before local potential integrals",
            "location": f"module.cpp:{loc['local_subtract']}",
            "status": "configurable_high_risk",
            "risk_note": "Mismatch with AE `-Z/r` branch leads to catastrophic cancellation failure.",
        },
        {
            "component": "compensation charge coupling",
            "input_convention": "n_hat from qij radial profiles",
            "code_convention": "added in PS Hartree/XC/local radial branches and deposited to PW grid",
            "integration_measure": "same 4*pi*r^2 dr convention in radial branch",
            "location": (
                f"module.cpp:{loc['qhat_profile']}; module.cpp:{loc['qhat_grid_deposit']}; "
                f"module.cpp:{loc['hartree_comp_self']}; module.cpp:{loc['local_comp']}"
            ),
            "status": "present_partial_accounting",
            "risk_note": "Explicit onsite terms exist, but cross-budget reconciliation with global PW electrostatics remains incomplete.",
        },
        {
            "component": "nuclear/local reference subtraction scaling",
            "input_convention": "reference occupancies vs runtime rho_ij",
            "code_convention": "atom_ref_norm_scale = ref_scale * ratio / (4*pi)",
            "integration_measure": "scalar applied to reference AE/PS nuclear-local constants",
            "location": f"module.cpp:{loc['nloc_ref_scale']}",
            "status": "heuristic_partial",
            "risk_note": "Current scaling law still leaves large signed missing residual across S01/S07.",
        },
        {
            "component": "POTCAR parsing hooks",
            "input_convention": "local part / occupancies / core AE / core PS sections",
            "code_convention": "explicit section scanners in parser",
            "integration_measure": "N/A (data ingest)",
            "location": (
                f"potcar_parser.cpp:{loc['potcar_local']}; potcar_parser.cpp:{loc['potcar_occ']}; "
                f"potcar_parser.cpp:{loc['potcar_core_ae']}; potcar_parser.cpp:{loc['potcar_core_ps']}"
            ),
            "status": "present",
            "risk_note": "Parsing works, but semantic convention of section payload still requires per-species validation.",
        },
    ]

    cycle10_rows = _load_cycle10_summary(cycle10_csv)

    term_csv = out_dir / "formalism_content_term_map.csv"
    dftk_csv = out_dir / "dftk_cross_reference.csv"
    radial_csv = out_dir / "radial_convention_audit.csv"
    gap_anchor_csv = out_dir / "cycle10_gap_anchor.csv"

    _write_csv(term_csv, term_rows, list(term_rows[0].keys()))
    _write_csv(dftk_csv, dftk_rows, list(dftk_rows[0].keys()))
    _write_csv(radial_csv, radial_rows, list(radial_rows[0].keys()))
    _write_csv(gap_anchor_csv, cycle10_rows, list(cycle10_rows[0].keys()))

    info_lines = [
        "# Cycle-11 Formalism-Content Re-Audit",
        "",
        "Assumptions (Autopilot):",
        "- Choose Option A from escalation: deep formalism-content audit before further tuning.",
        "- Do not introduce new normalization laws or heuristic runtime scale knobs in this cycle.",
        "- Treat Blöchl/Kresse PAW decomposition as authoritative; DFTK mainline is non-PAW reference only.",
        "",
        "## Output Artifacts",
        f"- {term_csv}",
        f"- {dftk_csv}",
        f"- {radial_csv}",
        f"- {gap_anchor_csv}",
        "",
        "## Key Cycle-11 Findings",
        "- DFTK does not implement PAW one-center energy decomposition (UPF parser rejects `pseudo_type=PAW`).",
        "- MaterialDFT has explicit terms for AE/PS kinetic, Hartree, XC, nuclear/local, and compensation self/cross in radial onsite path.",
        "- Dominant unresolved content is structural: compensation-to-global-electrostatics/`Ebar`-style accounting remains unresolved in one-center budget form.",
        "- Radial convention usage is internally consistent in code shape (`rho(r)` + `4*pi*r^2 dr`), but cancellation-sensitive branches (`v_loc` vs `-Z/r`, reference subtraction scale) remain high-risk.",
        "",
        "## Gap Anchors (from Cycle-10 best abs-gap mode)",
    ]

    for row in cycle10_rows:
        info_lines.append(
            "- "
            f"{row['case_id']}: baseline={row['baseline_gap_ev_per_atom']:.6f} eV/atom, "
            f"best={row['best_gap_ev_per_atom']:.6f} eV/atom "
            f"(mode={row['best_mode_by_abs_gap']}), missing={row['best_missing_ev_per_atom']:.6f}"
        )

    info_lines.extend(
        [
            "",
            "## Decision",
            "- Continue in formalism-content re-audit mode; do not run parity expansion.",
            "- Next implementation cycle should target explicit missing electrostatic content identified in `formalism_content_term_map.csv`.",
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info_lines) + "\n", encoding="utf-8")

    print(f"Wrote Cycle-11 formalism-content audit artifacts under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
