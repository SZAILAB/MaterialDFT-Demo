from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_manifest(path: Path, *, case_id: str, output: dict) -> None:
    manifest = {
        "schema_version": "vasp-contract-v0",
        "case_id": case_id,
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "H", "position": [0.0, 0.0, 0.0]}],
            }
        },
        "output": output,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_step35_parity_eval_reports_pass_counts(tmp_path: Path) -> None:
    oracle_root = tmp_path / "oracle"
    replica_root = tmp_path / "replica"
    summary_path = tmp_path / "summary.json"

    _write_manifest(
        oracle_root / "case_ok" / "manifest.json",
        case_id="case_ok",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0000,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_root / "case_ok" / "manifest.json",
        case_id="case_ok",
        output={
            "status": "ok",
            "energy_per_atom_ev": -0.9995,
            "forces_ev_per_a": [[0.001, 0.0, 0.0]],
            "stress_kbar": [[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]],
        },
    )

    _write_manifest(
        oracle_root / "case_fail" / "manifest.json",
        case_id="case_fail",
        output={
            "status": "ok",
            "energy_per_atom_ev": -2.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_root / "case_fail" / "manifest.json",
        case_id="case_fail",
        output={"status": "error", "error": {"type": "RUNTIME_ERROR", "message": "boom"}},
    )

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_parity_gate_b.py"),
        "--oracle-root",
        str(oracle_root),
        "--replica-root",
        str(replica_root),
        "--out",
        str(summary_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "development_pass=1/2" in done.stdout
    assert summary_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_cases"] == 2
    assert summary["development_pass_cases"] == 1
    assert summary["final_pass_cases"] == 1
    assert "force_norm_mev_per_a" in summary["thresholds"]["development"]


def test_step35_parity_eval_rejects_nonfinite_and_force_mismatch(tmp_path: Path) -> None:
    oracle_root = tmp_path / "oracle"
    replica_root = tmp_path / "replica"
    summary_path = tmp_path / "summary.json"

    _write_manifest(
        oracle_root / "case_nan" / "manifest.json",
        case_id="case_nan",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_root / "case_nan" / "manifest.json",
        case_id="case_nan",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0,
            "forces_ev_per_a": [[float("nan"), 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )

    _write_manifest(
        oracle_root / "case_force_mismatch" / "manifest.json",
        case_id="case_force_mismatch",
        output={
            "status": "ok",
            "energy_per_atom_ev": -2.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_root / "case_force_mismatch" / "manifest.json",
        case_id="case_force_mismatch",
        output={
            "status": "ok",
            "energy_per_atom_ev": -2.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_parity_gate_b.py"),
        "--oracle-root",
        str(oracle_root),
        "--replica-root",
        str(replica_root),
        "--out",
        str(summary_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["development_pass_cases"] == 0
    recs = {rec["case_id"]: rec for rec in summary["cases"]}
    assert "missing comparable forces" in recs["case_nan"]["reasons"]
    assert "missing comparable forces" in recs["case_force_mismatch"]["reasons"]


def test_step35_parity_eval_limits_sigma0_fallback_to_static_relax_modes(tmp_path: Path) -> None:
    oracle_root = tmp_path / "oracle"
    replica_root = tmp_path / "replica"
    summary_path = tmp_path / "summary.json"

    oracle_manifest = oracle_root / "case_md_sigma0" / "manifest.json"
    replica_manifest = replica_root / "case_md_sigma0" / "manifest.json"
    _write_manifest(
        oracle_manifest,
        case_id="case_md_sigma0",
        output={
            "status": "ok",
            "energy_sigma0_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_manifest,
        case_id="case_md_sigma0",
        output={
            "status": "ok",
            "energy_sigma0_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )

    oracle_obj = json.loads(oracle_manifest.read_text(encoding="utf-8"))
    replica_obj = json.loads(replica_manifest.read_text(encoding="utf-8"))
    oracle_obj["mode"] = "md"
    replica_obj["mode"] = "md"
    oracle_manifest.write_text(json.dumps(oracle_obj, indent=2) + "\n", encoding="utf-8")
    replica_manifest.write_text(json.dumps(replica_obj, indent=2) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_parity_gate_b.py"),
        "--oracle-root",
        str(oracle_root),
        "--replica-root",
        str(replica_root),
        "--out",
        str(summary_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["development_pass_cases"] == 0
    rec = summary["cases"][0]
    assert rec["case_id"] == "case_md_sigma0"
    assert "missing comparable energy_per_atom" in rec["reasons"]


def test_step35_parity_eval_marks_ismear_clamp_note(tmp_path: Path) -> None:
    oracle_root = tmp_path / "oracle"
    replica_root = tmp_path / "replica"
    summary_path = tmp_path / "summary.json"

    _write_manifest(
        oracle_root / "case_ismear" / "manifest.json",
        case_id="case_ismear",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_root / "case_ismear" / "manifest.json",
        case_id="case_ismear",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )

    o_path = oracle_root / "case_ismear" / "manifest.json"
    r_path = replica_root / "case_ismear" / "manifest.json"
    oracle_obj = json.loads(o_path.read_text(encoding="utf-8"))
    replica_obj = json.loads(r_path.read_text(encoding="utf-8"))
    oracle_obj.setdefault("input", {}).setdefault("settings", {})["ismear"] = -5
    replica_obj.setdefault("input", {}).setdefault("settings", {})["ismear"] = 0
    o_path.write_text(json.dumps(oracle_obj, indent=2) + "\n", encoding="utf-8")
    r_path.write_text(json.dumps(replica_obj, indent=2) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_parity_gate_b.py"),
        "--oracle-root",
        str(oracle_root),
        "--replica-root",
        str(replica_root),
        "--out",
        str(summary_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rec = summary["cases"][0]
    assert rec["ismear_changed"] is True
    assert rec["ismear_oracle"] == -5
    assert rec["ismear_replica"] == 0
    assert any("ISMEAR clamped from tetrahedron to 0" in note for note in rec["notes"])


def test_step35_parity_eval_warns_on_duplicate_case_ids(tmp_path: Path) -> None:
    oracle_root = tmp_path / "oracle"
    replica_root = tmp_path / "replica"
    summary_path = tmp_path / "summary.json"

    _write_manifest(
        oracle_root / "one" / "manifest.json",
        case_id="dup_case",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        oracle_root / "two" / "manifest.json",
        case_id="dup_case",
        output={
            "status": "ok",
            "energy_per_atom_ev": -2.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )
    _write_manifest(
        replica_root / "dup_case" / "manifest.json",
        case_id="dup_case",
        output={
            "status": "ok",
            "energy_per_atom_ev": -1.0,
            "forces_ev_per_a": [[0.0, 0.0, 0.0]],
            "stress_kbar": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    )

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "evaluate_parity_gate_b.py"),
        "--oracle-root",
        str(oracle_root),
        "--replica-root",
        str(replica_root),
        "--out",
        str(summary_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "duplicate case_id='dup_case' under oracle root" in done.stdout
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    warnings_obj = summary["discovery_warnings"]
    assert len(warnings_obj["oracle_duplicate_case_ids"]) == 1
    assert warnings_obj["replica_duplicate_case_ids"] == []
