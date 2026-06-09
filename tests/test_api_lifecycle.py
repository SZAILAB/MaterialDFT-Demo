from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import materialdft_cpp_core
from jsonschema import Draft202012Validator

from materialdft.api.app import create_app


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schema" / "contract.schema.json"
pytestmark = pytest.mark.anyio


def _payload(case_id: str = "S01_static_metal_bulk_mp_001") -> dict:
    return {
        "case_id": case_id,
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Si", "position": [0, 0, 0]}],
            },
            "settings": {
                "xc": "PBE",
                "encut_ev": 520,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                "ediff": 1e-6,
                "ismear": 0,
            },
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
    }


def _client(app) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_run_lifecycle_create_get_cancel(tmp_path) -> None:
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        res = await client.post("/v1/runs", json=_payload())
        assert res.status_code == 201
        body = res.json()
        assert body["status"] == "queued"

        run_id = body["run_id"]
        fetched = await client.get(f"/v1/runs/{run_id}")
        assert fetched.status_code == 200
        assert fetched.json()["run_id"] == run_id

        canceled = await client.post(f"/v1/runs/{run_id}/cancel")
        assert canceled.status_code == 200
        assert canceled.json()["status"] == "canceled"


async def test_result_not_ready_returns_409(tmp_path) -> None:
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        run_id = (await client.post("/v1/runs", json=_payload())).json()["run_id"]
        res = await client.get(f"/v1/runs/{run_id}/result")
        assert res.status_code == 409


async def test_missing_run_returns_404(tmp_path) -> None:
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        res = await client.get("/v1/runs/does-not-exist")
        assert res.status_code == 404


async def test_create_from_manifest(tmp_path) -> None:
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        case_dir = tmp_path / "case"
        (case_dir / "input").mkdir(parents=True)
        for name in ("POSCAR", "INCAR", "KPOINTS"):
            (case_dir / "input" / name).write_text(f"{name}\n", encoding="utf-8")

        manifest = {
            "schema_version": "vasp-contract-v0",
            "case_id": "case_001",
            "mode": "static",
            "input": {
                "structure": {
                    "lattice": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "coordinate_mode": "Direct",
                    "atoms": [{"element": "Si", "position": [0, 0, 0]}],
                },
                "settings": {
                    "xc": "PBE",
                    "encut_ev": 520,
                    "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1]},
                    "ediff": 1e-6,
                    "ismear": 0,
                },
                "files": {
                    "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                    "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                    "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
                },
            },
            "oracle": {"code": "VASP", "version": "pending"},
            "output": {"status": "ok"},
        }
        manifest_path = case_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        res = await client.post(
            "/v1/runs/from-manifest",
            json={"manifest_path": str(manifest_path), "timeout_sec": 10, "omp_num_threads": 1},
        )
        assert res.status_code == 201
        assert res.json()["case_id"] == "case_001"


async def test_input_and_potential_endpoints_are_functional(tmp_path) -> None:
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        payload = _payload(case_id="functional_input_endpoints")

        parsed = await client.post("/v1/inputs/parse", json=payload)
        assert parsed.status_code == 200
        parsed_body = parsed.json()
        assert parsed_body["status"] == "ok"
        assert parsed_body["parsed"]["mode"] == "static"

        validated = await client.post("/v1/inputs/validate", json=payload)
        assert validated.status_code == 200
        validated_body = validated.json()
        assert validated_body["status"] == "ok"
        assert validated_body["valid"] is True
        assert validated_body["errors"] == []

        normalized = await client.post(
            "/v1/inputs/normalize",
            json={"case_id": "normalize_case", "input": payload["input"]},
        )
        assert normalized.status_code == 200
        normalized_body = normalized.json()
        assert normalized_body["status"] == "ok"
        assert normalized_body["normalized"]["api_version"] == "replica-api-v1"
        assert normalized_body["normalized"]["runtime_policy"]["timeout_sec"] == 1800
        assert normalized_body["normalized"]["input"]["settings"]["prec"] == "Normal"
        assert normalized_body["normalized"]["input"]["settings"]["lreal"] is False

        caseful_payload = _payload(case_id="caseful_prec_lreal")
        caseful_payload["input"]["settings"]["Prec"] = "Accurate"
        caseful_payload["input"]["settings"]["Lreal"] = "Auto"
        caseful_normalized = await client.post(
            "/v1/inputs/normalize",
            json={"case_id": "caseful_prec_lreal", "input": caseful_payload["input"]},
        )
        assert caseful_normalized.status_code == 200
        caseful_settings = caseful_normalized.json()["normalized"]["input"]["settings"]
        assert caseful_settings["Prec"] == "Accurate"
        assert caseful_settings["Lreal"] == "Auto"
        assert "prec" not in caseful_settings
        assert "lreal" not in caseful_settings

        invalid_payload = _payload(case_id="invalid_ediff")
        invalid_payload["input"]["settings"]["ediff"] = 0.0
        invalid_payload["input"]["settings"]["rho_tol_inf"] = -1.0
        invalid_validated = await client.post("/v1/inputs/validate", json=invalid_payload)
        assert invalid_validated.status_code == 200
        invalid_validated_body = invalid_validated.json()
        assert invalid_validated_body["status"] == "error"
        assert "input.settings.ediff must be a positive number when provided" in invalid_validated_body["errors"]
        assert "input.settings.rho_tol_inf must be a positive number when provided" in invalid_validated_body["errors"]

        invalid_normalized = await client.post(
            "/v1/inputs/normalize",
            json={"case_id": "invalid_ediff_normalize", "input": invalid_payload["input"]},
        )
        assert invalid_normalized.status_code == 200
        invalid_normalized_body = invalid_normalized.json()
        assert invalid_normalized_body["normalized"]["input"]["settings"]["ediff"] == 0.0
        assert invalid_normalized_body["normalized"]["input"]["settings"]["rho_tol_inf"] == -1.0
        assert "clamped input.settings.ediff to 1e-6" not in invalid_normalized_body["changes"]

        missing_ediff_payload = _payload(case_id="missing_ediff_default")
        del missing_ediff_payload["input"]["settings"]["ediff"]
        missing_ediff_normalized = await client.post(
            "/v1/inputs/normalize",
            json={"case_id": "missing_ediff_default", "input": missing_ediff_payload["input"]},
        )
        assert missing_ediff_normalized.status_code == 200
        missing_ediff_body = missing_ediff_normalized.json()
        assert missing_ediff_body["normalized"]["input"]["settings"]["ediff"] == pytest.approx(1.0e-4)

        potcar_root = tmp_path / "potcars" / "PBE" / "Si"
        potcar_root.mkdir(parents=True)
        (potcar_root / "POTCAR").write_text("POTCAR\n", encoding="utf-8")
        resolve_payload = _payload(case_id="resolve_case")
        resolve_payload["runtime_policy"] = {"potcar_root": str(tmp_path / "potcars"), "potcar_set": "PBE"}

        resolved = await client.post("/v1/potentials/resolve", json=resolve_payload)
        assert resolved.status_code == 200
        resolved_body = resolved.json()
        assert resolved_body["status"] == "ok"
        assert resolved_body["missing_elements"] == []
        assert resolved_body["resolved"][0]["element"] == "Si"
        assert resolved_body["resolved"][0]["exists"] is True


async def test_backend_selection_from_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MaterialDFT_BACKEND", "cpp_core")
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["backend"] == "cpp_core"

    monkeypatch.setenv("MaterialDFT_BACKEND", "invalid-backend")
    app2 = create_app(tmp_path / "runs2", auto_execute=False)
    async with _client(app2) as client2:
        health2 = await client2.get("/health")
        assert health2.status_code == 200
        assert health2.json()["backend"] == "vasp_wrapper"


async def test_calc_and_diagnostics_cpp_core(monkeypatch, tmp_path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    monkeypatch.setenv("MaterialDFT_BACKEND", "cpp_core")
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        payload = _payload(case_id="cpp_static_case")
        bohr_to_ang = 0.529177210903
        a_ang = 10.0 * bohr_to_ang
        payload["input"]["structure"]["lattice"] = [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]]
        payload["input"]["structure"]["atoms"] = [
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ]
        payload["input"]["settings"]["xc"] = "NONE"
        payload["input"]["settings"]["encut_ev"] = 6.0 * 27.211386245988
        payload["input"]["settings"]["nelm"] = 20
        payload["input"]["settings"]["mix_beta"] = 0.4
        calc = await client.post("/v1/calc/static", json=payload)
        assert calc.status_code == 200
        result = calc.json()
        assert result["status"] == "succeeded"
        assert result["run_meta"]["backend"] == "cpp_core"
        assert result["output"]["status"] == "ok"
        assert result["output"]["converged_electronic"] is True

        run_id = result["run_id"]
        scf_diag = await client.get(f"/v1/runs/{run_id}/diagnostics/scf")
        assert scf_diag.status_code == 200
        assert scf_diag.json()["scf"]["converged"] is True

        ionic_diag = await client.get(f"/v1/runs/{run_id}/diagnostics/ionic")
        assert ionic_diag.status_code == 200
        assert ionic_diag.json()["ionic"]["available"] is False

        errors_diag = await client.get(f"/v1/runs/{run_id}/diagnostics/errors")
        assert errors_diag.status_code == 200
        assert errors_diag.json()["errors"] == []

        contract = await client.get(f"/v1/runs/{run_id}/contract")
        assert contract.status_code == 200
        contract_payload = contract.json()
        validator = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
        errors = sorted(validator.iter_errors(contract_payload), key=lambda e: list(e.path))
        assert not errors


async def test_calc_static_cpp_core_unsupported_subset_returns_explicit_error(monkeypatch, tmp_path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    monkeypatch.setenv("MaterialDFT_BACKEND", "cpp_core")
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        payload = _payload(case_id="cpp_static_unsupported_case")
        payload["input"]["settings"]["xc"] = "NONE"
        payload["input"]["settings"]["kpoints"]["grid"] = [2, 1, 1]
        calc = await client.post("/v1/calc/static", json=payload)
        assert calc.status_code == 200
        result = calc.json()
        assert result["status"] == "failed"
        assert result["output"]["status"] == "error"
        assert result["output"]["error"]["type"] == "INPUT_INVALID"
        assert "kpoints" in result["output"]["error"]["message"]


async def test_calc_static_cpp_core_monkhorst_pack_supported(monkeypatch, tmp_path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    monkeypatch.setenv("MaterialDFT_BACKEND", "cpp_core")
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        payload = _payload(case_id="cpp_static_mp_case")
        bohr_to_ang = 0.529177210903
        a_ang = 10.0 * bohr_to_ang
        payload["input"]["structure"]["lattice"] = [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]]
        payload["input"]["structure"]["atoms"] = [
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ]
        payload["input"]["settings"]["xc"] = "NONE"
        payload["input"]["settings"]["encut_ev"] = 6.0 * 27.211386245988
        payload["input"]["settings"]["nelm"] = 20
        payload["input"]["settings"]["mix_beta"] = 0.4
        payload["input"]["settings"]["kpoints"] = {"scheme": "Monkhorst-Pack", "grid": [2, 1, 1]}

        calc = await client.post("/v1/calc/static", json=payload)
        assert calc.status_code == 200
        result = calc.json()
        assert result["status"] == "succeeded"
        assert result["output"]["status"] == "ok"
        assert result["run_meta"]["backend"] == "cpp_core"
        assert result["run_meta"]["kpoints_scheme"] == "Monkhorst-Pack"
        assert result["run_meta"]["n_kpoints"] == 2


async def test_calc_relax_cpp_core_contains_ionic_fields(monkeypatch, tmp_path) -> None:
    if not materialdft_cpp_core.is_available():
        pytest.skip("materialdft_cpp_core binary module is unavailable in this environment")

    monkeypatch.setenv("MaterialDFT_BACKEND", "cpp_core")
    app = create_app(tmp_path / "runs", auto_execute=False)
    async with _client(app) as client:
        payload = _payload(case_id="cpp_relax_case")
        bohr_to_ang = 0.529177210903
        a_ang = 10.0 * bohr_to_ang
        payload["input"]["structure"]["lattice"] = [[a_ang, 0.0, 0.0], [0.0, a_ang, 0.0], [0.0, 0.0, a_ang]]
        payload["input"]["structure"]["atoms"] = [
            {"element": "H", "position": [0.0, 0.0, 0.0]},
            {"element": "H", "position": [0.5, 0.5, 0.5]},
        ]
        payload["input"]["settings"]["xc"] = "NONE"
        payload["input"]["settings"]["encut_ev"] = 6.0 * 27.211386245988
        payload["input"]["settings"]["nelm"] = 20
        payload["input"]["settings"]["mix_beta"] = 0.4
        payload["input"]["settings"]["nsw"] = 3
        payload["input"]["settings"]["ediffg"] = -1.0e6

        calc = await client.post("/v1/calc/relax", json=payload)
        assert calc.status_code == 200
        result = calc.json()
        assert result["status"] == "succeeded"
        assert result["output"]["status"] == "ok"
        assert result["output"]["converged_ionic"] is True
        assert result["output"]["ionic_steps"] >= 1
        assert result["output"]["ionic_stop_reason"] == "force_threshold"
        assert "final_structure" in result["output"]
        assert result["diagnostics"]["ionic"]["available"] is True
        assert result["diagnostics"]["ionic"]["converged"] is True
        assert isinstance(result["diagnostics"]["ionic"].get("trace"), list)

        run_id = result["run_id"]
        ionic_diag = await client.get(f"/v1/runs/{run_id}/diagnostics/ionic")
        assert ionic_diag.status_code == 200
        ionic_payload = ionic_diag.json()["ionic"]
        assert ionic_payload["available"] is True
        assert isinstance(ionic_payload.get("trace"), list)

        contract = await client.get(f"/v1/runs/{run_id}/contract")
        assert contract.status_code == 200
        contract_payload = contract.json()
        validator = Draft202012Validator(json.loads(SCHEMA_PATH.read_text(encoding="utf-8")))
        errors = sorted(validator.iter_errors(contract_payload), key=lambda e: list(e.path))
        assert not errors
